"""The release channel: its configuration and every network read the client makes
(feature_release_updates FR-5, NFR-5, D-A6, D-A11; Task 2.2).

Configuration, per field, highest wins (FR-5):

    RELEASE.json (the running release's defaults)
      < <config>/release-channel.json   {"channel", "url", "source"}
      < IGORLM_RELEASE_CHANNEL / IGORLM_RELEASE_URL
    token: IGORLM_RELEASE_TOKEN, else <config>/release-token (one line, mode 0600 on POSIX;
           a file readable by group or others is refused, EC-2), else the token built into the
           running version's tree (tree.EMBEDDED_TOKEN, shipped by `release.py build
           --embed-token-file`; pre-beta decision 1). The built-in token is used only while the
           channel URL has the origin of the release's own channel_url, so pointing the channel
           at another host never sends it there; one readable by others is made 0600 (it is
           IgorLM's own file), not refused. `token_state` says which: "set", "built in" or
           "not set", never the token. A github channel is anonymous: no token is read or sent
           for it, to any host, and `token_state` is "not used (public channel)"
           (feature_open_source_release FR-2).

Sources:
  forgejo  url = https://<host>/<owner>/<repo> (D-A11). The head is the highest `v<ver>` release
           (drafts skipped) whose assets include manifest.<channel>.json, found through the
           releases list; manifest, signature and archive come through the download route.
  static   url = an https base, a `file://` URL or a local/UNC directory (D-A6):
           <base>/manifest.<channel>.json and .minisig; the archive is relative to the manifest.
  github   url = https://github.com/<owner>/<repo>, or a GitHub Enterprise host
           (feature_open_source_release FR-1). The head is chosen by the forgejo rule
           (_best_release) over GitHub's releases list (per_page GITHUB_PAGE_SIZE, at most
           GITHUB_MAX_PAGES pages, stopping at a short page); manifest, signature and archive come
           through the download route, which redirects to GitHub's asset host (github.py).
`check_source_url` is the one per-source URL rule (the release tool uses it too).

Every read goes through `fetch`, which sends the token only to the channel's own origin (never
for a github channel), uses igorlm.release.transport for HTTP (https or loopback http only,
same-origin redirects only except a github channel's asset hosts, timeouts, body caps) and
refuses a local read outside the channel directory. A 403/429 that says a rate limit is used up
is "rate-limited" with when to retry, for every source; nothing retries it. Errors are
ChannelError with a typed `reason`; no message ever carries the token. Stdlib only.
"""
from __future__ import annotations

import contextlib
import os
import re
import stat
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import url2pathname

from igorlm.release import atomic, forgejo, github, transport, tree
from igorlm.release.tree import ReleaseInfo
from igorlm.version import SEMVER

SETTINGS_FILE = "release-channel.json"
TOKEN_FILE = "release-token"
ENV_CHANNEL, ENV_URL, ENV_TOKEN = ("IGORLM_RELEASE_CHANNEL", "IGORLM_RELEASE_URL",
                                   "IGORLM_RELEASE_TOKEN")
PUBLISH_TOKEN_ENV = "IGORLM_RELEASE_PUBLISH_TOKEN"      # the maintainer's (tools/release)
FORGEJO, STATIC, GITHUB = "forgejo", "static", "github"
SOURCES = (FORGEJO, STATIC, GITHUB)
CHANNEL_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")      # as manifest.py's _CHANNEL
TOKEN_SHAPE = re.compile(r"[\x21-\x7e]{1,512}")              # printable ASCII, no spaces
TOKEN_SET, TOKEN_BUILT_IN, TOKEN_NOT_SET = "set", "built in", "not set"
TOKEN_NOT_USED = "not used (public channel)"
DEFAULT_TIMEOUT_S = 30.0
LIST_CAP = 4 << 20
PAGE_SIZE = 50
MAX_PAGES = 20
GITHUB_PAGE_SIZE = 100
GITHUB_MAX_PAGES = 2
RATE_LIMITED_STATUSES = (403, 429)
MAX_RETRY_S = 86400                 # a longer retry-after is shown as "later"


class ChannelError(Exception):
    """A channel read or setting that failed. `reason`: config, token-permissions, network,
    not-found, http, rate-limited, too-large or listing."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


@dataclass(frozen=True)
class ChannelConfig:
    """The resolved channel. The token never appears in repr() or str()."""

    channel: str
    url: str
    source: str
    token: str | None = field(default=None, repr=False)
    token_built_in: bool = False

    @property
    def token_state(self) -> str:
        """Where the token comes from, for people: "set" (the environment or the stored
        token), "built in" (shipped in the release), "not set", or "not used (public channel)"
        for a github channel. Never the token itself."""
        if self.source == GITHUB:
            return TOKEN_NOT_USED
        if not self.token:
            return TOKEN_NOT_SET
        return TOKEN_BUILT_IN if self.token_built_in else TOKEN_SET

    def __str__(self) -> str:
        return f"channel {self.channel} ({self.source}) at {self.url}, token {self.token_state}"


@dataclass(frozen=True)
class Head:
    """Where the channel's newest manifest is: its release tag and version when the source
    knows them before the manifest is read (forgejo), and the two URLs."""

    tag: str | None
    version: str | None
    manifest_url: str
    signature_url: str


def without_secrets(env: Mapping[str, str]) -> dict[str, str]:
    """`env` without the release tokens: what child processes (pip, the smoke, an installer)
    get, so a token never reaches their output or their own children."""
    return {k: v for k, v in env.items() if k not in (ENV_TOKEN, PUBLISH_TOKEN_ENV)}


# ---- configuration ----------------------------------------------------------------------------
def _settings(config_dir: str) -> dict:
    path = os.path.join(config_dir, SETTINGS_FILE)
    try:
        doc = atomic.read_json_object(path)
    except FileNotFoundError:
        return {}
    if doc is None:
        raise ChannelError("config", f"{path} is not a JSON object; fix or delete it")
    return doc


def _check_fields(ch: str | None, url: str | None, source: str | None) -> None:
    if ch is not None and not (isinstance(ch, str) and CHANNEL_NAME.fullmatch(ch)):
        raise ChannelError("config", f"not a channel name: {ch!r} (lowercase letters, digits, -)")
    if isinstance(url, str) and "@" in urlsplit(url).netloc:
        raise ChannelError("config", "a channel URL must not carry credentials; the token has "
                                     "its own setting (config --token-stdin)")
    if url is not None and not (isinstance(url, str) and url.strip() == url and url):
        raise ChannelError("config", f"not a channel URL: {url!r}")
    if source is not None and source not in SOURCES:
        raise ChannelError("config", f"not a channel source: {source!r} (one of {SOURCES})")


URL_SHAPES = {FORGEJO: "https://<host>/<owner>/<repo>", GITHUB: github.SHAPE,
              STATIC: "an https base URL"}


def _url_refusal(source: str, url: str, local_ok: bool = True) -> ChannelError:
    """The config error for a `source` URL that breaks its rule: the shape, and whether it
    carries credentials; never the URL itself (it may hold a query or a password)."""
    try:
        credentials = "@" in urlsplit(url).netloc
    except ValueError:
        credentials = False
    shape = URL_SHAPES[source] + (" or a local directory" if source == STATIC and local_ok else "")
    why = "; it must not carry credentials (the token has its own setting)" if credentials else ""
    return ChannelError("config", f"a {source} channel URL must be {shape}{why}")


def _repo(source: str, url: str) -> forgejo.Repo | github.Repo:
    """The forgejo or github releases repo at `url`; ChannelError("config") naming the shape."""
    try:
        return (forgejo if source == FORGEJO else github).parse_repo_url(url)
    except forgejo.RepoUrlError:
        raise _url_refusal(source, url) from None


def check_source_url(source: str, url: str, *, local_ok: bool = True) -> None:
    """The one per-source URL rule: ChannelError("config") unless `url` is what `source` reads
    (forgejo and github: https://<host>/<owner>/<repo>; static: an https base, or a local
    directory or `file://` URL when `local_ok`). The release tool passes local_ok=False: a URL
    it ships must work for every user. The message names the rule, never the URL."""
    if source not in SOURCES:
        raise ChannelError("config", f"not a channel source: {source!r} (one of {SOURCES})")
    if source != STATIC:
        _repo(source, url)
        return
    if local_ok and _is_local(url):
        return
    try:
        transport.check_url(url)
    except transport.TransportError:
        raise _url_refusal(STATIC, url, local_ok) from None


def _token_mode_ok(path: str, system: str) -> bool:
    if system.startswith("win"):
        return True                     # %LOCALAPPDATA% is per-user; POSIX bits mean nothing
    return stat.S_IMODE(os.stat(path).st_mode) & 0o077 == 0


def _checked_token(token: str, source: str) -> str:
    """`token` when it is one run of printable ASCII; ChannelError naming `source` (never the
    token) otherwise. A line break in a header value would make http.client quote it in an
    error, which is how a token would reach a log."""
    if not TOKEN_SHAPE.fullmatch(token):
        raise ChannelError("config", f"{source} holds a malformed token (spaces, line breaks or "
                                     "non-ASCII); store it again with config --token-stdin")
    return token


def _token_text(path: str) -> str | None:
    """The stripped text of the token file at `path`; None when there is none. The error names
    the file and the kind of failure, never its content."""
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as e:
        raise ChannelError("config", f"cannot read {path}: {type(e).__name__}") from e


def read_token(config_dir: str, env: Mapping[str, str], system: str | None = None) -> str | None:
    """The token: IGORLM_RELEASE_TOKEN, else <config>/release-token, else None. A token file
    readable by group or others is refused on POSIX (EC-2); a malformed token is refused."""
    if env.get(ENV_TOKEN):
        return _checked_token(env[ENV_TOKEN], ENV_TOKEN)
    path = os.path.join(config_dir, TOKEN_FILE)
    text = _token_text(path)
    if text is None:
        return None
    if not _token_mode_ok(path, (system or sys.platform).lower()):
        raise ChannelError("token-permissions",
                           f"{path} can be read by other users; run: chmod 600 {path}")
    return _checked_token(text, path) if text else None


def read_built_in_token(release_root: str, system: str | None = None) -> str | None:
    """The token built into the release tree at `release_root` (tree.EMBEDDED_TOKEN), or None.
    One readable by group or others is made 0600 first rather than refused (EC-2): it is
    IgorLM's own file, the same for everyone holding the zip, and refusing it would leave the
    updater unable to reach its channel. A malformed one is refused without quoting it."""
    path = tree.embedded_token_path(release_root)
    if os.path.islink(path):
        raise ChannelError("config", f"{path} is a link; a release's built-in token is a plain "
                                     "file: install the release again")
    text = _token_text(path)
    if text is None:
        return None
    if not _token_mode_ok(path, (system or sys.platform).lower()):
        try:
            os.chmod(path, tree.TOKEN_MODE)
        except OSError as e:
            raise ChannelError("token-permissions",
                               f"{path} can be read by other users and could not be made "
                               f"private ({e.strerror or 'error'}); run: chmod 600 {path}") from e
    return _checked_token(text, path) if text else None


def _same_origin(a: str, b: str) -> bool:
    """Whether URLs `a` and `b` have one scheme, host and port (a malformed port: no)."""
    try:
        return _origin(a) == _origin(b)
    except ValueError:
        return False


def resolve(defaults: ReleaseInfo | None, config_dir: str, env: Mapping[str, str],
            system: str | None = None, *, release_root: str | None = None) -> ChannelConfig:
    """The channel configuration, field by field (module docstring). `release_root` is the
    running version's tree (versions/<v>), where a built-in token is looked for; None (a git
    checkout, or a caller with no release) means none."""
    saved = _settings(config_dir)
    base = defaults or ReleaseInfo("0.0.0", "", 0, "3.11", None, None, None)
    ch = env.get(ENV_CHANNEL) or saved.get("channel") or base.channel
    url = env.get(ENV_URL) or saved.get("url") or base.channel_url
    source = saved.get("source") or base.channel_source or FORGEJO
    _check_fields(ch, url, source)
    if not ch or not url:
        raise ChannelError("config", "no channel is configured (no channel name or URL in "
                                     f"RELEASE.json, {SETTINGS_FILE} or the environment)")
    if source == GITHUB:                # anonymous (FR-2): no token is read, none can be sent
        return ChannelConfig(channel=ch, url=url, source=source)
    token = read_token(config_dir, env, system)
    built_in = False
    if token is None and release_root and base.channel_url and _same_origin(url, base.channel_url):
        token = read_built_in_token(release_root, system)
        built_in = token is not None
    return ChannelConfig(channel=ch, url=url, source=source, token=token, token_built_in=built_in)


def write_settings(config_dir: str, *, channel: str | None = None, url: str | None = None,
                   source: str | None = None) -> None:
    """Set the given fields of <config>/release-channel.json (atomic); the others are kept.
    When both `url` and `source` are given, the URL must suit the source (check_source_url)."""
    _check_fields(channel, url, source)
    if url is not None and source is not None:
        check_source_url(source, url)
    doc = _settings(config_dir)
    for key, value in (("channel", channel), ("url", url), ("source", source)):
        if value is not None:
            doc[key] = value
    atomic.write_json(os.path.join(config_dir, SETTINGS_FILE), doc)


def write_token(config_dir: str, token: str) -> None:
    """Store the token in <config>/release-token, mode 0600, atomically."""
    token = token.strip()
    if not TOKEN_SHAPE.fullmatch(token):
        raise ChannelError("config", "the token must be one line of printable ASCII with no "
                                     "spaces")
    atomic.write_bytes(os.path.join(config_dir, TOKEN_FILE), (token + "\n").encode(), 0o600)


def clear_token(config_dir: str) -> None:
    """Delete <config>/release-token (absent: nothing to do). A token built into the release
    is not touched: it is used again from then on."""
    with contextlib.suppress(FileNotFoundError):
        os.unlink(os.path.join(config_dir, TOKEN_FILE))


# ---- reads ------------------------------------------------------------------------------------
def _is_local(url: str) -> bool:
    scheme = urlsplit(url).scheme.lower()
    return scheme == "file" or scheme == "" or (len(scheme) == 1 and url[1:2] == ":")


def _local_path(url: str) -> str:
    if urlsplit(url).scheme.lower() == "file":
        return os.path.realpath(url2pathname(unquote(urlsplit(url).path)))
    return os.path.realpath(url)


def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urlsplit(url)
    return parts.scheme.lower(), (parts.hostname or "").lower(), parts.port


def _read_local(cfg: ChannelConfig, url: str, max_bytes: int) -> bytes:
    root, path = _local_path(cfg.url), _local_path(url)
    try:
        inside = os.path.commonpath([root, path]) == root
    except ValueError:                                  # another drive (Windows)
        inside = False
    if not inside:
        raise ChannelError("config", f"{url} is outside the channel directory {cfg.url}")
    try:
        with open(path, "rb") as f:
            data = f.read(max_bytes + 1)
    except FileNotFoundError as e:
        raise ChannelError("not-found", f"{url} does not exist") from e
    except OSError as e:
        raise ChannelError("network", f"cannot read {url}: {e.strerror or e}") from e
    if len(data) > max_bytes:
        raise ChannelError("too-large", f"{url} is larger than {max_bytes} bytes")
    return data


MAX_HEADER_DIGITS = 15             # a longer number is not a time anyone can wait for


def _decimal(text: str | None) -> int | None:
    """`text` as a non-negative ASCII decimal integer of at most MAX_HEADER_DIGITS digits, else
    None (a server's header value: never a ValueError, however long)."""
    text = (text or "").strip()
    if len(text) > MAX_HEADER_DIGITS or not (text.isascii() and text.isdigit()):
        return None
    return int(text)


def _retry_when(retry: str | None, reset: str | None, now: float | None) -> str:
    """When to retry, from `retry-after` (seconds) or `x-ratelimit-reset` (epoch seconds, shown
    in local time); "later" for anything else, including a reset the platform cannot show or a
    retry-after over MAX_RETRY_S."""
    seconds = _decimal(retry)
    if retry is not None:
        return f"in {seconds} s" if seconds is not None and seconds <= MAX_RETRY_S else "later"
    epoch = _decimal(reset)
    if epoch is None:
        return "later"
    try:
        at = time.strftime("%Y-%m-%d %H:%M", time.localtime(epoch))
    except (OverflowError, OSError, ValueError):
        return "later"
    wait = max(0, epoch - int(now if now is not None else time.time()))
    return f"after {at} (local time, in about {(wait + 59) // 60} min)"


def rate_limit_message(status: int, headers: Mapping[str, str],
                       now: float | None = None) -> str | None:
    """What to tell people about a rate-limited answer (403/429 with `retry-after`, or with
    `x-ratelimit-remaining: 0`), or None when the answer is not one. Spike 1.0: GitHub answers an
    anonymous client with x-ratelimit-limit 60 and x-ratelimit-reset (epoch seconds)."""
    if status not in RATE_LIMITED_STATUSES:
        return None
    retry, remaining = headers.get("retry-after"), headers.get("x-ratelimit-remaining")
    if retry is None and (remaining or "").strip() != "0":
        return None
    when = _retry_when(retry, headers.get("x-ratelimit-reset"), now)
    return (f"answered HTTP {status}: the server's rate limit is used up; try again {when}. "
            "An anonymous limit counts every request from this network address")


def _request_options(cfg: ChannelConfig, url: str) -> tuple[str | None, frozenset[str],
                                                            dict[str, str]]:
    """(token, redirect hosts, headers) for a read of `url` on `cfg`'s channel: the token only
    for the channel's own origin and never for github; a github channel's asset hosts and
    User-Agent."""
    if cfg.source == GITHUB:
        return None, _repo(GITHUB, cfg.url).redirect_hosts, {"User-Agent": github.USER_AGENT}
    try:
        token = cfg.token if _origin(url) == _origin(cfg.url) else None
    except ValueError:
        token = None
    return token, transport.NO_REDIRECT_HOSTS, {}


def fetch(cfg: ChannelConfig, url: str, *, max_bytes: int,
          timeout: float = DEFAULT_TIMEOUT_S, headers: Mapping[str, str] | None = None) -> bytes:
    """The bytes at `url`, at most `max_bytes`. The token is sent only when `url` has the
    channel URL's own scheme, host and port, never for a github channel, never to a file.
    `headers` are added to the source's own (github: its User-Agent)."""
    if _is_local(url):
        if not _is_local(cfg.url):
            raise ChannelError("config", f"{url} is a local path but the channel is {cfg.url}")
        return _read_local(cfg, url, max_bytes)
    token, hosts, base = _request_options(cfg, url)
    try:
        r = transport.request("GET", url, token=token, timeout=timeout, max_bytes=max_bytes,
                              headers={**base, **(headers or {})}, redirect_hosts=hosts)
    except transport.TransportError as e:
        reason = "too-large" if e.kind == transport.KIND_TOO_LARGE else "network"
        raise ChannelError(reason, str(e)) from e
    if r.status == 404:
        raise ChannelError("not-found", f"{url} answered 404 (not found, or no access with this "
                                        "token)")
    limited = rate_limit_message(r.status, r.headers)
    if limited is not None:
        raise ChannelError("rate-limited", f"{url} {limited}")
    if r.status != 200:
        raise ChannelError("http", f"{url} answered HTTP {r.status}")
    return r.body


# ---- the channel's head -----------------------------------------------------------------------
def _tag_version(tag: object) -> str | None:
    if isinstance(tag, str) and tag.startswith(forgejo.TAG_PREFIX):
        v = tag[len(forgejo.TAG_PREFIX):]
        return v if SEMVER.fullmatch(v) else None
    return None


def _key(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split("."))


def _carries(release: dict, asset: str) -> bool:
    assets = release.get("assets")
    return isinstance(assets, list) and any(isinstance(a, dict) and a.get("name") == asset
                                            for a in assets)


def _best_release(releases: list[dict], asset: str) -> tuple[str, str] | None:
    """(tag, version) of the highest `v<semver>` release that is not a draft and carries
    `asset`, or None. The one head rule of the forgejo and github sources; a prerelease is
    eligible (channel membership is the manifest asset)."""
    best: tuple[tuple[int, ...], str, str] | None = None
    for rel in releases:
        version = _tag_version(rel.get("tag_name"))
        if version is None or rel.get("draft") is True or not _carries(rel, asset):
            continue
        if best is None or _key(version) > best[0]:
            best = (_key(version), version, rel["tag_name"])
    return None if best is None else (best[2], best[1])


def _release_page(cfg: ChannelConfig, url: str, timeout: float,
                  headers: Mapping[str, str] | None = None) -> list[dict]:
    """One page of a releases list route: a list of objects, else ChannelError("listing")."""
    body = fetch(cfg, url, max_bytes=LIST_CAP, timeout=timeout, headers=headers)
    try:
        doc = transport.Response(200, body, url).json()
    except transport.TransportError as e:
        raise ChannelError("listing", str(e)) from e
    if not isinstance(doc, list) or not all(isinstance(r, dict) for r in doc):
        raise ChannelError("listing", f"{url} did not answer a list of releases")
    return doc


def _releases(cfg: ChannelConfig, repo: forgejo.Repo, page_size: int,
              timeout: float) -> list[dict]:
    """Every release the list route returns, page by page until an empty page (at most
    MAX_PAGES)."""
    out: list[dict] = []
    for page in range(1, MAX_PAGES + 1):
        doc = _release_page(cfg, repo.api(f"/releases?limit={page_size}&page={page}"), timeout)
        out += doc
        if not doc:                  # a server may cap pages below `limit`: read to the end
            break
    return out


def _github_releases(cfg: ChannelConfig, repo: github.Repo, timeout: float) -> list[dict]:
    """GitHub's releases list, newest first: GITHUB_PAGE_SIZE per page, stopping at a short
    page, at most GITHUB_MAX_PAGES (one API request in the normal case, NFR-5)."""
    out: list[dict] = []
    for page in range(1, GITHUB_MAX_PAGES + 1):
        url = repo.api(f"/releases?per_page={GITHUB_PAGE_SIZE}&page={page}")
        doc = _release_page(cfg, url, timeout, github.API_HEADERS)
        out += doc
        if len(doc) < GITHUB_PAGE_SIZE:
            break
    return out


def _listed_head(cfg: ChannelConfig, releases: list[dict],
                 repo: forgejo.Repo | github.Repo) -> Head:
    """The Head of the best release in `releases` (_best_release), on `repo`'s download route;
    ChannelError("not-found") when none carries the channel's manifest."""
    name = forgejo.manifest_asset(cfg.channel)
    best = _best_release(releases, name)
    if best is None:
        raise ChannelError("not-found", f"no release on {cfg.url} carries {name}: nothing is "
                                        f"published on the {cfg.channel} channel")
    tag, version = best
    return Head(tag=tag, version=version, manifest_url=repo.download(tag, name),
                signature_url=repo.download(tag, forgejo.signature_asset(cfg.channel)))


def _forgejo_head(cfg: ChannelConfig, page_size: int, timeout: float) -> Head:
    repo = _repo(FORGEJO, cfg.url)
    return _listed_head(cfg, _releases(cfg, repo, page_size, timeout), repo)


def _github_head(cfg: ChannelConfig, timeout: float) -> Head:
    repo = _repo(GITHUB, cfg.url)
    return _listed_head(cfg, _github_releases(cfg, repo, timeout), repo)


def _static_head(cfg: ChannelConfig) -> Head:
    name = forgejo.manifest_asset(cfg.channel)
    if _is_local(cfg.url) and urlsplit(cfg.url).scheme.lower() != "file":
        manifest = os.path.join(cfg.url, name)
        return Head(None, None, manifest, manifest + forgejo.SIGNATURE_SUFFIX)
    base = cfg.url if cfg.url.endswith("/") else cfg.url + "/"
    manifest = urljoin(base, name)
    return Head(None, None, manifest, manifest + forgejo.SIGNATURE_SUFFIX)


def find_head(cfg: ChannelConfig, *, page_size: int = PAGE_SIZE,
              timeout: float = DEFAULT_TIMEOUT_S) -> Head:
    """Where the channel's newest manifest and signature are (module docstring)."""
    if cfg.source == FORGEJO:
        return _forgejo_head(cfg, page_size, timeout)
    if cfg.source == GITHUB:
        return _github_head(cfg, timeout)
    return _static_head(cfg)


def resolve_url(manifest_url: str, relative: str) -> str:
    """`relative` (a manifest's archive URL) resolved against the manifest's own URL or path."""
    if _is_local(manifest_url) and urlsplit(manifest_url).scheme.lower() != "file":
        return os.path.join(os.path.dirname(manifest_url), relative)
    return urljoin(manifest_url, relative)
