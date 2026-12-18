#!/usr/bin/env python3
"""The maintainer release tool (feature_release_updates FR-2, FR-3, FR-4, Tasks 1.5 and 1.6,
D-A12; feature_open_source_release FR-5, FR-6, FR-12, FR-13): make the release key, then build,
sign, verify, check and publish a release from a tag. Maintainer-only: tools/ is never shipped
in a release. No `minisign` binary is needed. docs/RELEASING.md is the public release runbook.

    <venv>/bin/python -m tools.release.release lock    [--repo .]
    <venv>/bin/python -m tools.release.release keygen  --secret-key /media/usb/igorlm-release.key
                                                       [--public-dir igorlm/release/keys]
    <venv>/bin/python -m tools.release.release build   --tag v0.9.0 [--out dist] [--notes-file F]
                                                       [--config tools/release/release.json]
                                                       [--embed-token-file F
                                                        [--embed-token-key KEY]]
    <venv>/bin/python -m tools.release.release sign    --manifest dist/manifest.json
                                                       --secret-key /media/usb/igorlm-release.key
                                                       [--overwrite]
    <venv>/bin/python -m tools.release.release verify  --tag v0.9.0 --manifest dist/manifest.json
                                                       [--archive dist/igorlm-0.9.0.zip]
    <venv>/bin/python -m tools.release.release publish --tag v0.9.0 --manifest dist/manifest.json
                                                       --archive dist/igorlm-0.9.0.zip [--dry-run]
                                                       [--config F | --repo-url URL]
    <venv>/bin/python -m tools.release.release check-public dist/igorlm-0.9.0.zip
                                                       [--manifest dist/manifest.json] [--sig S]
                                                       [--repo .] [--tag v0.9.0] [--denylist F]
    <venv>/bin/python -m tools.release.release publish-github --tag v0.9.0 --dist dist
                                                       [--repo .] [--repo-url URL] [--denylist F]
    <venv>/bin/python -m tools.release.release promote --manifest dist/manifest.json --to stable
                                                       --out dist/stable

lock     regenerates requirements.lock from requirements.txt with uv (Task 1.7): a universal,
         hash-pinned resolve for Python >= 3.11 on every OS (lock_argv). Run it after changing
         requirements.txt and commit both; build refuses a lock that does not cover the pins.
build    refuses a dirty work tree, a missing tag or one that is not v<MAJOR>.<MINOR>.<PATCH>,
         igorlm/VERSION != the tag, a top-level path include.txt does not classify, and a
         requirements.lock that does not cover requirements.txt. It reads everything at the tag
         (the tree, include.txt, the release config, the lock), so the same tag builds the same
         zip with the same toolchain (zlib builds may differ; the signed sha256 is what counts).
         --config PATH names the release config at the tag (default tools/release/release.json);
         its channel_source is one of the client's sources (channel.SOURCES) and its channel_url
         must pass the client's own rule (channel.check_source_url).
         --embed-token-file F (a self-hosted private channel only) ships that channel's
         READ-ONLY download token inside the zip at igorlm/release/channel-token (mode 0600),
         so the people installing it enter nothing (anyone holding the zip can fetch later
         zips; rotate the token to cut that off). F holds the token alone on one line, or, with
         --embed-token-key KEY, is an env-style file whose KEY=value line holds it (e.g.
         --embed-token-file ~/release-tokens.env --embed-token-key RELEASE_READ_TOKEN). The
         token is never printed, never in the manifest or RELEASE.json,
         and never in git: build refuses when that path is present in the work tree or tracked
         (now or at the tag). Without the option the zip carries no token, and build says so.
         A github channel is public and anonymous: build refuses --embed-token-file for it
         (feature_open_source_release FR-5).
keygen   makes an Ed25519 release key (signing.py): the passphrase-encrypted secret key at
         --secret-key (mode 0600; keep it off the release machine, e.g. on a USB stick) and the
         minisign-format public key <KEYID>.pub in --public-dir (default igorlm/release/keys/
         of --repo), to commit and release. It asks for the passphrase twice and never overwrites
         a key file. Run it a second time, onto another medium, for the escrowed backup key (Q-11).
sign     signs the manifest into <manifest>.minisig in minisign's prehashed `ED` format, with the
         trusted comment "igorlm <ver> channel=<ch> archive_sha256=<sha>". It asks for the
         passphrase once and refuses to replace an existing signature unless --overwrite.
         keygen and sign take --passphrase-fd N to read the passphrase as one line from an
         inherited file descriptor instead of the terminal (tests and scripts; never put the
         passphrase in argv or the environment).
verify   checks the signature with the keyring OF THE TAG (igorlm/release/keys/ at the tag), so
         a release signed by a key its own tree does not trust is caught before publishing.
publish  (a self-hosted Forgejo/Gitea channel) verifies as above, then attaches the archive,
         the signature and the manifest (in that order) to the immutable release v<ver> in the
         releases repo (the forgejo channel_url of --config at the tag, or --repo-url), never
         replacing an asset (publish.py, D-A11). The token is read from
         IGORLM_RELEASE_PUBLISH_TOKEN. --dry-run prints the plan and sends nothing.
check-public refuses a zip that is not fit for the public repo (public_release.py, FR-12): it
         carries igorlm/release/channel-token, its RELEASE.json source is not github, or
         scrub.py finds a forbidden identifier in a file or path (the denylist of --repo, or
         --denylist, joins the generic rules). With --manifest it also verifies the signature
         with the tag's keyring, as verify does.
publish-github runs check-public's zip checks on <dist>/igorlm-<ver>.zip, verifies
         <dist>/manifest.json(.minisig) with the trusted keys of --repo (read as files), then
         PRINTS the commands that publish it on GitHub (FR-13, OD-14): two cp lines naming the
         manifest for its channel, a draft `gh release create` with the three assets, and the
         `gh release edit --draft=false` that publishes the draft. It starts no program, writes
         nothing and never talks to GitHub: the maintainer runs the commands.
promote  writes the same version's manifest for another channel (sign, verify, publish it next).

The signature and public key files are minisign's, so `minisign -Vm <manifest> -P <public key>`
still checks a release by hand. Whether pip accepts the lock on Windows is spike 0.2's question. Exit
codes: 0 done, 1 refused, 2 usage or environment (no passphrase could be read, no publish token).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone

if __package__ in (None, ""):                  # run as a script: make the repo importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from igorlm.release import channel as ch  # noqa: E402
from igorlm.release import manifest as mf  # noqa: E402
from igorlm.release import tree as rtree  # noqa: E402
from igorlm.release import verify as mv  # noqa: E402
from igorlm.version import SEMVER  # noqa: E402
from tools.release import archive  # noqa: E402
from tools.release import public_release  # noqa: E402
from tools.release import publish as pub  # noqa: E402
from tools.release import scrub  # noqa: E402
from tools.release import signing  # noqa: E402
from tools.release.errors import Refused  # noqa: E402

CONFIG_PATH = "tools/release/release.json"
INCLUDE_PATH = "tools/release/include.txt"
VERSION_PATH = "igorlm/VERSION"
KEYS_PATH = "igorlm/release/keys"
REQUIREMENTS, LOCK = "requirements.txt", "requirements.lock"
TAG = re.compile(r"v(" + SEMVER.pattern + ")")
PIN = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*([^\s;]+)\s*(;.*)?")
GIT_TIMEOUT_S = 60
EXIT_OK, EXIT_REFUSED, EXIT_USAGE = 0, 1, 2
CONFIG_FIELDS = {"state_schema": int, "requires_python": str, "min_version": str,
                 "channel": str, "channel_source": str}
PASSPHRASE_FD_HELP = ("read the passphrase as one line from this inherited file descriptor "
                      "instead of the terminal (tests, scripts)")


@dataclass(frozen=True)
class BuildResult:
    """What `build` wrote: the archive, the unsigned manifest, and the archive's sha256/size."""

    version: str
    zip_path: str
    manifest_path: str
    sha256: str
    size: int
    token_embedded: bool = False


@dataclass(frozen=True)
class ReleaseConfig:
    """tools/release/release.json at the tag."""

    state_schema: int
    requires_python: str
    min_version: str
    channel: str
    channel_source: str
    channel_url: str | None


# ---- git at the tag --------------------------------------------------------------------------
def _git(repo: str, *args: str) -> bytes | None:
    """`git -C repo <args>`'s stdout, or None when it fails."""
    try:
        r = subprocess.run(["git", "-C", repo, *args], capture_output=True, check=False,
                           timeout=GIT_TIMEOUT_S, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def _show(repo: str, commit: str, path: str) -> bytes | None:
    """The bytes of `path` at `commit`, or None when it is not there."""
    return _git(repo, "show", f"{commit}:{path}")


def check_clean(repo: str) -> None:
    """Refuse a work tree with uncommitted changes to tracked files."""
    status = _git(repo, "status", "--porcelain", "--untracked-files=no")
    if status is None:
        raise Refused(f"{repo} is not a git work tree")
    if status.strip():
        raise Refused("the work tree has uncommitted changes; commit or stash them first")


def resolve_tag(repo: str, tag: str) -> tuple[str, str]:
    """(version, commit) of a `v<MAJOR>.<MINOR>.<PATCH>` tag that exists in `repo`."""
    m = TAG.fullmatch(tag)
    version = m.group(1) if m else None
    if version is None:
        raise Refused(f"tag {tag!r} must look like v<MAJOR>.<MINOR>.<PATCH> (e.g. v0.9.0)")
    commit = _git(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}")
    if not commit:
        raise Refused(f"tag {tag} does not exist; create it on the commit being released")
    return version, commit.decode().strip()


def check_version_file(repo: str, commit: str, tag: str, version: str) -> None:
    """Refuse when igorlm/VERSION at the tag is not the tag's version."""
    raw = _show(repo, commit, VERSION_PATH)
    found = raw.decode(errors="replace").strip() if raw is not None else "absent"
    if found != version:
        raise Refused(f"{VERSION_PATH} at {tag} is {found}, not {version}: bump it, commit, re-tag")


def read_config(repo: str, commit: str, tag: str, path: str = CONFIG_PATH) -> ReleaseConfig:
    """The release config at `path` (default tools/release/release.json) at the tag, every field
    exactly typed (nothing coerced); the channel source and URL by the client's own rule."""
    where = f"{path} at {tag}"
    raw = _show(repo, commit, path)
    try:
        doc = json.loads(raw) if raw is not None else None
    except ValueError as e:
        raise Refused(f"{where} is not JSON: {e}") from e
    if not isinstance(doc, dict):
        raise Refused(f"{where} is missing or not a JSON object")
    for key, kind in CONFIG_FIELDS.items():
        if type(doc.get(key)) is not kind:
            raise Refused(f"{where}: {key} must be of type {kind.__name__}, "
                          f"got {doc.get(key)!r}")
    if doc["channel_source"] not in ch.SOURCES:
        raise Refused(f"{where}: channel_source must be one of "
                      f"{', '.join(ch.SOURCES)}, got {doc['channel_source']!r}")
    url = doc.get("channel_url")
    if url is not None and type(url) is not str:
        raise Refused(f"{where}: channel_url must be a string or null, got {url!r}")
    if url is not None:
        _check_channel_url(url, doc["channel_source"], where)
    return ReleaseConfig(state_schema=doc["state_schema"], requires_python=doc["requires_python"],
                         min_version=doc["min_version"], channel=doc["channel"],
                         channel_source=doc["channel_source"], channel_url=url)


def _check_channel_url(url: str, source: str, where: str) -> None:
    """Refuse a channel_url that would ship to every user but that the client must refuse, by
    the client's own rule (channel.check_source_url; a local path never ships): not https,
    carrying credentials, or (forgejo, github) not https://<host>/<owner>/<repo>. The URL is
    not echoed: it may hold a secret."""
    try:
        ch.check_source_url(source, url, local_ok=False)
    except ch.ChannelError as e:
        reason = "credentials" if "credentials" in str(e) else "not a usable releases URL"
        raise Refused(f"{where}: channel_url is {reason} "
                      f"(channel_source {source}); fix it before releasing") from None


# ---- the lock --------------------------------------------------------------------------------
def _norm(name: str) -> str:
    """A PEP 503 normalised project name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _logical_lines(text: str) -> list[str]:
    """requirements-file lines with backslash continuations joined and comments dropped."""
    out, cur = [], ""
    for raw in text.splitlines():
        line = raw.split(" #", 1)[0].rstrip() if not raw.lstrip().startswith("#") else ""
        if line.endswith("\\"):
            cur += line[:-1] + " "
            continue
        cur += line
        if cur.strip():
            out.append(cur.strip())
        cur = ""
    if cur.strip():
        out.append(cur.strip())
    return out


def lock_problems(requirements: str, lock: str) -> list[str]:
    """Why `lock` does not cover `requirements` (empty when it does): every requirements.txt line
    must be an exact `name==version` pin present in the lock, and every lock entry must carry at
    least one --hash."""
    locked: dict[str, list[str]] = {}
    problems = []
    for line in _logical_lines(lock):
        if line.startswith("-"):
            continue
        req, _sep, _opts = line.partition(" --")
        m = PIN.fullmatch(req.strip())
        if m is None:
            problems.append(f"{LOCK}: {req.strip()!r} is not an exact name==version pin")
            continue
        name, ver = _norm(m.group(1)), m.group(2)
        locked.setdefault(name, []).append(ver)
        if "--hash=" not in line:
            problems.append(f"{LOCK}: {name}=={ver} has no --hash")
    for line in _logical_lines(requirements):
        m = PIN.fullmatch(line)
        if m is None:
            problems.append(f"{REQUIREMENTS}: {line!r} is not an exact name==version pin")
            continue
        name, ver = _norm(m.group(1)), m.group(2)
        if name not in locked:
            problems.append(f"{REQUIREMENTS} pins {name}=={ver}; {LOCK} does not")
        elif ver not in locked[name]:
            have = ", ".join(f"{name}=={v}" for v in locked[name])
            problems.append(f"{REQUIREMENTS} pins {name}=={ver}; {LOCK} has {have}")
    return problems


LOCK_PYTHON = "3.11"                  # the lowest Python a release supports (release.json)
LOCK_TIMEOUT_S = 600
LOCK_HEADER = (
    "# requirements.lock: every dependency of requirements.txt, pinned with hashes, for every OS\n"
    "# (feature_release_updates Task 1.7). GENERATED: do not edit. Regenerate after changing\n"
    "# requirements.txt, from the repo root, with uv on PATH:\n"
    "#   <venv>/bin/python -m tools.release.release lock\n"
    "# which runs: {command}\n"
    "# Each release builds its venv from it: pip install --require-hashes --no-deps -r <this>.\n")


def lock_argv() -> list[str]:
    """The one command that makes requirements.lock (run in the repo root): a universal resolve
    (platform markers kept, so Windows and macOS install from the same file) for Python >=
    LOCK_PYTHON, with every artifact's sha256."""
    return ["uv", "pip", "compile", "--universal", "--generate-hashes",
            "--python-version", LOCK_PYTHON, "--no-header", REQUIREMENTS, "-o", LOCK]


def write_lock(repo: str) -> str:
    """Regenerate <repo>/requirements.lock with lock_argv() and put LOCK_HEADER on top; its
    path. Refused when uv is missing or fails, or the result does not cover requirements.txt."""
    argv = lock_argv()
    path = os.path.join(repo, LOCK)
    try:
        with open(path, "rb") as f:
            before: bytes | None = f.read()
    except FileNotFoundError:
        before = None
    try:
        p = subprocess.run(argv, cwd=repo, capture_output=True, text=True,
                           timeout=LOCK_TIMEOUT_S, stdin=subprocess.DEVNULL, check=False)
    except FileNotFoundError as e:
        raise Refused("uv is not on PATH: install it (https://docs.astral.sh/uv/) and re-run") \
            from e
    except subprocess.TimeoutExpired as e:
        raise Refused(f"uv did not finish within {LOCK_TIMEOUT_S} s") from e
    if p.returncode != 0:
        raise Refused(f"uv pip compile failed (exit {p.returncode}): {p.stderr.strip()[-2000:]}")
    with open(path, encoding="utf-8") as f:
        body = f.read()
    text = LOCK_HEADER.format(command=" ".join(argv)) + body
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(repo, REQUIREMENTS), encoding="utf-8") as f:
        problems = lock_problems(f.read(), text)
    if problems:
        if before is None:
            os.remove(path)
        else:
            with open(path, "wb") as f:
                f.write(before)                  # a refused lock never stays on disk
        raise Refused(f"the new {LOCK} does not cover {REQUIREMENTS}:\n  " + "\n  ".join(problems))
    return path


def check_lock(repo: str, commit: str, tag: str) -> bytes:
    """The lock's bytes at the tag, after refusing a missing or stale one."""
    req, lock = _show(repo, commit, REQUIREMENTS), _show(repo, commit, LOCK)
    if req is None or lock is None:
        raise Refused(f"{REQUIREMENTS} and {LOCK} must both be tracked at {tag}")
    problems = lock_problems(req.decode(), lock.decode())
    if problems:
        raise Refused(f"{LOCK} is stale at {tag} (regenerate it):\n  " + "\n  ".join(problems))
    return lock


# ---- the embedded channel token ---------------------------------------------------------------
def check_no_token_in_source(repo: str, commit: str, tag: str) -> None:
    """Refuse a channel token at tree.EMBEDDED_TOKEN in the work tree, in the index or at the
    tag: it is only ever added to the archive from a file outside the repo."""
    path = rtree.EMBEDDED_TOKEN
    fix = ("the channel token never lives in the source tree: keep it outside the repo and pass "
           "--embed-token-file")
    if os.path.lexists(os.path.join(repo, *path.split("/"))):
        raise Refused(f"{path} is present in {repo}; delete it ({fix})")
    if (_git(repo, "ls-files", "--", path) or b"").strip():
        raise Refused(f"{path} is tracked in {repo}; `git rm --cached` it and rotate the token "
                      f"({fix})")
    if _show(repo, commit, path) is not None:
        raise Refused(f"{path} is tracked at {tag}; rotate the token and tag a commit without it "
                      f"({fix})")


def _unquote(value: str) -> str:
    """`value` without one pair of matching surrounding quotes (single or double)."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def _env_value(text: str, key: str, path: str) -> str:
    """The value of `key` in env-file `text` (blank lines and # comments skipped, an optional
    `export ` prefix, the value optionally quoted); Refused, never quoting a value, when the key
    is missing or set twice."""
    values = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, sep, value = line.partition("=")
        if sep and name.strip() == key:
            value = _unquote(value.strip())
            if any(c in value for c in "\"'#"):
                raise Refused(f"the {key} line of the token file {path} has a stray quote or # "
                              f"(an unbalanced quote or a trailing comment): write it as "
                              f"{key}=<token> or {key}=\"<token>\"")
            values.append(value)
    if not values:
        raise Refused(f"the token file {path} has no {key}= line")
    if len(values) > 1:
        raise Refused(f"the token file {path} sets {key} more than once")
    return values[0]


def _sole_line(text: str, path: str) -> str:
    """The one non-blank line of `text`; Refused (never quoting it) otherwise, or when it looks
    like a KEY=value line."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) != 1 or "=" in lines[0]:
        raise Refused(f"the token file {path} must hold only the token, on one line; for an "
                      "env-style KEY=value file name the key with --embed-token-key")
    return lines[0]


def read_embed_token(path: str, key: str | None = None) -> str:
    """The token to embed, from `path`: its only line, or with `key` the value of its KEY=value
    line. Refused, never quoting the file, when it cannot be read or the token is not one run
    of printable ASCII."""
    try:
        text = _read(path, "token file").decode("utf-8")
    except UnicodeDecodeError as e:
        raise Refused(f"the token file {path} is not UTF-8") from e
    token = _sole_line(text, path) if key is None else _env_value(text, key, path)
    if not ch.TOKEN_SHAPE.fullmatch(token):
        where = f"{key} in {path}" if key else path
        raise Refused(f"the token ({where}) is not one run of printable ASCII with no spaces")
    return token


# ---- build -----------------------------------------------------------------------------------
def _utc(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime(mf.PUBLISHED_FORMAT)


def select_at(repo: str, commit: str, tag: str) -> dict[str, archive.TreeFile]:
    """The allowlisted tree at the tag, after refusing unclassified or missing paths."""
    include = _show(repo, commit, INCLUDE_PATH)
    if include is None:
        raise Refused(f"{INCLUDE_PATH} is not tracked at {tag}")
    try:
        sel = archive.select(archive.read_tree(repo, commit),
                             archive.parse_allowlist(include.decode()))
    except archive.ArchiveError as e:
        raise Refused(str(e)) from e
    if sel.unclassified:
        raise Refused(f"top-level paths at {tag} that {INCLUDE_PATH} does not classify: "
                      f"{', '.join(sel.unclassified)} (ship them, or list them with '-')")
    if sel.missing:
        raise Refused(f"allowlisted paths missing at {tag}: {', '.join(sel.missing)}")
    return sel.files


def release_json(cfg: ReleaseConfig, version: str, commit: str, built_at: str, lock: bytes,
                 channel: str, channel_url: str) -> bytes:
    """RELEASE.json: what the installed tree is (version.py reads it, FR-1/FR-2)."""
    doc = {"schema": 1, "product": mf.PRODUCT, "version": version, "commit": commit,
           "built_at": built_at, "state_schema": cfg.state_schema,
           "requires_python": cfg.requires_python, "lock_sha256": hashlib.sha256(lock).hexdigest(),
           "channel": channel, "channel_source": cfg.channel_source, "channel_url": channel_url}
    return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()


def build(repo: str, tag: str, out_dir: str, *, channel: str | None = None,
          channel_url: str | None = None, archive_url: str | None = None,
          published: str | None = None, notes: str = "", embed_token_file: str | None = None,
          embed_token_key: str | None = None, config: str = CONFIG_PATH) -> BuildResult:
    """Build `igorlm-<ver>.zip` and its unsigned `manifest.json` into `out_dir` from `tag`,
    with the release config `config` read at the tag, and with the channel token from
    `embed_token_file` (read_embed_token) at tree.EMBEDDED_TOKEN when given (refused for a
    github channel: it is public and anonymous). Nothing is written unless every check
    passes."""
    if embed_token_key is not None and embed_token_file is None:
        raise Refused("--embed-token-key names a line of --embed-token-file; give the file too")
    check_clean(repo)
    version, commit = resolve_tag(repo, tag)
    check_no_token_in_source(repo, commit, tag)
    cfg = read_config(repo, commit, tag, config)
    if embed_token_file is not None and cfg.channel_source == ch.GITHUB:
        raise Refused(f"{config} at {tag} names a github channel, which is public and never "
                      "uses a token: build it without --embed-token-file (a pilot build names "
                      "its config with --config)")
    token = read_embed_token(embed_token_file, embed_token_key) if embed_token_file else None
    check_version_file(repo, commit, tag, version)
    files = select_at(repo, commit, tag)
    lock = check_lock(repo, commit, tag)
    url = channel_url or cfg.channel_url
    if not url:
        raise Refused(f"channel_url is not set in {config} at {tag} and --channel-url was not "
                      "given (forgejo, github: https://<host>/<owner>/<repo> of the releases "
                      "repo)")
    _check_channel_url(url, cfg.channel_source,            # the override ships too
                       "--channel-url" if channel_url else f"{config} at {tag}")
    chan = channel or cfg.channel
    stamp = (_git(repo, "show", "-s", "--format=%ct", commit) or b"").strip()
    if not stamp.isdigit():
        raise Refused(f"cannot read the committer time of {tag}")
    built_at = _utc(int(stamp))
    files = {**files, "RELEASE.json": archive.TreeFile(
        archive.FILE_MODE, release_json(cfg, version, commit, built_at, lock, chan, url))}
    if token is not None:
        files[rtree.EMBEDDED_TOKEN] = archive.TreeFile(rtree.TOKEN_MODE, (token + "\n").encode())
    data = archive.zip_bytes(files, f"igorlm-{version}")
    name = f"igorlm-{version}.zip"
    sha = hashlib.sha256(data).hexdigest()
    m = mf.Manifest(schema=mf.SCHEMA, product=mf.PRODUCT, channel=chan, version=version,
                    published=published or _utc(int(datetime.now(timezone.utc).timestamp())),
                    min_version=cfg.min_version, requires_python=cfg.requires_python,
                    state_schema=cfg.state_schema, notes=notes,
                    archive=mf.Archive(name=name, url=archive_url or name, sha256=sha,
                                       size=len(data)))
    body = mf.dumps(m)
    try:
        mf.parse(body)                               # the client must accept what we sign
    except mf.ManifestError as e:
        raise Refused(f"the manifest {tag} would produce is invalid: {e}") from e
    os.makedirs(out_dir, exist_ok=True)
    zip_path, manifest_path = os.path.join(out_dir, name), os.path.join(out_dir, "manifest.json")
    with open(zip_path, "wb") as f:
        f.write(data)
    with open(manifest_path, "wb") as f:
        f.write(body)
    return BuildResult(version=version, zip_path=zip_path, manifest_path=manifest_path,
                       sha256=sha, size=len(data), token_embedded=token is not None)


# ---- sign and verify -------------------------------------------------------------------------
def trusted_comment(m: mf.Manifest) -> str:
    """The signed (trusted) comment of a manifest's signature."""
    return f"igorlm {m.version} channel={m.channel} archive_sha256={m.archive.sha256}"


def keyring_at(repo: str, commit: str, tag: str) -> dict[bytes, mv.PublicKey]:
    """The trusted keys in igorlm/release/keys/ at the tag."""
    listing = _git(repo, "ls-tree", "-z", "--name-only", f"{commit}:{KEYS_PATH}") or b""
    texts = []
    try:
        for name in listing.decode().split("\0"):
            if name.endswith(".pub"):
                texts.append((_show(repo, commit, f"{KEYS_PATH}/{name}") or b"").decode())
        ring = mv.keyring(texts)
    except (UnicodeDecodeError, mv.VerifyError) as e:
        raise Refused(f"the keyring at {tag} is broken: {e}") from e
    if not ring:
        raise Refused(f"{KEYS_PATH}/ at {tag} holds no key: add the release key's .pub first")
    return ring


def _read(path: str, what: str) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as e:
        raise Refused(f"cannot read the {what} {path}: {e.strerror}") from e


def verify_bytes(repo: str, tag: str, body: bytes, sig_file: bytes,
                 archive: bytes | None = None) -> str:
    """A one-line summary when `sig_file` is a valid signature of the manifest `body` by a key in
    the tag's keyring, the manifest describes the tag's version and (if given) `archive` matches
    it; Refused otherwise."""
    version, commit = resolve_tag(repo, tag)
    return verify_with_ring(keyring_at(repo, commit, tag), f"keyring of {tag}", version, tag,
                            body, sig_file, archive)


def verify_with_ring(ring: dict[bytes, mv.PublicKey], ring_name: str, version: str, tag: str,
                     body: bytes, sig_file: bytes, archive: bytes | None = None) -> str:
    """verify_bytes() against a keyring already read (`ring_name` says which, for the
    summary): the signature, the manifest's version and (if given) the archive's sha256."""
    try:
        sig = mv.verify(body, sig_file, ring)
        m = mf.parse(body)
    except (mv.VerifyError, mf.ManifestError) as e:
        raise Refused(f"the signed manifest does not verify: {e}") from e
    if m.version != version:
        raise Refused(f"the manifest is for {m.version}, the tag is {tag}")
    if archive is not None:
        got = hashlib.sha256(archive).hexdigest()
        if got != m.archive.sha256 or len(archive) != m.archive.size:
            raise Refused(f"the archive's sha256 {got} ({len(archive)} bytes) does not match the "
                          f"manifest's {m.archive.sha256} ({m.archive.size} bytes)")
    return (f"verified: igorlm {m.version} channel {m.channel}, archive {m.archive.name} "
            f"sha256 {m.archive.sha256}, signed by key {sig.key_id_hex} ({ring_name})")


def verify_release(repo: str, tag: str, manifest_path: str, sig_path: str | None = None,
                   archive_path: str | None = None) -> str:
    """verify_bytes() over the files at these paths."""
    archive = _read(archive_path, "archive") if archive_path is not None else None
    return verify_bytes(repo, tag, _read(manifest_path, "manifest"),
                        _read(sig_path or manifest_path + ".minisig", "signature"), archive)


# ---- CLI -------------------------------------------------------------------------------------
def _cmd_build(a: argparse.Namespace) -> int:
    notes = ""
    if a.notes_file:
        try:
            notes = _read(a.notes_file, "notes file").decode("utf-8")
        except UnicodeDecodeError as e:
            raise Refused(f"the notes file {a.notes_file} is not UTF-8: {e}") from e
    res = build(a.repo, a.tag, a.out, channel=a.channel, channel_url=a.channel_url,
                archive_url=a.archive_url, published=a.published, notes=notes,
                embed_token_file=a.embed_token_file, embed_token_key=a.embed_token_key,
                config=a.config)
    print(f"built {res.zip_path} ({res.size} bytes, sha256 {res.sha256})")
    if res.token_embedded:
        source = a.embed_token_file + (f" ({a.embed_token_key})" if a.embed_token_key else "")
        print(f"embedded the channel token from {source} at {rtree.EMBEDDED_TOKEN} (mode 0600): "
              "anyone holding this zip can download from the channel")
    else:
        print("no channel token embedded: a public channel needs none; on a private channel "
              "each user stores one (igorlmctl release config --token-stdin)")
    print(f"wrote {res.manifest_path} (unsigned): sign it, then verify")
    return EXIT_OK


def _cmd_keygen(a: argparse.Namespace) -> int:
    key = signing.generate()
    public = a.public_key or signing.default_public_path(
        a.public_dir or os.path.join(a.repo, KEYS_PATH), key)
    top = _git(a.repo, "rev-parse", "--show-toplevel")          # the real repo, not just cwd
    guard = top.decode(errors="replace").strip() if top else a.repo
    signing.check_new_paths(a.secret_key, public, guard)       # before the passphrase prompt
    signing.write_keypair(key, a.secret_key, public,
                          signing.obtain_passphrase(a.passphrase_fd, confirm=True))
    print(f"made release key {key.key_id_hex}")
    print(f"  secret key {a.secret_key} (encrypted, mode 0600): keep it offline; never commit it")
    print(f"  public key {public}: commit it and release it before signing with this key")
    return EXIT_OK


def _cmd_sign(a: argparse.Namespace) -> int:
    body = _read(a.manifest, "manifest")            # the bytes parsed are the bytes signed
    try:
        m = mf.parse(body)
    except mf.ManifestError as e:
        raise Refused(str(e)) from e
    out = signing.signature_path(a.manifest)
    signing.check_signature_target(out, a.overwrite)            # before the passphrase prompt
    key = signing.load_secret(a.secret_key, signing.obtain_passphrase(a.passphrase_fd,
                                                                      confirm=False))
    signing.sign_bytes(key, body, trusted_comment(m), out, a.overwrite)
    print(f"signed {a.manifest} -> {out} with key {key.key_id_hex}: now verify it against the tag")
    return EXIT_OK


def _cmd_verify(a: argparse.Namespace) -> int:
    print(verify_release(a.repo, a.tag, a.manifest, sig_path=a.sig, archive_path=a.archive))
    return EXIT_OK


def _publish_url(a: argparse.Namespace) -> str:
    """The releases repo URL: --repo-url, else the forgejo channel_url of --config at the tag."""
    if a.repo_url:
        return a.repo_url
    _version, commit = resolve_tag(a.repo, a.tag)
    cfg = read_config(a.repo, commit, a.tag, a.config)
    if cfg.channel_source != ch.FORGEJO or not cfg.channel_url:
        raise Refused(f"{a.config} at {a.tag} names no forgejo releases repo; pass "
                      "--config <the private channel's config> or --repo-url "
                      "https://<host>/<owner>/<repo>")
    return cfg.channel_url


def _cmd_publish(a: argparse.Namespace) -> int:
    # Read each file once: the bytes that are verified are the bytes that are uploaded.
    body = _read(a.manifest, "manifest")
    sig_file = _read(a.sig or a.manifest + ".minisig", "signature")
    archive = _read(a.archive, "archive")
    print(verify_bytes(a.repo, a.tag, body, sig_file, archive))
    plan = pub.plan_release(_publish_url(a), a.tag, body, sig_file, archive)
    if a.dry_run:
        print("dry run: nothing is sent")
        print("\n".join(pub.describe(plan)))
        return EXIT_OK
    token = pub.token_from_env()
    if token is None:
        print(f"set {pub.TOKEN_ENV} to your write:repository token first, without echoing it: "
              f"read -rs {pub.TOKEN_ENV} && export {pub.TOKEN_ENV}", file=sys.stderr)
        return EXIT_USAGE
    pub.publish(plan, pub.Forgejo(plan.repo, token), print)
    return EXIT_OK


def _cmd_check_public(a: argparse.Namespace) -> int:
    rules = public_release.checkout_rules(a.repo, a.denylist)
    archive_bytes = _read(a.zip, "archive")
    facts = public_release.check_zip(archive_bytes, rules)
    print(f"public zip: igorlm {facts.version} channel {facts.channel} ({ch.GITHUB} source), "
          f"no channel token, {facts.files} files with no forbidden identifier")
    if not a.manifest:
        print("signature not checked: pass --manifest (and --sig) to verify it")
        return EXIT_OK
    body = _read(a.manifest, "manifest")
    public_release.check_text(a.manifest, body, rules)
    tag = a.tag or f"v{facts.version}"
    print(verify_bytes(a.repo, tag, body, _read(a.sig or a.manifest + ".minisig", "signature"),
                       archive_bytes))
    return EXIT_OK


def _cmd_publish_github(a: argparse.Namespace) -> int:
    """FR-13: check the three files and print the gh commands. Starts no program (no git
    either: the keyring is this checkout's own files) and writes nothing."""
    m = TAG.fullmatch(a.tag)
    if m is None:
        raise Refused(f"tag {a.tag!r} must look like v<MAJOR>.<MINOR>.<PATCH> (e.g. v0.9.0)")
    version = m.group(1)
    repo = public_release.github_repo(a.repo_url or public_release.public_repo_url(a.repo))
    names = {"archive": f"igorlm-{version}.zip", "manifest": "manifest.json"}
    paths = {k: os.path.abspath(os.path.join(a.dist, n)) for k, n in names.items()}
    paths["signature"] = paths["manifest"] + ".minisig"
    data = {k: _read(p, k) for k, p in paths.items()}
    rules = public_release.checkout_rules(a.repo, a.denylist)
    facts = public_release.check_zip(data["archive"], rules)
    public_release.check_text(paths["manifest"], data["manifest"], rules)   # its notes are printed
    if facts.version != version:
        raise Refused(f"the zip is igorlm {facts.version}, the tag is {a.tag}")
    print(verify_with_ring(public_release.trusted_keys(a.repo, KEYS_PATH),
                           f"the trusted keys of {a.repo}", version, a.tag, data["manifest"],
                           data["signature"], data["archive"]))
    plan = pub.plan_release(f"https://github.com/{repo.owner}/{repo.name}", a.tag,
                            data["manifest"], data["signature"], data["archive"])
    if plan.assets[0].name != names["archive"] or plan.channel != facts.channel:
        raise Refused(f"the manifest names {plan.assets[0].name} on channel {plan.channel}; the "
                      f"zip is {names['archive']} on channel {facts.channel}")
    staged = {asset.name: os.path.join(os.path.dirname(paths["manifest"]), asset.name)
              for asset in plan.assets}
    copies = [(paths["manifest"], staged[f"manifest.{plan.channel}.json"]),
              (paths["signature"], staged[f"manifest.{plan.channel}.json.minisig"])]
    title = f"{repo.name} {version}"
    print("\nRun these yourself (nothing has been run or uploaded). Push the tag first.")
    print("# 1. give the manifest and its signature the names clients read:")
    print("\n".join(public_release.stage_commands(copies)))
    first, second = public_release.gh_commands(repo, a.tag, title, plan.notes,
                                              [staged[asset.name] for asset in plan.assets],
                                              prerelease=plan.prerelease)
    print("# 2. a DRAFT release with all three assets (anonymous clients do not see drafts):")
    print(first)
    print("# 3. look at the draft on GitHub (three assets, the notes), then publish it:")
    print(second)
    return EXIT_OK


def _cmd_promote(a: argparse.Namespace) -> int:
    published = a.published or _utc(int(datetime.now(timezone.utc).timestamp()))
    body = pub.promote(_read(a.manifest, "manifest"), a.to, published)
    out = os.path.join(a.out, "manifest.json")
    try:
        os.makedirs(a.out, exist_ok=True)
        with open(out, "wb") as f:
            f.write(body)
    except OSError as e:
        raise Refused(f"cannot write {out}: {e.strerror}") from e
    print(f"wrote {out} (channel {a.to}, unsigned): sign it, verify it, then publish it")
    return EXIT_OK


def _cmd_lock(a: argparse.Namespace) -> int:
    print(f"wrote {write_lock(a.repo)}: review the diff and commit it with requirements.txt")
    return EXIT_OK


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="release.py",
                                description="Build, sign, verify, publish and promote a release.")
    sub = p.add_subparsers(dest="command", required=True)
    lk = sub.add_parser("lock", help="regenerate requirements.lock from requirements.txt (uv)")
    lk.add_argument("--repo", default=".")
    lk.set_defaults(func=_cmd_lock)
    k = sub.add_parser("keygen", help="make a release key (secret key file + minisign .pub)")
    k.add_argument("--secret-key", required=True,
                   help="where to write the encrypted secret key: off the repo, e.g. a USB stick")
    where = k.add_mutually_exclusive_group()
    where.add_argument("--public-dir",
                       help=f"directory for <KEYID>.pub (default <repo>/{KEYS_PATH})")
    where.add_argument("--public-key", help="exact path of the .pub file to write")
    k.add_argument("--repo", default=".")
    k.add_argument("--passphrase-fd", type=int, help=PASSPHRASE_FD_HELP)
    k.set_defaults(func=_cmd_keygen)
    b = sub.add_parser("build", help="archive + unsigned manifest from a tag")
    b.add_argument("--repo", default=".")
    b.add_argument("--tag", required=True)
    b.add_argument("--out", default="dist")
    b.add_argument("--channel")
    b.add_argument("--channel-url")
    b.add_argument("--archive-url",
                   help="the archive URL written in the manifest (default: its name)")
    b.add_argument("--published", help="UTC YYYY-MM-DDTHH:MM:SSZ (default: now)")
    b.add_argument("--notes-file")
    b.add_argument("--config", default=CONFIG_PATH, metavar="PATH",
                   help=f"the release config, read at the tag (default {CONFIG_PATH}; a pilot "
                        "build names its own)")
    b.add_argument("--embed-token-file", metavar="FILE",
                   help="ship the channel's read-only token from FILE (the token alone on one "
                        "line, or a KEY=value file with --embed-token-key); never printed")
    b.add_argument("--embed-token-key", metavar="KEY",
                   help="the KEY=value line of --embed-token-file that holds the token")
    b.set_defaults(func=_cmd_build)
    s = sub.add_parser("sign", help="sign the manifest into <manifest>.minisig")
    s.add_argument("--manifest", required=True)
    s.add_argument("--secret-key", required=True, help="the secret key file keygen wrote")
    s.add_argument("--overwrite", action="store_true", help="replace an existing signature")
    s.add_argument("--passphrase-fd", type=int, help=PASSPHRASE_FD_HELP)
    s.set_defaults(func=_cmd_sign)
    v = sub.add_parser("verify", help="verify the signed manifest with the tag's keyring")
    v.add_argument("--repo", default=".")
    v.add_argument("--tag", required=True)
    v.add_argument("--manifest", required=True)
    v.add_argument("--sig")
    v.add_argument("--archive")
    v.set_defaults(func=_cmd_verify)
    u = sub.add_parser("publish", help="attach the verified release to v<ver> in the releases repo")
    u.add_argument("--repo", default=".")
    u.add_argument("--tag", required=True)
    u.add_argument("--manifest", required=True)
    u.add_argument("--sig")
    u.add_argument("--archive", required=True)
    u.add_argument("--repo-url",
                   help="https://<host>/<owner>/<repo> (default: channel_url at the tag)")
    u.add_argument("--config", default=CONFIG_PATH, metavar="PATH",
                   help=f"the release config at the tag whose forgejo channel_url is the "
                        f"releases repo when --repo-url is not given (default {CONFIG_PATH})")
    u.add_argument("--dry-run", action="store_true")
    u.set_defaults(func=_cmd_publish)
    c = sub.add_parser("check-public", help="refuse a zip that is not fit for the public repo")
    c.add_argument("zip", help="the built igorlm-<ver>.zip")
    c.add_argument("--repo", default=".", help="the checkout holding the tag (and the denylist)")
    c.add_argument("--manifest", help="also verify this signed manifest with the tag's keyring")
    c.add_argument("--sig")
    c.add_argument("--tag", help="default: v<the zip's version>")
    c.add_argument("--denylist", help=f"the private denylist (default: <repo>/{scrub.DENYLIST_PATH} "
                                      "when present; generic rules only otherwise)")
    c.set_defaults(func=_cmd_check_public)
    g = sub.add_parser("publish-github",
                       help="check a public release and PRINT the gh commands that publish it")
    g.add_argument("--repo", default=".", help="the checkout whose trusted keys verify it")
    g.add_argument("--tag", required=True)
    g.add_argument("--dist", required=True,
                   help="the directory holding igorlm-<ver>.zip, manifest.json(.minisig)")
    g.add_argument("--repo-url", help="https://github.com/<owner>/<repo> (default: repo_url "
                                      f"of {public_release.PUBLIC_CONFIG_PATH} in --repo)")
    g.add_argument("--denylist", help="as for check-public")
    g.set_defaults(func=_cmd_publish_github)
    r = sub.add_parser("promote", help="the same version's manifest for another channel")
    r.add_argument("--manifest", required=True)
    r.add_argument("--to", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--published", help="UTC YYYY-MM-DDTHH:MM:SSZ (default: now)")
    r.set_defaults(func=_cmd_promote)
    return p


def main(argv: list[str]) -> int:
    """Run one subcommand; 0 done, 1 refused, 2 usage or environment."""
    args = _parser().parse_args(argv)
    try:
        return args.func(args)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except signing.NoPassphrase as e:
        print(f"no passphrase: {e}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
