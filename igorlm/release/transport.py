"""The release channel's one HTTP path (feature_release_updates NFR-5, FR-5), shared by the
client and the maintainer's publish tool.

Rules:
  * only `https:` URLs, or `http:` to a loopback host (tests); nothing else is requested;
  * the token goes only in `Authorization: token <t>`, never in a URL, a log or an error;
  * a redirect to the same scheme, host and port is followed. A redirect to another origin is
    refused unless the caller allows that host (`redirect_hosts`, exact lower-case host names;
    empty by default). Spike 0.1 (Forgejo 15, 2026-11-23) found that Forgejo's
    /<owner>/<repo>/releases/download/<tag>/<name> answers 200 with no redirect, so Forgejo and
    static channels allow none; spike 1.0 of feature_open_source_release (2026-11-24) found that
    GitHub's answers 302 to its asset host, which the github source allows (github.py);
  * an allowed cross-origin hop must be https (http only between loopback hosts, for tests; never
    a downgrade from https), carry no credentials, and a chain has at most MAX_REDIRECTS hops;
  * the Authorization header goes only to the origin the request was made for: it is removed on
    the first hop to another origin and never comes back, so a redirect is not a way for the
    token to reach another host;
  * no error names a redirect target's URL (an asset host's URL carries signed parameters); a
    Response from another origin carries the requested URL, not the final one;
  * every request has a timeout, a response body can be capped, and proxies from the environment
    are honoured (urllib's default handlers);
  * an HTTP error status is returned as a Response; only transport failures raise TransportError.

Stdlib only.
"""
from __future__ import annotations

import http.client
import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin, urlsplit

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
DEFAULT_TIMEOUT_S = 30.0
READ_CHUNK = 1 << 16
MAX_REDIRECTS = 3
NO_REDIRECT_HOSTS: frozenset[str] = frozenset()


class TransportError(Exception):
    """The request could not be made or completed (refused URL, network, timeout, cap).
    `kind`: KIND_NETWORK (the default), KIND_TOO_LARGE (a body over its cap) or KIND_REDIRECT
    (a redirect the rules refuse), so callers never classify by the message's text."""

    def __init__(self, message: str, kind: str = "network") -> None:
        self.kind = kind
        super().__init__(message)


KIND_NETWORK, KIND_TOO_LARGE, KIND_REDIRECT = "network", "too-large", "redirect"


@dataclass(frozen=True)
class Response:
    """An HTTP answer: status, lower-cased headers, body and the final URL (the requested URL
    when the answer came from another origin: never an asset host's signed URL)."""

    status: int
    body: bytes
    url: str
    headers: dict[str, str] = field(default_factory=dict)

    def json(self) -> Any:
        """The body as JSON; TransportError when it is not."""
        try:
            return json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as e:
            raise TransportError(f"{self.url} did not answer JSON: {e}") from e


def _origin(url: str) -> tuple[str, str, int | None]:
    """(scheme, host, port) of `url`; ValueError for a malformed port."""
    parts = urlsplit(url)
    return parts.scheme, (parts.hostname or "").lower(), parts.port


def check_url(url: str) -> None:
    """Refuse anything but https:, or http: to a loopback host, and any URL that carries
    credentials (they would end up in logs and errors; the token has its own setting)."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        _port = parts.port
    except ValueError as e:                    # its text may quote the URL: not echoed
        raise TransportError("refused a malformed URL (bad host or port)") from e
    if parts.username is not None or parts.password is not None:
        raise TransportError("refused a URL with credentials in it; the token goes in its own "
                             "setting, never in a URL")
    if not host:
        raise TransportError(f"refused {url!r}: no host")
    if parts.scheme == "https" or (parts.scheme == "http" and host in LOOPBACK_HOSTS):
        return
    raise TransportError(f"refused {url!r}: only https (or http to loopback) is allowed")


def _has_credentials(url: str) -> bool:
    parts = urlsplit(url)
    return parts.username is not None or parts.password is not None


def redirect_refusal(from_url: str, target: str, redirect_hosts: frozenset[str],
                     hop: int) -> str | None:
    """Why the redirect from `from_url` to `target` (hop number `hop`, 1-based) must not be
    followed, or None to follow it (the module docstring's rules). The reason never quotes
    `target`: at most its host name."""
    if hop > MAX_REDIRECTS:
        return f"more than {MAX_REDIRECTS} redirects"
    try:
        src, dst = _origin(from_url), _origin(target)
        credentials = _has_credentials(target)
    except ValueError:
        return "a redirect to a malformed URL (bad host or port)"
    if credentials:
        return "a redirect to a URL with credentials in it"
    if src == dst:
        return None
    scheme, host, _port = dst
    if src[0] == "https" and scheme != "https":
        return "a redirect from https to plain http"
    if not (scheme == "https" or (scheme == "http" and host in LOOPBACK_HOSTS
                                  and src[1] in LOOPBACK_HOSTS)):
        return "a redirect to a URL that is not https"
    if host not in redirect_hosts:
        return (f"a redirect to another host ({host or 'none'}) that this request does not "
                "allow; the release host is expected to answer directly")
    return None


class _AllowlistRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect under redirect_refusal(); drop Authorization once the chain leaves the
    origin the request was made for. One instance serves one request (it counts the hops)."""

    def __init__(self, url: str, redirect_hosts: frozenset[str]) -> None:
        super().__init__()
        self._url = url
        self._origin = _origin(url)
        self._hosts = frozenset(h.lower() for h in redirect_hosts)
        self._hops = 0
        self.left_origin = False

    def redirect_request(self, req: urllib.request.Request, fp: Any, code: int, msg: str,
                         headers: Any, newurl: str) -> urllib.request.Request | None:
        target = urljoin(req.full_url, newurl)
        self._hops += 1
        why = redirect_refusal(req.full_url, target, self._hosts, self._hops)
        if why is not None:
            fp.close()
            raise TransportError(f"refused {self._url}: {why}", KIND_REDIRECT)
        new = super().redirect_request(req, fp, code, msg, headers, target)
        if new is not None and _origin(target) != self._origin:
            self.left_origin = True
            new.remove_header("Authorization")
            # ProxyHandler stores proxy credentials as a request header, which urllib copies
            # into the redirected request; it adds them again when a proxy applies there.
            new.remove_header("Proxy-authorization")
        return new


def _opener(url: str, handler: _AllowlistRedirect) -> urllib.request.OpenerDirector:
    """An opener for `url`: environment proxies for real hosts, never for loopback (a test's
    token must not travel to a proxy in clear text)."""
    if (urlsplit(url).hostname or "").lower() in LOOPBACK_HOSTS:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}), handler)
    return urllib.request.build_opener(handler)


def _read(handle: Any, max_bytes: int | None, url: str) -> bytes:
    """The whole body, refusing more than `max_bytes` and fewer than its Content-Length."""
    chunks, total = [], 0
    try:
        while True:
            chunk = handle.read(READ_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if max_bytes is not None and total > max_bytes:
                raise TransportError(f"{url} sent more than {max_bytes} bytes", KIND_TOO_LARGE)
            chunks.append(chunk)
    except http.client.IncompleteRead as e:
        raise TransportError(f"{url} closed the connection mid-body: {e}") from e
    declared = (handle.headers.get("Content-Length") or "").strip() if handle.headers else ""
    if declared.isdigit() and int(declared) != total:
        raise TransportError(f"{url} closed after {total} of {declared} bytes")
    return b"".join(chunks)


def _final_url(url: str, answered: str | None, left_origin: bool) -> str | None:
    """The URL a Response names: `answered` when it has `url`'s origin and the chain never left
    it, else `url`. None when urllib stopped at a redirect to another origin it would not follow
    (a scheme other than http(s)): that is a refused redirect, not an answer."""
    if left_origin or not answered:
        return url
    try:
        same = _origin(answered) == _origin(url)
    except ValueError:
        same = False
    return answered if same else None


def request(method: str, url: str, *, token: str | None = None, data: bytes | None = None,
            headers: dict[str, str] | None = None, timeout: float = DEFAULT_TIMEOUT_S,
            max_bytes: int | None = None,
            redirect_hosts: frozenset[str] = NO_REDIRECT_HOSTS) -> Response:
    """Make one request under the rules above and return its Response (any HTTP status).
    `redirect_hosts`: the hosts a redirect may lead to from another origin (default: none)."""
    check_url(url)
    req = urllib.request.Request(url, data=data, method=method, headers=dict(headers or {}))
    if token:
        req.add_header("Authorization", f"token {token}")
    redirect = _AllowlistRedirect(url, redirect_hosts)
    try:
        with _opener(url, redirect).open(req, timeout=timeout) as resp:
            body = _read(resp, max_bytes, url)
            return Response(resp.status, body, url if redirect.left_origin else resp.geturl(),
                            {k.lower(): v for k, v in resp.headers.items()})
    except urllib.error.HTTPError as e:
        # The HTTPError's own text can quote a redirect target urllib refused: it is never
        # chained into the TransportErrors raised here (from None), and its body is not read.
        with e:
            final = _final_url(url, e.geturl(), redirect.left_origin)
            if final is None:                 # urllib refused a redirect itself (its scheme)
                raise TransportError(f"refused {url}: a redirect to a URL that is not http(s)",
                                     KIND_REDIRECT) from None
            try:
                body = _read(e, max_bytes, url) if e.fp is not None else b""
            except TransportError as err:
                raise TransportError(str(err), err.kind) from None
        return Response(e.code, body, final, {k.lower(): v for k, v in (e.headers or {}).items()})
    except TransportError:
        raise
    except (socket.timeout, TimeoutError) as e:
        raise TransportError(f"{url} did not answer within {timeout:g} s") from e
    except urllib.error.URLError as e:
        if isinstance(e.reason, (socket.timeout, TimeoutError)):
            raise TransportError(f"{url} did not answer within {timeout:g} s") from e
        raise TransportError(f"{url} could not be reached: {e.reason}") from e
    except ValueError as e:
        # http.client's ValueError quotes the offending value (an invalid header: the token
        # among them), so its text is never repeated.
        raise TransportError(f"{url} failed: the request was malformed ({type(e).__name__})") \
            from None
    except (OSError, http.client.HTTPException) as e:
        raise TransportError(f"{url} failed: {type(e).__name__}: {e}") from e
