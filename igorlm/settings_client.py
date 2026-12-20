"""The Settings TUI's only HTTP client (feature_settings_tui Phase 1, FR-3, FR-4, FR-5, NFR-4).

Every read and write the TUI makes goes through `Client.request()`, against the same daemon
Settings API the page uses (settings_page.py's ROUTES on 127.0.0.1:<IGORLM_DAEMON_PORT or
1236>). The client complies with the guard by construction: it connects from 127.0.0.1 and
sends no forwarding header. Its requests also meet the guard's other rules:

  - Host and Origin name the same loopback host:port (`headers_for`, one function);
  - POSTs are application/json and carry the per-process token;
  - Sec-Fetch-Site is never sent.

The token comes from the page itself (D-T1 = A): GET /settings, then the
`<meta name="igorlm-token">` tag, parsed with html.parser. It changes when the daemon
restarts, so a POST refused with the guard's token reason is retried once after one refetch; a
second refusal is returned as it came (FR-5). No other 403 is ever retried.

The connection is http.client straight to 127.0.0.1, so http_proxy, HTTP_PROXY and all_proxy
never apply (NFR-4). Outcomes are a small Result: a refused, reset or timed-out connection is
`down`, a non-JSON body is "HTTP <status>", and a service that is not IgorLM is named as such.
The client never raises for a network outcome. Stdlib only (NFR-1); one Client is used by one
thread at a time (the TUI's single worker), so its token cache needs no lock.
"""
from __future__ import annotations

import html.parser
import http.client
import json
import re
import urllib.parse
from typing import Any, NamedTuple

from igorlm import model_select as ms
from igorlm.hostos import net as hostnet

DEFAULT_TIMEOUT_S = 60.0          # NFR-2: longer than the daemon's 30 s `lms` timeout
LOOPBACK = "127.0.0.1"
TOKEN_HEADER = "X-IgorLM-Token"
TOKEN_META = "igorlm-token"
PAGE_PATH = "/settings"
PAGE_PATHS = (PAGE_PATH, "/dashboard")     # one page, two addresses (settings_page.PAGE_PATHS)
BODY_MAX = 8 * 1024 * 1024        # a bigger answer is no Settings payload
# The guard's reason for a bad token (settings_page.guard): the only 403 that is retried.
TOKEN_REFUSAL = "Settings token"
HISTORY_SCAN_RUN = "/settings/api/history-scan/run"   # the launch scan's route (FR-22)
PERFORMANCE_DATA = "/settings/api/performance/data"    # the report's data (Phase 10 FR-60)
# Routes whose 404 is the daemon's own answer when its body is a JSON object with an "error"
# (the data route before any build), not another service.
ANSWERED_404 = frozenset({PERFORMANCE_DATA})
# The daemon's Settings routes (settings_page.ROUTES but its report frame, whose 404 means "no
# report yet" and which this client never asks for; T-05 pins them). A 404 on one of them (but
# an ANSWERED_404 route's JSON error), or a non-JSON 2xx from a JSON API route, is another service.
API_ROUTES = ("/settings/api/state", "/settings/api/catalog", "/settings/api/selection",
              "/settings/api/test", "/settings/api/setup/act", "/settings/api/home",
              "/settings/api/mode", "/settings/api/footer", "/settings/api/restart",
              "/settings/api/performance", "/settings/api/performance/refresh",
              PERFORMANCE_DATA, "/settings/api/history-scan", "/settings/api/history-scan/cadence",
              HISTORY_SCAN_RUN, "/settings/api/autostart",
              # feature_dashboard Phase 7: Stop IgorLM, Unload models, Quit LM Studio
              "/settings/api/stop", "/settings/api/lmstudio/unload",
              "/settings/api/lmstudio/quit", "/settings/api/stop-all",
              # feature_dashboard Phase 9: the Update button (GET and POST)
              "/settings/api/update", "/settings/api/update/check",
              "/settings/api/update/rollback", "/settings/api/release/channel",
              "/settings/api/release/token",
              # feature_lmstudio_model_catalog Phase 3: the install job
              "/settings/api/catalog/install", "/settings/api/catalog/dismiss",
              "/settings/api/catalog/stop", "/settings/api/catalog/load",
              # feature_model_profiles Phase 4: model profiles
              "/settings/api/profiles", "/settings/api/profiles/set",
              "/settings/api/profiles/reset",
              # feature_lmstudio_management: the LM Studio tab's confirmed actions
              "/settings/api/lmstudio/act",
              # feature_igorlm_bench Phase C2: the daemon bench session (GET and POST)
              "/settings/api/bench/session",
              # feature_shared_lmstudio_keeper Phase 3: the keeper and the user hold
              "/settings/api/lmstudio/keeper")
ROUTES = PAGE_PATHS + API_ROUTES
# The launch scan's per-exchange timeout. The run route answers at once; a post is at most
# four exchanges (the token, the POST, and once more after a restart's new token), so a daemon
# that answered and then stalled holds the page for at most 4 x this.
LAUNCH_SCAN_TIMEOUT_S = 1.5
# secrets.token_urlsafe's alphabet: anything else could not be sent as a header value.
TOKEN_SHAPE = re.compile(r"[A-Za-z0-9_-]{16,256}")
# The TUI's tabs, in order: model_select.TUI_PANELS with settings_page.PANEL_LABELS' labels
# (that module imports starlette, so this stdlib layer keeps its own copy; T-05 pins them).
PANELS = (("models", "Models"), ("catalog", "Model catalog"), ("lmstudio", "LM Studio"),
          ("about", "About"))


class NotSettingsPage(ValueError):
    """The page at /settings carries no IgorLM token: it is not an IgorLM Settings page."""


class Result(NamedTuple):
    """One request's outcome.

    Attributes:
        ok: a 2xx status with a JSON object body.
        status: the HTTP status, or None when nothing answered.
        data: the JSON object body, or {} when there was none.
        error: the human message ("" when ok): the body's `error`, "HTTP <status>", or why
            IgorLM is not answering.
        down: nothing usable answered (refused, reset, timed out, or another service).
    """
    ok: bool
    status: int | None
    data: dict[str, Any]
    error: str
    down: bool


class _TokenParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.token: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "meta" and a.get("name") == TOKEN_META and self.token is None:
            self.token = a.get("content") or None


def parse_token(page: str) -> str:
    """The token in the Settings page's `<meta name="igorlm-token">` tag.

    Raises:
        NotSettingsPage: the page has no such tag, or its content is not a token's shape.
    """
    parser = _TokenParser()
    parser.feed(page)
    parser.close()
    if not parser.token or not TOKEN_SHAPE.fullmatch(parser.token):
        raise NotSettingsPage("this is not an IgorLM Settings page (no igorlm-token tag)")
    return parser.token


def headers_for(port: int, post: bool = False, token: str | None = None) -> dict[str, str]:
    """The guard-compliant headers (FR-4): Host always; for a POST also Origin (the same
    host:port), Content-Type application/json and the token. Never Sec-Fetch-Site."""
    host = f"{LOOPBACK}:{port}"
    if not post:
        return {"Host": host}
    return {"Host": host, "Origin": f"http://{host}", "Content-Type": "application/json",
            TOKEN_HEADER: token or ""}


def daemon_port() -> int:
    """The port of model_select.daemon_base() (IGORLM_DAEMON_PORT, else 1236)."""
    return urllib.parse.urlsplit(ms.daemon_base()).port or ms.DEFAULT_DAEMON_PORT


def _down(message: str) -> Result:
    return Result(False, None, {}, message, True)


def _is_foreign(path: str, status: int, data: dict[str, Any] | None) -> bool:
    """True when an answer from a Settings route cannot be the daemon's: a 404 on one of its
    routes (but an ANSWERED_404 route's JSON {"error"}), or a 2xx from a JSON API route that
    is not a JSON object."""
    route = path.split("?", 1)[0]
    if route not in ROUTES:
        return False
    if status == 404 and route in ANSWERED_404:
        return not (isinstance(data, dict) and "error" in data)
    return status == 404 or (route in API_ROUTES and 200 <= status < 300
                             and not isinstance(data, dict))


class Client:
    """The Settings API on 127.0.0.1:`port`.

    Attributes:
        port: the daemon's port.
        timeout: the per-request timeout in seconds (connect and each read).
        token_fetches: how often the token was fetched (once, plus one per daemon restart).
    """

    def __init__(self, port: int | None = None, timeout: float = DEFAULT_TIMEOUT_S) -> None:
        self.port = daemon_port() if port is None else port
        self.timeout = timeout
        self.token_fetches = 0
        self._token: str | None = None

    @property
    def where(self) -> str:
        """127.0.0.1:<port>, as the messages name it."""
        return f"{LOOPBACK}:{self.port}"

    def get(self, path: str) -> Result:
        """GET `path`."""
        return self.request("GET", path)

    def post(self, path: str, body: dict[str, Any]) -> Result:
        """POST `body` as JSON to `path`, with the token (fetched first when not cached)."""
        return self.request("POST", path, body)

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Result:
        """One Settings API call; a POST refused for its token is resent once (FR-5)."""
        if method != "POST":
            return self._send(method, path, None)
        if self._token is None:
            refused = self._refresh_token()
            if refused:
                return refused
        result = self._send(method, path, body)
        if result.status != 403 or TOKEN_REFUSAL not in result.error:
            return result
        refused = self._refresh_token()                # the daemon restarted: a new token
        return refused or self._send(method, path, body)

    def _refresh_token(self) -> Result | None:
        """Fetch the token from the page: None on success, else the failure as a Result."""
        self._token = None
        self.token_fetches += 1
        status, ctype, raw = self._exchange("GET", PAGE_PATH, None, headers_for(self.port))
        if status is None:
            return _down(raw.decode())
        if status != 200:
            return self._outcome(PAGE_PATH, status, ctype, raw)
        try:
            self._token = parse_token(raw.decode("utf-8", "replace"))
        except NotSettingsPage:
            return self._foreign()
        return None

    def _send(self, method: str, path: str, body: dict[str, Any] | None) -> Result:
        payload = None if body is None else json.dumps(body).encode()
        headers = headers_for(self.port, post=method == "POST", token=self._token)
        status, ctype, raw = self._exchange(method, path, payload, headers)
        if status is None:
            return _down(raw.decode())
        return self._outcome(path, status, ctype, raw)

    def _exchange(self, method: str, path: str, payload: bytes | None,
                  headers: dict[str, str]) -> tuple[int | None, str, bytes]:
        """(status, content type, body), or (None, "", the down message) when nothing
        answered. http.client directly: no proxy is ever consulted (NFR-4)."""
        conn = http.client.HTTPConnection(LOOPBACK, self.port, timeout=self.timeout)
        try:
            if not hostnet.port_open(self.port, LOOPBACK):
                raise hostnet.refusal()         # at once, and worded alike on both systems
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read(BODY_MAX + 1)
            return resp.status, resp.getheader("Content-Type") or "", raw
        except TimeoutError:
            return None, "", (f"IgorLM did not answer on {self.where} within "
                              f"{self.timeout:g} s").encode()
        except (OSError, http.client.HTTPException) as exc:
            why = getattr(exc, "strerror", None) or type(exc).__name__
            return None, "", f"IgorLM is not answering on {self.where} ({why})".encode()
        finally:
            conn.close()

    def _foreign(self) -> Result:
        return _down(f"something else is answering on {self.where}, not IgorLM")

    def _outcome(self, path: str, status: int, ctype: str, raw: bytes) -> Result:
        """The Result of an answer: JSON objects as data, anything else as "HTTP <status>"
        (as the page's `.catch(() => ({}))`), and another service named."""
        data = None
        if len(raw) <= BODY_MAX and "json" in ctype.lower():
            try:
                data = json.loads(raw)
            except ValueError:
                data = None
        if _is_foreign(path, status, data):
            return self._foreign()
        if not isinstance(data, dict):
            return Result(False, status, {}, f"HTTP {status}", False)
        ok = 200 <= status < 300
        error = "" if ok else str(data.get("error") or f"HTTP {status}")
        return Result(ok, status, data, error, False)


def scan_on_launch(base: str, timeout: float = LAUNCH_SCAN_TIMEOUT_S) -> str:
    """POST the history scan's run route on the daemon at `base` (http://127.0.0.1:<port>), the
    launcher's scan on app launch (feature_dashboard FR-22), and say in one line what it did.
    The route answers at once (the scan is the daemon's child), so this never waits for the
    scan; `timeout` bounds each exchange (see LAUNCH_SCAN_TIMEOUT_S). A refusal or no answer
    is only reported, never an error for the launch."""
    port = urllib.parse.urlsplit(base).port
    if port is None:
        return f"history scan not asked for: {base} names no port"
    result = Client(port, timeout).post(HISTORY_SCAN_RUN, {})
    if not result.ok:
        return f"history scan not started: {result.error}"
    status = result.data.get("status")
    if status == "started":
        return "history scan started in the background"
    if status == "off":
        return "the history scan is off: nothing scanned (Home > History scan)"
    return f"history scan: {status}"
