"""The Settings routes on the daemon (feature_lmstudio_multi_engine Task 4.2, FR-11, FR-12;
feature_lmstudio_model_catalog Phase 2: the tabs and the catalog state API).

  GET  /settings                 the static page, nonce'd inline JS/CSS: the shell
                                 (settings_page.html) with one tab and one panel fragment
                                 (settings_panels/<id>.html) per PANELS entry, assembled once
                                 at import
  GET  /settings/api/state       model_select.snapshot(): the list, discovery, live health and
                                 the FR-14 catalog badges
  GET  /settings/api/catalog     catalog_panel.Panel.state(): the catalog, LM Studio and About
  POST /settings/api/selection   validate() + save(): {"version": v, "selection": {...}}
  POST /settings/api/test        the advisory connection test (EC-16): {"url": ...}
  POST /settings/api/setup/act   one confirmed setup action (feature_lmstudio_setup_assistant
                                 Task 3.4): {"action", "fingerprint"} -> setup_actions.run(),
                                 which re-checks the view-only gate and the fingerprint
                                 against a fresh checklist and journals the attempt

The catalog's install job (feature_lmstudio_model_catalog Phase 3, slice 3a; the Runner is
catalog_jobs.Runner, passed in as `catalog_jobs`):

  POST /settings/api/catalog/install  {"entry": id} -> 202 {"job"} | 400 (not exactly a catalog
                                 id) | 409 (a job runs, the gate is closed, a hidden candidate,
                                 not a chat entry, it does not fit) | 503 (no job runner here)
  POST /settings/api/catalog/dismiss  {} -> 200 {"job": null} | 409 (the job still runs)
  POST /settings/api/catalog/stop     {} -> 202 {"job"} | 409 outside `downloading`: stop
                                 watching (D-C5); LM Studio keeps downloading. Not
                                 /settings/api/stop, which stops the daemon.
  POST /settings/api/catalog/load     {} (body ignored) -> 202 {"kick"} | 409 (the gate is
                                 closed, the autoload model is not a catalog one, it is already
                                 loaded, or lms ps failed) | 503 (no kick port): "Load now"
                                 (slice 3b, EC-25); catalog.load_now_refusal() decides.

Slice 3b: a selection save whose autoload identifier changed kicks the healer once through the
`on_autoload_change` port (FR-9, EC-23); the answer's "kick" says so ("started", "queued" or
null). validate() and the state API get the catalog port (catalog_panel.LocationRule) over the
same discovery read: FR-17's location rule and the pins rule.

Model profiles (feature_model_profiles Phase 4; the answers are profiles_api's, over the
daemon's profiles_api.Ports passed in as `profiles`):

  GET  /settings/api/profiles        profiles_api.block(): every catalog model's effective
                                     settings, sources, diffs, status and applicability, the
                                     models in use first, and the vision placement record
  POST /settings/api/profiles/set    {"entry", "setting", "value"} -> 200 block | 400 | 503,
                                     then the change port (the daemon reconciles at once)
  POST /settings/api/profiles/reset  {"entry"} -> 200 block | 400 | 503 ("Use approved
                                     settings")

The dashboard (feature_dashboard Phase 2; the handlers are dashboard_api.Dashboard's):

  GET  /dashboard                the same page as /settings (U-3: the main address)
  GET  /settings/api/home        the Home payload: {"boot_id", "daemon", "freshness",
                                 "engines", "setup", "routing", "footer", "savings", "job",
                                 "restart", "autostart", "power"}
  POST /settings/api/mode        {"mode"} -> 200 Home | 400 | 409 (a saved model list)
  POST /settings/api/footer      {"mode"} -> 200 Home | 400
  POST /settings/api/restart     {} -> 202 {"boot_id"} | 409 (not managed, or already pending)
  POST /settings/api/stop        {} -> 202 {"boot_id"} | 409 (not managed, or a restart or stop
                                 is already pending): Stop IgorLM (Phase 7 FR-30)
  POST /settings/api/lmstudio/unload
                                 {} -> 200 {"unloaded", "failed", "skipped_remote", "text"}
                                 | 503 (no model list: lms missing or failing) (FR-31)
  POST /settings/api/lmstudio/quit
                                 {} -> 200 {"state": quit | killed | not-running | daemon-down,
                                 "text"} | 409 (view-only host) | 503 (lms failed) (FR-32)
  POST /settings/api/stop-all    {} -> 202 {"lmstudio", "boot_id", "text"} | 409 (FR-33)
  POST /settings/api/autostart   {"enabled": bool} -> 200 Home | 400 | 409 (unavailable: off
                                 Linux, not unit-managed, or the units' state cannot be read)
                                 | 503 (systemctl failed; the state is unchanged)
  GET  /settings/api/performance          {"boot_id", "report", "job"}
  POST /settings/api/performance/refresh  {} -> 202 {"boot_id", "report", "job",
                                          "already": false}
                                          | 200 with "already": true (one build at a time)
  GET  /settings/api/performance/report   the stamped report for the Performance tab's
                                          sandboxed frame, with _report_headers() (its own
                                          CSP and X-Frame-Options SAMEORIGIN, the one frame
                                          header that is not DENY) | 404 when none is stamped
  GET  /settings/api/performance/data     the report's data (Phase 10 FR-60): the JSON file
                                          the build writes beside the report, plus "built_at"
                                          and "boot_id" | 404 {"error"} before any build; it
                                          never starts one (NFR-60)

One guard wraps every route in ROUTES (FR-12): the connection's own peer address must be this
machine and the request must carry no forwarding header (feature_settings_peer_guard FR-1..FR-3,
the rules in loopback.py), so a daemon bound to 0.0.0.0 by accident still refuses a remote
browser; the Host hostname must be a loopback name (any port: an `ssh -L <port>:127.0.0.1:1236`
arrives from this machine and works, a DNS-rebinding page carries its own name); the POSTs also
need Origin == "http://" + Host, Content-Type application/json and the per-process token
(embedded in the page, compared in constant time); a browser request that says it is cross-site
(Sec-Fetch-Site) is refused on every route. The version CAS is save()'s, under
state_lock, never the guard's. Every response carries X-Frame-Options and a CSP with a fresh
nonce; no CORS header is ever sent. Bodies are capped at 64 KB: a declared length over the cap
is refused before reading, an undeclared one while streaming. Discovery, the catalog facts,
save(), the connection test and a setup action run in a worker thread (anyio.to_thread),
never on the event loop (NFR-6).
"""
import hmac
import html
import json
import os
import secrets
import time
import urllib.parse
from collections.abc import Callable
from typing import Any

import anyio
from starlette.requests import Request
from starlette.responses import Response

from igorlm import backends
from igorlm import bench_session
from igorlm import briefing_log
from igorlm import catalog
from igorlm import catalog_jobs as cjobs   # the module; `catalog_jobs` is register()'s Runner
from igorlm import catalog_panel
from igorlm import dashboard_api
from igorlm import dashboard_state
from igorlm import favicon
from igorlm import history_scan_api
from igorlm import lmstudio_jobs
from igorlm import loopback
from igorlm import model_select as ms
from igorlm import perf_job
from igorlm import profiles_api
from igorlm import setup_actions
from igorlm.credit import CREDIT                   # the author credit: footer and About

BODY_MAX = 64 * 1024                               # NFR-6
TOKEN = secrets.token_urlsafe(32)                  # once per daemon process (FR-12)
BOOT_ID = secrets.token_urlsafe(12)                # once per daemon process: the page reloads
                                                   # when a restart gives a new one (FR-4)
TOKEN_HEADER = "X-IgorLM-Token"
_HERE = os.path.dirname(os.path.abspath(__file__))
PAGE_FILE = os.path.join(_HERE, "settings_page.html")
PANELS_DIR = os.path.join(_HERE, "settings_panels")
# The tabs' labels. Their ids are the URL hashes (/dashboard#home) and their order is
# model_select.SETTINGS_PANELS (feature_dashboard U-2), igorlmctl's list.
PANEL_LABELS = {"home": "Home", "performance": "Performance", "models": "Models",
                "catalog": "Model catalog", "lmstudio": "LM Studio", "about": "About"}
# Page tabs held out because their fragment (settings_panels/<id>.html) does not ship yet: a
# missing fragment fails the import. Empty since feature_dashboard Phase 3 shipped home and
# performance; test_settings_tabs T-28 fails while a shipped fragment's tab is left out.
AWAITING_FRAGMENTS: frozenset = frozenset()
PANELS = [(ident, PANEL_LABELS[ident]) for ident in ms.SETTINGS_PANELS
          if ident not in AWAITING_FRAGMENTS]
PAGE_PATHS = ("/settings", "/dashboard")           # one page, two addresses (U-3, FR-12)
REPORT_PATH = "/settings/api/performance/report"
PERFORMANCE_DATA_PATH = "/settings/api/performance/data"     # Phase 10 FR-60
# The history scan's routes (feature_dashboard Phase 6: FR-20..FR-22; history_scan_api).
# Stop IgorLM and LM Studio's power actions (feature_dashboard Phase 7: FR-30..FR-33).
POWER_ROUTES = {"/settings/api/stop": "POST", "/settings/api/lmstudio/unload": "POST",
                "/settings/api/lmstudio/quit": "POST", "/settings/api/stop-all": "POST"}
# Home's Update button (feature_dashboard Phase 9: FR-51, FR-52): one path, read with GET and
# acted on with POST, so its ROUTES entry names both methods. The guard checks by the request's
# own method (a POST gets the Origin, JSON and token checks), whatever the entry says.
UPDATE_PATH = "/settings/api/update"
UPDATE_CHECK_PATH = "/settings/api/update/check"   # Check for updates: a fetch, no pull
UPDATE_ROLLBACK_PATH = "/settings/api/update/rollback"   # a release install's Roll back
RELEASE_CHANNEL_PATH = "/settings/api/release/channel"   # feature_release_updates FR-13
RELEASE_TOKEN_PATH = "/settings/api/release/token"       # answers only "set" / "not set"
UPDATE_ROUTES = {UPDATE_PATH: "GET POST", UPDATE_CHECK_PATH: "POST", UPDATE_ROLLBACK_PATH: "POST",
                 RELEASE_CHANNEL_PATH: "POST", RELEASE_TOKEN_PATH: "POST"}
HISTORY_SCAN_ROUTES = {"/settings/api/history-scan": "GET",
                       "/settings/api/history-scan/cadence": "POST",
                       "/settings/api/history-scan/run": "POST"}
# The catalog's install job (Phase 3, slice 3a; Task 3.5).
CATALOG_INSTALL, CATALOG_DISMISS, CATALOG_STOP, CATALOG_LOAD = (
    "/settings/api/catalog/install", "/settings/api/catalog/dismiss", "/settings/api/catalog/stop",
    "/settings/api/catalog/load")
CATALOG_ROUTES = {CATALOG_INSTALL: "POST", CATALOG_DISMISS: "POST", CATALOG_STOP: "POST",
                  CATALOG_LOAD: "POST"}
# Model profiles (feature_model_profiles Task 4.1).
PROFILES_PATH, PROFILES_SET, PROFILES_RESET = (
    "/settings/api/profiles", "/settings/api/profiles/set", "/settings/api/profiles/reset")
PROFILE_ROUTES = {PROFILES_PATH: "GET", PROFILES_SET: "POST", PROFILES_RESET: "POST"}
# The LM Studio tab's management actions (feature_lmstudio_management, D-M11): one route,
# setup_actions.run_manage() behind it.
LMSTUDIO_ACT = setup_actions.MANAGE_ROUTE
# The daemon bench session (feature_igorlm_bench Phase C2, Task C2.5): GET its status, POST
# {begin | renew | end}; `igorlmctl bench --profile` (C3) is its client.
BENCH_SESSION = bench_session.ROUTE
NO_BENCH = "this IgorLM has no benchmark session here (no session service is wired)"
# The model keeper and the user hold (feature_shared_lmstudio_keeper Task 3.6): GET its lines,
# POST {"action": "now" | "hold" | "release"}; `igorlmctl lmstudio keeper|hold|release`.
KEEPER = "/settings/api/lmstudio/keeper"
NO_KEEPER = "this IgorLM has no model keeper here (no keeper is wired)"
# Phase C3 (C2's open MEDIUM, gate M6): while a bench session holds LM Studio, the POSTs that
# would disturb it are refused before their handler runs. Each changes what the session's
# restore checks (FR-C13: models.json, the overrides file, the routing-mode file, the loaded
# instances) or LM Studio itself, so the restore would end "not exact". Stop everything is
# refused rather than ended-then-run: ending first would race the daemon's own restore (its
# file put-back and the healer's reload), which quitting LM Studio would cut short. Restart,
# Stop IgorLM and Update stay allowed: the daemon's resume restores a session at its next
# start (EC-C2, EC-C5).
BENCH_GATED = ("/settings/api/selection", CATALOG_LOAD, PROFILES_SET, PROFILES_RESET,
               "/settings/api/setup/act", LMSTUDIO_ACT, "/settings/api/lmstudio/unload",
               "/settings/api/lmstudio/quit", "/settings/api/stop-all", "/settings/api/mode")
BENCH_REFUSAL = ("refused while a {line}: this would disturb the benchmark and its restore. "
                 "End the session first with `igorlmctl bench session end`, or wait until "
                 "it ends")
ROUTES = {"/settings": "GET", "/dashboard": "GET",
          "/settings/api/state": "GET", "/settings/api/catalog": "GET",
          "/settings/api/selection": "POST", "/settings/api/test": "POST",
          "/settings/api/setup/act": "POST", LMSTUDIO_ACT: "POST",
          "/settings/api/home": "GET", "/settings/api/mode": "POST",
          "/settings/api/footer": "POST", "/settings/api/restart": "POST",
          "/settings/api/performance": "GET", "/settings/api/performance/refresh": "POST",
          REPORT_PATH: "GET", PERFORMANCE_DATA_PATH: "GET", **HISTORY_SCAN_ROUTES,
          "/settings/api/autostart": "POST",               # Phase 6 FR-23: start at login
          **POWER_ROUTES, **UPDATE_ROUTES, **CATALOG_ROUTES, **PROFILE_ROUTES,
          BENCH_SESSION: "GET POST", KEEPER: "GET POST"}
_LOOPBACK = ("127.0.0.1", "localhost", "::1")
_CSP = ("frame-ancestors 'none'; default-src 'none'; script-src 'nonce-{n}'; "
        "style-src 'nonce-{n}'; connect-src 'self'; frame-src 'self'; img-src data:")
# The report frame's own policy (Design Risk Register row 2.4): the finished report has inline
# <style> and style= attributes and no script; the frame is sandboxed and only this page may
# frame it.
REPORT_CSP = ("default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
              "frame-ancestors 'self'; sandbox")


class PanelError(RuntimeError):
    """A Settings panel fragment is missing or malformed (raised at import, so the daemon
    refuses to start with a broken page instead of serving one)."""


def _fragment(folder, ident):
    """settings_panels/<ident>.html, which must open with its tabpanel section."""
    path = os.path.join(folder, f"{ident}.html")
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as exc:
        raise PanelError(f"Settings panel {ident!r}: {path} is missing or unreadable "
                         f"({exc})") from exc
    head = f'<section role="tabpanel" id="panel-{ident}" aria-labelledby="tab-{ident}"'
    if not text.lstrip().startswith(head):
        raise PanelError(f"Settings panel {ident!r}: {path} must start with {head}")
    return text.strip()


def _tab(ident, label, selected):
    """One role=tab button; only the selected tab is in the Tab order (roving tabindex)."""
    return (f'<button type="button" role="tab" id="tab-{ident}" aria-controls="panel-{ident}" '
            f'aria-selected="{"true" if selected else "false"}" '
            f'tabindex="{0 if selected else -1}" data-panel="{ident}">{html.escape(label)}'
            f'</button>')


DISPLAY_NAME = "IgorLM"     # the heading's one copy of the name: the lockup's alt, the fallback
_LOCKUP_SIZE = (263, 96)    # assets/igorlm-lockup-96.png in pixels; the class rule scales it


def heading(uri: str) -> str:
    """What h1#page-title holds: the lockup as one <img> whose alt is DISPLAY_NAME, or
    DISPLAY_NAME as text. The image is made only from an inline PNG, the form
    favicon.lockup_uri() returns; "" (no usable file) and any other string give the text, so
    no caller can put another address in the src."""
    name = html.escape(DISPLAY_NAME)
    if not uri.startswith(favicon.URI_PREFIX):
        return name
    width, height = _LOCKUP_SIZE
    return (f'<img class="brand-lockup" src="{html.escape(uri)}" alt="{name}" '
            f'width="{width}" height="{height}">')


def assemble(shell, panels, folder):
    """The page: `shell` with its {{TABS}} and {{PANELS}} markers replaced, one tab and one
    fragment per (id, label) in `panels`, in that order. The first panel is shown; the others
    carry `hidden` until the tab controller shows them. Every {{CREDIT}} marker, in the shell
    and in the fragments, becomes igorlm.credit.CREDIT, the one copy of the author credit.
    {{FAVICON}} becomes the tab icon's <link> tag (favicon.link_tag()) and {{HEADING}} the
    lockup image or the name (heading()): both are the same for every response, so they are
    filled here, once. {{NONCE}} and {{TOKEN}} stay for the per-response replace.

    Raises:
        PanelError: a fragment is missing, unreadable or does not open with its tabpanel.
    """
    tabs, bodies = [], []
    for i, (ident, label) in enumerate(panels):
        tabs.append(_tab(ident, label, i == 0))
        body = _fragment(folder, ident)
        bodies.append(body if i == 0 else body.replace("<section ", "<section hidden ", 1))
    page = shell.replace("{{TABS}}", "\n".join(tabs)).replace("{{PANELS}}", "\n".join(bodies))
    page = page.replace("{{CREDIT}}", html.escape(CREDIT))
    page = page.replace("{{FAVICON}}", favicon.link_tag())
    return page.replace("{{HEADING}}", heading(favicon.lockup_uri()))


with open(PAGE_FILE, encoding="utf-8") as _f:
    _SHELL = _f.read()
_PAGE = assemble(_SHELL, PANELS, PANELS_DIR)


def page_html(nonce):
    """The page as one response serves it: this response's nonce and the process's token."""
    return _PAGE.replace("{{NONCE}}", nonce).replace("{{TOKEN}}", TOKEN)


def _hostname(host):
    """The hostname of a Host header value, or None when it is not a valid host[:port]."""
    if not host or any(c in host for c in "/?#@\\ "):
        return None
    try:
        parts = urllib.parse.urlsplit("//" + host)
        _ = parts.port                                # raises on a non-numeric port
    except ValueError:
        return None
    return (parts.hostname or "").lower() or None


PEER_REFUSAL = ("Settings answers only requests from this machine, and this connection came "
                "from another address. From another machine, use an SSH tunnel: "
                f"{loopback.TUNNEL_HINT}, then open http://127.0.0.1:1236/settings")
FORWARDED_REFUSAL = ("a request carrying X-Forwarded-For, Forwarded or X-Real-IP is refused: "
                     "Settings never takes a forwarding header as proof that a request is "
                     "local. Connect directly from this machine, or through ssh -L")


def guard(method, path, host, origin, content_type, token, expected=None, *, peer, forwarded):
    """FR-12 as a pure function: None when the request may proceed, else (status, reason).

    `peer` is the connection's own peer address (request.client.host, or None) and
    `forwarded` whether the request carries any loopback.FORWARDING_HEADERS. Both are
    required keywords, so a caller that forgets them crashes instead of skipping the check.
    The checks run in order: 404 for a path outside ROUTES; 403 for a peer that is not this
    machine (feature_settings_peer_guard FR-1, FR-2), then 403 for a forwarding header (FR-3);
    403 for a foreign Host, Origin or token; 415 for a non-JSON POST."""
    if path not in ROUTES:
        return 404, "no such Settings route"
    if not loopback.is_loopback_peer(peer):
        return 403, PEER_REFUSAL
    if forwarded:
        return 403, FORWARDED_REFUSAL
    if _hostname(host) not in loopback.BIND_NAMES:
        return 403, "the Host must be 127.0.0.1, localhost or [::1] (any port)"
    if method != "POST":
        return None
    if not origin or origin.lower() != f"http://{host}".lower():
        return 403, "the Origin must be this page's own (http:// + Host)"
    if (content_type or "").split(";")[0].strip().lower() != "application/json":
        return 415, "the body must be application/json"
    want = TOKEN if expected is None else expected
    if not token or not hmac.compare_digest(token.encode(), want.encode()):
        return 403, "the Settings token is missing or wrong (reload the page)"
    return None


def _headers():
    """FR-12's headers with a fresh nonce (Cache-Control: no-store on the page and the API
    alike): (headers, nonce)."""
    nonce = secrets.token_urlsafe(16)
    h = {"X-Frame-Options": "DENY", "Content-Security-Policy": _CSP.format(n=nonce),
         "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
         "Cache-Control": "no-store"}
    return h, nonce


def _report_headers() -> dict[str, str]:
    """The report frame's headers: REPORT_CSP and X-Frame-Options SAMEORIGIN, the only frame
    header that is not DENY (Task 2.4)."""
    return {"X-Frame-Options": "SAMEORIGIN", "Content-Security-Policy": REPORT_CSP,
            "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store"}


def _json(status, payload):
    h, _nonce = _headers()
    return Response(json.dumps(payload), status_code=status, headers=h,
                    media_type="application/json")


def _denied(request):
    """The guard's refusal as a response, or None. Beyond FR-12, a browser request that says it
    comes from another site (Sec-Fetch-Site) is refused too: a foreign page cannot make the
    daemon run discovery through an <img> tag. The CLI and curl send no such header.

    This is the one place that reads the peer: the ASGI client address (None when the server
    gives none), and whether any forwarding header is present at all, empty or not."""
    h = request.headers
    if h.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
        return _json(403, {"error": "a cross-site request (Sec-Fetch-Site) is refused"})
    verdict = guard(request.method, request.url.path, h.get("host"), h.get("origin"),
                    h.get("content-type"), h.get(TOKEN_HEADER),
                    peer=request.client.host if request.client else None,
                    forwarded=any(name in h for name in loopback.FORWARDING_HEADERS))
    return _json(verdict[0], {"error": verdict[1]}) if verdict else None


async def _read_json(request):
    """(the JSON object, None) or (None, the error response). The cap holds whether or not
    the length is declared: nothing beyond BODY_MAX + 1 bytes is ever buffered."""
    declared = request.headers.get("content-length")
    if declared is not None:
        if not declared.isdigit():
            return None, _json(400, {"error": "invalid Content-Length"})
        if int(declared) > BODY_MAX:
            return None, _json(413, {"error": f"the body is over {BODY_MAX} bytes"})
    buf = bytearray()
    async for chunk in request.stream():
        buf += chunk
        if len(buf) > BODY_MAX:
            return None, _json(413, {"error": f"the body is over {BODY_MAX} bytes"})
    try:
        body = json.loads(bytes(buf))
    except ValueError:
        return None, _json(400, {"error": "the body is not valid JSON"})
    if not isinstance(body, dict):
        return None, _json(400, {"error": "the body must be a JSON object"})
    return body, None


class Settings:
    """The handlers over the daemon's gated `lms` runner, the catalog panel's facts and, for
    the setup actions, the daemon's ports (setup_actions.Ports; None: not wired).

    `last_setup` is the setup checklist the catalog route, a setup action or a verified install
    job (refresh_setup) built last (None before the first): the Home tab shows it and does not
    build one itself (NFR-2). One reference assignment per build, so a reader in another worker
    thread sees the old or the new. `catalog_jobs` is the install job's catalog_jobs.Runner
    (None: the install routes answer 503). `on_autoload_change` () -> "started" | "queued" is
    the healer kick a save whose autoload model changed, and Load now, call (server's
    _kick_after_save; None: no kick, Load now answers 503)."""

    def __init__(self, runner, panel, actions=None, catalog_jobs=None, on_autoload_change=None):
        self.runner = runner
        self.panel = panel
        self.actions = actions
        self.catalog_jobs = catalog_jobs
        self.on_autoload_change = on_autoload_change
        self.last_setup = None
        self.dashboard = None              # register() wires the dashboard_api.Dashboard

    def state(self):
        """GET /settings/api/state's payload, with the FR-14 badges and the catalog port (a
        verified, not-yet-loaded catalog identifier shows on this machine); runs in a worker
        thread."""
        return ms.snapshot(self.runner, catalog_index=self.panel.badges(),
                           catalog_rule=self.panel.location_rule)

    def catalog(self):
        """GET /settings/api/catalog's payload; runs in a worker thread (NFR-2)."""
        doc = self.panel.state()
        self.last_setup = doc.get("setup")
        return doc

    def save(self, body):
        """(status, payload) of a selection POST; runs in a worker thread."""
        doc, version, _source, _note = ms.editable()
        if not ms.same_version(body.get("version"), version):
            # A stale page: answer with the current list before validating against it (a 400
            # caused by someone else's newer save would be misleading). save() re-checks
            # under state_lock; this is only the early answer.
            return 409, {"error": str(ms.Stale(version)), "state": self.state()}
        engines, _problem = ms.engines_or_note()
        found = ms.discovery_for(doc, engines, self.runner)
        v = ms.validate(body.get("selection"), found, doc, engines,
                        catalog=self.panel.location_rule(found))
        if v.errors:
            return 400, {"errors": v.errors, "warnings": v.warnings}
        try:
            out = ms.save(v.doc, body.get("version"))
        except ms.Busy as exc:
            return 503, {"error": str(exc)}
        except ms.Stale as exc:
            return 409, {"error": str(exc), "state": self.state()}
        except ms.Refused as exc:
            return 503, {"error": str(exc)}
        except ms.SelectError as exc:
            return 400, {"errors": [str(exc)], "warnings": v.warnings}
        changed = (catalog_panel.autoload_model(doc, engines)
                   != catalog_panel.autoload_model(v.doc, engines))
        kick = self.on_autoload_change() if changed and self.on_autoload_change else None
        return 200, {"outcome": {"status": out.status, "applied": out.status == "applied",
                                 "ok": out.ok, "version": out.version, "message": out.message},
                     "warnings": v.warnings, "kick": kick, "state": self.state()}

    def load_now(self, _body):
        """(status, payload) of POST /settings/api/catalog/load ("Load now", EC-25): the gate,
        the autoload identifier's catalog identity and a fresh `lms ps` read go to
        catalog.load_now_refusal(); 202 kicks the healer (its own load_refusal decides)."""
        if self.on_autoload_change is None or self.panel.identity is None:
            return 503, {"error": "Load now is not available in this process"}
        facts = self.panel.facts()
        held = catalog_panel.maintenance_refusal(facts)     # gate L3: never mid-update
        if held:
            return 409, {"error": held}
        gate = (bool(facts["actions"]["ok"]), facts["actions"]["reason"] or "")
        auto = facts.get("autoload")
        ident = self.panel.identity(auto) if gate[0] and auto else None
        view = None
        if ident is not None:
            view = catalog.instance_view(ident[0], ident[1], ms.lms_rows(self.runner, "ps"))
        status, why = catalog.load_now_refusal(gate, ident, view)
        if status != 202:
            return status, {"error": why}
        return 202, {"kick": self.on_autoload_change()}

    def act(self, body):
        """(status, payload) of a confirmed setup action; runs in a worker thread. 200 when
        it ran (worked or not), 409 when the runner refused it, 400 for a malformed body or
        an unknown action, 503 where this process has no action ports. The payload is
        {"outcome": setup_actions.run()'s answer without its checklist, "setup": the fresh
        checklist}."""
        action, fingerprint = body.get("action"), body.get("fingerprint")
        if not isinstance(action, str) or not isinstance(fingerprint, str):
            return 400, {"error": "the body must be {\"action\": str, \"fingerprint\": str}"}
        if self.actions is None:
            return 503, {"error": "setup actions are not available in this process"}
        out = setup_actions.run(action, fingerprint, self.actions, setup_actions.SETTINGS,
                                self.panel.fresh_checklist)
        status = 200 if out["outcome"] != setup_actions.REFUSED else (
            400 if out["why"] == setup_actions.UNKNOWN_ACTION else 409)
        outcome = {k: v for k, v in out.items() if k != "setup"}
        self.last_setup = out["setup"]
        return status, {"outcome": outcome, "setup": out["setup"]}

    def manage_act(self, body):
        """(status, payload) of POST /settings/api/lmstudio/act, one confirmed LM Studio
        management action (setup_actions.run_manage(); feature_lmstudio_management FR-13);
        runs in a worker thread. 200 when it ran (worked or not), 409 when refused, 400 for a
        malformed body or an unknown action, 503 where this process has no action ports. The
        payload is {"outcome", "manage": the tab's management block read again}."""
        action, fingerprint, when = body.get("action"), body.get("fingerprint"), body.get("when")
        if not isinstance(action, str) or not isinstance(fingerprint, str) or \
                (when is not None and not isinstance(when, str)):
            return 400, {"error": "the body must be {\"action\": str, \"fingerprint\": str, "
                                  "\"when\": str (optional)}"}
        if self.actions is None:
            return 503, {"error": "LM Studio actions are not available in this process"}
        out = setup_actions.run_manage(action, fingerprint, self.actions, setup_actions.SETTINGS,
                                       self.panel.action_card, when)
        status = 200 if out["outcome"] != setup_actions.REFUSED else (
            400 if out["why"] == setup_actions.UNKNOWN_ACTION else 409)
        return status, {"outcome": out, "manage": self.panel.manage_card()}

    def refresh_setup(self, _entry_id=None):
        """FR-18's on_verified port: build the checklist from facts read now, write its summary
        file (doctor's setup line and the TUI read it) and keep it as last_setup (Home's
        ring). Runs in the job's worker thread; the Runner logs a failure and never lets it
        change the job."""
        self.last_setup = self.panel.fresh_checklist(write=True)

    def install(self, body):
        """(status, payload) of POST /settings/api/catalog/install; runs in a worker thread.
        Refusals in the plan's order: 400 for anything but exactly a catalog id, 409 while a
        job runs, then the gate, a hidden candidate, the role and the fit (catalog_panel). An
        orphaned job is taken over instead (409 "resuming the earlier ... job").

        An optional boolean "screening" (feature_vram_tiers, user decision 2026-11-26) asks
        for a screening install: the same refusals, except that the catalog's test-record
        clause is replaced by the screening rule (a candidate, the catalog-candidates Setting
        on); any other value is 400."""
        entry_id = body.get("entry")
        screening = body.get("screening", False)
        entries, problems = catalog.load()
        if problems:
            return 409, {"error": "the catalog is invalid: " + "; ".join(problems)}
        entry = catalog.entry(entry_id, entries) if isinstance(entry_id, str) else None
        if entry is None:
            return 400, {"error": f"{entry_id!r} is not a catalog entry id"}
        if not isinstance(screening, bool):
            return 400, {"error": f"\"screening\" must be true or false, not {screening!r}"}
        jobs = self.catalog_jobs
        if jobs is None:
            return 503, {"error": "the install job is not available in this process"}
        job = jobs.job()
        orphan = bool(job and job.get("resuming"))
        if job and job.get("state") in cjobs.NON_TERMINAL and not orphan:
            return 409, {"error": cjobs.running_text(job), "job": job}
        # A non-terminal job no worker holds (a daemon that could not record its end, or a
        # resume that lost the lock) goes straight to start(), which takes it over and answers
        # Busy "resuming the earlier ... job": the slot never sticks until a restart.
        why = None if orphan else self.panel.install_check(entry, screening=screening)
        if why:
            return 409, {"error": why, "job": job}
        try:
            return 202, {"job": jobs.start(entry["id"], screening=screening)}
        except (cjobs.Busy, cjobs.NotAllowed) as exc:
            return 409, {"error": str(exc), "job": jobs.job()}
        except (cjobs.ReadOnly, cjobs.Unwritable) as exc:
            return 503, {"error": str(exc)}

    def dismiss_job(self, _body):
        """(status, payload) of POST /settings/api/catalog/dismiss."""
        return self._job_event(lambda jobs: jobs.dismiss(), 200)

    def stop_job(self, _body):
        """(status, payload) of POST /settings/api/catalog/stop (D-C5's stop watching)."""
        return self._job_event(lambda jobs: jobs.stop(), 202)

    def _job_event(self, act, ok_status):
        jobs = self.catalog_jobs
        if jobs is None:
            return 503, {"error": "the install job is not available in this process"}
        try:
            act(jobs)
        except cjobs.NotAllowed as exc:
            return 409, {"error": str(exc), "job": jobs.job()}
        except cjobs.ReadOnly as exc:
            return 503, {"error": str(exc)}
        return ok_status, {"job": jobs.job()}

    @staticmethod
    def probe(body):
        """(status, payload) of the advisory connection test; runs in a worker thread."""
        url = body.get("url")
        if not isinstance(url, str) or backends.url_problem(url.strip().rstrip("/")):
            return 400, {"error": f"url {backends.url_problem(url) or 'is required'}"}
        return 200, ms.probe_connection(url.strip().rstrip("/"))


def _get(mcp_server: Any, path: str, answer: Callable[[], Any]) -> None:
    """Register GET `path`: the guard, then `answer()` (blocking) in a worker thread, as
    JSON 200."""
    _get_reply(mcp_server, path, lambda: (200, answer()))


def _get_reply(mcp_server: Any, path: str, answer: Callable[[], tuple[int, Any]]) -> None:
    """Register GET `path`: the guard, then `answer()` (blocking, -> (status, payload)) in a
    worker thread, as JSON."""
    async def route(request: Request) -> Response:
        denied = _denied(request)
        if denied:
            return denied
        return _json(*await anyio.to_thread.run_sync(answer))
    mcp_server.custom_route(path, methods=["GET"], include_in_schema=False)(route)


def bench_refusal(hold: dict | None) -> tuple[int, dict] | None:
    """409 naming the bench session and its end while one holds LM Studio, else None."""
    if hold is None:
        return None
    return 409, {"error": BENCH_REFUSAL.format(line=lmstudio_jobs.bench_line(hold)),
                 "bench": True}


def unless_benching(benching: Callable[[], dict | None],
                    answer: Callable[[dict], tuple[int, dict]]
                    ) -> Callable[[dict], tuple[int, dict]]:
    """`answer`, refused with bench_refusal() while `benching()` names a session."""
    def gated(body: dict) -> tuple[int, dict]:
        return bench_refusal(benching()) or answer(body)
    return gated


def _post(mcp_server: Any, path: str,
          answer: Callable[[dict], tuple[int, dict]]) -> None:
    """Register POST `path`: the guard, the capped JSON body, then `answer(body)` (blocking,
    -> (status, payload)) in a worker thread."""
    async def route(request: Request) -> Response:
        denied = _denied(request)
        if denied:
            return denied
        body, error = await _read_json(request)
        if error:
            return error
        return _json(*await anyio.to_thread.run_sync(answer, body))
    mcp_server.custom_route(path, methods=["POST"], include_in_schema=False)(route)


async def _page_route(request: Request) -> Response:
    """GET /settings and GET /dashboard: one page (U-3)."""
    denied = _denied(request)
    if denied:
        return denied
    h, nonce = _headers()
    return Response(page_html(nonce), headers=h, media_type="text/html; charset=utf-8")


def _report_route(dashboard: dashboard_api.Dashboard) -> Callable[[Request], Any]:
    """GET REPORT_PATH: the stamped report with _report_headers(), else a guarded 404."""
    async def route(request: Request) -> Response:
        denied = _denied(request)
        if denied:
            return denied
        data = await anyio.to_thread.run_sync(dashboard.report)
        if data is None:
            return _json(404, {"error": dashboard_state.NO_REPORT_TEXT})
        return Response(data, headers=_report_headers(), media_type="text/html; charset=utf-8")
    return route


def wire_catalog_jobs(settings: Settings, panel: catalog_panel.Panel,
                      jobs: cjobs.Runner) -> None:
    """The one wiring of the install job's Runner (Task 3.7, FR-18): the panel reads its job
    (facts["job"], for the card and setup's S14), and a job that ends `verified` refreshes
    the checklist (Settings.refresh_setup), so Home's ring and doctor's setup line follow it
    without anyone opening the LM Studio or Model catalog tab."""
    panel.use_jobs(jobs.job)
    jobs.set_on_verified(settings.refresh_setup)


def _default_profile_ports(panel: catalog_panel.Panel,
                           applies: Callable[[], bool]) -> profiles_api.Ports:
    """The profile ports of a process that wires none (a stdio server, a test app): the
    panel's cached GPU, the gate, no placement record, nothing in use, no change port."""
    return profiles_api.Ports(machine=lambda: panel.accelerator(build=False), applies=applies,
                              placement=lambda: None, in_use=lambda: {},
                              changed=lambda _entry: None, state_dir=briefing_log.state_dir,
                              host=lambda: panel.host(build=False))


def register(mcp_server, runner, applies=None, actions=None, launch_preview=None, *,
             jobs: Callable[[str], perf_job.Runner], control: dashboard_api.Control,
             boot_id: str = BOOT_ID, power=None, catalog_jobs=None, identity=None,
             stack_state=None, on_autoload_change=None, autoload=None,
             profiles: Callable[[catalog_panel.Panel], profiles_api.Ports] | None = None,
             bench: bench_session.Service | None = None,
             benching: Callable[[], dict | None] | None = None,
             keeper=None, owner: Callable[[], dict] | None = None):
    """Add the ROUTES to the daemon's MCPServer (custom_route; handlers must be async).
    `applies` () -> bool says whether IgorLM manages this host's LM Studio (the catalog
    gate's first half, FR-10); without it the catalog is view-only. `actions` are the setup
    actions' ports (setup_actions.Ports; without them the act route answers 503) and
    `launch_preview` the healer's read-only launch plan (server._launch_preview). The commit
    About shows is read once, here, at daemon start.

    The dashboard's ports (feature_dashboard Task 2.2), chosen by the caller (server.py, the one
    wiring site): `jobs` (boot_id) -> perf_job.Runner makes the report job runner on first use,
    `control` is the service-control port (dashboard_api.SYSTEMD in the daemon), and `boot_id`
    is this process's identity (BOOT_ID), and `power` (lmstudio_power.Power over the daemon's
    ports, Phase 7) unloads and quits LM Studio; without it those routes answer 503.
    `catalog_jobs` is the install job's catalog_jobs.Runner (named so because `jobs` is the
    report's; without it the install routes answer 503). Slice 3b: `identity` is
    server._catalog_identity (the Panel's and the location rule's one identity port),
    `stack_state` () -> the healer's stack state (the card's Load now shows it) and
    `on_autoload_change` the healer kick (server._kick_after_save) and `autoload` () -> the
    healer's model (server._chat_model, so IGORLM_CHAT_MODEL counts). `profiles` (panel) ->
    profiles_api.Ports gives the model profile routes and Home's "profiles" block the daemon's
    ports (its placement record, the models in use, the reconcile kick); without it they read
    the panel's cached GPU and kick nothing. `bench` is the bench session's service
    (bench_session.Service over the daemon's LM Studio job Runner); without it the session
    route answers 503. `benching` () -> the live bench session's hold or None (server.py's
    one predicate, bench_session.active(); default: read the state dir) refuses BENCH_GATED
    while a session holds and gives Home its session line. `keeper` (keeper.Routes) answers
    the keeper route and gives Home its keeper lines; without it the route answers 503.
    `owner` () -> setup's S17/S18 fact (server._setup_owner_facts); without it those two
    checks are n/a ("not read").
    Returns the Settings handlers; the Dashboard is their `dashboard` attribute."""
    benching = benching or (lambda: bench_session.active(briefing_log.state_dir(), time.time()))
    commit = catalog_panel.repo_commit()
    panel = catalog_panel.Panel(runner, applies or (lambda: False), commit=commit,
                                launch_preview=launch_preview, identity=identity,
                                stack_state=stack_state, autoload=autoload, owner=owner)
    settings = Settings(runner, panel, actions, catalog_jobs=catalog_jobs,
                        on_autoload_change=on_autoload_change)
    if catalog_jobs is not None:
        wire_catalog_jobs(settings, panel, catalog_jobs)
    ports = (profiles(panel) if profiles is not None
             else _default_profile_ports(panel, applies or (lambda: False)))
    dashboard = dashboard_api.Dashboard(
        dashboard_api.identity(boot_id, catalog_panel.REPO, commit), lambda: jobs(boot_id),
        control, lambda: settings.last_setup, power=power,
        profiles=lambda: profiles_api.block(ports), benching=benching,
        keeper=keeper.home if keeper else None)
    settings.dashboard = dashboard

    def post(path: str, answer: Callable[[dict], tuple[int, dict]]) -> None:
        _post(mcp_server, path,
              unless_benching(benching, answer) if path in BENCH_GATED else answer)

    for path in PAGE_PATHS:
        mcp_server.custom_route(path, methods=["GET"], include_in_schema=False)(_page_route)
    _get(mcp_server, "/settings/api/state", settings.state)
    _get(mcp_server, "/settings/api/catalog", settings.catalog)
    post("/settings/api/selection", settings.save)
    post("/settings/api/test", settings.probe)
    post("/settings/api/setup/act", settings.act)
    post(LMSTUDIO_ACT, settings.manage_act)
    post(CATALOG_INSTALL, settings.install)
    post(CATALOG_DISMISS, settings.dismiss_job)
    post(CATALOG_STOP, settings.stop_job)
    post(CATALOG_LOAD, settings.load_now)
    _get(mcp_server, "/settings/api/home", dashboard.home)
    post("/settings/api/mode", dashboard.set_mode)
    post("/settings/api/footer", dashboard.set_footer)
    post("/settings/api/restart", lambda _body: dashboard.restart())
    post("/settings/api/autostart", dashboard.set_autostart)
    post("/settings/api/stop", lambda _body: dashboard.stop())
    post("/settings/api/lmstudio/unload", lambda _body: dashboard.unload())
    post("/settings/api/lmstudio/quit", lambda _body: dashboard.quit_lmstudio())
    post("/settings/api/stop-all", lambda _body: dashboard.stop_all())
    _get(mcp_server, UPDATE_PATH, dashboard.update_state)
    post(UPDATE_PATH, dashboard.update)
    post(UPDATE_CHECK_PATH, dashboard.check_updates)
    post(UPDATE_ROLLBACK_PATH, dashboard.rollback)
    post(RELEASE_CHANNEL_PATH, dashboard.release_channel)
    post(RELEASE_TOKEN_PATH, dashboard.release_token)
    _get(mcp_server, "/settings/api/performance", dashboard.performance)
    post("/settings/api/performance/refresh", lambda _body: dashboard.refresh())
    mcp_server.custom_route(REPORT_PATH, methods=["GET"],
                            include_in_schema=False)(_report_route(dashboard))
    _get_reply(mcp_server, PERFORMANCE_DATA_PATH, dashboard.performance_data)
    _get(mcp_server, "/settings/api/history-scan", history_scan_api.state)
    post("/settings/api/history-scan/cadence", history_scan_api.set_cadence)
    post("/settings/api/history-scan/run", history_scan_api.run)
    _get(mcp_server, PROFILES_PATH, lambda: profiles_api.block(ports))
    post(PROFILES_SET, lambda body: profiles_api.set_value(ports, body))
    post(PROFILES_RESET, lambda body: profiles_api.reset_entry(ports, body))
    _get_reply(mcp_server, BENCH_SESSION,
               lambda: (200, bench.status()) if bench else (503, {"error": NO_BENCH}))
    post(BENCH_SESSION,
          lambda body: bench.act(body) if bench else (503, {"error": NO_BENCH}))
    _get_reply(mcp_server, KEEPER,
               lambda: (200, keeper.status()) if keeper else (503, {"error": NO_KEEPER}))
    post(KEEPER, lambda body: keeper.act(body) if keeper else (503, {"error": NO_KEEPER}))
    return settings
