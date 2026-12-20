#!/usr/bin/env python3
"""feature_settings_tui Phase 1: igorlm/settings_client.py against the REAL daemon.

Covers T-01 (guard-compliant headers), T-02 (the token from the real assembled page), T-03 (no
proxies), T-04 (a closed port is `down`), T-05 (feature_dashboard T-28: the TUI's tabs are
model_select.TUI_PANELS, a subset of the page's, with the page's labels; the routes mirror
settings_page.ROUTES), T-29 (`igorlmctl tui home` is refused with the dashboard hint),
T-30 (every key path the fixtures use exists in the staged daemon's real payloads), IT-1
(bootstrap, GET state and catalog, POST test, POST selection, then a stale POST that gets
409), IT-2 (a fresh daemon token is refetched once),
EC-08 (a non-JSON error body maps to "HTTP <status>"), and the approved stand-ins TM-T1 and
TM-T2.

HERMETIC (NFR-6), as tests/test_settings_api.py: `balancer_stage.stage()` points HOME,
IGORLM_BACKENDS, IGORLM_MODELS_FILE and the mode file into a throwaway directory before
anything is imported. IGORLM_LMS and IGORLM_NVIDIA_SMI name missing files (no real `lms`
can run), IGORLM_LMSTUDIO and IGORLM_VISION_PORT name closed ports, IGORLM_LMSTUDIO_HOME
is an empty temp dir. The daemon is igorlm/server.py's own app on an ephemeral port
(tests/settings_daemon.py); the balancer is the REAL igorlm/balancer.py in-process on
another. Discovery is the real merge of fixture rows seeded through ms.seed_discovery().

IT-2 gives the daemon a fresh process token with importlib.reload(settings_page), the option
the plan names: a second in-process daemon cannot start (the MCP session manager runs once per
process), and the guard and the page both read the module's TOKEN at request time.

MOCKING (RULE 5): only the two stand-ins the user approved on 2026-11-15:
  TM-T1  a "blackhole" TCP listener on an ephemeral 127.0.0.1 port (accepts, never writes)
  TM-T2  a stdlib http.server on an ephemeral port serving a fixed foreign page
Left out (no approved stand-in can produce it): IT-2's "a second forced 403 is surfaced"
half, which needs a daemon whose page hands out a token its guard refuses.

Run: .venv/bin/python tests/test_settings_client.py (from the repo root)
     .venv/bin/python tests/test_settings_client.py --capture   (rewrite tests/fixtures/tui)
"""
import contextlib
import copy
import getpass
import http.server
import importlib
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

# The account's own home, whatever HOME says ("~name" asks the system, not the environment).
REAL_HOME = os.path.expanduser("~" + getpass.getuser())
FILES = st.stage("igorlm-tui-client-")
LOCAL_URL = st.closed_url()
LOCAL_MODEL, REMOTE_MODEL = "qwen3.6-35b-a3b", "remote-qwen3.6-35b-a3b"
TWO = (st.toml_engine("local", LOCAL_URL, LOCAL_MODEL, budget=65536)
       + st.toml_engine("remote", LOCAL_URL, REMOTE_MODEL, budget=32768))
FILES.write_toml(TWO)
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-tui-client-test")
_LMS_HOME = tempfile.mkdtemp(prefix="igorlm-tui-client-lms-home-")
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": _LMS_HOME,
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_CTX", "IGORLM_CHAT_PARALLEL",
           "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT", "IGORLM_CATALOG_FILE",
           "IGORLM_CATALOG_CANDIDATES", "http_proxy", "HTTP_PROXY", "all_proxy",
           "ALL_PROXY", "no_proxy", "NO_PROXY"):
    os.environ.pop(_k, None)
from igorlm import balancer as bal  # noqa: E402
from igorlm import model_select as ms  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import settings_page as sp  # noqa: E402
import settings_daemon as sd  # noqa: E402
import tui_fixtures as fx  # noqa: E402
try:
    from igorlm import settings_client as sc  # noqa: E402
    from igorlm import tui_model as tm  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"settings_client not importable: {_exc}")
    sc = tm = None

BAL_SRV, BAL_BASE = st.serve(bal.Handler)
os.environ["IGORLM_BALANCER"] = BAL_BASE + "/v1"
server.BALANCER = BAL_BASE + "/v1"
with open(os.path.join(FIXTURES, "lms_ps_idle_remote.json")) as _f:
    PS = json.load(_f)
with open(os.path.join(FIXTURES, "lms_ls_vision.json")) as _f:
    LS = json.load(_f)
# A local model on exactly one device, with a context length: a candidate a save accepts
# (test_settings_api's T-24 row). The fixture's vision model stays ambiguous and budgetless.
MINE_B = dict(copy.deepcopy(PS[0]), identifier="mine-b", modelKey="llama-x",
              deviceIdentifier=None, contextLength=8192)

DAEMON = sd.Daemon(server.server)
HOST = DAEMON.host
os.environ["IGORLM_DAEMON_PORT"] = str(DAEMON.port)


# ---- helpers: the real daemon through exact-header requests (never the client under test) ---
def request(method, path, **kw):
    return sd.request(DAEMON.port, method, path, HOST, **kw)


def get_json(path):
    status, _h, body = request("GET", path)
    assert status == 200, (path, status, body[:300])
    return json.loads(body)


def post_json(path, payload):
    status, _h, body = request("POST", path, origin=f"http://{HOST}", ctype="application/json",
                               token=sp.TOKEN, body=json.dumps(payload).encode())
    return status, json.loads(body)


@contextlib.contextmanager
def clean():
    """No models.json before and after, discovery seeded with the fixture rows."""
    for p in (FILES.models, FILES.models + ".bak"):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(p)
    ms.clear_discovery()
    ms.seed_discovery(LOCAL_URL, ms.merge_discovery(LOCAL_URL, True,
                                                    ms.Listings(ps=PS + [MINE_B], ls=LS)),
                      ttl=600)
    try:
        yield
    finally:
        for p in (FILES.models, FILES.models + ".bak"):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(p)
        FILES.write_toml(TWO)
        ms.clear_discovery()
        bal.reload()


def add_mine_b(state):
    """The page's addCandidate() for the discovered candidate "mine-b", as a selection body."""
    m = next(m for m in state["models"] if not m["in_selection"] and m["model"] == "mine-b")
    entry = {"name": m["name"], "enabled": False, "autoload": False, "model": m["model"],
             "url": m["url"]}
    for k in ("context_budget", "parallel"):
        if m.get(k):
            entry[k] = m[k]
    sel = copy.deepcopy(state["selection"])
    return {"version": state["version"],
            "selection": {"connection": sel.get("connection") or {}, "spread": sel["spread"],
                          "vision": sel["vision"], "entries": sel["entries"] + [entry]}}


def live_payloads():
    """The real daemon's three base payloads: the migrated state, the state after a save that
    added a discovered candidate, and the catalog. Call inside clean()."""
    migrated = get_json("/settings/api/state")
    status, out = post_json("/settings/api/selection", add_mine_b(migrated))
    assert status == 200, (status, out)
    return {"state_migrated.json": migrated, "state_saved.json": get_json("/settings/api/state"),
            "catalog.json": get_json("/settings/api/catalog")}


@contextlib.contextmanager
def env(**changes):
    saved = {k: os.environ.get(k) for k in changes}
    os.environ.update(changes)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def blackhole():
    """TM-T1 (APPROVED 2026-11-15): a listener that accepts and never answers. Its port."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    held, stop = [], threading.Event()

    def accept():
        srv.settimeout(0.2)
        while not stop.is_set():
            try:
                held.append(srv.accept()[0])
            except OSError:
                continue

    th = threading.Thread(target=accept, daemon=True)
    th.start()
    try:
        yield srv.getsockname()[1]
    finally:
        stop.set()
        th.join(2)
        for c in held:
            c.close()
        srv.close()


class _Foreign(http.server.BaseHTTPRequestHandler):
    """TM-T2 (APPROVED 2026-11-15): some other web service on the daemon's port."""

    def _send(self, status, ctype, body):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 (http.server's naming)
        if self.path == "/settings":
            self._send(200, "text/html", b"<html><head><title>Router</title></head></html>")
        else:
            self._send(404, "application/json", b'{"detail": "Not Found"}')

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._send(404, "application/json", b'{"detail": "Not Found"}')

    def log_message(self, *_args):
        pass


@contextlib.contextmanager
def foreign():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Foreign)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()


# ---- NFR-6: the isolation preconditions ---------------------------------------------------
def nfr6_the_suite_is_isolated():
    assert DAEMON.port not in (1234, 1235, 1236), DAEMON.port
    assert os.environ["HOME"] != REAL_HOME, "HOME is staged"
    assert not FILES.models.startswith(REAL_HOME), FILES.models
    assert sc.Client().port == DAEMON.port, "the client resolves the staged daemon port"


# ---- T-01: guard-compliant headers ----------------------------------------------------------
def t01_headers_for_post_and_get():
    post = sc.headers_for(4321, post=True, token="tok")
    assert post == {"Host": "127.0.0.1:4321", "Origin": "http://127.0.0.1:4321",
                    "Content-Type": "application/json", "X-IgorLM-Token": "tok"}, post
    get = sc.headers_for(4321)
    assert get == {"Host": "127.0.0.1:4321"}, get
    for h in (post, get):
        assert not any(k.lower() == "sec-fetch-site" for k in h), h
    assert sc.TOKEN_HEADER == sp.TOKEN_HEADER
    refusal = sp.guard("POST", "/settings/api/test", HOST, f"http://{HOST}", "application/json",
                       "bad-token", peer="127.0.0.1", forwarded=False)
    assert refusal[0] == 403 and sc.TOKEN_REFUSAL in refusal[1], refusal
    for other in (sp.guard("POST", "/settings/api/test", HOST, "http://evil.example",
                           "application/json", sp.TOKEN, peer="127.0.0.1", forwarded=False),
                  sp.guard("GET", "/settings", "evil.example", None, None, None,
                           peer="127.0.0.1", forwarded=False)):
        assert other[0] == 403 and sc.TOKEN_REFUSAL not in other[1], other


# ---- T-02: the token from the real assembled page ----------------------------------------
def t02_the_token_comes_from_the_real_page():
    assert sc.parse_token(sp.page_html("n")) == sp.TOKEN
    try:
        sc.parse_token("<html><head><title>x</title></head></html>")
    except sc.NotSettingsPage as exc:
        assert "IgorLM Settings page" in str(exc), exc
    else:
        raise AssertionError("a page with no meta tag is refused by name")
    for bad in ("a&#10;b", "short", "caf&#233;" * 4):        # unsendable as a header value
        try:
            sc.parse_token(f'<meta name="igorlm-token" content="{bad}">')
        except sc.NotSettingsPage:
            continue
        raise AssertionError(f"a malformed token is refused: {bad!r}")


# ---- T-03: proxies are never used ------------------------------------------------------------
def t03_proxies_in_the_environment_are_ignored():
    closed = st.closed_url()
    with env(http_proxy=closed, HTTP_PROXY=closed, all_proxy=closed, ALL_PROXY=closed):
        r = sc.Client().get("/settings/api/state")
    assert r.ok and r.status == 200 and not r.down, r
    assert "models" in r.data


# ---- T-04: a closed port is down, never an exception ------------------------------------
def t04_a_closed_port_is_down():
    port = int(st.closed_url().rsplit(":", 1)[1])
    client = sc.Client(port=port)
    for r in (client.get("/settings/api/state"), client.post("/settings/api/test", {"url": "x"})):
        assert r.down and not r.ok and r.status is None, r
        assert "not answering" in r.error and str(port) in r.error, r.error


# ---- T-05: labels and ids pinned to their single sources ----------------------------------
def t05_labels_equal_settings_page_panels():
    """T-28 (feature_dashboard Task 2.1): the TUI's tabs are model_select.TUI_PANELS, each a
    page tab with the page's label; the page has tabs the TUI does not (Home, Performance)."""
    assert tuple(i for i, _label in sc.PANELS) == ms.TUI_PANELS, sc.PANELS
    assert set(ms.TUI_PANELS) <= set(ms.SETTINGS_PANELS), "every TUI tab is a page tab"
    assert {"home", "performance"} <= set(ms.SETTINGS_PANELS) - set(ms.TUI_PANELS)
    assert list(sc.PANELS) == [(i, sp.PANEL_LABELS[i]) for i in ms.TUI_PANELS], sc.PANELS
    assert tm.TABS == sc.PANELS, "the TUI draws exactly its own tabs"
    # The report route is a framed page whose 404 means "no report yet": the client never asks
    # for it, so a 404 there is not taken for another service.
    assert set(sc.ROUTES) == set(sp.ROUTES) - {sp.REPORT_PATH}, (sc.ROUTES, sp.ROUTES)
    assert set(sc.API_ROUTES) == set(sp.ROUTES) - set(sp.PAGE_PATHS) - {sp.REPORT_PATH}
    assert set(sc.PAGE_PATHS) == set(sp.PAGE_PATHS) == {"/settings", "/dashboard"}


# ---- T-29 (feature_dashboard Task 2.1): `igorlmctl tui` keeps to the TUI's tabs -----------
def _tui(*argv):
    """settings_tui.main(argv): (exit code, stderr). A refusal returns before curses starts."""
    from igorlm import settings_tui
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        try:
            code = settings_tui.main(list(argv))
        except SystemExit as e:              # argparse's own refusals exit
            code = e.code
    return code, err.getvalue()


def t29_a_dashboard_only_tab_is_refused_with_the_dashboard_hint():
    for panel in ("home", "performance"):
        code, err = _tui(panel)
        assert code == 2, (panel, code, err)
        assert f"{panel} is on the dashboard only (igorlmctl dashboard {panel})" in err, err
    code, err = _tui("bogus")
    assert code == 2 and "bogus" in err, err
    assert "home" not in err.split("bogus", 1)[1], f"the TUI lists only its own tabs: {err}"
    from igorlm import settings_tui
    helptext = settings_tui._parser().format_help()
    for panel in ms.TUI_PANELS:
        assert panel in helptext, (panel, helptext)
    assert "performance" not in helptext, helptext


# ---- T-30: the fixtures' key paths exist in the real payloads ---------------------------
def t30_fixture_key_paths_exist_in_the_real_payloads():
    with clean():
        live = live_payloads()
    known = set().union(*(fx.key_paths(doc) for doc in live.values()))
    names = sorted(n for n in os.listdir(fx.DIR) if n.endswith(".json"))
    assert set(fx.BASES) | set(fx.VARIANTS) <= set(names), names
    for name in names:
        missing = sorted(fx.key_paths(fx.load(name)) - known)
        assert not missing, f"{name}: not in the real payloads: {missing[:8]}"


# ---- IT-1: the client against the real daemon --------------------------------------------
def it1_the_client_round_trips_on_the_real_daemon():
    with clean():
        client = sc.Client()
        state = client.get("/settings/api/state")
        assert state.ok and state.status == 200, state
        cat = client.get("/settings/api/catalog")
        assert cat.ok and "entries" in cat.data and "about" in cat.data, cat
        probe = client.post("/settings/api/test", {"url": st.closed_url()})
        assert probe.status == 200 and probe.data["ok"] is False, probe
        assert client.token_fetches == 1, client.token_fetches
        body = add_mine_b(state.data)
        saved = client.post("/settings/api/selection", body)
        assert saved.status == 200 and saved.data["outcome"]["status"], saved
        stale = client.post("/settings/api/selection", body)
        assert stale.status == 409 and not stale.ok and "state" in stale.data, stale
        assert stale.error, "the 409's error text is carried"
        assert client.token_fetches == 1, "one token, reused"


# ---- IT-1 (Phase 4) / SC-1: the TUI's reducer saves through the real client ----------------
def drive(client, s, effects):
    """Run every request the reducer asks for through the real client, feeding the answers
    back, until it asks for nothing more."""
    todo = [e for e in effects if isinstance(e, (tm.Fetch, tm.Post))]
    while todo:
        e = todo.pop(0)
        r = client.post(e.path, e.body) if isinstance(e, tm.Post) else client.get(e.path)
        s, more = tm.reduce(s, tm.Result(e.rid, r))
        todo += [m for m in more if isinstance(m, (tm.Fetch, tm.Post))]
    return s


def press(client, s, *keys):
    for k in keys:
        s, effects = tm.reduce(s, tm.Key(k))
        s = drive(client, s, effects)
    return s


def it1_a_reducer_driven_save_then_a_409_after_a_concurrent_save():
    with clean():
        client = sc.Client()
        s, effects = tm.init("models", rows=24, cols=80)
        s = drive(client, s, effects)
        assert s.buffer and s.sources["state"].data["source"] == "migrated", s.sources["state"]
        order = [r["entry"]["name"] for r in s.buffer.rows]
        s = press(client, s, "tab", "J")
        assert s.buffer.dirty
        s = press(client, s, "s")
        assert not s.buffer.dirty and s.buffer.messages, s.buffer.messages
        assert s.buffer.messages[0][0] in ("ok", "warn"), s.buffer.messages
        assert s.sources["state"].data["source"] == "saved"
        assert [r["entry"]["name"] for r in s.buffer.rows] == [order[1], order[0]] + order[2:]
        with open(FILES.models, encoding="utf-8") as f:
            saved = json.load(f)
        assert [e["name"] for e in saved["entries"]][:2] == [order[1], order[0]], saved
        other = get_json("/settings/api/state")      # another page saves first
        status, out = post_json("/settings/api/selection",
                                {"version": other["version"], "selection": other["selection"]})
        assert status == 200, out
        s = press(client, s, "J", "s")
        (kind, text), = s.buffer.messages
        assert kind == "err" and text.endswith("This view now shows the current list."), text
        assert not s.buffer.dirty
        assert s.sources["state"].data["version"] == out["state"]["version"], "replaced"


# ---- IT-2: a restarted daemon's fresh token is refetched once ------------------------------
def it2_a_fresh_daemon_token_is_refetched_once():
    client = sc.Client()
    first = client.post("/settings/api/test", {"url": st.closed_url()})
    assert first.status == 200 and client.token_fetches == 1, first
    old = sp.TOKEN
    importlib.reload(sp)                                 # the daemon's new process token
    assert sp.TOKEN != old
    again = client.post("/settings/api/test", {"url": st.closed_url()})
    assert again.status == 200 and again.data["ok"] is False, again
    assert client.token_fetches == 2, "one refetch, then the resend succeeded"


# ---- EC-08: a non-JSON error body ------------------------------------------------------------
def ec08_a_non_json_error_body_is_http_status():
    r = sc.Client().get("/settings/api/no-such-route")
    assert r.status == 404 and not r.ok and not r.down, r
    assert r.error == "HTTP 404" and r.data == {}, r
    page = sc.Client().get("/settings")                 # the real page is HTML, not foreign
    assert page.status == 200 and not page.down and page.error == "HTTP 200", page
    client = sc.Client(port=1)
    big = client._outcome("/settings/api/no-such", 500, "application/json",
                          b"{" + b" " * (sc.BODY_MAX + 1) + b"}")
    assert big.error == "HTTP 500" and big.data == {} and not big.down, big
    odd = client._outcome("/settings/api/state", 200, "text/plain", b"hello")
    assert odd.down and "something else is answering" in odd.error, odd


# ---- TM-T1: a hung daemon times out as down ------------------------------------------------
def tm_t1_a_hung_daemon_times_out_as_down():
    with blackhole() as port:
        client = sc.Client(port=port, timeout=0.5)
        t0 = time.monotonic()
        r = client.get("/settings/api/state")
        took = time.monotonic() - t0
    assert r.down and not r.ok, r
    assert "did not answer" in r.error and "0.5" in r.error, r.error
    assert took < 2, took


# ---- TM-T2 / EC-07: something else on the daemon's port ------------------------------------
def tm_t2_a_foreign_service_is_named():
    with foreign() as port:
        client = sc.Client(port=port)
        got = client.get("/settings/api/state")
        sent = client.post("/settings/api/selection", {"version": 0, "selection": {}})
    for r in (got, sent):
        assert r.down and not r.ok, r
        assert f"something else is answering on 127.0.0.1:{port}" in r.error, r.error


TESTS = [nfr6_the_suite_is_isolated, t01_headers_for_post_and_get,
         t02_the_token_comes_from_the_real_page, t03_proxies_in_the_environment_are_ignored,
         t04_a_closed_port_is_down, t05_labels_equal_settings_page_panels,
         t29_a_dashboard_only_tab_is_refused_with_the_dashboard_hint,
         t30_fixture_key_paths_exist_in_the_real_payloads,
         it1_the_client_round_trips_on_the_real_daemon,
         it1_a_reducer_driven_save_then_a_409_after_a_concurrent_save,
         it2_a_fresh_daemon_token_is_refetched_once, ec08_a_non_json_error_body_is_http_status,
         tm_t1_a_hung_daemon_times_out_as_down, tm_t2_a_foreign_service_is_named]


def capture():
    """Rewrite tests/fixtures/tui from this staged daemon (Task 1.4's one generator), with the
    throwaway staging paths written as stable placeholders."""
    with clean():
        names = fx.write(live_payloads(), {os.path.dirname(FILES.models): "/tmp/igorlm-staged",
                                           _LMS_HOME: "/tmp/igorlm-lms-home"})
    print("wrote", ", ".join(names), "in", fx.DIR)


if __name__ == "__main__":
    if "--capture" in sys.argv[1:]:
        try:
            capture()
        finally:
            DAEMON.stop()
            BAL_SRV.shutdown()
    else:
        st.run(TESTS, cleanup=(DAEMON.stop, BAL_SRV.shutdown))
