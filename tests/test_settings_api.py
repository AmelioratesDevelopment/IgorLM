#!/usr/bin/env python3
"""feature_lmstudio_multi_engine Phase 4, Task 4.2 (and the daemon halves of 4.1): the Settings
routes on the REAL daemon app, their guard, the static page, and the healer's L-b re-read.

Covers T-22, T-23, T-34 (the 413 half), T-37, T-38, T-50 (the 503 half), TM-3, the CLI with
the daemon up (FR-13), and L-b (Phase 3's carried LOW: a reset makes the healer re-read
[engine.local]). feature_settings_peer_guard Phase 1: T-04..T-07 (T-07 is T-22 with a local
peer), IT-01..IT-04 and EC-01..EC-03; Phase 2: T-08's daemon half, EC-04 and EC-01's probe half.
EC-01 binds a second test daemon to this machine's LAN address for about a second (U-3, staged
state only); IGORLM_TEST_NO_LAN_BIND=1 skips it, as does a machine with no LAN address.

HERMETIC: `balancer_stage.stage()` points HOME, IGORLM_BACKENDS, IGORLM_MODELS_FILE and the
mode file into a throwaway directory before anything is imported. IGORLM_LMS names a missing
file (no real `lms` can ever run), IGORLM_LMSTUDIO and IGORLM_VISION_PORT name closed
ports, IGORLM_LMSTUDIO_HOME is an empty temp dir (the wake gate stays shut). The daemon is
igorlm/server.py's own app (`server.streamable_http_app`) under uvicorn on an ephemeral
127.0.0.1 port; the balancer is the REAL igorlm/balancer.py in-process on another, and
IGORLM_BALANCER points at it, so every save reloads it and never the live :1235.

MOCKING (RULE 5): only TM-3 (APPROVED 2026-11-09, plan D3): a fake `lms` executable printing the
captured fixture JSON for `ps --json` / `ls --json`, installed as the daemon's LMS_BIN, with
IGORLM_LMS_WAKE_GATE=0 in that test only (TM-3's own provision). Everywhere else discovery is
the real merge of fixture rows seeded through model_select.seed_discovery() (T-23's "public
setter"), and T-38's slow Settings call is a real save() waiting on a state_lock the test holds.

Run: .venv/bin/python tests/test_settings_api.py (from the repo root)
"""
import ast
import contextlib
import copy
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("igorlm-p4-settings-")
LOCAL_URL = st.closed_url()
LOCAL_MODEL, REMOTE_MODEL = "qwen3.6-35b-a3b", "remote-qwen3.6-35b-a3b"
REMOTE_HASH = "0123456789abcdef0123456789abcdef"
TWO = (st.toml_engine("local", LOCAL_URL, LOCAL_MODEL, budget=65536)
       + st.toml_engine("remote", LOCAL_URL, REMOTE_MODEL, budget=32768))
FILES.write_toml(TWO)
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-p4-test")
_LMS_HOME = tempfile.mkdtemp(prefix="igorlm-p4-lms-home-")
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
           "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT"):
    os.environ.pop(_k, None)
from igorlm import backends  # noqa: E402
from igorlm import balancer as bal  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import statefile  # noqa: E402
import settings_daemon as sd  # noqa: E402
try:
    from igorlm import model_select as ms  # noqa: E402
    from igorlm import settings_page as sp  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"settings modules not importable: {_exc}")
    ms = sp = None
try:
    from igorlm import loopback as lb  # noqa: E402
except ImportError as _exc:                    # feature_settings_peer_guard's red phase
    print(f"igorlm.loopback not importable: {_exc}")
    lb = None

BAL_SRV, BAL_BASE = st.serve(bal.Handler)
os.environ["IGORLM_BALANCER"] = BAL_BASE + "/v1"
server.BALANCER = BAL_BASE + "/v1"
with open(os.path.join(FIXTURES, "lms_ps_idle_remote.json")) as _f:
    PS = json.load(_f)
with open(os.path.join(FIXTURES, "lms_ls_vision.json")) as _f:
    LS = json.load(_f)
PAGE_FILE = os.path.join(ROOT, "igorlm", "settings_page.html")
CREDIT = "IgorLM, created by Blake Azuela"


# ---- the real daemon app on an ephemeral port (tests/settings_daemon.py) -----------------
DAEMON = sd.Daemon(server.server)
HOST = DAEMON.host
os.environ["IGORLM_DAEMON_PORT"] = str(DAEMON.port)


def request(method, path, host=HOST, **kw):
    """(status, headers dict lower-cased, body bytes) of one request with exact headers."""
    return sd.request(DAEMON.port, method, path, host, **kw)


def token():
    status, _h, body = request("GET", "/settings")
    assert status == 200, status
    m = re.search(rb'name="igorlm-token" content="([^"]+)"', body)
    assert m, "the page embeds the token"
    return m.group(1).decode()


def post(path, payload, host=HOST, origin=None, tok=None, ctype="application/json", raw=None):
    origin = origin if origin is not None else f"http://{host}"
    body = raw if raw is not None else json.dumps(payload).encode()
    return request("POST", path, host=host, origin=origin, ctype=ctype,
                   token=tok if tok is not None else token(), body=body)


def state():
    status, _h, body = request("GET", "/settings/api/state")
    assert status == 200, (status, body[:300])
    return json.loads(body)


def submit(st_doc, version=None, mutate=None):
    """POST /settings/api/selection with the state's own selection (optionally mutated)."""
    sel = copy.deepcopy(st_doc["selection"])
    if mutate:
        mutate(sel)
    return post("/settings/api/selection",
                {"version": st_doc["version"] if version is None else version, "selection": sel})


def models_bytes():
    try:
        with open(FILES.models, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


@contextlib.contextmanager
def clean():
    """No models.json before and after, the discovery cache cleared, the balancer migrated."""
    for p in (FILES.models, FILES.models + ".bak"):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(p)
    if ms:
        ms.clear_discovery()
    try:
        yield
    finally:
        for p in (FILES.models, FILES.models + ".bak"):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(p)
        FILES.write_toml(TWO)
        if ms:
            ms.clear_discovery()
        bal.reload()


def seed(ps=PS, ls=LS):
    """T-23's pre-seeded discovery: the real merge of fixture rows, through the public setter."""
    found = ms.merge_discovery(LOCAL_URL, True, ms.Listings(ps=ps, ls=ls))
    ms.seed_discovery(LOCAL_URL, found, ttl=600)


@contextlib.contextmanager
def env(**changes):
    saved_env = {k: os.environ.get(k) for k in changes}
    for k, v in changes.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def reorder(sel):
    sel["entries"].reverse()


# ---- T-22: the guard as a pure function (feature_settings_peer_guard T-07: a local peer) ---
LOCAL_PEER = dict(peer="127.0.0.1", forwarded=False)          # what _denied passes for a
                                                               # direct same-machine request


def t22_guard_every_case():
    tok = sp.TOKEN
    ok_post = dict(origin="http://localhost:11236", content_type="application/json", token=tok,
                   **LOCAL_PEER)
    for path in ("/settings", "/settings/api/state"):
        for host in ("127.0.0.1:1236", "localhost:11236", "[::1]:1236", "localhost"):
            assert sp.guard("GET", path, host, None, None, None,
                            **LOCAL_PEER) is None, (path, host)
        for host in ("evil.example:1236", "", "127.0.0.1.evil.example:1236",
                     "localhost.evil:1236", "127.0.0.1:abc"):
            assert sp.guard("GET", path, host, None, None, None,
                            **LOCAL_PEER)[0] == 403, (path, host)
    for path in ("/settings/api/selection", "/settings/api/test"):
        assert sp.guard("POST", path, "localhost:11236", **ok_post) is None, path
        assert sp.guard("POST", path, "evil.example:1236", **dict(
            ok_post, origin="http://evil.example:1236"))[0] == 403
        for origin in (None, "http://evil.example", "http://localhost:1236",
                       "https://localhost:11236", "null"):
            assert sp.guard("POST", path, "localhost:11236",
                            **dict(ok_post, origin=origin))[0] == 403, (path, origin)
        for ctype in (None, "text/plain", "application/x-www-form-urlencoded",
                      "multipart/form-data"):
            assert sp.guard("POST", path, "localhost:11236",
                            **dict(ok_post, content_type=ctype))[0] == 415, (path, ctype)
        assert sp.guard("POST", path, "localhost:11236",
                        **dict(ok_post, content_type="application/json; charset=utf-8")) is None
        for bad in (None, "", tok[:-1] + ("x" if tok[-1] != "x" else "y")):
            assert sp.guard("POST", path, "localhost:11236",
                            **dict(ok_post, token=bad))[0] == 403, (path, bad)
    assert sp.guard("GET", "/settings/api/other", "127.0.0.1:1236", None, None, None,
                    **LOCAL_PEER)[0] == 404


# ---- T-23: the real daemon's deny cases leave the file alone ------------------------------
def t23_deny_cases_on_the_real_daemon():
    with clean():
        seed()
        tok = token()
        good = {"version": 0, "selection": state()["selection"]}
        cases = [
            ("foreign Host GET", request("GET", "/settings/api/state", host="evil.example:1236"),
             403),
            ("foreign Host POST", post("/settings/api/selection", good, host="evil.example:1236",
                                       tok=tok), 403),
            ("foreign Origin", post("/settings/api/selection", good,
                                    origin="http://evil.example", tok=tok), 403),
            ("missing token", post("/settings/api/selection", good, tok=""), 403),
            ("non-JSON", post("/settings/api/selection", good, tok=tok, ctype="text/plain"),
             415),
            ("stale version", post("/settings/api/selection", dict(good, version=7), tok=tok),
             409),
            ("oversized", post("/settings/api/selection", None, tok=tok,
                               raw=b"{" + b" " * (65 * 1024) + b"}"), 413),
        ]
        for label, (status, _h, body), want in cases:
            assert status == want, (label, status, body[:300])
            assert models_bytes() is None, f"{label}: the state file was written"
        status, _h, body = cases[5][1]
        assert json.loads(body)["state"]["version"] == 0, "409 carries the current state"
        other = "localhost:11236"
        status, _h, _b = request("GET", "/settings", host=other)
        assert status == 200, "a loopback Host on another port (an ssh -L) is allowed"
        status, _h, body = post("/settings/api/selection", dict(good, version=7), host=other,
                                tok=tok)
        assert status == 409, (status, body[:200])


# ---- T-34: the body cap on the real daemon ---------------------------------------------------
def t34_oversized_bodies_get_413_declared_or_not():
    with clean():
        tok = token()
        status, _h, _b = request("POST", "/settings/api/selection", origin=f"http://{HOST}",
                                 ctype="application/json", token=tok,
                                 body=b"x" * (sp.BODY_MAX + 1))
        assert status == 413, status
        chunks = [b" " * 8192] * 9                         # 72 KB, no Content-Length
        status, _h, _b = request("POST", "/settings/api/selection", origin=f"http://{HOST}",
                                 ctype="application/json", token=tok, chunks=chunks)
        assert status == 413, status
        assert models_bytes() is None
    with open(sp.__file__) as f:
        src = f.read()
    assert "request.stream()" in src and "request.body()" not in src \
        and "request.json()" not in src, "a capped streamed read, never a whole-body buffer"


# ---- T-37: the headers, the nonce, the page --------------------------------------------------
CSP = re.compile(r"frame-ancestors 'none'; default-src 'none'; "
                 r"script-src 'nonce-([A-Za-z0-9_-]+)'; "
                 r"style-src 'nonce-([A-Za-z0-9_-]+)'; connect-src 'self'; frame-src 'self'"
                 r"; img-src data:")   # FR-17: the tab icon is a data: URI


def t37_every_response_carries_the_headers():
    with clean():
        seed()
        tok = token()
        responses = {
            "page": request("GET", "/settings"),
            "page2": request("GET", "/settings"),
            "state": request("GET", "/settings/api/state"),
            "403": request("GET", "/settings/api/state", host="evil.example"),
            "415": post("/settings/api/selection", {}, tok=tok, ctype="text/plain"),
            "409": post("/settings/api/selection",
                        {"version": 9, "selection": state()["selection"]}, tok=tok),
            "413": post("/settings/api/selection", None, tok=tok, raw=b" " * (sp.BODY_MAX + 1)),
            "test": post("/settings/api/test", {"url": st.closed_url()}, tok=tok),
        }
        nonces = []
        for label, (status, h, body) in responses.items():
            assert h.get("x-frame-options") == "DENY", (label, h)
            m = CSP.fullmatch(h.get("content-security-policy", ""))
            assert m and m.group(1) == m.group(2), (label, h.get("content-security-policy"))
            nonces.append(m.group(1))
            assert not any(k.startswith("access-control-") for k in h), (label, h)
        assert len(set(nonces)) == len(nonces), "a fresh nonce per response"
        status, h, body = responses["page"]
        assert h.get("cache-control") == "no-store", h
        page = body.decode()
        nonce = CSP.fullmatch(h["content-security-policy"]).group(1)
        tags = re.findall(r"<(script|style)\b([^>]*)>", page)
        assert tags and all(f'nonce="{nonce}"' in attrs for _t, attrs in tags), tags
        assert CREDIT in page, "the author credit in the footer"
        assert " style=" not in page and "onclick" not in page.lower(), "CSP-safe markup"
        # feature_rename_project T-15 (FR-17): one tab icon, a data: PNG, and the policy's only
        # image source is data:
        links = re.findall(r"<link\b[^>]*>", page)
        assert len(links) == 1 and links[0].startswith(
            '<link rel="icon" type="image/png" sizes="64x64" href="data:image/png;base64,'), \
            [link[:90] for link in links]
        imgs = re.findall(r"<img\b[^>]*>", page)     # Task 4.4 (FR-16): the heading's lockup
        assert len(imgs) == 1, [img[:60] for img in imgs]
        assert imgs[0].startswith('<img class="brand-lockup" src="data:image/png;base64,') \
            and imgs[0].endswith(' alt="IgorLM" width="263" height="96">'), \
            (imgs[0][:60], imgs[0][-50:])
        policy = h["content-security-policy"]
        assert [d for d in policy.split("; ") if d.startswith("img-src")] == ["img-src data:"]
    with open(PAGE_FILE) as f:
        assert "innerHTML" not in f.read(), "text-only rendering"


# ---- T-38: Settings work runs off the event loop -------------------------------------------
def _mcp_call(timeout=20):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "savings_report", "arguments": {}}}).encode()
    status, _h, raw = request("POST", "/mcp", ctype="application/json", body=body,
                              headers={"Accept": "application/json, text/event-stream",
                                       "MCP-Protocol-Version": "2025-06-18"}, timeout=timeout)
    return status, raw


def t38_an_mcp_call_completes_while_a_settings_call_waits():
    with clean():
        seed()
        st_doc = state()
        before = ms.LOCK_TIMEOUT_S
        ms.LOCK_TIMEOUT_S = 10
        got, started = {}, threading.Event()

        def hold():
            with statefile.state_lock(FILES.models) as ok:
                assert ok
                started.set()
                time.sleep(3)
        holder = threading.Thread(target=hold)
        holder.start()
        started.wait(5)
        try:
            th = threading.Thread(target=lambda: got.update(r=submit(st_doc, mutate=reorder)))
            th.start()
            time.sleep(0.3)
            t0 = time.monotonic()
            status, raw = _mcp_call()
            took = time.monotonic() - t0
            assert status == 200 and b"No IgorLM calls recorded yet" in raw, (status, raw[:300])
            assert th.is_alive() and took < 2.5, f"the MCP call waited on Settings ({took:.1f}s)"
        finally:
            holder.join(10)
            th.join(20)
            ms.LOCK_TIMEOUT_S = before
        assert got["r"][0] == 200, got["r"][:2]
    with open(sp.__file__) as f:
        tree = ast.parse(f.read())
    # Every API handler (the shared GET and POST route factories and the report frame's; the
    # page itself is a string replace) runs its work in a worker thread.
    handlers = [n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef)
                and n.name not in ("_page_route", "_read_json")]
    assert len(handlers) >= 3, [h.name for h in handlers]
    for h in handlers:
        assert "anyio.to_thread.run_sync" in ast.unparse(h), f"{h.name} blocks the event loop"


# ---- T-50 (API half): Busy is 503 ------------------------------------------------------------
def t50_busy_is_503_and_nothing_is_written():
    with clean():
        seed()
        st_doc = state()
        before = ms.LOCK_TIMEOUT_S
        ms.LOCK_TIMEOUT_S = 0.3
        started = threading.Event()

        def hold():
            with statefile.state_lock(FILES.models):
                started.set()
                time.sleep(2)
        holder = threading.Thread(target=hold)
        holder.start()
        started.wait(5)
        try:
            status, _h, body = submit(st_doc, mutate=reorder)
        finally:
            holder.join(10)
            ms.LOCK_TIMEOUT_S = before
        assert status == 503, (status, body[:300])
        assert models_bytes() is None


def t50_the_state_api_serves_the_corrupt_token():
    with clean():
        os.makedirs(os.path.dirname(FILES.models), exist_ok=True)
        with open(FILES.models, "wb") as f:
            f.write(b"\x00garbage")
        import hashlib
        want = "corrupt:" + hashlib.sha256(b"\x00garbage").hexdigest()
        st_doc = state()
        assert st_doc["version"] == want and st_doc["note"], st_doc["version"]
        status, _h, body = submit(st_doc)
        assert status == 200, (status, body[:400])
        assert json.loads(models_bytes())["version"] == 1, "repaired under state_lock"


# ---- TM-3: discovery through the daemon's own lms runner, a save, the balancer's ranks -------
@contextlib.contextmanager
def fake_lms():
    """TM-3 (APPROVED 2026-11-09, D3): an executable printing the captured fixture JSON for
    `ps --json` and `ls --json`, recording each argv; the daemon's LMS_BIN for the block."""
    with tempfile.TemporaryDirectory() as d:
        log, exe = os.path.join(d, "argv.log"), os.path.join(d, "lms")
        ps, ls = os.path.join(d, "ps.json"), os.path.join(d, "ls.json")
        with open(ps, "w") as f:
            json.dump(PS, f)
        with open(ls, "w") as f:
            json.dump(LS, f)
        with open(exe, "w") as f:
            f.write(f"#!{sys.executable}\nimport sys\n"
                    f"open({log!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
                    f"cmd = sys.argv[1:2]\n"
                    f"print(open({ps!r}).read() if cmd == ['ps'] else "
                    f"open({ls!r}).read() if cmd == ['ls'] else '')\n")
        os.chmod(exe, os.stat(exe).st_mode | stat.S_IEXEC)
        before = server.LMS_BIN
        server.LMS_BIN = exe
        try:
            with env(IGORLM_LMS_WAKE_GATE="0"):
                yield lambda: open(log).read().split("\n")[:-1] if os.path.exists(log) else []
        finally:
            server.LMS_BIN = before


def tm3_settings_api_reorder_reaches_the_balancer():
    with clean(), fake_lms() as argv:
        threads = [threading.Thread(target=state) for _ in range(4)]
        for th in threads:                     # concurrent reads: discovery runs lms once
            th.start()
        for th in threads:
            th.join(30)
        assert sorted(argv()) == ["ls --json", "ps --json"], argv()
        st_doc = state()
        assert sorted(argv()) == ["ls --json", "ps --json"], "a cached read runs nothing"
        by = {m["name"]: m for m in st_doc["models"]}
        assert by["local"]["badge"] == "this machine" and by["remote"]["badge"] == "LM Link peer"
        assert by["local"]["present"] is True, by["local"]
        rows = {r["name"]: r["rank"] for r in st.get(BAL_BASE, "/status")["backends"]}
        assert rows == {"local": 0, "remote": 1}, rows
        status, _h, body = submit(st_doc, mutate=reorder)
        assert status == 200, (status, body[:400])
        answer = json.loads(body)
        assert answer["outcome"]["status"] == "applied", answer["outcome"]
        assert json.loads(models_bytes())["version"] == 1
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            rows = {r["name"]: r["rank"] for r in st.get(BAL_BASE, "/status")["backends"]}
            if rows == {"remote": 0, "local": 1}:
                break
            time.sleep(0.05)
        assert rows == {"remote": 0, "local": 1}, rows
        assert answer["state"]["source"] == "saved" and answer["state"]["version"] == 1


def t4_2_not_applied_is_a_warning_not_success():
    with clean(), env(IGORLM_BALANCER=st.closed_url() + "/v1"):
        seed()
        status, _h, body = submit(state(), mutate=reorder)
        assert status == 200, (status, body[:300])
        out = json.loads(body)["outcome"]
        assert out["status"] == "pending" and "starts" in out["message"], out


def t4_2_validation_errors_are_400_and_inline():
    with clean():
        seed()

        def none_enabled(sel):
            for e in sel["entries"]:
                e["enabled"] = False
        status, _h, body = submit(state(), mutate=none_enabled)
        assert status == 400 and json.loads(body)["errors"], (status, body[:300])
        assert models_bytes() is None


def t4_2_connection_test_is_advisory():
    with clean():
        status, _h, body = post("/settings/api/test", {"url": st.closed_url()})
        assert status == 200 and json.loads(body)["ok"] is False, (status, body)
        status, _h, body = post("/settings/api/test", {"url": "file:///etc"})
        assert status == 400, (status, body)
        status, _h, body = post("/settings/api/test", {"url": BAL_BASE})
        assert status == 200 and json.loads(body)["ok"] is True, (status, body)


# ---- gate round 1: M2 (single-flight discovery, cross-site refused), M3 (409 first) ----------
def g1_m2_a_cross_site_request_is_refused():
    with clean():
        seed()
        for site in ("cross-site", "same-site"):
            status, h, _b = request("GET", "/settings/api/state",
                                    headers={"Sec-Fetch-Site": site})
            assert status == 403 and h.get("x-frame-options") == "DENY", (site, status)
        for site in ("same-origin", "none"):
            status, _h, _b = request("GET", "/settings/api/state",
                                     headers={"Sec-Fetch-Site": site})
            assert status == 200, (site, status)


def g1_m3_a_stale_page_gets_409_before_validation():
    with clean():
        seed()
        stale = state()
        assert submit(stale, mutate=reorder)[0] == 200                   # someone saves

        def broken(sel):                       # invalid against ANY file: nothing enabled
            for e in sel["entries"]:
                e["enabled"] = False
        status, _h, body = submit(stale, mutate=broken)
        assert status == 409 and json.loads(body)["state"]["version"] == 1, (status, body[:200])


# ---- FR-13: the CLI reads discovery from the daemon ------------------------------------------
def t24_cli_enables_a_discovered_model_through_the_daemon():
    with clean():
        seed(ps=PS + [dict(copy.deepcopy(PS[0]), identifier="mine-b", modelKey="llama-x",
                           deviceIdentifier=None, contextLength=8192)], ls=[])
        cand = next(m for m in state()["models"] if m["model"] == "mine-b")
        r = subprocess.run([sys.executable, "-m", "igorlm.model_select", "enable", cand["name"]],
                           cwd=ROOT, env=dict(os.environ), capture_output=True, text=True,
                           timeout=60)
        assert r.returncode == 0, (r.stdout, r.stderr)
        entry = next(e for e in json.loads(models_bytes())["entries"] if e.get("model") == "mine-b")
        assert entry["enabled"] and entry["location"] == "local", entry
        assert entry["context_budget"] == 8192, entry


# ---- L-b: a reset makes the healer re-read [engine.local] (NFR-1 kept before a save) ---------
def lb_reset_makes_the_healer_reread_engine_local():
    with clean():
        server._autoload_last.update(value=None, good=False)
        assert server._autoload_engine()["model"] == LOCAL_MODEL
        FILES.write_toml(TWO.replace(f'"{LOCAL_MODEL}"', '"edited-model"'))
        assert server._autoload_engine()["model"] == LOCAL_MODEL, "NFR-1: read once"
        FILES.write_models({"schema": 1, "version": 1, "connection": {}, "spread": "fill-first",
                            "vision": "auto", "entries": [
                                {"name": "local", "enabled": True, "autoload": True,
                                 "location": "local"}]})
        assert server._autoload_engine()["model"] == "edited-model", "saved: read live"
        FILES.remove_models()                                  # models reset
        assert server._autoload_engine()["model"] == "edited-model", "L-b: re-read after reset"
        FILES.write_toml(TWO.replace(f'"{LOCAL_MODEL}"', '"third-model"'))
        assert server._autoload_engine()["model"] == "edited-model", "NFR-1 again: read once"
        FILES.write_models({"schema": 1, "version": 2, "connection": {}, "spread": "fill-first",
                            "vision": "auto", "entries": [
                                {"name": "local", "enabled": True, "autoload": True,
                                 "location": "local"}]})
        server._autoload_engine()                              # the saved view, seen
        FILES.write_toml("[engine.local\nbroken")
        FILES.remove_models()                                  # a reset while the TOML is broken
        assert server._autoload_engine()["model"] == "edited-model", \
            "a failed re-read keeps the last good answer, never None"
    server._autoload_last.update(value=None, good=False, stale=False)


# ---- feature_settings_peer_guard Phase 1: the peer check (FR-1..FR-4) ----------------------
REMOTE_PEER = "203.0.113.5"                    # TEST-NET-3: never a real peer
NO_LAN_BIND = "IGORLM_TEST_NO_LAN_BIND"        # U-3: =1 turns EC-01's LAN bind off


def _valid_args(method, host=HOST):
    """guard()'s (host, origin, content_type, token) for a request that passes FR-12."""
    if method == "POST":
        return host, f"http://{host}", "application/json", sp.TOKEN
    return host, None, None, None


def _route_request(path, method, headers):
    """One otherwise-valid request to a ROUTES entry on the real daemon, with `headers`."""
    if method == "POST":
        return request("POST", path, origin=f"http://{HOST}", ctype="application/json",
                       token=sp.TOKEN, body=b"{}", headers=headers)
    return request("GET", path, headers=headers)


def _error(body):
    return json.loads(body)["error"]


def t04_a_remote_peer_is_refused_on_every_route():
    for path, method in sp.ROUTES.items():
        args = _valid_args(method)
        assert sp.guard(method, path, *args, **LOCAL_PEER) is None, (path, "a local peer")
        for peer in (REMOTE_PEER, None, "", "testclient", "localhost", "0.0.0.0", "::",
                     "fe80::1", "::ffff:10.0.0.1"):
            got = sp.guard(method, path, *args, peer=peer, forwarded=False)
            assert got == (403, sp.PEER_REFUSAL), (path, peer, got)
    assert "this machine" in sp.PEER_REFUSAL and "ssh -L" in sp.PEER_REFUSAL, sp.PEER_REFUSAL


def t05_a_forwarding_header_is_refused_with_its_own_message():
    for path, method in sp.ROUTES.items():
        got = sp.guard(method, path, *_valid_args(method), peer="127.0.0.1", forwarded=True)
        assert got == (403, sp.FORWARDED_REFUSAL), (path, got)
    assert sp.FORWARDED_REFUSAL != sp.PEER_REFUSAL
    got = sp.guard("GET", "/settings/api/other", *_valid_args("GET"), peer=REMOTE_PEER,
                   forwarded=True)
    assert got[0] == 404, "the path check still comes first"


def t06_the_peer_is_a_required_keyword():
    args = ("GET", "/settings", "127.0.0.1:1236", None, None, None)
    for kw in ({}, {"peer": "127.0.0.1"}, {"forwarded": False}):
        try:
            sp.guard(*args, **kw)
        except TypeError:
            continue
        raise AssertionError(f"guard() ran without {set(LOCAL_PEER) - set(kw)}")
    try:
        sp.guard(*args, None, "127.0.0.1", False)
    except TypeError:
        pass
    else:
        raise AssertionError("peer and forwarded must be keyword-only")


def it01_a_direct_local_request_still_works():
    for path in ("/settings", "/settings/api/state", "/settings/api/catalog"):
        status, _h, body = request("GET", path)
        assert status == 200, (path, status, body[:300])


def it02_a_forwarded_remote_peer_is_refused_on_every_route():
    """uvicorn's real proxy handling turns X-Forwarded-For into the app's peer address."""
    for path, method in sp.ROUTES.items():
        status, _h, body = _route_request(path, method, {"X-Forwarded-For": REMOTE_PEER})
        assert status == 403, (path, status, body[:300])
        assert _error(body) == sp.PEER_REFUSAL, (path, body[:300])


def it03_a_forwarded_local_peer_is_refused_as_forwarded():
    status, _h, body = request("GET", "/settings", headers={"X-Forwarded-For": "127.0.0.1"})
    assert status == 403 and _error(body) == sp.FORWARDED_REFUSAL, (status, body[:300])


def it04_forwarded_and_x_real_ip_are_refused_too():
    for header, value in (("Forwarded", "for=127.0.0.1"), ("X-Real-IP", "127.0.0.1"),
                          ("X-Real-IP", "")):
        status, _h, body = request("GET", "/settings", headers={header: value})
        assert status == 403 and _error(body) == sp.FORWARDED_REFUSAL, (header, status,
                                                                        body[:300])


def ec01_a_real_lan_peer_is_refused():
    """U-3: the test daemon binds this machine's LAN address for about a second (staged
    state only); a request over that interface has the LAN address as its peer."""
    if os.environ.get(NO_LAN_BIND) == "1":
        print(f"  SKIP ec01: {NO_LAN_BIND}=1")
        return
    lan = lb.primary_lan_ipv4()
    if lan is None:
        print("  SKIP ec01: this machine has no primary LAN address")
        return
    daemon = sd.Daemon(server.server, bind=lan)
    try:
        status, _h, body = sd.request(daemon.port, "GET", "/settings",
                                      f"127.0.0.1:{daemon.port}", connect=lan)
        reached = lb.port_answers(lan, daemon.port)
        with env(IGORLM_DAEMON_PORT=str(daemon.port)):
            line = server._bind_doctor_line()      # this process is the CLI: it probes
    finally:
        daemon.stop()
    assert status == 403 and _error(body) == sp.PEER_REFUSAL, (lan, status, body[:300])
    assert reached is True, f"Phase 2's probe did not reach {lan}:{daemon.port}"
    assert line.startswith("bind       : WARN") and f"{lan}:{daemon.port}" in line, line


def ec02_an_ipv6_loopback_peer_is_accepted():
    try:
        daemon = sd.Daemon(server.server, bind="::1")
    except OSError as exc:
        print(f"  SKIP ec02: no IPv6 loopback ({exc})")
        return
    try:
        status, _h, body = sd.request(daemon.port, "GET", "/settings", daemon.host,
                                      connect="::1")
    finally:
        daemon.stop()
    assert daemon.host == f"[::1]:{daemon.port}", daemon.host
    assert status == 200, (status, body[:300])


def ec03_cross_site_and_a_forwarded_remote_peer_is_still_403():
    status, _h, body = request("GET", "/settings/api/state",
                               headers={"Sec-Fetch-Site": "cross-site",
                                        "X-Forwarded-For": REMOTE_PEER})
    assert status == 403, (status, body[:300])


# ---- feature_settings_peer_guard Phase 2: the doctor bind line (FR-5, FR-7) ----------------
def t08_the_doctor_line_comes_from_the_bind_in_the_daemon():
    """In the daemon (http, its bind recorded) the line is the recorded bind's, no probe."""
    saved = server._TRANSPORT, server._BIND_HOST
    try:
        server._TRANSPORT, server._BIND_HOST = "http", "0.0.0.0"
        line = server._bind_doctor_line()
        assert line.startswith("bind       : WARN") and "0.0.0.0" in line, line
        server._BIND_HOST = "127.0.0.1"
        assert server._bind_doctor_line() == lb.bind_line("127.0.0.1", False)
        server._BIND_HOST = ""                     # --host "" --allow-remote-bind: all
        line = server._bind_doctor_line()          # interfaces, reported as bound, no probe
        assert line == lb.bind_line("", False) and line.startswith("bind       : WARN"), line
    finally:
        server._TRANSPORT, server._BIND_HOST = saved
    report = server.doctor.__wrapped__(fix=False)
    lines = [ln for ln in report.splitlines() if ln.startswith("bind       :")]
    assert len(lines) == 1, report


def t08_an_unreadable_daemon_port_warns_and_doctor_still_reports():
    """IGORLM_DAEMON_PORT passes model_select's isdigit() yet is out of range."""
    with env(IGORLM_DAEMON_PORT="70000"):
        line = server._bind_doctor_line()
        report = server.doctor.__wrapped__(fix=False)
    assert line.startswith("bind       : WARN") and "70000" in line, line
    assert "nothing was probed" in line, line
    assert line in report.splitlines(), report


def ec04_a_loopback_only_daemon_does_not_answer_on_the_lan():
    lan = lb.primary_lan_ipv4()
    if lan is None:
        print("  SKIP ec04: this machine has no primary LAN address")
        return
    assert os.environ["IGORLM_DAEMON_PORT"] == str(DAEMON.port)
    assert lb.port_answers("127.0.0.1", DAEMON.port) is True, "the probe itself works"
    assert lb.port_answers(lan, DAEMON.port) is False, (lan, DAEMON.port)
    line = server._bind_doctor_line()
    assert line.startswith("bind       : OK") and "primary LAN address only" in line, line


def tm_k10_lmstudio_hold_and_release_through_the_settings_api():
    """TM-K10 (APPROVED 2026-11-25, OD-K11; feature_shared_lmstudio_keeper FR-K15): `igorlmctl
    lmstudio hold/release` is POST /settings/api/lmstudio/keeper on the REAL daemon app, which
    writes and removes a hold of kind "user" in the (staged, temp) state dir; GET shows it and
    the keeper's lines. The call half (an IgorLM call under the hold fails loud with the hold
    text) is test_keeper.py's tm_k10."""
    from igorlm import lmstudio_jobs
    route = "/settings/api/lmstudio/keeper"
    try:
        status, _h, body = post(route, {"action": "hold", "seconds": 600, "reason": "gaming"})
        assert status == 200, (status, body[:300])
        doc = lmstudio_jobs.active_user_hold(server.LEDGER_DIR, time.time())
        assert doc and doc["kind"] == lmstudio_jobs.USER_HOLD, doc
        assert "held by the user (gaming)" in lmstudio_jobs.hold_text(doc)
        status, _h, body = request("GET", route)
        data = json.loads(body)
        assert status == 200 and "held by the user (gaming)" in data["hold"], data
        assert isinstance(data["lines"], list), data
        status, _h, body = post(route, {"action": "hold", "seconds": "lots"})
        assert status == 400, (status, body[:300])
        status, _h, body = post(route, {"action": "explode"})
        assert status == 400, (status, body[:300])
        status, _h, body = post(route, {"action": "release"})
        assert status == 200, (status, body[:300])
        assert lmstudio_jobs.active_user_hold(server.LEDGER_DIR, time.time()) is None
        status, _h, body = post(route, {"action": "now"})
        assert status == 409 and b"no keeper runs" in body, (status, body[:300])
    finally:
        lmstudio_jobs.release_user_hold(server.LEDGER_DIR)


TESTS = [t22_guard_every_case, t23_deny_cases_on_the_real_daemon,
         t34_oversized_bodies_get_413_declared_or_not, t37_every_response_carries_the_headers,
         t38_an_mcp_call_completes_while_a_settings_call_waits,
         t50_busy_is_503_and_nothing_is_written, t50_the_state_api_serves_the_corrupt_token,
         tm3_settings_api_reorder_reaches_the_balancer, t4_2_not_applied_is_a_warning_not_success,
         t4_2_validation_errors_are_400_and_inline, t4_2_connection_test_is_advisory,
         g1_m2_a_cross_site_request_is_refused,
         g1_m3_a_stale_page_gets_409_before_validation,
         t24_cli_enables_a_discovered_model_through_the_daemon,
         lb_reset_makes_the_healer_reread_engine_local,
         t04_a_remote_peer_is_refused_on_every_route,
         t05_a_forwarding_header_is_refused_with_its_own_message,
         t06_the_peer_is_a_required_keyword, it01_a_direct_local_request_still_works,
         it02_a_forwarded_remote_peer_is_refused_on_every_route,
         it03_a_forwarded_local_peer_is_refused_as_forwarded,
         it04_forwarded_and_x_real_ip_are_refused_too, ec01_a_real_lan_peer_is_refused,
         ec02_an_ipv6_loopback_peer_is_accepted,
         ec03_cross_site_and_a_forwarded_remote_peer_is_still_403,
         t08_the_doctor_line_comes_from_the_bind_in_the_daemon,
         t08_an_unreadable_daemon_port_warns_and_doctor_still_reports,
         ec04_a_loopback_only_daemon_does_not_answer_on_the_lan,
         tm_k10_lmstudio_hold_and_release_through_the_settings_api]

if __name__ == "__main__":
    st.run(TESTS, cleanup=(DAEMON.stop, BAL_SRV.shutdown))
