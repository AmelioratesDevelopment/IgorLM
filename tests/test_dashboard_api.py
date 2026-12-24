#!/usr/bin/env python3
"""feature_dashboard Phase 2 (Tasks 2.2 and 2.4): the dashboard's routes on the REAL daemon app.

Covers T-20 (every new route is in settings_page.ROUTES with its method; guard() refuses a
non-loopback peer, a forwarding header, a foreign Host and, on a POST, a foreign Origin, a
missing token and a non-JSON body; no CORS header), T-21 (POST /settings/api/mode), T-22 (POST
/settings/api/footer), T-25 (the report frame: only a stamped report is served, with its own
headers; the page's CSP gains frame-src 'self' and keeps frame-ancestors 'none'), T-26 (two
refreshes join one job), T-27 (/dashboard serves the /settings page), IT-6 (every ROUTES path on
the real daemon refuses a foreign Host, a forwarded request, a cross-site Sec-Fetch-Site and,
on a POST, a missing token, and none of them changes anything), EC-11 (a build whose report lock
another run holds ends `busy`), and the Home payload's daemon block, which launch.probe() reads.

The restart route's own behaviour is tests/test_dashboard_restart.py (TM-1). Here it is only
ever refused by the guard: no valid restart request is sent.

HERMETIC, as tests/test_settings_api.py: balancer_stage.stage() points HOME, IGORLM_BACKENDS,
IGORLM_MODELS_FILE and the mode file into a throwaway directory before anything is imported.
IGORLM_LMS and IGORLM_NVIDIA_SMI name missing files (no real `lms` can run), LM Studio and
the vision port are closed ports, and the daemon unit is a staged name no systemd unit and no
scheduled task has, so the Home route's read of it (`systemctl --user show`, or the task's
definition on Windows; read-only) can only say "not managed".
The daemon is igorlm/server.py's own app on an ephemeral port (tests/settings_daemon.py); the
balancer is the REAL igorlm/balancer.py in-process on another. The report build is the real
performance.py child (perf_job.Runner); the "another run holds the lock" case holds the real
report lock (statefile.state_lock), which is what a report timer or a terminal run takes.

MOCKING (RULE 5): none. TM-4 (the fake `lms`) is approved for this suite but not needed: no
route here runs discovery.

Run: .venv/bin/python tests/test_dashboard_api.py (from the repo root)
"""
import contextlib
import json
import os
import re
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("igorlm-dash-api-")
LOCAL_URL = st.closed_url()
FILES.write_toml(st.toml_engine("local", LOCAL_URL, "test-local-model")
                 + st.toml_engine("remote", LOCAL_URL, "test-remote-model"))
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-dash-api")
DAEMON_UNIT = "igorlm-test-dash-api-no-such.service"
BALANCER_UNIT = "igorlm-test-dash-api-no-such-balancer.service"
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_CLEW_MCP": os.path.join(_NOWHERE, "clew-mcp"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-dash-api-lms-home-"),
    "IGORLM_DAEMON_UNIT": DAEMON_UNIT,
    "IGORLM_BALANCER_UNIT": BALANCER_UNIT,
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_CTX", "IGORLM_CHAT_PARALLEL",
           "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT", "IGORLM_FOOTER",
           "IGORLM_LEDGER", "IGORLM_APP_DIR", "XDG_STATE_HOME", "CLEW_STATE_HOME"):
    os.environ.pop(_k, None)
from igorlm import balancer as bal  # noqa: E402
from igorlm import capacity  # noqa: E402
from igorlm import catalog_panel  # noqa: E402
from igorlm import dashboard_state as ds  # noqa: E402
from igorlm import favicon  # noqa: E402
from igorlm import perf_job  # noqa: E402
from igorlm import performance as perf  # noqa: E402
from igorlm import routing_mode  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import service_control  # noqa: E402
from igorlm import settings_page as sp  # noqa: E402
from igorlm import statefile  # noqa: E402
import settings_daemon as sd  # noqa: E402

BAL_SRV, BAL_BASE = st.serve(bal.Handler)
os.environ["IGORLM_BALANCER"] = BAL_BASE + "/v1"
server.BALANCER = BAL_BASE + "/v1"
DAEMON = sd.Daemon(server.server)
HOST = DAEMON.host
os.environ["IGORLM_DAEMON_PORT"] = str(DAEMON.port)

LOCAL_PEER = {"peer": "127.0.0.1", "forwarded": False}
NEW_ROUTES = {"/dashboard": "GET", "/settings/api/home": "GET", "/settings/api/mode": "POST",
              "/settings/api/footer": "POST", "/settings/api/restart": "POST",
              "/settings/api/performance": "GET",
              "/settings/api/performance/refresh": "POST",
              "/settings/api/performance/report": "GET",
              "/settings/api/autostart": "POST"}          # Phase 6 FR-23 (T-65)
REPORT_CSP = ("default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
              "frame-ancestors 'self'; sandbox")
NONCE = re.compile(r"nonce-[A-Za-z0-9_-]+|nonce=\"[A-Za-z0-9_-]+\"")
HOME_KEYS = {"boot_id", "daemon", "freshness", "engines", "setup", "routing", "footer",
             "savings", "job", "restart", "history_scan", "autostart",
             "power",                                     # Phase 7
             "profiles",                                  # feature_model_profiles Task 4.2
             "bench",                                     # feature_igorlm_bench FR-C16
             "keeper"}                                    # feature_shared_lmstudio_keeper FR-K16
DAEMON_KEYS = {"pid", "repo", "commit", "started", "uptime_s", "managed", "managed_reason",
               "advice"}                    # bug_release_install_fresh_findings FR-15
ADVICE_KEYS = {"release_root", "release_versions", "release", "noun"}


# ---- helpers ------------------------------------------------------------------------------
def request(method, path, host=HOST, **kw):
    """(status, headers dict lower-cased, body bytes) of one request with exact headers."""
    return sd.request(DAEMON.port, method, path, host, **kw)


def token():
    status, _h, body = request("GET", "/settings")
    assert status == 200, status
    m = re.search(rb'name="igorlm-token" content="([^"]+)"', body)
    assert m, "the page embeds the token"
    return m.group(1).decode()


def post(path, payload, tok=None, host=HOST, ctype="application/json", headers=None):
    return request("POST", path, host=host, origin=f"http://{host}", ctype=ctype,
                   token=token() if tok is None else tok, body=json.dumps(payload).encode(),
                   headers=headers)


def get_json(path):
    status, h, body = request("GET", path)
    assert status == 200, (path, status, body[:300])
    assert h.get("content-type", "").startswith("application/json"), h
    return json.loads(body)


def error(body):
    return json.loads(body)["error"]


def read(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


def write(path, text):
    """`text` as the file's bytes: no line ending is rewritten (read() compares bytes)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def remove(path):
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)


def stamped(days=30):
    return ("<!doctype html><html><head><style>p{color:red}</style></head><body>"
            "<p style=\"margin:0\">the report</p>\n"
            + perf.stamp_for(days, perf.code_fingerprint()) + "\n</body></html>\n")


def footer_file():
    return capacity.mode_setting().path


def wait_job_end(timeout=60):
    """GET performance until the job is no longer running; its last snapshot."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = get_json("/settings/api/performance")["job"]
        if job and job.get("state") != perf_job.RUNNING:
            return job
        time.sleep(0.2)
    raise AssertionError(f"the job still runs after {timeout} s")


# ---- T-20: the routes and the guard's verdicts ---------------------------------------------
def t20_every_new_route_is_in_routes_with_its_method():
    for path, method in NEW_ROUTES.items():
        assert sp.ROUTES.get(path) == method, (path, sp.ROUTES.get(path))
    assert set(sp.PAGE_PATHS) == {"/settings", "/dashboard"}, sp.PAGE_PATHS
    assert sp.REPORT_PATH == "/settings/api/performance/report"


def t20_the_guard_refuses_the_new_paths_like_the_old():
    tok = sp.TOKEN
    for path, method in NEW_ROUTES.items():
        good = ("localhost:11236", "http://localhost:11236", "application/json", tok) \
            if method == "POST" else ("127.0.0.1:1236", None, None, None)
        assert sp.guard(method, path, *good, **LOCAL_PEER) is None, path
        assert sp.guard(method, path, *good, peer="10.0.0.7", forwarded=False) == (
            403, sp.PEER_REFUSAL), path
        assert sp.guard(method, path, *good, peer="127.0.0.1", forwarded=True) == (
            403, sp.FORWARDED_REFUSAL), path
        foreign = ("evil.example:1236",) + good[1:]
        assert sp.guard(method, path, *foreign, **LOCAL_PEER)[0] == 403, path
        if method != "POST":
            continue
        host = good[0]
        assert sp.guard(method, path, host, "http://evil.example", "application/json", tok,
                        **LOCAL_PEER)[0] == 403, path
        assert sp.guard(method, path, host, good[1], "text/plain", tok,
                        **LOCAL_PEER)[0] == 415, path
        for bad in (None, "", tok[:-1] + ("x" if tok[-1] != "x" else "y")):
            assert sp.guard(method, path, host, good[1], "application/json", bad,
                            **LOCAL_PEER)[0] == 403, (path, bad)


def t20_no_route_sends_a_cors_header():
    tok = token()
    answers = [request("GET", p) for p in ("/dashboard", "/settings/api/home",
                                           "/settings/api/performance",
                                           "/settings/api/performance/report")]
    answers.append(post("/settings/api/footer", {"mode": "auto"}, tok=tok))
    answers.append(post("/settings/api/mode", {"mode": "no-such-mode"}, tok=tok))
    answers.append(request("GET", "/settings/api/home", headers={"Origin": "http://evil.x"}))
    for status, h, _b in answers:
        assert not any(k.startswith("access-control-") for k in h), (status, h)


# ---- IT-6: every ROUTES path on the real daemon ---------------------------------------------
def it6_every_route_refuses_foreign_host_forwarded_cross_site_and_no_token():
    tok = token()
    before = {"mode": read(routing_mode.STATE_FILE), "footer": read(footer_file()),
              "job": read(perf_job.job_path())}
    for path, method in sp.ROUTES.items():
        def send(host=HOST, tok=tok, headers=None):
            if method == "POST":
                return request("POST", path, host=host, origin=f"http://{host}",
                               ctype="application/json", token=tok,
                               body=b'{"mode": "auto"}', headers=headers)
            return request("GET", path, host=host, headers=headers)
        cases = {"foreign Host": send(host="evil.example:1236"),
                 "X-Forwarded-For": send(headers={"X-Forwarded-For": "127.0.0.1"}),
                 "cross-site": send(headers={"Sec-Fetch-Site": "cross-site"})}
        if method == "POST":
            cases["no token"] = send(tok="")
        for label, (status, h, body) in cases.items():
            assert status == 403, (path, label, status, body[:300])
            assert h.get("x-frame-options") == "DENY", (path, label, h)
            assert "error" in json.loads(body), (path, label, body[:300])
    after = {"mode": read(routing_mode.STATE_FILE), "footer": read(footer_file()),
             "job": read(perf_job.job_path())}
    assert after == before, "a refused request changed nothing"


# ---- T-27: one page, two addresses ---------------------------------------------------------
def t27_dashboard_serves_the_settings_page():
    s_status, s_h, s_body = request("GET", "/settings")
    d_status, d_h, d_body = request("GET", "/dashboard")
    assert s_status == d_status == 200, (s_status, d_status)
    assert d_h.get("content-type", "").startswith("text/html"), d_h
    assert NONCE.sub("N", d_body.decode()) == NONCE.sub("N", s_body.decode())
    assert d_h.get("x-frame-options") == "DENY" and d_h.get("cache-control") == "no-store"
    # feature_rename_project T-16 (FR-17): both addresses carry the tab icon, and the policy
    # lets it load
    icon = favicon.link_tag()
    assert icon and icon in d_body.decode() and icon in s_body.decode(), "the icon tag"
    for label, h in (("dashboard", d_h), ("settings", s_h)):
        assert "img-src data:" in h.get("content-security-policy", ""), (label, h)


# ---- the Home payload ------------------------------------------------------------------------
def home_payload_carries_the_daemon_block_launch_reads():
    doc = get_json("/settings/api/home")
    assert set(doc) == HOME_KEYS, sorted(doc)
    assert doc["boot_id"] == sp.BOOT_ID and len(sp.BOOT_ID) >= 16, doc["boot_id"]
    d = doc["daemon"]
    assert set(d) == DAEMON_KEYS, sorted(d)
    assert d["pid"] == os.getpid(), d
    assert d["repo"] == ROOT and d["commit"] == catalog_panel.repo_commit(), d
    assert isinstance(d["started"], float) and d["started"] <= time.time(), d
    # FR-15: Home's advice for a tree this daemon does not serve. This daemon is a checkout and
    # the staged HOME holds no release install, so only the checkout's noun is set.
    assert set(d["advice"]) == ADVICE_KEYS, d["advice"]
    assert d["advice"] == {"release_root": None, "release_versions": None, "release": None,
                           "noun": "checkout"}, d["advice"]
    # A system with a service manager (systemd, Task Scheduler) has no such unit; elsewhere
    # service_control says "unsupported".
    want = DAEMON_UNIT if service_control.manager() else "unsupported"
    assert d["managed"] is False and want in (d["managed_reason"] or ""), d
    assert doc["restart"] == {"pending": False, "error": None}, doc["restart"]
    # FR-23: start at login is read (`is-enabled` of the staged names, read-only) and shown,
    # but a daemon its service manager did not start cannot change it.
    a = doc["autostart"]
    assert set(a) == {"available", "reason", "enabled", "units"}, a
    assert a["available"] is False and a["reason"], a
    if service_control.unit_facts(DAEMON_UNIT).error is None:    # the manager answers here
        assert a["reason"] == ds.AUTOSTART_UNMANAGED, a
        assert [u["unit"] for u in a["units"]] == [BALANCER_UNIT, DAEMON_UNIT], a
    assert doc["engines"]["balancer"] == "up", doc["engines"]
    sv = doc["savings"]
    assert set(sv) == {"today", "alltime", "series"}, sv
    assert sv["today"] == [0, 0] and sv["alltime"] == [0, 0], sv
    assert len(sv["series"]) == 14 and not any(d["calls"] or d["tokens"] for d in sv["series"]), \
        "Phase 8 FR-43: 14 zero days on an empty ledger"
    assert doc["footer"]["modes"] == list(capacity.MODES), doc["footer"]
    assert doc["job"]["state"] in perf_job.STATES, doc["job"]
    second = get_json("/settings/api/home")
    assert second["boot_id"] == doc["boot_id"], "one boot id per daemon process"


# ---- T-21: the routing mode -----------------------------------------------------------------
def t21_a_mode_post_writes_the_mode_file_and_answers_home():
    FILES.remove_models()
    avail = routing_mode.available()
    usable = [m for m, ok in avail.items() if ok]
    assert len(usable) >= 2, avail
    tok = token()
    for mode in usable[:2]:
        status, _h, body = post("/settings/api/mode", {"mode": mode}, tok=tok)
        assert status == 200, (mode, status, body[:300])
        doc = json.loads(body)
        assert set(doc) == HOME_KEYS and doc["routing"]["mode"] == mode, doc["routing"]
        assert read(routing_mode.STATE_FILE).decode().strip() == mode
    kept = read(routing_mode.STATE_FILE)
    for bad in ({"mode": "no-such-mode"}, {"mode": 3}, {}, {"mode": None}):
        status, _h, body = post("/settings/api/mode", bad, tok=tok)
        assert status == 400, (bad, status, body[:300])
        assert error(body), body
        assert read(routing_mode.STATE_FILE) == kept, f"{bad}: the mode file changed"
    unusable = [m for m, ok in avail.items() if not ok]
    for mode in unusable:
        status, _h, body = post("/settings/api/mode", {"mode": mode}, tok=tok)
        assert status == 400 and "not available" in error(body), (mode, status, body[:300])
    assert read(routing_mode.STATE_FILE) == kept


def t21_a_saved_model_list_refuses_the_mode_with_409():
    tok = token()
    kept = read(routing_mode.STATE_FILE)
    FILES.write_models({"version": 1, "entries": []})
    try:
        mode = next(m for m, ok in routing_mode.available().items() if ok)
        status, _h, body = post("/settings/api/mode", {"mode": mode}, tok=tok)
        assert status == 409, (status, body[:300])
        assert error(body) == routing_mode.SAVED_REFUSAL, body[:300]
        assert read(routing_mode.STATE_FILE) == kept, "a refused mode wrote nothing"
        routing = get_json("/settings/api/home")["routing"]
        assert routing["source"] == "saved" and routing["mode"] is None, routing
    finally:
        FILES.remove_models()


# ---- T-22: the answer footer ---------------------------------------------------------------
def t22_each_footer_mode_is_written_and_junk_is_400():
    tok = token()
    for mode in capacity.MODES:
        status, _h, body = post("/settings/api/footer", {"mode": mode}, tok=tok)
        assert status == 200, (mode, status, body[:300])
        assert json.loads(body)["footer"]["mode"] == mode, body[:300]
        assert read(footer_file()).decode().strip() == mode
    kept = read(footer_file())
    for bad in ({"mode": "sometimes"}, {"mode": ["on"]}, {}):
        status, _h, body = post("/settings/api/footer", bad, tok=tok)
        assert status == 400 and error(body), (bad, status, body[:300])
        assert read(footer_file()) == kept, f"{bad}: the footer file changed"


# ---- T-25: the report frame ----------------------------------------------------------------
def t25_only_a_stamped_report_is_framed_with_its_own_headers():
    path = ds.report_path()
    assert path.startswith(os.environ["HOME"]), path
    remove(path)
    status, h, body = request("GET", "/settings/api/performance/report")
    assert status == 404 and h.get("x-frame-options") == "DENY", (status, h)
    assert get_json("/settings/api/performance")["report"]["exists"] is False
    write(path, "<html><body>building, step 2 of 6<script>x()</script></body></html>")
    status, _h, body = request("GET", "/settings/api/performance/report")
    assert status == 404, "a progress page is never framed"
    report = stamped()
    write(path, report)
    status, h, body = request("GET", "/settings/api/performance/report")
    assert status == 200 and body == report.encode(), (status, body[:200])
    assert h.get("content-security-policy") == REPORT_CSP, h
    assert h.get("x-frame-options") == "SAMEORIGIN", h
    assert h.get("cache-control") == "no-store", h
    assert h.get("x-content-type-options") == "nosniff", h
    assert h.get("content-type", "").startswith("text/html"), h
    doc = get_json("/settings/api/performance")
    assert doc["report"]["exists"] is True and doc["report"]["days"] == 30, doc["report"]
    assert set(doc) == {"boot_id", "report", "job", "history_scan"} and \
        doc["boot_id"] == sp.BOOT_ID, doc
    status, _h, body = request("GET", "/settings/api/performance/report?built=1700000000.5")
    assert status == 200 and body == report.encode(), "the page's cache-busting query"
    status, h, _b = request("GET", "/dashboard")
    csp = h.get("content-security-policy", "")
    assert "frame-src 'self'" in csp and "frame-ancestors 'none'" in csp, csp


def t25_the_report_route_takes_no_path():
    status, _h, _b = request("GET", "/settings/api/performance/report/../../x")
    assert status == 404, status
    plain = request("GET", "/settings/api/performance/report")
    named = request("GET", "/settings/api/performance/report?path=/etc/passwd")
    assert (named[0], named[2]) == (plain[0], plain[2]), "the query names no file"
    assert b"root:" not in named[2]


# ---- T-26 / EC-11: one job for two clicks; a held lock ends busy ----------------------------
def t26_two_refreshes_join_one_job_and_a_held_lock_ends_busy():
    path = ds.report_path()
    report = stamped(7)
    write(path, report)
    tok = token()
    with statefile.state_lock(path, 5) as held:          # the lock a timer or a terminal takes
        assert held, "the test holds the report lock"
        status, _h, body = post("/settings/api/performance/refresh", {}, tok=tok)
        assert status == 202, (status, body[:300])
        first = json.loads(body)
        assert first["already"] is False and first["job"]["state"] == perf_job.RUNNING, first
        status, _h, body = post("/settings/api/performance/refresh", {}, tok=tok)
        assert status == 200, (status, body[:300])
        second = json.loads(body)
        assert second["already"] is True and second["job"]["id"] == first["job"]["id"], second
        assert set(second) == {"boot_id", "report", "job", "already", "history_scan"}, \
            sorted(second)
        doc = get_json("/settings/api/performance")
        assert doc["job"]["id"] == first["job"]["id"], doc["job"]
        assert doc["report"]["exists"] is True, "the old report is shown while a build waits"
        job = wait_job_end(timeout=60)                   # the child's --wait runs out
    assert job["state"] == perf_job.BUSY and job["id"] == first["job"]["id"], job
    assert get_json("/settings/api/performance")["job"]["text"] == perf_job.BUSY_TEXT
    assert read(path) == report.encode(), "a busy build leaves the report alone"
    assert get_json("/settings/api/home")["job"]["state"] == perf_job.BUSY


TESTS = [t20_every_new_route_is_in_routes_with_its_method,
         t20_the_guard_refuses_the_new_paths_like_the_old,
         t20_no_route_sends_a_cors_header,
         it6_every_route_refuses_foreign_host_forwarded_cross_site_and_no_token,
         t27_dashboard_serves_the_settings_page,
         home_payload_carries_the_daemon_block_launch_reads,
         t21_a_mode_post_writes_the_mode_file_and_answers_home,
         t21_a_saved_model_list_refuses_the_mode_with_409,
         t22_each_footer_mode_is_written_and_junk_is_400,
         t25_only_a_stamped_report_is_framed_with_its_own_headers,
         t25_the_report_route_takes_no_path,
         t26_two_refreshes_join_one_job_and_a_held_lock_ends_busy]

if __name__ == "__main__":
    st.run(TESTS, cleanup=(DAEMON.stop, BAL_SRV.shutdown))
