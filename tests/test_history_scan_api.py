#!/usr/bin/env python3
"""feature_dashboard Phase 6 (FR-20..FR-22): the history scan's routes on the REAL daemon app.

  GET  /settings/api/history-scan          the cadence, its choices, Off's warning, the scan job
  POST /settings/api/history-scan/cadence  {"mode": "off"|"1"|"2"|"4"|"8"|"12"|"24"}, the body
                                           the mode and footer routes take
  POST /settings/api/history-scan/run      one scan child now, unless one runs or the cadence is
                                           Off; answers at once

Covers IT-9 (a cadence POST then GET round trip; the guard's 403s on every new route, and a
refused or invalid POST changes nothing; EC-30's garbage file is reported), T-62 (Off: Home and
Performance carry the warning with Claude Code's cleanupPeriodDays from the staged
~/.claude/settings.json, else 30 days; the run route answers "off" and starts nothing; the page
fragments render the warning and the History card), and T-63 (the run route is single-flight,
answers 202 then 200 "already running" at once, and the scan is a child process, never this
daemon's).

HERMETIC, as tests/test_dashboard_api.py: balancer_stage.stage() points HOME and the config
files into a throwaway directory before anything is imported, so the cadence file, the indexes
and ~/.claude/settings.json are all staged; LM Studio and the vision port are closed ports, no
`lms` exists. The scan child is the real `python -m igorlm.history_scan --once --now` on a
real staged transcript tree.

MOCKING (RULE 5): none. TM-4 (the fake `lms`) is approved for the dashboard's route suites but
not needed: no route here runs discovery.

Run: .venv/bin/python tests/test_history_scan_api.py (from the repo root)
"""
import datetime as dt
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
import bench_fixture  # noqa: E402  home_vars: every variable that names the home here

FILES = st.stage("igorlm-scan-api-")
# stage() names the home by HOME; Python's `~` reads USERPROFILE on Windows, so that one is
# pointed at the staged home too, before anything of igorlm's is imported.
os.environ.update(bench_fixture.home_vars(os.environ["HOME"]))
FILES.write_toml(st.toml_engine("local", st.closed_url(), "test-local-model"))
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-scan-api")
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_CLEW_MCP": os.path.join(_NOWHERE, "clew-mcp"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-scan-api-lms-home-"),
    "IGORLM_DAEMON_UNIT": "igorlm-test-scan-api-no-such.service",
    "IGORLM_BALANCER_UNIT": "igorlm-test-scan-api-no-such-balancer.service",
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_CTX", "IGORLM_CHAT_PARALLEL",
           "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT", "IGORLM_FOOTER",
           "IGORLM_LEDGER", "XDG_STATE_HOME", "CLEW_STATE_HOME", "IGORLM_HISTORY_SCAN",
           "IGORLM_HISTORY_SCAN_EVERY", "IGORLM_CLAUDE_PROJECTS", "IGORLM_EFF_INDEX",
           "IGORLM_USAGE_INDEX"):
    os.environ.pop(_k, None)
HOME = os.environ["HOME"]

from igorlm import balancer as bal  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import settings_page as sp  # noqa: E402
import settings_daemon as sd  # noqa: E402

try:
    from igorlm import scan_cadence as sc
except ImportError as _exc:                       # the red phase: each test fails on its own
    print(f"igorlm.scan_cadence not importable: {_exc}")
    sc = None

BAL_SRV, BAL_BASE = st.serve(bal.Handler)
os.environ["IGORLM_BALANCER"] = BAL_BASE + "/v1"
server.BALANCER = BAL_BASE + "/v1"
DAEMON = sd.Daemon(server.server)
HOST = DAEMON.host

SCAN_API = "/settings/api/history-scan"
CADENCE_API = "/settings/api/history-scan/cadence"
RUN_API = "/settings/api/history-scan/run"
NEW_ROUTES = {SCAN_API: "GET", CADENCE_API: "POST", RUN_API: "POST"}
STATE = os.path.join(HOME, ".local", "state", "igorlm")
CLAUDE_SETTINGS = os.path.join(HOME, ".claude", "settings.json")
INDEX = "effectiveness-index.json"
PANELS_DIR = os.path.join(ROOT, "igorlm", "settings_panels")
WAIT_S = 60


# ---- helpers --------------------------------------------------------------------------------
def request(method, path, host=HOST, **kw):
    return sd.request(DAEMON.port, method, path, host, **kw)


def token():
    status, _h, body = request("GET", "/settings")
    assert status == 200, status
    m = re.search(rb'name="igorlm-token" content="([^"]+)"', body)
    assert m, "the page embeds the token"
    return m.group(1).decode()


def post(path, payload, tok=None, **kw):
    return request("POST", path, origin=f"http://{HOST}", ctype="application/json",
                   token=token() if tok is None else tok, body=json.dumps(payload).encode(),
                   **kw)


def get_json(path):
    status, _h, body = request("GET", path)
    assert status == 200, (path, status, body[:300])
    return json.loads(body)


def cadence_file():
    return os.path.join(STATE, sc.FILE)


def read(path):
    try:
        with open(path, encoding="utf-8", newline="") as f:
            return f.read()
    except FileNotFoundError:
        return None


def set_cadence(value):
    status, _h, body = post(CADENCE_API, {"mode": value})
    assert status == 200, (value, status, body[:300])
    return json.loads(body)


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat().replace("+00:00", "Z")


def stage_transcripts(files, rows=40, result_lines=20):
    """Real settled main transcripts under the staged ~/.claude/projects."""
    proj = os.path.join(HOME, ".claude", "projects", "-w")
    os.makedirs(proj, exist_ok=True)
    t0 = time.time() - 3 * 86400
    for k in range(files):
        lines = []
        for i in range(rows):
            tid = f"toolu_s{k}_{i:04d}"
            lines.append({"type": "assistant", "cwd": "/w", "timestamp": iso(t0 + i),
                          "message": {"id": "msg_" + tid, "model": "claude-opus-5-5",
                                      "content": [{"type": "tool_use", "id": tid,
                                                   "name": "Read",
                                                   "input": {"file_path": f"/w/f{i}.py"}}],
                                      "usage": {"input_tokens": 10, "output_tokens": 5}}})
            lines.append({"type": "user", "timestamp": iso(t0 + i + 0.5),
                          "message": {"content": [{"type": "tool_result", "tool_use_id": tid,
                                                   "content": "line\n" * result_lines}]}})
        path = os.path.join(proj, f"s{k:04d}.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(json.dumps(r) + "\n" for r in lines))
        os.utime(path, (t0 + 3600, t0 + 3600))


def wait_idle(timeout=WAIT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        doc = get_json(SCAN_API)
        if not doc["running"]:
            return doc
        time.sleep(0.1)
    raise AssertionError(f"the scan still runs after {timeout} s")


# ---- IT-9: the cadence round trip and the guard ----------------------------------------------
def it9_every_new_route_is_in_routes_and_mirrored_by_the_client():
    from igorlm import settings_client as scl
    for path, method in NEW_ROUTES.items():
        assert sp.ROUTES.get(path) == method, (path, sp.ROUTES.get(path))
        assert path in scl.API_ROUTES, path


def it9_a_cadence_post_then_get_round_trip():
    doc = get_json(SCAN_API)
    assert doc["cadence"] == "4" and doc["source"] == "default" and not doc["note"], doc
    assert [c["value"] for c in doc["choices"]] == list(sc.CHOICES), doc["choices"]
    assert doc["off"] is False and doc["warning"] is None, doc
    for value in ("1", "24", "off", "4"):
        answer = set_cadence(value)
        assert answer["cadence"] == value and answer["source"] == "state file", answer
        assert get_json(SCAN_API)["cadence"] == value
        assert read(cadence_file()) == value + "\n"


def it9_an_invalid_cadence_is_400_and_changes_nothing():
    set_cadence("8")
    for body in ({"mode": "3"}, {"mode": 4}, {"mode": "OFF"}, {}, {"cadence": "4"},
                 {"mode": None}, {"mode": ["4"]}):
        status, _h, raw = post(CADENCE_API, body)
        assert status == 400, (body, status, raw[:300])
        assert "error" in json.loads(raw), raw
    assert read(cadence_file()) == "8\n"
    set_cadence("4")


def it9_the_guard_refuses_the_new_routes_and_a_refusal_changes_nothing():
    set_cadence("12")
    before = (read(cadence_file()), get_json(SCAN_API)["job"]["runs"])
    tok = token()
    for path, method in NEW_ROUTES.items():
        def send(host=HOST, tok=tok, headers=None, origin=None, ctype="application/json"):
            if method == "POST":
                return request("POST", path, host=host, origin=origin or f"http://{host}",
                               ctype=ctype, token=tok, body=b'{"mode": "off"}',
                               headers=headers)
            return request("GET", path, host=host, headers=headers)
        cases = {"foreign Host": (send(host="evil.example:1236"), 403),
                 "X-Forwarded-For": (send(headers={"X-Forwarded-For": "10.0.0.7"}), 403),
                 "cross-site": (send(headers={"Sec-Fetch-Site": "cross-site"}), 403)}
        if method == "POST":
            cases.update({"no token": (send(tok=""), 403),
                          "bad token": (send(tok=tok[:-1] + ("x" if tok[-1] != "x" else "y")),
                                        403),
                          "foreign Origin": (send(origin="http://evil.example"), 403),
                          "not JSON": (send(ctype="text/plain"), 415)})
        for label, ((status, _h, body), want) in cases.items():
            assert status == want, (path, label, status, body[:300])
            assert "error" in json.loads(body), (path, label, body[:300])
        for peer, forwarded in (("10.0.0.7", False), ("127.0.0.1", True)):
            got = sp.guard(method, path, f"127.0.0.1:{DAEMON.port}",
                           f"http://127.0.0.1:{DAEMON.port}", "application/json", tok,
                           peer=peer, forwarded=forwarded)
            assert got and got[0] == 403, (path, peer, forwarded, got)
    after = (read(cadence_file()), get_json(SCAN_API)["job"]["runs"])
    assert after == before, "a refused request changed the cadence or started a scan"
    set_cadence("4")


def ec30_a_garbage_cadence_file_is_the_default_and_home_says_so():
    with open(cadence_file(), "w") as f:
        f.write("fortnightly\n")
    doc = get_json(SCAN_API)
    assert doc["cadence"] == "4" and doc["source"] == "default", doc
    assert "fortnightly" in doc["note"], doc
    assert "fortnightly" in get_json("/settings/api/home")["history_scan"]["note"]
    set_cadence("4")
    assert not get_json(SCAN_API)["note"]


# ---- T-62: Off means off, and it says what it costs ------------------------------------------
def _write_claude_settings(doc):
    os.makedirs(os.path.dirname(CLAUDE_SETTINGS), exist_ok=True)
    with open(CLAUDE_SETTINGS, "w") as f:
        json.dump(doc, f)


def t62_off_warns_on_home_and_performance_with_claude_codes_retention():
    if os.path.exists(CLAUDE_SETTINGS):
        os.unlink(CLAUDE_SETTINGS)
    set_cadence("off")
    try:
        doc = get_json(SCAN_API)
        assert doc["off"] is True and doc["retention_days"] == 30, doc
        assert "30 days" in doc["warning"] and "lost" in doc["warning"], doc
        _write_claude_settings({"cleanupPeriodDays": 9})
        before = read(CLAUDE_SETTINGS)
        home = get_json("/settings/api/home")["history_scan"]
        perf = get_json("/settings/api/performance")["history_scan"]
        for block in (home, perf, get_json(SCAN_API)):
            assert block["retention_days"] == 9, block
            assert "9 days" in block["warning"] and "cleanupPeriodDays" in block["warning"], \
                block
        assert read(CLAUDE_SETTINGS) == before, "Claude Code's settings were written"
    finally:
        set_cadence("4")
    for block in (get_json("/settings/api/home")["history_scan"],
                  get_json("/settings/api/performance")["history_scan"]):
        assert block["off"] is False and block["warning"] is None, block


def t62_off_answers_off_on_the_run_route_and_starts_nothing():
    wait_idle()
    set_cadence("off")
    try:
        runs = get_json(SCAN_API)["job"]["runs"]
        status, _h, body = post(RUN_API, {})
        assert status == 200 and json.loads(body)["status"] == "off", (status, body[:300])
        time.sleep(0.3)
        doc = get_json(SCAN_API)
        assert doc["job"]["runs"] == runs and not doc["running"], doc
    finally:
        set_cadence("4")


def t62_the_fragments_render_the_history_card_and_the_warning():
    with open(os.path.join(PANELS_DIR, "home.html"), encoding="utf-8") as f:
        home = f.read()
    with open(os.path.join(PANELS_DIR, "performance.html"), encoding="utf-8") as f:
        perf = f.read()
    for ident in ('id="home-scan"', 'id="home-scan-title"', 'id="home-scan-modes"',
                  'id="home-scan-warning"', 'id="home-scan-note"', 'id="home-scan-line"'):
        assert ident in home, ident
    assert "d.history_scan" in home and '"/settings/api/history-scan/cadence"' in home
    assert 'id="perf-scan-warning"' in perf and "d.history_scan" in perf
    for text in (home, perf):
        assert "innerHTML" not in text and "fetch(" not in text


# ---- T-63: the run route ---------------------------------------------------------------------
def t63_the_run_route_is_single_flight_and_the_scan_is_a_child():
    stage_transcripts(150)
    wait_idle()
    runs = get_json(SCAN_API)["job"]["runs"]
    t0 = time.monotonic()
    first = post(RUN_API, {})
    second = post(RUN_API, {})
    took = time.monotonic() - t0
    assert first[0] == 202 and json.loads(first[2])["status"] == "started", first[2][:300]
    assert second[0] == 200 and json.loads(second[2])["status"] == "already running", \
        second[2][:300]
    assert took < 5.0, f"the route waited for the scan ({took:.1f} s)"
    assert get_json(SCAN_API)["running"] is True
    doc = wait_idle()
    job = doc["job"]
    assert job["runs"] == runs + 1 and job["outcome"] == "ok", job
    assert job["pid"] and job["pid"] != os.getpid(), "the scan ran in the daemon's process"
    assert os.path.exists(os.path.join(STATE, INDEX + ".status")), os.listdir(STATE)
    assert doc["last_scan"] and time.time() - doc["last_scan"] < WAIT_S, doc
    status, _h, body = post(RUN_API, {})
    assert status == 202, "a finished scan does not block the next one"
    wait_idle()


TESTS = [it9_every_new_route_is_in_routes_and_mirrored_by_the_client,
         it9_a_cadence_post_then_get_round_trip,
         it9_an_invalid_cadence_is_400_and_changes_nothing,
         it9_the_guard_refuses_the_new_routes_and_a_refusal_changes_nothing,
         ec30_a_garbage_cadence_file_is_the_default_and_home_says_so,
         t62_off_warns_on_home_and_performance_with_claude_codes_retention,
         t62_off_answers_off_on_the_run_route_and_starts_nothing,
         t62_the_fragments_render_the_history_card_and_the_warning,
         t63_the_run_route_is_single_flight_and_the_scan_is_a_child]

if __name__ == "__main__":
    st.run(TESTS, cleanup=(DAEMON.stop, BAL_SRV.shutdown))
