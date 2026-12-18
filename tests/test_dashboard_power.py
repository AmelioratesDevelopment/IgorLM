#!/usr/bin/env python3
"""feature_dashboard Phase 7 (FR-30..FR-33, NFR-30, EC-40..EC-42): Stop IgorLM, Unload models,
Quit LM Studio and Stop everything on the REAL daemon app (TM-6, TM-7, TM-8).

Pinned:

  * T-70 / NFR-30: POST /settings/api/stop, /settings/api/lmstudio/unload,
    /settings/api/lmstudio/quit and /settings/api/stop-all are in settings_page.ROUTES and in
    settings_client.API_ROUTES, and behind the guard: a foreign Host, a forwarded request, a
    cross-site request, a foreign Origin, no or a wrong token and a non-JSON body are refused
    and none of them stops, unloads or signals anything. Only the token refusal's text says
    "token",
  * Home's payload carries {"power": {"stop": {"available", "reason"}, "lmstudio":
    {"available", "reason", "kind", "running"}}}, unavailable with the reason when the daemon
    is not unit-managed or LM Studio is not running,
  * T-70: a daemon systemd did not start (another MainPID): Stop and Stop everything answer 409
    with the reason, and nothing is stopped or signalled (LM Studio survives Stop everything),
  * T-71 (TM-6): Stop answers 202 {"boot_id": <old>} first, then about 0.5 s later runs exactly
    `systemctl --user --no-block stop <balancer unit>`, then `... stop <daemon unit>` (one call
    per unit, the daemon's own last: bug_daemon_slow_stop D-1); a stop that fails clears the
    pending mark and Home shows the error; a stop pending refuses Stop, Restart and Stop
    everything with 409,
  * T-74 (TM-7): Unload runs `lms ps --json`, then one `lms unload <identifier>` per row of THIS
    machine and none for the LM Link peer's row: 200 {"unloaded", "failed", "skipped_remote",
    "text"}, the text naming a model that was generating (EC-40) and an unload that failed as
    "<id> (rc=N)"; with LM Studio not running, lms never runs (the wake gate) and the answer
    says so; with lms missing, 503,
  * T-76 (TM-8): Quit on the desktop app SIGTERMs the stand-in started from the staged app path
    (200 {"state": "quit"}); a lookalike from another path survives; EC-41: with nothing
    running, 200 {"state": "not-running", "text": "LM Studio is not running"} and nothing is
    signalled; EC-42: a stand-in that ignores SIGTERM is SIGKILLed after the wait and the
    answer's state is "killed", its text the normal "LM Studio closed: force-quit ..." (follow-up
    M2), with no "left" pids,
  * T-111 (FR-34, TM-7 + TM-8): Quit on the desktop app first runs `lms ps --json` and one
    `lms unload <identifier>` per local row (never the peer's), all before the SIGTERM; a
    stand-in engine that the stand-in app started as its own child from the staged
    <LM Studio home>/extensions/backends/ path is gone after Quit, whether the app ended on
    SIGTERM (the engine outlived it: SIGKILL after the wait) or ignored it (SIGKILL to both);
    a stand-in of IgorLM's own vision engine at the same backends path, which does not
    descend from the app, survives; with nvidia-smi absent, no GPU memory is reported,
  * T-77 (TM-7): Quit on a headless llmster runs `lms daemon down` and signals nothing,
  * the view-only host (no engine here uses this LM Studio): Quit is 409 and signals nothing,
  * T-78: Stop everything quits LM Studio first, then queues the stop: 202 {"lmstudio": <the
    quit answer>, "boot_id": <old>, "text"}, the stand-in already ended when the 202 arrives,
  * RT-E1..RT-E3 (bug_stop_everything_relaunch_race Phase E, Q-5 "unload, then force-quit after
    ~3 s"): QUIT_WAIT_S is 3 s and the daemon's own Power uses it; the real Quit route unloads
    first, then SIGKILLs a TM-8 stand-in that ignores SIGTERM after 3 s, not 15 s; Home's
    Stop everything duration covers the constants' estimate without overstating it.

MOCKING (RULE 5), all APPROVED by the user 2026-11-19 (the plan's Phase 7 addendum):
  * TM-6: a fake `systemctl` first on PATH recording `stop` argv. It is TM-5's fake extended: it
    answers `show` for the staged daemon unit with the MainPID the test names (this process,
    which runs the daemon app, or another one), `is-enabled` for Home's switch, records every
    argv, fails `stop` when the test marks it, and refuses (exit 64) every other call,
  * TM-7: a fake `lms` (IGORLM_LMS) replaying the recorded `ps --json` rows of
    tests/fixtures/lms_ps_unload_mixed.json (two local rows plus an LM Link peer row) and
    recording `unload` / `daemon down` argv; an unload the test marks fails with rc 1,
  * TM-8: a stand-in LM Studio: a copy of the harmless `sleep` binary at a staged path named
    like the app's executable (and like llmster's), started by this test, which the staged
    install-location files name. A second copy at another path is the lookalike that must
    survive. FR-34 adds a third copy at the staged LM Studio home's extensions/backends/
    path: the stand-in engine, which the stand-in app starts as its own child (the shell that
    starts it backgrounds the engine, then execs the app in its own place), and a second
    process of it started directly by this test as IgorLM's own engine, which must survive.
Nothing else is doubled: the daemon is igorlm/server.py's own app, the routes, the guard,
service_control, lmstudio_power, server's gated _lms and its ports are the real code. The test
checks that PATH resolves `systemctl` to the fake and that the daemon's lms is the fake before
anything runs.

HERMETIC, as tests/test_dashboard_autostart.py: balancer_stage.stage() points HOME and the
config files into a throwaway directory before anything is imported; LM Studio's API, the
vision port and the engines are closed ports; IGORLM_LMSTUDIO_HOME is a staged directory, so
the only LM Studio the code can find is the stand-in; the unit names are staged ones only the
fake answers for. Every process signalled is one this test started.

Run: .venv/bin/python tests/test_dashboard_power.py (from the repo root)
"""
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("igorlm-dash-power-")
ENGINE_TOML = st.toml_engine("local", st.closed_url(), "test-local-model")
FILES.write_toml(ENGINE_TOML)
DAEMON_UNIT = "igorlm-test-tm6.service"
BALANCER_UNIT = "igorlm-test-tm6-balancer.service"
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-dash-power")
FAKE_DIR = tempfile.mkdtemp(prefix="igorlm-dash-power-fake-")
FAKE_BIN = os.path.join(FAKE_DIR, "bin")
FAKE_SYSTEMCTL = os.path.join(FAKE_BIN, "systemctl")
FAKE_LMS = os.path.join(FAKE_BIN, "lms")
SYSTEMCTL_LOG = os.path.join(FAKE_DIR, "systemctl.log")
LMS_LOG = os.path.join(FAKE_DIR, "lms.log")
PS_FIXTURE = os.path.join(ROOT, "tests", "fixtures", "lms_ps_unload_mixed.json")
LMS_HOME = tempfile.mkdtemp(prefix="igorlm-dash-power-lms-home-")
INTERNAL = os.path.join(LMS_HOME, ".internal")
STANDINS = tempfile.mkdtemp(prefix="igorlm-dash-power-standins-")
APP = os.path.join(STANDINS, "LM-Studio", "lm-studio")
LOOKALIKE = os.path.join(STANDINS, "Other-LM-Studio", "lm-studio")
LLMSTER = os.path.join(STANDINS, "llmster", "llmster")
ENGINE = os.path.join(LMS_HOME, "extensions", "backends", "llama.cpp-test-runtime",
                      "llama-server")
os.environ.update({
    "IGORLM_LMS": FAKE_LMS,
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_CLEW_MCP": os.path.join(_NOWHERE, "clew-mcp"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": LMS_HOME,
    "IGORLM_DAEMON_UNIT": DAEMON_UNIT,
    "IGORLM_BALANCER_UNIT": BALANCER_UNIT,
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
    "IGORLM_HISTORY_SCAN": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_CTX", "IGORLM_CHAT_PARALLEL",
           "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT", "IGORLM_FOOTER",
           "IGORLM_LEDGER", "XDG_STATE_HOME", "CLEW_STATE_HOME"):
    os.environ.pop(_k, None)
os.environ.update({"PATH": FAKE_BIN + os.pathsep + os.environ.get("PATH", ""),
                   "FAKE_DIR": FAKE_DIR, "FAKE_DAEMON_UNIT": DAEMON_UNIT,
                   "FAKE_UNITS": f"{BALANCER_UNIT} {DAEMON_UNIT}", "FAKE_PS": PS_FIXTURE})

# TM-6's fake systemctl (TM-5's, extended with `stop`). It answers only for the two staged unit
# names, records every argv, and never runs the real systemctl.
FAKE_SYSTEMCTL_SOURCE = r'''#!{python}
import json, os, sys, time
D = os.environ["FAKE_DIR"]
DAEMON = os.environ["FAKE_DAEMON_UNIT"]
UNITS = os.environ["FAKE_UNITS"].split()
args = sys.argv[1:]
with open(os.path.join(D, "systemctl.log"), "a") as f:
    f.write(json.dumps({{"t": time.time(), "argv": args}}) + "\n")

def staged(name):
    try:
        with open(os.path.join(D, name)) as f:
            return f.read().strip()
    except OSError:
        return ""

if args[:3] == ["--user", "show", DAEMON]:
    print("LoadState=loaded")
    print("ActiveState=active")
    print("MainPID=" + (staged("mainpid") or "0"))
    print("ActiveEnterTimestampMonotonic=1000000")
    print("ExecStart={{ path=/x ; argv[]=/x/python /x/igorlm/server.py --transport http ; }}")
elif len(args) == 3 and args[:2] == ["--user", "is-enabled"] and args[2] in UNITS:
    print("enabled")
elif args[:3] == ["--user", "--no-block", "stop"] and args[3:] and set(args[3:]) <= set(UNITS):
    if staged("fail-stop"):
        print("Failed to stop units: Access denied", file=sys.stderr)
        sys.exit(1)
else:
    print("fake systemctl: not a staged call", file=sys.stderr)
    sys.exit(64)
'''

# TM-7's fake lms. It replays the recorded `ps --json` rows, records every argv, and never runs
# the real lms.
FAKE_LMS_SOURCE = r'''#!{python}
import json, os, sys, time
D = os.environ["FAKE_DIR"]
args = sys.argv[1:]
with open(os.path.join(D, "lms.log"), "a") as f:
    f.write(json.dumps({{"t": time.time(), "argv": args}}) + "\n")
if args == ["ps", "--json"]:
    with open(os.environ["FAKE_PS"]) as f:
        print(json.dumps(json.load(f)["rows"]))
elif len(args) == 2 and args[0] == "unload":
    if os.path.exists(os.path.join(D, "unload-fails-" + args[1])):
        print("Error: could not unload " + args[1], file=sys.stderr)
        sys.exit(1)
    print("Model unloaded.")
elif args == ["daemon", "down"]:
    print("llmster stopped.")
else:
    print("fake lms: not a staged call", file=sys.stderr)
    sys.exit(64)
'''


def install_fakes():
    os.makedirs(FAKE_BIN, exist_ok=True)
    for path, source in ((FAKE_SYSTEMCTL, FAKE_SYSTEMCTL_SOURCE), (FAKE_LMS, FAKE_LMS_SOURCE)):
        with open(path, "w") as f:
            f.write(source.format(python=sys.executable))
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
    assert shutil.which("systemctl") == FAKE_SYSTEMCTL, shutil.which("systemctl")


def stage_standins():
    """TM-8: copies of `sleep` at the staged app, lookalike and llmster paths, and the app's
    install-location file (LM Studio's own format) naming the staged app."""
    sleep = os.path.realpath(shutil.which("sleep"))
    for path in (APP, LOOKALIKE, LLMSTER, ENGINE):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.copy(sleep, path)
        os.chmod(path, 0o755)
    os.makedirs(INTERNAL, exist_ok=True)
    write_location("app-install-location.json", APP)


def write_location(name, path):
    with open(os.path.join(INTERNAL, name), "w") as f:
        json.dump({"path": path, "argv": [path], "cwd": os.path.dirname(path)}, f)


install_fakes()                   # before the daemon app exists: nothing can reach the real ones
stage_standins()

from igorlm import balancer as bal  # noqa: E402
from igorlm import dashboard_api  # noqa: E402
from igorlm import lmstudio_power as lp  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import settings_client as sclient  # noqa: E402
from igorlm import settings_page as sp  # noqa: E402
import settings_daemon as sd  # noqa: E402

BAL_SRV, BAL_BASE = st.serve(bal.Handler)
os.environ["IGORLM_BALANCER"] = BAL_BASE + "/v1"
server.BALANCER = BAL_BASE + "/v1"
DAEMON = sd.Daemon(server.server)
HOST = DAEMON.host
STOP, UNLOAD, QUIT, STOP_ALL = ("/settings/api/stop", "/settings/api/lmstudio/unload",
                                "/settings/api/lmstudio/quit", "/settings/api/stop-all")
NEW_ROUTES = (STOP, UNLOAD, QUIT, STOP_ALL)
STOP_ARGVS = [["--user", "--no-block", "stop", BALANCER_UNIT],      # the balancer first,
              ["--user", "--no-block", "stop", DAEMON_UNIT]]        # the daemon's own unit last
LOCAL_IDS = ["qwen3.6-35b-a3b", "qwen3-vl-4b-instruct@q4_k_m"]
PEER_ID = "remote-qwen3.6-35b-a3b"
QUIT_LMS = [["ps", "--json"]] + [["unload", i] for i in LOCAL_IDS]   # FR-34: Quit unloads first
_children = []
_engines = []                     # stand-in engines the stand-in app started (not Popen children)


# ---- the fakes' and stand-ins' staged state ------------------------------------------------------
def stage(*, mainpid=None, fail_stop=False):
    """The fakes' world: the daemon unit's MainPID (default: this process, which runs the daemon
    app), whether `stop` fails; both argv logs are cleared and no unload fails."""
    with open(os.path.join(FAKE_DIR, "mainpid"), "w") as f:
        f.write(str(os.getpid() if mainpid is None else mainpid))
    fail = os.path.join(FAKE_DIR, "fail-stop")
    if fail_stop:
        with open(fail, "w") as f:
            f.write("1")
    elif os.path.exists(fail):
        os.remove(fail)
    for name in os.listdir(FAKE_DIR):
        if name.startswith("unload-fails-"):
            os.remove(os.path.join(FAKE_DIR, name))
    for log in (SYSTEMCTL_LOG, LMS_LOG):
        with open(log, "w"):
            pass


def logged(path):
    try:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return []


def stops():
    return [c for c in logged(SYSTEMCTL_LOG) if "stop" in c["argv"]]


def lms_calls():
    return [c["argv"] for c in logged(LMS_LOG)]


def start(path, ignore_term=False):
    """A stand-in from `path` (TM-8), running once /proc says its exe is `path`."""
    if ignore_term:     # SIG_IGN survives exec: the staged binary itself ignores SIGTERM
        argv = ["/bin/sh", "-c", "trap '' TERM; exec \"$0\" 600", path]
    else:
        argv = [path, "600"]
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    _children.append(p)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            if os.readlink(f"/proc/{p.pid}/exe") == os.path.realpath(path):
                return p
        except OSError:
            pass
        time.sleep(0.02)
    raise AssertionError(f"the stand-in {path} did not start")


def runs(pid, path):
    """`pid` is alive and its /proc exe is the staged `path` (a zombie's exe is unreadable)."""
    try:
        return os.readlink(f"/proc/{pid}/exe") == os.path.realpath(path)
    except OSError:
        return False


def _child_of(ppid, path):
    """The pid of `ppid`'s child whose exe is the staged `path`, or None (read only)."""
    want = os.path.realpath(path)
    return next((p.pid for p in lp.read_procs() if p.ppid == ppid and p.exe == want), None)


def start_with_engine(ignore_term=False):
    """TM-8 (FR-34): the stand-in app with a stand-in engine as its own child, from the staged
    backends/ path: (the app's Popen, the engine's pid). The shell backgrounds the engine, then
    execs the app in its own place, so the engine's parent is the app's pid."""
    trap = "trap '' TERM; " if ignore_term else ""
    p = subprocess.Popen(["/bin/sh", "-c", trap + '"$1" 600 & exec "$0" 600', APP, ENGINE],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    _children.append(p)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        engine = _child_of(p.pid, ENGINE) if runs(p.pid, APP) else None
        if engine:
            _engines.append(engine)
            return p, engine
        time.sleep(0.02)
    raise AssertionError("the stand-in app and its engine did not start")


def ended(p, timeout=5.0):
    """The stand-in's exit code once it has ended (reaped), else None."""
    try:
        return p.wait(timeout)
    except subprocess.TimeoutExpired:
        return None


def end_children():
    """Only ever the processes this test started: its Popen children, and the stand-in
    engines its stand-in apps started, while their exe is still the staged engine path."""
    for p in _children:
        if p.poll() is None:
            p.kill()
            p.wait(5)
    for pid in _engines:
        if runs(pid, ENGINE):
            os.kill(pid, signal.SIGKILL)


# ---- requests -----------------------------------------------------------------------------------
def request(method, path, host=HOST, **kw):
    return sd.request(DAEMON.port, method, path, host, **kw)


def token():
    status, _h, body = request("GET", "/settings")
    assert status == 200, status
    m = re.search(rb'name="igorlm-token" content="([^"]+)"', body)
    assert m, "the page embeds the token"
    return m.group(1).decode()


def post(path, tok=None, host=HOST, origin=None, ctype="application/json", headers=None,
         raw=b"{}"):
    return request("POST", path, host=host, origin=origin or f"http://{host}", ctype=ctype,
                   token=token() if tok is None else tok, body=raw, headers=headers,
                   timeout=60)


def answer(path):
    """(status, JSON body) of a well-formed POST; no answer here says "token"."""
    status, _h, body = post(path)
    assert b"token" not in body.lower(), (path, body[:300])
    return status, json.loads(body)


def home():
    status, _h, body = request("GET", "/settings/api/home")
    assert status == 200, (status, body[:300])
    return json.loads(body)


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


# ---- the tests ----------------------------------------------------------------------------------
def tm6_tm7_the_fakes_are_the_systemctl_and_the_lms_the_daemon_runs():
    assert shutil.which("systemctl") == FAKE_SYSTEMCTL, shutil.which("systemctl")
    assert server.LMS_BIN == FAKE_LMS, server.LMS_BIN
    assert lp.GATE_RC == server.LMS_GATE_RC


def t70_the_routes_are_guarded_posts_in_routes_and_in_the_client():
    for path in NEW_ROUTES:
        assert sp.ROUTES.get(path) == "POST", (path, sp.ROUTES.get(path))
        assert path in sclient.API_ROUTES, path


def t79_the_guard_refuses_each_new_route_and_nothing_runs():
    stage()
    app = start(APP)
    tok = token()
    for path in NEW_ROUTES:
        cases = {
            "foreign Host": post(path, tok=tok, host="evil.example:1236"),
            "foreign Origin": post(path, tok=tok, origin="http://evil.example"),
            "X-Forwarded-For": post(path, tok=tok, headers={"X-Forwarded-For": "127.0.0.1"}),
            "cross-site": post(path, tok=tok, headers={"Sec-Fetch-Site": "cross-site"}),
            "no token": post(path, tok=""),
            "wrong token": post(path, tok="x" + tok),
            "not JSON": post(path, tok=tok, ctype="text/plain"),
        }
        for label, (status, h, resp) in cases.items():
            assert status in (403, 415), (path, label, status, resp[:300])
            assert h.get("x-frame-options") == "DENY", (path, label, h)
            says_token = "token" in json.loads(resp)["error"].lower()
            assert says_token == (label in ("no token", "wrong token")), (path, label, resp)
    time.sleep(lp_delay() + 0.3)
    assert stops() == [] and lms_calls() == [], (stops(), lms_calls())
    assert app.poll() is None, "a refused request signalled nothing"
    app.kill()
    app.wait(5)


def lp_delay():
    return dashboard_api.RESTART_DELAY_S


def home_shows_the_power_block_with_its_reasons():
    stage(mainpid=os.getpid() + 100000)
    power = home()["power"]
    assert set(power) == {"stop", "lmstudio"}, power
    assert power["stop"]["available"] is False and "not started by" in power["stop"]["reason"]
    assert power["lmstudio"] == {"available": False, "reason": lp.NOT_RUNNING,
                                 "kind": "desktop-app", "running": False}, power
    stage()
    app = start(APP)
    power = home()["power"]
    assert power["stop"]["available"] is True and power["stop"]["reason"] is None, power
    assert power["lmstudio"] == {"available": True, "reason": None, "kind": "desktop-app",
                                 "running": True}, power
    app.kill()
    app.wait(5)
    assert lms_calls() == [], "Home never runs lms (NFR-2)"


def t70_an_unmanaged_daemon_refuses_stop_and_stop_all_and_signals_nothing():
    stage(mainpid=os.getpid() + 100000)
    app = start(APP)
    for path in (STOP, STOP_ALL):
        status, doc = answer(path)
        assert status == 409, (path, status, doc)
        assert f"pid {os.getpid()}" in doc["error"] and DAEMON_UNIT in doc["error"], doc
    time.sleep(lp_delay() + 0.3)
    assert stops() == [], stops()
    assert app.poll() is None, "Stop everything quit nothing when it could not stop IgorLM"
    app.kill()
    app.wait(5)


def t74_unload_unloads_each_local_row_and_never_the_peer():
    stage()
    app = start(APP)                       # LM Studio is running: the wake gate lets lms run
    status, doc = answer(UNLOAD)
    assert status == 200, (status, doc)
    assert doc["unloaded"] == LOCAL_IDS and doc["failed"] == [], doc
    assert doc["skipped_remote"] == 1, doc
    assert lms_calls() == [["ps", "--json"]] + [["unload", i] for i in LOCAL_IDS], lms_calls()
    assert not any(PEER_ID in argv for argv in lms_calls()), lms_calls()
    assert "qwen3.6-35b-a3b" in doc["text"] and "generating" in doc["text"], doc   # EC-40
    assert "LM Link" in doc["text"], doc
    assert app.poll() is None, "Unload signals nothing"

    stage()
    with open(os.path.join(FAKE_DIR, "unload-fails-" + LOCAL_IDS[1]), "w"):
        pass
    status, doc = answer(UNLOAD)
    assert status == 200, (status, doc)
    assert doc["unloaded"] == LOCAL_IDS[:1], doc
    assert doc["failed"] == [f"{LOCAL_IDS[1]} (rc=1)"], doc
    assert f"{LOCAL_IDS[1]} (rc=1)" in doc["text"], doc
    app.kill()
    app.wait(5)


def t74_unload_with_lmstudio_down_runs_no_lms_and_with_lms_missing_is_503():
    stage()
    status, doc = answer(UNLOAD)           # nothing alive, the API closed: the gate shuts lms out
    assert status == 200, (status, doc)
    assert doc["unloaded"] == [] and doc["failed"] == [] and doc["skipped_remote"] == 0, doc
    assert lp.NOT_RUNNING in doc["text"], doc
    assert lms_calls() == [], lms_calls()

    stage()
    app = start(APP)
    os.rename(FAKE_LMS, FAKE_LMS + ".away")
    try:
        status, doc = answer(UNLOAD)
    finally:
        os.rename(FAKE_LMS + ".away", FAKE_LMS)
    assert status == 503, (status, doc)
    assert "lms" in doc["error"], doc
    app.kill()
    app.wait(5)


def t76_quit_sigterms_the_app_and_the_lookalike_survives():
    stage()
    app, other = start(APP), start(LOOKALIKE)
    status, doc = answer(QUIT)
    assert status == 200, (status, doc)
    assert doc["state"] == "quit", doc
    assert ended(app) == -signal.SIGTERM, "the app got SIGTERM, not SIGKILL"
    assert str(app.pid) in doc["text"] and "SIGTERM" in doc["text"], doc
    assert other.poll() is None, "the lookalike from another path is never signalled"
    assert lms_calls() == QUIT_LMS, lms_calls()
    other.kill()
    other.wait(5)


def ec41_quit_with_nothing_running_signals_nothing():
    stage()
    other = start(LOOKALIKE)
    status, doc = answer(QUIT)
    assert status == 200, (status, doc)
    assert doc == {"state": "not-running", "text": lp.NOT_RUNNING}, doc
    assert other.poll() is None
    assert lms_calls() == [], lms_calls()
    other.kill()
    other.wait(5)


def ec42_an_app_that_ignores_sigterm_is_killed_and_the_answer_says_so():
    stage()
    stubborn, other = start(APP, ignore_term=True), start(LOOKALIKE)
    power = lp.Power(server._power_ports(), quit_wait_s=1.0)   # the real ports, a short wait
    began = time.monotonic()
    status, doc = power.quit()
    assert status == 200, (status, doc)
    assert doc["state"] == "killed", doc
    assert ended(stubborn) == -signal.SIGKILL, "SIGKILL after the wait"
    assert time.monotonic() - began >= 1.0, "it waited before the SIGKILL"
    assert "SIGKILL" in doc["text"] and "1 s" in doc["text"], doc
    assert "LM Studio closed: force-quit" in doc["text"] and "left" not in doc, doc
    assert other.poll() is None
    other.kill()
    other.wait(5)


def a_second_lmstudio_action_while_one_runs_is_503_busy():
    stage()
    stubborn = start(APP, ignore_term=True)
    power = lp.Power(server._power_ports(), quit_wait_s=1.5)   # the real ports, a short wait
    first = {}
    worker = threading.Thread(target=lambda: first.update(answer=power.quit()))
    worker.start()
    assert wait_for(lambda: power._lock.locked(), 2.0), "the quit is running"
    assert power.unload() == (503, {"error": lp.BUSY})
    assert power.quit() == (503, {"error": lp.BUSY})
    worker.join(10)
    assert first["answer"][1]["state"] == "killed", first
    assert ended(stubborn) == -signal.SIGKILL
    assert lms_calls() == QUIT_LMS, "only the quit's own unload ran lms"


def t111_quit_unloads_before_the_sigterm_and_the_engine_that_outlived_the_app_is_gone():
    stage()
    app, engine = start_with_engine()
    own = start(ENGINE)                 # IgorLM's own engine: same binary, not the app's child
    exit_at = {}

    def watch():
        app.wait(30)
        exit_at["t"] = time.time()
    waiter = threading.Thread(target=watch)
    waiter.start()
    power = lp.Power(server._power_ports(), quit_wait_s=1.0)   # the real ports, a short wait
    status, doc = power.quit()
    waiter.join(10)
    assert status == 200, (status, doc)
    calls = logged(LMS_LOG)
    assert [c["argv"] for c in calls] == QUIT_LMS, calls
    assert app.returncode == -signal.SIGTERM, "the app itself got SIGTERM, not SIGKILL"
    assert all(c["t"] < exit_at["t"] for c in calls), ("every unload ran before the SIGTERM",
                                                      calls, exit_at)
    assert wait_for(lambda: not runs(engine, ENGINE)), "the engine that outlived the app is gone"
    assert doc["state"] == "quit", doc
    assert f"SIGKILL to pid {engine}" in doc["text"], doc
    assert doc["unloaded"] == LOCAL_IDS and "qwen3.6-35b-a3b" in doc["text"], doc
    assert "GPU memory" not in doc["text"] and "vram_mib" not in doc, doc   # no nvidia-smi here
    assert own.poll() is None, "IgorLM's own engine is never signalled"
    own.kill()
    own.wait(5)


def t111_an_app_that_ignores_sigterm_is_killed_with_its_engine():
    stage()
    app, engine = start_with_engine(ignore_term=True)
    own = start(ENGINE)
    power = lp.Power(server._power_ports(), quit_wait_s=1.0)
    status, doc = power.quit()
    assert status == 200, (status, doc)
    assert lms_calls() == QUIT_LMS, lms_calls()
    assert doc["state"] == "killed", doc
    assert ended(app) == -signal.SIGKILL, "SIGKILL after the wait"
    assert wait_for(lambda: not runs(engine, ENGINE)), "the engine child is gone"
    assert str(app.pid) in doc["text"] and str(engine) in doc["text"], doc
    assert own.poll() is None, "IgorLM's own engine is never signalled"
    own.kill()
    own.wait(5)


def t111_an_engine_is_ours_only_with_its_own_start_time_and_backends_dir():
    """FR-34's pid-reuse guard on a real TM-8 stand-in engine: Power signals nothing."""
    engine = start(ENGINE)
    backends = lp.backends_dir(LMS_HOME)
    started = lp._started(engine.pid)
    assert started is not None
    assert lp._still_engine(engine.pid, started, backends, os.getuid())
    assert not lp._still_engine(engine.pid, started + 1, backends, os.getuid()), "another start"
    assert not lp._still_engine(engine.pid, None, backends, os.getuid()), "start time unknown"
    assert not lp._still_engine(engine.pid, started, backends + "-old", os.getuid())
    assert not lp._still_engine(engine.pid, started, backends, os.getuid() + 1), "another uid"
    engine.kill()
    engine.wait(5)
    assert not lp._still_engine(engine.pid, started, backends, os.getuid()), "it is gone"


# ---- bug_stop_everything_relaunch_race Phase E: unload, then force-quit after ~3 s (Q-5) --------
# The laptop spike (2026-11-24) found that no polite quit ends LM Studio 0.4.x's desktop app
# (SIGTERM 15 s and 60 s, SIGINT, `lms daemon down`, `lms server stop` + SIGTERM), while its
# engines were gone within 0.9 s of the signal. Every second of the wait after that is wasted.
QUIT_WAIT_DECIDED_S = 3.0          # Q-5 (2026-11-24): "Unload, then force-quit after ~3 s"
QUIT_SLACK_S = 2.0                 # the unload through the fake lms, the HTTP round trip


def rte1_the_quit_waits_the_decided_3_s_before_the_sigkill():
    """RT-E1 (pure): one constant, QUIT_WAIT_S, is the decided 3 s, and the daemon's own Power
    (the one the Quit and Stop everything routes use) waits exactly that long."""
    assert lp.QUIT_WAIT_S == QUIT_WAIT_DECIDED_S, lp.QUIT_WAIT_S
    assert server._POWER.quit_wait_s == lp.QUIT_WAIT_S, server._POWER.quit_wait_s
    assert lp.Power(server._power_ports()).quit_wait_s == lp.QUIT_WAIT_S


def rte2_quit_lmstudio_unloads_then_force_quits_an_app_that_ignores_sigterm_in_about_3_s():
    """RT-E2 (TM-8: the stand-in that ignores SIGTERM, EC-42's and RTM-02's kind): the REAL
    Quit route, with the daemon's own Power and its default wait, against an app that ignores
    SIGTERM as LM Studio 0.4.x does. FR-34's unload still runs first, the app is SIGKILLed
    after QUIT_WAIT_S, not 15 s, and the answer names the wait as the normal close it now is
    (follow-up M2: "LM Studio closed: force-quit 3 s after SIGTERM ...")."""
    stage()
    stubborn = start(APP, ignore_term=True)
    began = time.monotonic()
    status, doc = answer(QUIT)
    took = time.monotonic() - began
    assert status == 200, (status, doc)
    assert lms_calls() == QUIT_LMS, lms_calls()          # FR-34: the unload is kept, first
    assert doc["state"] == "killed", doc
    assert ended(stubborn) == -signal.SIGKILL, "force-quit after the wait"
    assert took >= lp.QUIT_WAIT_S, f"it waited {took:.1f} s before the SIGKILL"
    assert took < QUIT_WAIT_DECIDED_S + lp.KILL_SETTLE_S + QUIT_SLACK_S, \
        f"Quit LM Studio took {took:.1f} s"
    assert f"closed: force-quit {QUIT_WAIT_DECIDED_S:g} s after SIGTERM" in doc["text"], doc
    assert "left" not in doc, "nothing of the app survived the SIGKILL (follow-up M2)"


UNLOAD_ONE_S = 1.0                 # FR-34's unload of one model (the laptop runs)
UNITS_STOP_S = 2.2                 # both units' stop, measured (bug_daemon_slow_stop)
STATED_OVER_S = 3.0                # the page rounds up, but by no more than this


def rte3_stop_everything_says_how_long_it_takes_from_the_quit_wait():
    """RT-E3 (pure): Home's Stop everything dialog states a duration that covers the estimate
    from the constants (one model's unload, QUIT_WAIT_S, KILL_SETTLE_S, the stop's
    RESTART_DELAY_S and the units' stop) and does not overstate it, so the text follows
    QUIT_WAIT_S instead of the 15 s wait it was written for."""
    estimate = (UNLOAD_ONE_S + lp.QUIT_WAIT_S + lp.KILL_SETTLE_S
                + dashboard_api.RESTART_DELAY_S + UNITS_STOP_S)
    with open(os.path.join(ROOT, "igorlm", "settings_panels", "home.html")) as f:
        said = re.search(r"This takes about (\d+) s\.", f.read())
    assert said, "the Stop everything dialog says how long it takes"
    stated = float(said.group(1))
    assert estimate <= stated <= estimate + STATED_OVER_S, (stated, estimate)


def t77_quit_on_llmster_runs_lms_daemon_down_and_signals_nothing():
    stage()
    write_location("llmster-install-location.json", LLMSTER)
    daemon = start(LLMSTER)
    try:
        status, doc = answer(QUIT)
        assert status == 200, (status, doc)
        assert doc["state"] == "daemon-down", doc
        assert lms_calls() == [["daemon", "down"]], lms_calls()
        assert "llmster stopped." in doc["text"], doc
        assert daemon.poll() is None, "llmster is stopped by lms, never signalled"
        assert home()["power"]["lmstudio"]["kind"] == "llmster"
    finally:
        os.remove(os.path.join(INTERNAL, "llmster-install-location.json"))
        daemon.kill()
        daemon.wait(5)


def quit_on_a_view_only_host_is_409_and_signals_nothing():
    stage()
    app = start(APP)
    saved = os.environ.pop("IGORLM_LMSTUDIO")
    FILES.write_toml(st.toml_engine("remote", "http://192.0.2.10:1234", "test-remote-model"))
    try:
        status, doc = answer(QUIT)
    finally:
        os.environ["IGORLM_LMSTUDIO"] = saved
        FILES.write_toml(ENGINE_TOML)
    assert status == 409 and doc == {"error": lp.VIEW_ONLY}, (status, doc)
    assert app.poll() is None
    app.kill()
    app.wait(5)


def t71_a_failed_stop_is_shown_and_clears_the_pending_mark():
    stage(fail_stop=True)
    old = home()["boot_id"]
    status, doc = answer(STOP)
    answered = time.time()
    assert status == 202 and doc == {"boot_id": old}, (status, doc)
    assert wait_for(lambda: len(stops()) == 2), "both stops were queued"
    assert [c["argv"] for c in stops()] == STOP_ARGVS, stops()
    # 202 first, the stop about RESTART_DELAY_S later (the restart route's pattern)
    assert stops()[0]["t"] >= answered + lp_delay() - 0.2, (stops()[0]["t"], answered)
    assert wait_for(lambda: home()["power"]["stop"].get("error")), home()["power"]
    stop = home()["power"]["stop"]
    assert stop["available"] is True and "Access denied" in stop["error"], stop
    assert stop["pending"] is False, ("a failed stop is no longer pending", stop)
    assert home()["boot_id"] == old, "the daemon still runs"


def t78_stop_everything_quits_lmstudio_first_then_queues_the_stop():
    stage()
    app = start(APP)
    old = home()["boot_id"]
    status, doc = answer(STOP_ALL)
    answered = time.time()
    assert status == 202, (status, doc)
    assert set(doc) == {"lmstudio", "boot_id", "text"} and doc["boot_id"] == old, doc
    assert doc["lmstudio"]["state"] == "quit", doc
    assert app.poll() == -signal.SIGTERM, "LM Studio ended before the 202"
    assert stops() == [] or stops()[0]["t"] >= answered - 0.05, "the stop comes after"
    assert wait_for(lambda: len(stops()) == 2), "both stops were queued"
    assert [c["argv"] for c in stops()] == STOP_ARGVS, stops()
    assert lms_calls() == QUIT_LMS, lms_calls()          # FR-34: its quit unloads first


def t71_a_pending_stop_refuses_stop_restart_and_stop_everything():
    stage()
    for path in (STOP, "/settings/api/restart", STOP_ALL):
        status, doc = answer(path)
        assert status == 409 and "stopping" in doc["error"], (path, status, doc)
    stop = home()["power"]["stop"]
    assert stop["available"] is False and "stopping" in stop["reason"], stop
    time.sleep(lp_delay() + 0.3)
    assert stops() == [], stops()


TESTS = [tm6_tm7_the_fakes_are_the_systemctl_and_the_lms_the_daemon_runs,
         t70_the_routes_are_guarded_posts_in_routes_and_in_the_client,
         t79_the_guard_refuses_each_new_route_and_nothing_runs,
         home_shows_the_power_block_with_its_reasons,
         t70_an_unmanaged_daemon_refuses_stop_and_stop_all_and_signals_nothing,
         t74_unload_unloads_each_local_row_and_never_the_peer,
         t74_unload_with_lmstudio_down_runs_no_lms_and_with_lms_missing_is_503,
         t76_quit_sigterms_the_app_and_the_lookalike_survives,
         ec41_quit_with_nothing_running_signals_nothing,
         ec42_an_app_that_ignores_sigterm_is_killed_and_the_answer_says_so,
         a_second_lmstudio_action_while_one_runs_is_503_busy,
         t111_quit_unloads_before_the_sigterm_and_the_engine_that_outlived_the_app_is_gone,
         t111_an_app_that_ignores_sigterm_is_killed_with_its_engine,
         t111_an_engine_is_ours_only_with_its_own_start_time_and_backends_dir,
         rte1_the_quit_waits_the_decided_3_s_before_the_sigkill,
         rte2_quit_lmstudio_unloads_then_force_quits_an_app_that_ignores_sigterm_in_about_3_s,
         rte3_stop_everything_says_how_long_it_takes_from_the_quit_wait,
         t77_quit_on_llmster_runs_lms_daemon_down_and_signals_nothing,
         quit_on_a_view_only_host_is_409_and_signals_nothing,
         t71_a_failed_stop_is_shown_and_clears_the_pending_mark,
         # these two run last: a successful stop stays pending in this process for good
         t78_stop_everything_quits_lmstudio_first_then_queues_the_stop,
         t71_a_pending_stop_refuses_stop_restart_and_stop_everything]

if __name__ == "__main__":
    st.run(TESTS, cleanup=(end_children, DAEMON.stop, BAL_SRV.shutdown))
