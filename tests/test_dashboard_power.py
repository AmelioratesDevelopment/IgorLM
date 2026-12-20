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
  * TM-8: a stand-in LM Studio: a harmless program that only sleeps, at a staged path named
    like the app's executable (and like llmster's), started by this test, which the staged
    install-location files name (tests/exe_standin.py: a copy of this interpreter's program
    file, the same on Linux and on Windows; it was a copy of the `sleep` binary, which Windows
    does not have and which exits at once under another name where `sleep` is a multi-call
    binary). A second copy at another path is the lookalike that must survive. FR-34 adds a
    third copy at the staged LM Studio home's extensions/backends/ path: the stand-in engine,
    which the stand-in app starts as its own child before it says it is ready, and a second
    process of it started directly by this test as IgorLM's own engine, which must survive.
Nothing else is doubled: the daemon is igorlm/server.py's own app, the routes, the guard,
service_control, lmstudio_power, server's gated _lms and its ports are the real code. The test
checks that PATH resolves `systemctl` to the fake and that the daemon's lms is the fake before
anything runs.

The two systems. Everything about LM Studio (Unload, Quit, the stand-ins, the fake lms) runs
the same on both. Two things differ, and each says so where it is skipped:

  * The service manager. On Windows nothing stands in for it (tests/unit_fixture.py): the
    daemon app this process runs was started by no unit, which is what the "not unit-managed"
    cases need, and the cases that need a unit-managed daemon have a twin (`...w`) that runs
    the real igorlm/server.py under a real supervisor, beside a balancer unit that only
    sleeps, and reads what the supervisors were asked. "A stop that fails" has no twin: a
    request to a supervisor has no failure a test can stage, and the mark it clears is
    Dashboard._run_queued's, one piece of code for both.
  * The request to stop. Linux asks (SIGTERM) and then forces (SIGKILL), and a program may
    ignore the first. Windows has one way to stop a process, which no program can ignore
    (igorlm.hostos.procs: terminate() and kill() are the same call there), so "an app that
    ignores the request" does not exist: those cases run on Linux only. The path Windows does
    take is the other one, which runs on both: the app ends at once and its engine outlives
    it until the wait is over (T-111).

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
import bench_fixture as fx  # noqa: E402
import exe_standin  # noqa: E402
import standin  # noqa: E402

FILES = st.stage("igorlm-dash-power-")
ENGINE_TOML = st.toml_engine("local", st.closed_url(), "test-local-model")
FILES.write_toml(ENGINE_TOML)
import unit_fixture as uf  # noqa: E402  (after stage(): the units are made in the staged home)
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402

UNITS_W = uf.Units("tm6") if uf.TASKS else None    # Windows: real units of this suite's own
DAEMON_UNIT = UNITS_W.daemon_unit if UNITS_W else "igorlm-test-tm6.service"
BALANCER_UNIT = UNITS_W.balancer_unit if UNITS_W else "igorlm-test-tm6-balancer.service"
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-dash-power")
FAKE_DIR = tempfile.mkdtemp(prefix="igorlm-dash-power-fake-")
FAKE_BIN = os.path.join(FAKE_DIR, "bin")
FAKE_SYSTEMCTL = os.path.join(FAKE_BIN, "systemctl")
os.makedirs(FAKE_BIN)
SYSTEMCTL_LOG = os.path.join(FAKE_DIR, "systemctl.log")
LMS_LOG = os.path.join(FAKE_DIR, "lms.log")
PS_FIXTURE = os.path.join(ROOT, "tests", "fixtures", "lms_ps_unload_mixed.json")
LMS_HOME = tempfile.mkdtemp(prefix="igorlm-dash-power-lms-home-")
INTERNAL = os.path.join(LMS_HOME, ".internal")
STANDINS = tempfile.mkdtemp(prefix="igorlm-dash-power-standins-")
APP = exe_standin.path(os.path.join(STANDINS, "LM-Studio", "lm-studio"))
LOOKALIKE = exe_standin.path(os.path.join(STANDINS, "Other-LM-Studio", "lm-studio"))
LLMSTER = exe_standin.path(os.path.join(STANDINS, "llmster", "llmster"))
ENGINE = exe_standin.path(os.path.join(LMS_HOME, "extensions", "backends",
                                       "llama.cpp-test-runtime", "llama-server"))
os.environ.update({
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
FAKE_LMS_SOURCE = r'''
import json, os, sys, time
D = os.environ["FAKE_DIR"]
args = sys.argv[1:]
with open(os.path.join(D, "lms.log"), "a") as f:
    f.write(json.dumps({"t": time.time(), "argv": args}) + "\n")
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


# The fake lms is a stand-in program this system starts by its path (tests/standin.py), put in
# place before the daemon's environment names it.
FAKE_LMS = standin.program(FAKE_BIN, "lms", FAKE_LMS_SOURCE)
os.environ["IGORLM_LMS"] = FAKE_LMS


def install_fakes():
    """TM-6's fake systemctl, where the units are systemd's (nothing stands in for the
    service manager on Windows: UNITS_W)."""
    if not uf.SYSTEMD:
        return
    with open(FAKE_SYSTEMCTL, "w") as f:
        f.write(FAKE_SYSTEMCTL_SOURCE.format(python=sys.executable))
    os.chmod(FAKE_SYSTEMCTL, os.stat(FAKE_SYSTEMCTL).st_mode | stat.S_IXUSR)
    assert shutil.which("systemctl") == FAKE_SYSTEMCTL, shutil.which("systemctl")


def stage_standins():
    """TM-8: a stand-in program at the staged app, lookalike, llmster and engine paths
    (tests/exe_standin.py), and the app's install-location file (LM Studio's own format)
    naming the staged app."""
    for path in (APP, LOOKALIKE, LLMSTER, ENGINE):
        assert exe_standin.install(path) == path, path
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
    TARGET.update(port=DAEMON.port, host=HOST)     # the daemon app this process runs


# ---- a unit-managed daemon, and one no unit started -----------------------------------------------
W_PORT = int(st.closed_url().rsplit(":", 1)[1])
_W = {}


def managed(**staged):
    """The requests that follow go to a daemon its unit started. Linux: the app this process
    runs, which TM-6's fake names as the daemon unit's MainPID. Windows: the real
    igorlm/server.py as the main process of the daemon unit's real supervisor, beside the
    balancer's unit running a stand-in that only sleeps (started when they are down)."""
    stage(**staged)
    if not UNITS_W:
        return
    if not (UNITS_W.active(DAEMON_UNIT) and UNITS_W.active(BALANCER_UNIT)):
        UNITS_W.stop()
        _W["balancer"] = UNITS_W.sleeper(BALANCER_UNIT)
        _W["daemon"] = UNITS_W.daemon(W_PORT)
    TARGET.update(port=W_PORT, host=f"127.0.0.1:{W_PORT}")
    deadline = time.monotonic() + 60
    while True:
        try:
            if request("GET", "/settings/api/home")[0] == 200:
                return
        except OSError:
            pass
        assert time.monotonic() < deadline and UNITS_W.active(DAEMON_UNIT), \
            f"the unit's daemon does not answer:\n{UNITS_W.log(DAEMON_UNIT)}"
        time.sleep(0.2)


def unmanaged():
    """The requests that follow go to a daemon no unit started: the app this process runs.
    Linux: the fake names another MainPID for the daemon unit. Windows: nothing to stage."""
    stage(mainpid=os.getpid() + 100000)


def no_stop_was_asked():
    """No unit was asked to stop. Linux: the fake recorded no `stop`. Windows: neither real
    supervisor was asked anything, and each still runs the process it ran."""
    if not UNITS_W:
        assert stops() == [], stops()
        return
    for unit, pid in ((BALANCER_UNIT, _W.get("balancer")), (DAEMON_UNIT, _W.get("daemon"))):
        assert UNITS_W.asked(unit) == [], UNITS_W.notes(unit)
        if UNITS_W.active(unit):
            assert UNITS_W.main_pid(unit) == pid, UNITS_W.notes(unit)


def needs_systemd():
    if not uf.SYSTEMD:
        raise fx.Skip(uf.NOT_SYSTEMD)


def needs_tasks():
    if not uf.TASKS:
        raise fx.Skip(uf.NOT_HERE)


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


# The stand-in app that starts a stand-in engine as its own child before it says it is ready
# (sys.argv[1]: the engine's program; sys.argv[2]: "ignore" to ignore SIGTERM first, which
# the engine then inherits, as a child of a shell with `trap '' TERM` did).
APP_WITH_ENGINE = (
    "import signal, subprocess, sys, time\n"
    "if sys.argv[2] == 'ignore':\n"
    "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "subprocess.Popen([sys.argv[1], '-c', 'import time; time.sleep(600)'],\n"
    "                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,\n"
    "                 stderr=subprocess.DEVNULL)\n"
    f"print({exe_standin.READY!r}, flush=True)\n"
    "time.sleep(600)\n")
NO_REQUEST_TO_IGNORE = (
    "this case needs a program that ignores the request to stop (SIGTERM) and is then "
    "forced; Windows has one way to stop a process, which no program can ignore "
    "(igorlm.hostos.procs: terminate() is kill() there), so that path does not exist. The "
    "path Windows takes, the app gone at once and its engine ended after the wait, is "
    "t111_quit_unloads_before_the_sigterm_and_the_engine_that_outlived_the_app_is_gone")


def needs_a_request_a_program_can_ignore():
    if WINDOWS:
        raise fx.Skip(NO_REQUEST_TO_IGNORE)


def asked_to_stop(returncode):
    """Whether a stand-in ended by the request to stop and not by force: SIGTERM, not
    SIGKILL. Where the system has one way to stop a process, that one."""
    return hostprocs.killed(returncode) if WINDOWS else returncode == -signal.SIGTERM


def start(path, ignore_term=False):
    """A stand-in from `path` (TM-8), running once the system says its program is `path` and
    (with `ignore_term`) it ignores SIGTERM."""
    p = exe_standin.start(path, exe_standin.IGNORES_TERM if ignore_term else exe_standin.SLEEP)
    _children.append(p)
    return p


def runs(pid, path):
    """`pid` is alive and the program the system says it runs is the staged `path` (a
    zombie's is unreadable)."""
    return exe_standin.runs(pid, path)


def _child_of(ppid, path):
    """The pid of `ppid`'s child whose exe is the staged `path`, or None (read only)."""
    return next((p.pid for p in lp.read_procs()
                 if p.ppid == ppid and hostprocs.same_exe(p.exe, path)), None)


def start_with_engine(ignore_term=False):
    """TM-8 (FR-34): the stand-in app with a stand-in engine as its own child, from the staged
    backends/ path: (the app's Popen, the engine's pid). The app starts the engine itself,
    so the engine's parent is the app's pid."""
    p = exe_standin.start(APP, APP_WITH_ENGINE, ENGINE, "ignore" if ignore_term else "ask")
    _children.append(p)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        engine = _child_of(p.pid, ENGINE)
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
            hostprocs.kill(pid)


# ---- requests -----------------------------------------------------------------------------------
TARGET = {"port": DAEMON.port, "host": HOST}       # the daemon the requests below go to


def request(method, path, host=None, **kw):
    return sd.request(TARGET["port"], method, path, host or TARGET["host"], **kw)


def token():
    status, _h, body = request("GET", "/settings")
    assert status == 200, status
    m = re.search(rb'name="igorlm-token" content="([^"]+)"', body)
    assert m, "the page embeds the token"
    return m.group(1).decode()


def post(path, tok=None, host=None, origin=None, ctype="application/json", headers=None,
         raw=b"{}"):
    host = host or TARGET["host"]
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
    if uf.SYSTEMD:                    # elsewhere nothing stands in for the service manager
        assert shutil.which("systemctl") == FAKE_SYSTEMCTL, shutil.which("systemctl")
    assert server.LMS_BIN == FAKE_LMS, server.LMS_BIN
    assert lp.GATE_RC == server.LMS_GATE_RC


def t70_the_routes_are_guarded_posts_in_routes_and_in_the_client():
    for path in NEW_ROUTES:
        assert sp.ROUTES.get(path) == "POST", (path, sp.ROUTES.get(path))
        assert path in sclient.API_ROUTES, path


def t79_the_guard_refuses_each_new_route_and_nothing_runs():
    managed()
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
    no_stop_was_asked()
    assert lms_calls() == [], lms_calls()
    assert app.poll() is None, "a refused request signalled nothing"
    app.kill()
    app.wait(5)


def lp_delay():
    return dashboard_api.RESTART_DELAY_S


def home_shows_the_power_block_with_its_reasons():
    unmanaged()
    power = home()["power"]
    assert set(power) == {"stop", "lmstudio"}, power
    assert power["stop"]["available"] is False and "not started by" in power["stop"]["reason"]
    assert power["lmstudio"] == {"available": False, "reason": lp.NOT_RUNNING,
                                 "kind": "desktop-app", "running": False}, power
    managed()
    app = start(APP)
    power = home()["power"]
    assert power["stop"]["available"] is True and power["stop"]["reason"] is None, power
    assert power["lmstudio"] == {"available": True, "reason": None, "kind": "desktop-app",
                                 "running": True}, power
    app.kill()
    app.wait(5)
    assert lms_calls() == [], "Home never runs lms (NFR-2)"


def t70_an_unmanaged_daemon_refuses_stop_and_stop_all_and_signals_nothing():
    unmanaged()
    app = start(APP)
    for path in (STOP, STOP_ALL):
        status, doc = answer(path)
        assert status == 409, (path, status, doc)
        assert f"pid {os.getpid()}" in doc["error"] and DAEMON_UNIT in doc["error"], doc
    time.sleep(lp_delay() + 0.3)
    no_stop_was_asked()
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
    assert asked_to_stop(ended(app)), "the app got SIGTERM, not SIGKILL"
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
    needs_a_request_a_program_can_ignore()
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
    """The quit that holds the lock for its whole wait: an app that ignores SIGTERM where a
    program can; where none can (Windows), an app whose engine outlives it."""
    stage()
    if WINDOWS:
        return _busy_while_an_engine_outlives_the_app()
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


def _busy_while_an_engine_outlives_the_app():
    app, engine = start_with_engine()
    power = lp.Power(server._power_ports(), quit_wait_s=1.5)   # the real ports, a short wait
    first = {}
    worker = threading.Thread(target=lambda: first.update(answer=power.quit()))
    worker.start()
    assert wait_for(lambda: power._lock.locked(), 2.0), "the quit is running"
    assert power.unload() == (503, {"error": lp.BUSY})
    assert power.quit() == (503, {"error": lp.BUSY})
    worker.join(10)
    assert first["answer"][1]["state"] == "quit", first
    assert asked_to_stop(ended(app)) and wait_for(lambda: not runs(engine, ENGINE)), first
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
    assert asked_to_stop(app.returncode), "the app itself got SIGTERM, not SIGKILL"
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
    needs_a_request_a_program_can_ignore()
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
    me = hostprocs.me()               # a number on Linux, an account's identifier on Windows
    someone_else = me + 1 if isinstance(me, int) else f"{me}-not-me"
    assert started is not None
    assert lp._still_engine(engine.pid, started, backends, me)
    assert not lp._still_engine(engine.pid, started + 1, backends, me), "another start"
    assert not lp._still_engine(engine.pid, None, backends, me), "start time unknown"
    assert not lp._still_engine(engine.pid, started, backends + "-old", me)
    assert not lp._still_engine(engine.pid, started, backends, someone_else), "another uid"
    engine.kill()
    engine.wait(5)
    assert not lp._still_engine(engine.pid, started, backends, me), "it is gone"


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
    needs_a_request_a_program_can_ignore()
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
    if not uf.SYSTEMD:
        raise fx.Skip("a stop that fails needs the stand-in for systemctl to refuse it; a "
                      "request to a real supervisor has no failure a test can stage. What "
                      "the failure does (the pending mark cleared, the error on Home) is "
                      "Dashboard._run_queued's, one piece of code for both managers, which "
                      "this case pins where the manager is the stand-in; the 202 before "
                      "the stop is t71w's here")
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
    needs_systemd()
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
    needs_systemd()
    stage()
    for path in (STOP, "/settings/api/restart", STOP_ALL):
        status, doc = answer(path)
        assert status == 409 and "stopping" in doc["error"], (path, status, doc)
    stop = home()["power"]["stop"]
    assert stop["available"] is False and "stopping" in stop["reason"], stop
    time.sleep(lp_delay() + 0.3)
    assert stops() == [], stops()


# ---- the same rules on real units (Windows) ----------------------------------------------------
def t78w_stop_everything_quits_lmstudio_first_then_stops_both_units():
    needs_tasks()
    managed()
    app = start(APP)
    old = home()["boot_id"]
    status, doc = answer(STOP_ALL)
    asked_at_the_202 = [UNITS_W.asked(u) for u in (BALANCER_UNIT, DAEMON_UNIT)]
    assert status == 202, (status, doc)
    assert set(doc) == {"lmstudio", "boot_id", "text"} and doc["boot_id"] == old, doc
    assert doc["lmstudio"]["state"] == "quit", doc
    assert asked_to_stop(app.poll()), "LM Studio ended before the 202"
    assert asked_at_the_202 == [[], []], "the stop comes after"
    assert UNITS_W.down(BALANCER_UNIT, DAEMON_UNIT), \
        (UNITS_W.notes(BALANCER_UNIT), UNITS_W.notes(DAEMON_UNIT))
    assert UNITS_W.asked(BALANCER_UNIT) == ["stop"] == UNITS_W.asked(DAEMON_UNIT), \
        (UNITS_W.notes(BALANCER_UNIT), UNITS_W.notes(DAEMON_UNIT))
    assert UNITS_W.gone(_W["balancer"], _W["daemon"]), "every process of both units ended"
    assert lms_calls() == QUIT_LMS, lms_calls()          # FR-34: its quit unloads first


def t71w_stop_answers_first_and_a_pending_stop_refuses_stop_restart_and_stop_everything():
    """T-71 on real units: 202 {"boot_id"} before anything is asked of a unit; while that
    stop is pending Stop, Restart and Stop everything are 409; then each unit's supervisor
    was asked for its one stop and for nothing else. (Home's block while a stop is pending:
    tests/test_dashboard_stop_pending.py.)"""
    needs_tasks()
    managed()
    tok, old = token(), home()["boot_id"]
    status, _h, body = post(STOP, tok=tok)
    asked_at_the_202 = [UNITS_W.asked(u) for u in (BALANCER_UNIT, DAEMON_UNIT)]
    assert status == 202 and json.loads(body) == {"boot_id": old}, (status, body[:300])
    assert asked_at_the_202 == [[], []], "202 first, the stop about RESTART_DELAY_S later"
    for path in (STOP, "/settings/api/restart", STOP_ALL):
        status, _h, body = post(path, tok=tok)
        assert status == 409 and "stopping" in json.loads(body)["error"], (path, status, body)
    assert UNITS_W.down(BALANCER_UNIT, DAEMON_UNIT), \
        (UNITS_W.notes(BALANCER_UNIT), UNITS_W.notes(DAEMON_UNIT))
    assert UNITS_W.asked(BALANCER_UNIT) == ["stop"] == UNITS_W.asked(DAEMON_UNIT), \
        (UNITS_W.notes(BALANCER_UNIT), UNITS_W.notes(DAEMON_UNIT))
    assert lms_calls() == [], "a refused Stop everything quit nothing"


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
         t71_a_pending_stop_refuses_stop_restart_and_stop_everything,
         t78w_stop_everything_quits_lmstudio_first_then_stops_both_units,
         t71w_stop_answers_first_and_a_pending_stop_refuses_stop_restart_and_stop_everything]


def stop_everything():
    end_children()
    DAEMON.stop()
    BAL_SRV.shutdown()
    if UNITS_W:
        UNITS_W.close()
    for folder in (FAKE_DIR, STANDINS, LMS_HOME):
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    fx.run(TESTS, cleanup=(stop_everything,))
