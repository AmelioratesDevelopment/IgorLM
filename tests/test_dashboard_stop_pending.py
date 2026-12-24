#!/usr/bin/env python3
"""bug_stop_everything_relaunch_race Phase B: the daemon says that a stop is pending.

Stop everything keeps the daemon answering, with both units active, for as long as Quit LM
Studio takes (~18-20 s with the old 15 s SIGTERM wait, a few seconds since Phase E's 3 s
force-quit), and only then queues the units' stop. The launcher could not tell that
apart from a healthy IgorLM, so an app-grid relaunch in that window opened the page, started
nothing, and the queued stop then ended the IgorLM the user had just opened. The daemon knew
(its pending mark is STOP from the click on) but said so only as a refusal string. Home's
`power.stop` now carries `"pending": bool`, the contract Phase A's launcher reads
(`home.power.stop.pending`), mirroring `restart.pending`.

Pinned:

  * RT-07 (pure): dashboard_api.stop_block(STOP, ...)["pending"] is True; with no pending kind
    (also after a failed stop, which clears the mark) or a pending RESTART it is False; the
    block keeps its other fields (available, reason, error) and their rules.
  * RTM-01 (real daemon over HTTP): GET /settings/api/home shows power.stop.pending False
    before, and True after POST /settings/api/stop answered 202, and still True once both units'
    stop has been queued (the process has not died). The same for POST /settings/api/stop-all
    with no LM Studio running.

MOCKING (RULE 5): RTM-01's fake `systemctl` only, the TM-6 kind of
tests/test_dashboard_stop_order.py, a NEW use APPROVED by the user 2026-11-24
(bug_stop_everything_relaunch_race "Mocking decisions" and "User decisions", Q-8). It records
every argv, answers `show` for the staged daemon unit with the staged daemon's own pid (so the
daemon is unit-managed and the claim is not refused), answers `is-enabled` for the staged units,
exits 0 for a `--user --no-block stop` of the staged units (and does nothing: the daemon does not
die, so the GET after the stop still answers), and refuses (exit 64) every other call. It is a
self-contained Python script: it never executes, imports or names the real systemctl, and the
unit names it answers for are staged names no real unit has. PATH is checked to resolve
`systemctl` to the fake before any daemon starts. Nothing else is doubled: the daemon is the real
igorlm/server.py (`--transport http`) in its own process group, and the routes, the guard,
dashboard_api and service_control are the real code. RT-07 uses no double at all.

On Windows the units are real and there is no stand-in (tests/unit_fixture.py): the daemon is
the main process of a real supervisor and the balancer's unit runs a stand-in that only sleeps.
A stop that is queued there really ends the daemon, so RTM-01 reads (rtm01w): pending is False
before; True in the answer that follows the 202; True in EVERY answer the daemon still gives
until the stop ends it; and then both units were asked for one stop and are down.

HERMETIC: balancer_stage.stage() points HOME and the config files into a throwaway directory;
LM Studio, the balancer and the vision port are closed ports; no `lms` exists and
IGORLM_LMSTUDIO_HOME is an empty staged directory, so Quit finds no LM Studio; each daemon runs
on a free port outside 1234-1237 and is always ended by this test (its whole process group, on
every exit path, also at interpreter exit).

Run: .venv/bin/python tests/test_dashboard_stop_pending.py (from the repo root)
"""
import atexit
import http.client
import json
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import bench_fixture as fx  # noqa: E402

FILES = st.stage("igorlm-stop-pending-")
FILES.write_toml(st.toml_engine("local", st.closed_url(), "test-local-model"))
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-stop-pending")
import unit_fixture as uf  # noqa: E402  (after stage(): the units are made in the staged home)

UNITS = uf.Units("pending") if uf.TASKS else None  # Windows: real units of this suite's own
DAEMON_UNIT = UNITS.daemon_unit if UNITS else "igorlm-test-stop-pending.service"
BALANCER_UNIT = UNITS.balancer_unit if UNITS else "igorlm-test-stop-pending-balancer.service"
LIVE_PORTS = range(1234, 1238)
START_WAIT_S = 60
EXIT_WAIT_S = 15
STOPS_WAIT_S = 5.0


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = _free_port()
assert PORT not in LIVE_PORTS, PORT
HOST = f"127.0.0.1:{PORT}"
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_CLEW_MCP": os.path.join(_NOWHERE, "clew-mcp"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_DAEMON_PORT": str(PORT),
    "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-stop-pending-lms-"),
    "IGORLM_DAEMON_UNIT": DAEMON_UNIT,
    "IGORLM_BALANCER_UNIT": BALANCER_UNIT,
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
    "IGORLM_HISTORY_SCAN": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT",
           "IGORLM_LMSTUDIO_AUTOSTART", "XDG_STATE_HOME", "CLEW_STATE_HOME"):
    os.environ.pop(_k, None)

FAKE_DIR = tempfile.mkdtemp(prefix="igorlm-stop-pending-fake-")
FAKE_BIN = os.path.join(FAKE_DIR, "bin")
FAKE_SYSTEMCTL = os.path.join(FAKE_BIN, "systemctl")
SYSTEMCTL_LOG = os.path.join(FAKE_DIR, "systemctl.log")
os.environ.update({"PATH": FAKE_BIN + os.pathsep + os.environ.get("PATH", ""),
                   "FAKE_DIR": FAKE_DIR, "FAKE_DAEMON_UNIT": DAEMON_UNIT,
                   "FAKE_UNITS": f"{BALANCER_UNIT} {DAEMON_UNIT}"})

# RTM-01's fake systemctl (TM-6 kind). Self-contained: no exec, no subprocess, no import of
# anything that could reach the real systemctl; it answers only for the two staged unit names.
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
    pass
else:
    print("fake systemctl: not a staged call", file=sys.stderr)
    sys.exit(64)
'''
# Words that would let the fake reach a real systemctl; none may appear in its source.
_REACH_OUT = ("subprocess", "os.exec", "os.system", "os.spawn", "/usr/bin", "/bin/systemctl")

STOP_ARGV = ["--user", "--no-block", "stop"]
STOP_PATH, STOP_ALL_PATH = "/settings/api/stop", "/settings/api/stop-all"
_procs = []


def install_fake():
    """Write the fake and prove PATH resolves `systemctl` to it, before any daemon starts."""
    assert not any(w in FAKE_SYSTEMCTL_SOURCE for w in _REACH_OUT), "the fake must stay inert"
    os.makedirs(FAKE_BIN, exist_ok=True)
    with open(FAKE_SYSTEMCTL, "w") as f:
        f.write(FAKE_SYSTEMCTL_SOURCE.format(python=sys.executable))
    os.chmod(FAKE_SYSTEMCTL, os.stat(FAKE_SYSTEMCTL).st_mode | stat.S_IXUSR)
    assert shutil.which("systemctl") == FAKE_SYSTEMCTL, shutil.which("systemctl")


def calls():
    try:
        with open(SYSTEMCTL_LOG) as f:
            return [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return []


def stops():
    return [c["argv"] for c in calls() if "stop" in c["argv"]]


def request(method, path, tok=None, body=None):
    """(status, body bytes) of one same-origin request to the staged daemon."""
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    h = {"Host": HOST}
    if method == "POST":
        h.update({"Origin": f"http://{HOST}", "Content-Type": "application/json",
                  "X-IgorLM-Token": tok or ""})
    try:
        conn.request(method, path, body=body, headers=h)
        r = conn.getresponse()
        return r.status, r.read()
    finally:
        conn.close()


def token():
    status, body = request("GET", "/settings")
    assert status == 200, status
    m = re.search(rb'name="igorlm-token" content="([^"]+)"', body)
    assert m, "the page embeds the token"
    return m.group(1).decode()


def power_stop():
    """GET /settings/api/home's power.stop block."""
    status, body = request("GET", "/settings/api/home")
    assert status == 200, (status, body[:300])
    return json.loads(body)["power"]["stop"]


def start_daemon():
    """The real igorlm/server.py daemon in its own process group, answering, with the fake's
    MainPID set to its pid (unit-managed, as the fake tells it); the Popen."""
    with open(os.path.join(FAKE_DIR, "daemon.log"), "ab") as log:
        p = subprocess.Popen([sys.executable, os.path.join(ROOT, "igorlm", "server.py"),
                              "--transport", "http", "--host", "127.0.0.1", "--port", str(PORT)],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                             start_new_session=True, cwd=os.environ["HOME"])
    _procs.append(p)
    with open(os.path.join(FAKE_DIR, "mainpid"), "w") as f:
        f.write(str(p.pid))
    deadline = time.monotonic() + START_WAIT_S
    while time.monotonic() < deadline:
        assert p.poll() is None, f"the staged daemon exited ({p.returncode}): see {FAKE_DIR}"
        try:
            if request("GET", "/settings/api/home")[0] == 200:
                return p
        except OSError:
            pass
        time.sleep(0.2)
    raise AssertionError(f"the staged daemon did not answer within {START_WAIT_S} s")


def _signal_group(p, sig):
    try:
        os.killpg(p.pid, sig)            # start_new_session: the group is the daemon's own
    except ProcessLookupError:
        pass


def end(p):
    """SIGTERM the staged daemon's process group (only ever one this test started), SIGKILL it
    after EXIT_WAIT_S, and reap it."""
    if p.poll() is None:
        _signal_group(p, signal.SIGTERM)
        try:
            p.wait(EXIT_WAIT_S)
        except subprocess.TimeoutExpired:
            _signal_group(p, signal.SIGKILL)
            p.wait()
    _signal_group(p, signal.SIGKILL)     # any child left behind in the group


def stop_all():
    """The staged daemons, then the staged directories. Idempotent (also run at exit)."""
    for p in _procs:
        end(p)
    for d in (FAKE_DIR, os.environ["IGORLM_LMSTUDIO_HOME"]):
        shutil.rmtree(d, ignore_errors=True)
    global UNITS
    if UNITS:
        UNITS, units = None, UNITS
        units.close()


atexit.register(stop_all)


def wait_for_stops(n):
    deadline = time.monotonic() + STOPS_WAIT_S
    while time.monotonic() < deadline and len(stops()) < n:
        time.sleep(0.05)
    return stops()


def _assert_pending_from_the_click_until_the_process_dies(path):
    if not uf.SYSTEMD:
        raise fx.Skip(uf.NOT_SYSTEMD)
    install_fake()
    p = start_daemon()
    try:
        before = power_stop()
        assert before["pending"] is False and before["available"] is True, before
        open(SYSTEMCTL_LOG, "w").close()
        status, body = request("POST", path, tok=token(), body=b"{}")
        assert status == 202, (path, status, body[:300])
        after = power_stop()
        assert after["pending"] is True, (path, after)
        assert after["available"] is False and "stopping" in after["reason"], (path, after)
        # The stop was queued (the fake answered ok) but the process lives on: still pending.
        got = wait_for_stops(2)
        assert got == [STOP_ARGV + [BALANCER_UNIT], STOP_ARGV + [DAEMON_UNIT]], (path, got)
        assert p.poll() is None, "the fake never ends the daemon"
        assert power_stop()["pending"] is True, (path, power_stop())
    finally:
        end(p)


# ---- RT-07 (pure) ----------------------------------------------------------------------------
def rt07_stop_block_says_pending_only_for_a_pending_stop():
    from igorlm import dashboard_api as api
    from igorlm.service_control import Managed
    managed = Managed(True, None)
    stopping = api.stop_block(api.STOP, api.ALREADY_STOPPING, managed, None)
    assert stopping == {"available": False, "reason": api.ALREADY_STOPPING, "pending": True,
                        "error": None}, stopping
    idle = api.stop_block(None, None, managed, None)
    assert idle == {"available": True, "reason": None, "pending": False, "error": None}, idle
    restarting = api.stop_block(api.RESTART, api.ALREADY_RESTARTING, managed, None)
    assert restarting["pending"] is False and restarting["available"] is False, restarting


def rt07_a_failed_stop_reads_not_pending_with_its_error():
    from igorlm import dashboard_api as api
    from igorlm.service_control import Managed
    # _run_queued() clears the mark and keeps the error when the stop call fails (EC-1).
    failed = api.stop_block(None, None, Managed(True, None), "Access denied")
    assert failed == {"available": True, "reason": None, "pending": False,
                      "error": "Access denied"}, failed


def rt07_stop_block_keeps_the_unmanaged_and_update_reasons():
    from igorlm import dashboard_api as api
    from igorlm.service_control import Managed
    unmanaged = api.stop_block(None, None, Managed(False, "not started by systemd"), None)
    assert unmanaged["available"] is False and unmanaged["pending"] is False, unmanaged
    assert unmanaged["reason"] == "not started by systemd", unmanaged
    no_reason = api.stop_block(None, None, Managed(False, None), None)
    assert no_reason["reason"] == "this IgorLM is not managed", no_reason
    update = api.stop_block(None, api.UPDATE_RUNNING, Managed(True, None), None)
    assert update == {"available": False, "reason": api.UPDATE_RUNNING, "pending": False,
                      "error": None}, update


# ---- RTM-01 (approved fake systemctl, real daemon) -------------------------------------------
def rtm01_stop_is_pending_over_http_until_the_process_dies():
    _assert_pending_from_the_click_until_the_process_dies(STOP_PATH)


def rtm01_stop_everything_is_pending_over_http_until_the_process_dies():
    _assert_pending_from_the_click_until_the_process_dies(STOP_ALL_PATH)


# ---- RTM-01 on real units (Windows) -----------------------------------------------------------
def _answering():
    deadline = time.monotonic() + START_WAIT_S
    while time.monotonic() < deadline:
        assert UNITS.active(DAEMON_UNIT), f"the staged daemon ended:\n{UNITS.log(DAEMON_UNIT)}"
        try:
            if request("GET", "/settings/api/home")[0] == 200:
                return
        except OSError:
            pass
        time.sleep(0.2)
    raise AssertionError(f"the staged daemon did not answer within {START_WAIT_S} s")


def _assert_pending_from_the_click_until_the_units_stop(path):
    if not uf.TASKS:
        raise fx.Skip(uf.NOT_HERE)
    UNITS.sleeper(BALANCER_UNIT)
    daemon = UNITS.daemon(PORT)
    try:
        _answering()
        before = power_stop()
        assert before["pending"] is False and before["available"] is True, before
        status, body = request("POST", path, tok=token(), body=b"{}")
        assert status == 202, (path, status, body[:300])
        after = power_stop()
        assert after["pending"] is True, (path, after)
        assert after["available"] is False and "stopping" in after["reason"], (path, after)
        answers, deadline = 1, time.monotonic() + EXIT_WAIT_S
        while time.monotonic() < deadline:   # until the queued stop has ended the daemon
            try:
                seen = power_stop()
            except (OSError, http.client.HTTPException):
                break
            assert seen["pending"] is True, (path, answers, seen)
            answers += 1
        assert UNITS.down(BALANCER_UNIT, DAEMON_UNIT, seconds=EXIT_WAIT_S), \
            (path, UNITS.notes(BALANCER_UNIT), UNITS.notes(DAEMON_UNIT))
        assert UNITS.asked(BALANCER_UNIT) == ["stop"] == UNITS.asked(DAEMON_UNIT), \
            (path, UNITS.notes(BALANCER_UNIT), UNITS.notes(DAEMON_UNIT))
        assert UNITS.gone(daemon), "the stop ended the daemon"
        print(f"  {path}: {answers} answers between the 202 and the daemon's end, "
              "each with pending true")
    finally:
        UNITS.stop()


def rtm01w_stop_is_pending_over_http_until_the_units_stop():
    _assert_pending_from_the_click_until_the_units_stop(STOP_PATH)


def rtm01w_stop_everything_is_pending_over_http_until_the_units_stop():
    _assert_pending_from_the_click_until_the_units_stop(STOP_ALL_PATH)


TESTS = [rt07_stop_block_says_pending_only_for_a_pending_stop,
         rt07_a_failed_stop_reads_not_pending_with_its_error,
         rt07_stop_block_keeps_the_unmanaged_and_update_reasons,
         rtm01_stop_is_pending_over_http_until_the_process_dies,
         rtm01_stop_everything_is_pending_over_http_until_the_process_dies,
         rtm01w_stop_is_pending_over_http_until_the_units_stop,
         rtm01w_stop_everything_is_pending_over_http_until_the_units_stop]

if __name__ == "__main__":
    fx.run(TESTS, cleanup=(stop_all,))
