#!/usr/bin/env python3
"""bug_daemon_slow_stop RT-1 (FR-1, FR-2): Stop IgorLM and Stop everything on a staged REAL
daemon queue the balancer's stop first, in its own systemctl call, and the daemon's own unit
last.

Why it matters (H1): the daemon's systemctl runs inside igorlm.service's cgroup. Once systemd
has answered the daemon unit's StopUnit, the unit's stop SIGTERMs that systemctl too, so a unit
named after the daemon's own in the same call was never stopped. On the laptop (2026-11-19) the
balancer survived every Stop.

Pinned:

  * RT-1: POST /settings/api/stop answers 202, then the recorded `stop` calls are exactly
    `--user --no-block stop <balancer unit>` and then `--user --no-block stop <daemon unit>`,
    and the daemon unit's stop is the last systemctl call the daemon made,
  * RT-1 (FR-2): the same for POST /settings/api/stop-all, after Quit LM Studio has answered.

MOCKING (RULE 5): TM-6 only, APPROVED by the user 2026-11-19 (feature_dashboard Phase 7
addendum; reused for this plan's RT-1, bug_daemon_slow_stop "Mocking decisions"), used the same
way as tests/test_dashboard_power.py: a fake `systemctl` first on PATH that records every argv,
answers `show` for the staged daemon unit with the MainPID the test names (the staged daemon's
own pid), answers `is-enabled` for the staged units, exits 0 for a `--user --no-block stop` of
staged units, and refuses (exit 64) every other call. It never signals anything. Nothing else is
doubled: the daemon is the real igorlm/server.py (`--transport http`) in its own process, and
the routes, the guard, dashboard_api and service_control are the real code. The test checks that
PATH resolves `systemctl` to the fake before any daemon starts.

On Windows the units are real and there is no stand-in (tests/unit_fixture.py): the daemon is
the main process of a real supervisor and the balancer's unit runs a stand-in that only sleeps,
both under unit names of this suite's own. What can be read there is what happened, not the
calls: after the 202 each unit's supervisor was asked for exactly one stop, both units are down
and their processes are gone (rt1w). The ORDER of the two requests is not observable from
outside (each supervisor notes its own, a millisecond apart), and no call is killed by its own
stop there; the order itself is service_control.stop_units()'s one rule for both systems, which
the Linux cases here and tests/test_service_control.py (RT-6, and WS-4 from inside a real unit
on Windows) pin.

HERMETIC: balancer_stage.stage() points HOME and the config files into a throwaway directory;
LM Studio, the balancer and the vision port are closed ports; no `lms` exists and
IGORLM_LMSTUDIO_HOME is an empty staged directory, so Quit finds no LM Studio; each daemon
runs on a free non-live port and is ended by this test (SIGTERM to its own pid); the unit names
are staged ones only the fake answers for.

Run: .venv/bin/python tests/test_dashboard_stop_order.py (from the repo root)
"""
import http.client
import json
import os
import re
import shutil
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

FILES = st.stage("igorlm-stop-order-")
FILES.write_toml(st.toml_engine("local", st.closed_url(), "test-local-model"))
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-stop-order")
import unit_fixture as uf  # noqa: E402  (after stage(): the units are made in the staged home)

UNITS = uf.Units("rt1") if uf.TASKS else None      # Windows: real units of this suite's own
DAEMON_UNIT = UNITS.daemon_unit if UNITS else "igorlm-test-rt1.service"
BALANCER_UNIT = UNITS.balancer_unit if UNITS else "igorlm-test-rt1-balancer.service"
START_WAIT_S = 60
EXIT_WAIT_S = 15
STOPS_WAIT_S = 5.0


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = _free_port()
HOST = f"127.0.0.1:{PORT}"
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_CLEW_MCP": os.path.join(_NOWHERE, "clew-mcp"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_DAEMON_PORT": str(PORT),
    "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-stop-order-lms-"),
    "IGORLM_DAEMON_UNIT": DAEMON_UNIT,
    "IGORLM_BALANCER_UNIT": BALANCER_UNIT,
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
    "IGORLM_HISTORY_SCAN": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT",
           "IGORLM_LMSTUDIO_AUTOSTART", "XDG_STATE_HOME", "CLEW_STATE_HOME"):
    os.environ.pop(_k, None)

FAKE_DIR = tempfile.mkdtemp(prefix="igorlm-stop-order-fake-")
FAKE_BIN = os.path.join(FAKE_DIR, "bin")
FAKE_SYSTEMCTL = os.path.join(FAKE_BIN, "systemctl")
SYSTEMCTL_LOG = os.path.join(FAKE_DIR, "systemctl.log")
os.environ.update({"PATH": FAKE_BIN + os.pathsep + os.environ.get("PATH", ""),
                   "FAKE_DIR": FAKE_DIR, "FAKE_DAEMON_UNIT": DAEMON_UNIT,
                   "FAKE_UNITS": f"{BALANCER_UNIT} {DAEMON_UNIT}"})

# TM-6's fake systemctl, as tests/test_dashboard_power.py has it. It answers only for the two
# staged unit names, records every argv, and never runs the real systemctl.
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

STOP = ["--user", "--no-block", "stop"]
_procs = []


def install_fake():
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


def start_daemon():
    """The real igorlm/server.py daemon in its own process, answering, with the fake's MainPID
    set to its pid (unit-managed, as the fake tells it); the Popen."""
    log = open(os.path.join(FAKE_DIR, "daemon.log"), "ab")
    p = subprocess.Popen([sys.executable, os.path.join(ROOT, "igorlm", "server.py"),
                          "--transport", "http", "--host", "127.0.0.1", "--port", str(PORT)],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                         start_new_session=True, cwd=os.environ["HOME"])
    log.close()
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


def end(p):
    """SIGTERM the staged daemon (only ever one this test started) and reap it."""
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(EXIT_WAIT_S)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def stop_all():
    """The staged daemons, then the staged directories."""
    for p in _procs:
        end(p)
    for d in (FAKE_DIR, os.environ["IGORLM_LMSTUDIO_HOME"]):
        shutil.rmtree(d, ignore_errors=True)
    if UNITS:
        UNITS.close()


def wait_for_stops(n):
    deadline = time.monotonic() + STOPS_WAIT_S
    while time.monotonic() < deadline and len(stops()) < n:
        time.sleep(0.05)
    time.sleep(0.5)                      # a late extra call would show up here
    return stops()


def _assert_balancer_first_and_own_unit_last(path):
    if not uf.SYSTEMD:
        raise fx.Skip(uf.NOT_SYSTEMD)
    install_fake()
    p = start_daemon()
    try:
        open(SYSTEMCTL_LOG, "w").close()
        status, body = request("POST", path, tok=token(), body=b"{}")
        assert status == 202, (path, status, body[:300])
        got = wait_for_stops(2)
        assert got == [STOP + [BALANCER_UNIT], STOP + [DAEMON_UNIT]], (path, got)
        assert calls()[-1]["argv"] == STOP + [DAEMON_UNIT], (path, calls()[-1])
    finally:
        end(p)


# ---- RT-1 ------------------------------------------------------------------------------------
def rt1_stop_queues_the_balancer_first_and_the_daemon_unit_last():
    _assert_balancer_first_and_own_unit_last("/settings/api/stop")


def rt1_stop_everything_queues_the_balancer_first_and_the_daemon_unit_last():
    _assert_balancer_first_and_own_unit_last("/settings/api/stop-all")


# ---- RT-1 on real units (Windows) --------------------------------------------------------------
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


def _assert_both_units_are_stopped(path):
    if not uf.TASKS:
        raise fx.Skip(uf.NOT_HERE)
    balancer = UNITS.sleeper(BALANCER_UNIT)
    daemon = UNITS.daemon(PORT)
    try:
        _answering()
        status, body = request("POST", path, tok=token(), body=b"{}")
        assert status == 202, (path, status, body[:300])
        assert UNITS.asked(BALANCER_UNIT) == [] == UNITS.asked(DAEMON_UNIT), \
            "nothing is asked of a unit before the 202 has reached the client"
        assert UNITS.down(BALANCER_UNIT, DAEMON_UNIT, seconds=EXIT_WAIT_S), \
            (path, UNITS.notes(BALANCER_UNIT), UNITS.notes(DAEMON_UNIT))
        assert UNITS.asked(BALANCER_UNIT) == ["stop"], (path, UNITS.notes(BALANCER_UNIT))
        assert UNITS.asked(DAEMON_UNIT) == ["stop"], (path, UNITS.notes(DAEMON_UNIT))
        assert UNITS.gone(balancer, daemon), "every process of both units has ended"
        time.sleep(1.5)                      # Restart=always must not bring a stopped unit back
        assert not UNITS.active(DAEMON_UNIT) and len(UNITS.started(DAEMON_UNIT)) == 1, \
            UNITS.notes(DAEMON_UNIT)
    finally:
        UNITS.stop()


def rt1w_stop_stops_the_balancers_unit_and_the_daemons_own():
    _assert_both_units_are_stopped("/settings/api/stop")


def rt1w_stop_everything_stops_the_balancers_unit_and_the_daemons_own():
    _assert_both_units_are_stopped("/settings/api/stop-all")


TESTS = [rt1_stop_queues_the_balancer_first_and_the_daemon_unit_last,
         rt1_stop_everything_queues_the_balancer_first_and_the_daemon_unit_last,
         rt1w_stop_stops_the_balancers_unit_and_the_daemons_own,
         rt1w_stop_everything_stops_the_balancers_unit_and_the_daemons_own]

if __name__ == "__main__":
    fx.run(TESTS, cleanup=(stop_all,))
