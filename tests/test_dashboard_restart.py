#!/usr/bin/env python3
"""feature_dashboard Task 2.3: POST /settings/api/restart on a staged REAL daemon (TM-1; FR-4,
FR-5, EC-10, EC-13, IT-4).

Pinned:

  * T-23 / EC-10: a daemon that is not the daemon unit's MainPID (a manual run) answers 409 with
    service_control's reason, and nothing is restarted;
  * TM-1: a managed daemon answers 202 {"boot_id": <its own>} BEFORE it dies; a second POST in
    the pending window is 409; the one restart run is exactly
    `systemctl --user --no-block restart <daemon unit>`, and it runs after the 202 was received;
  * IT-4 / EC-13: the next daemon answers with a new boot_id, and a POST carrying the old
    page's token is refused with the guard's token reason (the page's reload trigger);
  * RT-5 (bug_daemon_slow_stop FR-3): a restart touches only the daemon unit: no systemctl
    call names the balancer unit.

MOCKING (RULE 5): TM-1, APPROVED by the user 2026-11-18 (decision U-6), exactly as the plan
describes it: a fake `systemctl` executable first on PATH for the staged daemon process. It
records its argv (with the time) to a staged file, answers `show` for the staged daemon unit
with the MainPID the test names (the daemon's own pid, or another one), and on
`--user --no-block restart <unit>` sends SIGTERM to that pid after 1 s, and only when it is the
staged daemon the test started (any other MainPID: nothing is signalled, exit 1). Nothing else is
doubled: the daemon is the real igorlm/server.py (`--transport http`) in its own process, and the
route, the guard and service_control are the real code. Why a fake: the real call would restart
the live user unit, which the hard rules forbid in tests. The test checks that PATH resolves
`systemctl` to the fake before any daemon starts.

HERMETIC: balancer_stage.stage() points HOME and the config files into a throwaway directory;
LM Studio, the balancer and the vision port are closed ports; no `lms` exists; the daemon runs
on a free non-live port; the unit names are staged ones only the fake answers for.

Run: .venv/bin/python tests/test_dashboard_restart.py (from the repo root)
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

FILES = st.stage("igorlm-dash-restart-")
FILES.write_toml(st.toml_engine("local", st.closed_url(), "test-local-model"))
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-dash-restart")
DAEMON_UNIT = "igorlm-test-tm1.service"
BALANCER_UNIT = "igorlm-test-tm1-balancer.service"
START_WAIT_S = 60
EXIT_WAIT_S = 15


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
    "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-dash-restart-lms-"),
    "IGORLM_DAEMON_UNIT": DAEMON_UNIT,
    "IGORLM_BALANCER_UNIT": BALANCER_UNIT,
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT",
           "IGORLM_LMSTUDIO_AUTOSTART", "XDG_STATE_HOME", "CLEW_STATE_HOME"):
    os.environ.pop(_k, None)

FAKE_DIR = tempfile.mkdtemp(prefix="igorlm-dash-restart-fake-")
FAKE_BIN = os.path.join(FAKE_DIR, "bin")
FAKE_SYSTEMCTL = os.path.join(FAKE_BIN, "systemctl")
MAINPID_FILE = os.path.join(FAKE_DIR, "mainpid")
DAEMON_PID_FILE = os.path.join(FAKE_DIR, "daemon-pid")   # the one pid the fake may SIGTERM
ARGV_LOG = os.path.join(FAKE_DIR, "argv.log")
os.environ.update({"PATH": FAKE_BIN + os.pathsep + os.environ.get("PATH", ""),
                   "FAKE_SYSTEMCTL_DIR": FAKE_DIR, "FAKE_DAEMON_UNIT": DAEMON_UNIT})

# TM-1's fake systemctl. It answers only for the staged daemon unit, records every argv, and
# never runs the real systemctl.
FAKE_SOURCE = r'''#!{python}
import json, os, subprocess, sys, time
D = os.environ["FAKE_SYSTEMCTL_DIR"]
UNIT = os.environ["FAKE_DAEMON_UNIT"]
args = sys.argv[1:]
with open(os.path.join(D, "argv.log"), "a") as f:
    f.write(json.dumps({{"t": time.time(), "argv": args}}) + "\n")

def mainpid():
    with open(os.path.join(D, "mainpid")) as f:
        return f.read().strip()

if args[:3] == ["--user", "show", UNIT]:
    print("LoadState=loaded")
    print("ActiveState=active")
    print("MainPID=" + mainpid())
    print("ActiveEnterTimestampMonotonic=1000000")
    print("ExecStart={{ path=/x ; argv[]=/x/python /x/igorlm/server.py --transport http ; }}")
elif args == ["--user", "--no-block", "restart", UNIT]:
    with open(os.path.join(D, "daemon-pid")) as f:
        staged = f.read().strip()
    if mainpid() != staged:           # only ever the staged daemon the test started
        print("fake: MainPID is not the staged daemon; nothing stopped", file=sys.stderr)
        sys.exit(1)
    subprocess.Popen([sys.executable, "-c",
                      "import os, signal, sys, time; time.sleep(1); "
                      "os.kill(int(sys.argv[1]), signal.SIGTERM)", staged],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
else:
    sys.exit(64)
'''

_procs = []


def install_fake():
    os.makedirs(FAKE_BIN, exist_ok=True)
    with open(FAKE_SYSTEMCTL, "w") as f:
        f.write(FAKE_SOURCE.format(python=sys.executable))
    os.chmod(FAKE_SYSTEMCTL, os.stat(FAKE_SYSTEMCTL).st_mode | stat.S_IXUSR)
    assert shutil.which("systemctl") == FAKE_SYSTEMCTL, shutil.which("systemctl")


def set_mainpid(pid):
    with open(MAINPID_FILE, "w") as f:
        f.write(str(pid))


def calls():
    try:
        with open(ARGV_LOG) as f:
            return [json.loads(line) for line in f]
    except OSError:
        return []


def restarts():
    return [c for c in calls() if "restart" in c["argv"]]


def request(method, path, tok=None, body=None):
    """(status, body bytes) of one same-origin request to the staged daemon."""
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30)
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


def home():
    status, body = request("GET", "/settings/api/home")
    assert status == 200, (status, body[:300])
    return json.loads(body)


def start_daemon():
    """The real igorlm/server.py daemon in its own process, answering; the Popen."""
    log = open(os.path.join(FAKE_DIR, "daemon.log"), "ab")
    p = subprocess.Popen([sys.executable, os.path.join(ROOT, "igorlm", "server.py"),
                          "--transport", "http", "--host", "127.0.0.1", "--port", str(PORT)],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                         start_new_session=True, cwd=os.environ["HOME"])
    log.close()
    _procs.append(p)
    with open(DAEMON_PID_FILE, "w") as f:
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


def stop_all():
    for p in _procs:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(EXIT_WAIT_S)
            except subprocess.TimeoutExpired:
                p.kill()


def daemon():
    """The running staged daemon, started when none is."""
    live = [p for p in _procs if p.poll() is None]
    return live[-1] if live else start_daemon()


# ---- T-23 / EC-10 --------------------------------------------------------------------------
def t23_an_unmanaged_daemon_answers_409_and_nothing_restarts():
    install_fake()
    p = daemon()
    set_mainpid(p.pid + 100000)                 # systemd's MainPID is some other process
    status, body = request("POST", "/settings/api/restart", tok=token(), body=b"{}")
    assert status == 409, (status, body[:300])
    why = json.loads(body)["error"]
    assert f"pid {p.pid}" in why and DAEMON_UNIT in why and "not started by" in why, why
    assert any(c["argv"][:3] == ["--user", "show", DAEMON_UNIT] for c in calls()), calls()
    assert restarts() == [], restarts()
    doc = home()
    assert doc["daemon"]["managed"] is False and doc["daemon"]["managed_reason"] == why, doc
    assert doc["restart"] == {"pending": False, "error": None}, doc["restart"]
    assert p.poll() is None, "the daemon still runs"


# ---- TM-1 then IT-4 / EC-13 ------------------------------------------------------------------
def tm1_202_first_then_one_queued_restart_then_a_new_daemon():
    install_fake()
    p = daemon()
    set_mainpid(p.pid)
    tok, old, before = token(), home(), len(restarts())
    assert old["daemon"]["managed"] is True and old["daemon"]["managed_reason"] is None, old
    status, body = request("POST", "/settings/api/restart", tok=tok, body=b"{}")
    answered = time.time()
    assert status == 202, (status, body[:300])
    assert json.loads(body) == {"boot_id": old["boot_id"]}, body
    assert p.poll() is None, "the 202 arrived while the daemon still ran"
    status, body = request("POST", "/settings/api/restart", tok=tok, body=b"{}")
    assert status == 409 and "already" in json.loads(body)["error"], (status, body[:300])
    assert home()["restart"]["pending"] is True
    p.wait(EXIT_WAIT_S)                         # the fake's SIGTERM, as systemd's stop sends
    done = restarts()[before:]
    assert [c["argv"] for c in done] == [["--user", "--no-block", "restart", DAEMON_UNIT]], done
    assert done[0]["t"] >= answered, "the restart ran after the 202 reached the client"
    touched = [c["argv"] for c in calls() if BALANCER_UNIT in c["argv"]
               and {"start", "stop", "restart"} & set(c["argv"])]      # Home's reads aside
    assert touched == [], f"RT-5: a restart leaves the balancer alone: {touched}"
    fresh = start_daemon()                      # what systemd starts after the stop
    new = home()
    assert new["boot_id"] != old["boot_id"] and new["daemon"]["pid"] == fresh.pid, new
    status, body = request("POST", "/settings/api/footer", tok=tok, body=b'{"mode": "auto"}')
    assert status == 403 and "Settings token" in json.loads(body)["error"], (status, body)


TESTS = [t23_an_unmanaged_daemon_answers_409_and_nothing_restarts,
         tm1_202_first_then_one_queued_restart_then_a_new_daemon]

if __name__ == "__main__":
    st.run(TESTS, cleanup=(stop_all,))
