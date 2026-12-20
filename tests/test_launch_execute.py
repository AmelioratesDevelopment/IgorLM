#!/usr/bin/env python3
"""The launcher end to end on a staged daemon (feature_dashboard IT-5 through TM-3; FR-10, FR-11).

launch.run() gathers the units' facts, decides, starts what is down, waits until the daemon
answers, and opens /dashboard?checkout=<this checkout>#home (T-66, FR-24), or the failure
page. Pinned:

  * IT-5 down: the daemon unit is inactive -> `systemctl --user start <balancer unit>`, then
    `... start <daemon unit>` (the balancer is started with the daemon even though it reads
    active: bug_daemon_slow_stop D-3, which changed this from "the daemon only") -> the REAL
    daemon (igorlm/server.py) answers -> the opener gets
    <base>/dashboard?checkout=<this checkout, url-encoded>#home,
  * IT-5 current / NFR-7 / T-42 (U-1): with both units active and the daemon answering, only the
    page is opened, in <= 5 s, and nothing is started or restarted although the fake reports the
    units active since just after boot (older than any checkout's code),
  * EC-12: headless, the URL and the way in from another machine (an SSH tunnel to the
    daemon's port, and the terminal commands) are printed and nothing is opened,
  * FR-11: a daemon that never answers -> after the (shortened) deadline the failure page is
    written in the staged state dir and opened instead; a failed start -> the failure page names
    that step without waiting out the deadline,
  * IT-8 (FR-22): once the daemon answers, the launcher POSTs /settings/api/history-scan/run and
    opens the page without waiting: the real daemon's scan child is still running when run()
    returns, then ends ok in its own process; with the cadence Off it starts no scan.

MOCKING (RULE 5): TM-3, APPROVED by the user 2026-11-18 (decision U-6), exactly as the plan
describes it: a fake `systemctl` executable first on PATH, whose `start` of the daemon unit
launches the real staged daemon app on an ephemeral port, and a fake browser opener (an injected
callable that records the URL instead of opening a browser). Nothing else is doubled: the daemon
is the real igorlm/server.py, the launcher and service_control are the real modules.
Why a fake: the real units and the real browser are off limits in tests.

HERMETIC: balancer_stage.stage() points HOME and the config files into a throwaway directory,
LM Studio, the balancer and the vision port are closed ports, no `lms` exists, and the unit
names are staged ones (IGORLM_DAEMON_UNIT / IGORLM_BALANCER_UNIT) that the fake alone
answers for; the test checks the fake is the `systemctl` PATH resolves before anything runs.

Run: .venv/bin/python tests/test_launch_execute.py (from the repo root)
"""
import io
import json
import os
import shutil
import signal
import socket
import stat
import sys
import tempfile
import time
import urllib.parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("igorlm-launch-execute-")
FILES.write_toml(st.toml_engine("local", st.closed_url(), "test-local-model"))
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-launch-execute")
DAEMON_UNIT = "igorlm-test-tm3.service"
BALANCER_UNIT = "igorlm-test-tm3-balancer.service"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = _free_port()
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_CLEW_MCP": os.path.join(_NOWHERE, "clew-mcp"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_DAEMON_PORT": str(PORT),
    "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-launch-execute-lms-"),
    "IGORLM_DAEMON_UNIT": DAEMON_UNIT,
    "IGORLM_BALANCER_UNIT": BALANCER_UNIT,
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT",
           "IGORLM_LMSTUDIO_AUTOSTART", "XDG_STATE_HOME", "CLEW_STATE_HOME"):
    os.environ.pop(_k, None)

FAKE_DIR = tempfile.mkdtemp(prefix="igorlm-launch-execute-fake-")
FAKE_BIN = os.path.join(FAKE_DIR, "bin")
FAKE_SYSTEMCTL = os.path.join(FAKE_BIN, "systemctl")
os.environ.update({"PATH": FAKE_BIN + os.pathsep + os.environ.get("PATH", ""),
                   "IGORLM_NO_OPEN": "1",   # the opener is injected; the real one stays shut
                   "FAKE_SYSTEMCTL_DIR": FAKE_DIR, "FAKE_REPO": ROOT,
                   "FAKE_DAEMON_UNIT": DAEMON_UNIT})

from igorlm import launch  # noqa: E402
from igorlm import settings_client  # noqa: E402

BASE = f"http://127.0.0.1:{PORT}"
# T-66 (FR-24): the page Home opens on names this checkout, url-encoded, so Home can tell a
# daemon that serves another checkout.
PAGE_URL = BASE + "/dashboard?checkout=" + urllib.parse.quote(ROOT, safe="") + "#home"
# The daemon's Home answer reads whether the units start at login (FR-23): `is-enabled`, a
# read like `show`. Neither starts, stops or restarts anything.
READ_VERBS = {"show", "is-enabled"}
STATE = os.path.join(os.environ["HOME"], ".local", "state", "igorlm")

# TM-3's fake systemctl. It answers only for the two staged unit names, records every argv,
# and never runs the real systemctl.
FAKE_SOURCE = r'''#!{python}
import json, os, subprocess, sys
D = os.environ["FAKE_SYSTEMCTL_DIR"]
REPO = os.environ["FAKE_REPO"]
DAEMON = os.environ["FAKE_DAEMON_UNIT"]
with open(os.path.join(D, "argv.log"), "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
args = sys.argv[1:]
if args[:1] != ["--user"] or len(args) < 3:
    sys.exit(64)
verb, unit = args[1], args[2]

def path(name):
    return os.path.join(D, unit + "." + name)

def read(name, default=""):
    try:
        with open(path(name)) as f:
            return f.read().strip()
    except OSError:
        return default

if verb == "show":
    active = read("state", "inactive") == "active"
    if unit == DAEMON:
        repo = os.environ.get("FAKE_DAEMON_UNIT_REPO") or REPO
        argv = f"{{repo}}/.venv/bin/python {{repo}}/igorlm/server.py --transport http"
    else:
        argv = f"/usr/bin/python3 {{REPO}}/igorlm/balancer.py --port 1235"
    print("LoadState=loaded")
    print("ActiveState=" + ("active" if active else "inactive"))
    print("MainPID=" + (read("pid", "4242") if active else "0"))
    print("ActiveEnterTimestampMonotonic=" + ("1000000" if active else "0"))
    print("ExecStart={{ path=" + argv.split()[0] + " ; argv[]=" + argv + " ; ignore_errors=no }}")
elif verb == "start":
    if unit in os.environ.get("FAKE_START_FAIL", "").split():
        print("Job for " + unit + " failed.", file=sys.stderr)
        sys.exit(1)
    if unit == DAEMON and os.environ.get("FAKE_DAEMON") == "real":
        log = open(os.path.join(D, "daemon.log"), "ab")
        p = subprocess.Popen([{python!r}, os.path.join(REPO, "igorlm", "server.py"),
                              "--transport", "http", "--host", "127.0.0.1",
                              "--port", os.environ["IGORLM_DAEMON_PORT"]],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                             start_new_session=True, cwd=os.environ["HOME"])
        with open(path("pid"), "w") as f:
            f.write(str(p.pid))
    with open(path("state"), "w") as f:
        f.write("active")
else:
    sys.exit(64)
'''


def install_fake():
    os.makedirs(FAKE_BIN, exist_ok=True)
    with open(FAKE_SYSTEMCTL, "w") as f:
        f.write(FAKE_SOURCE.format(python=sys.executable))
    os.chmod(FAKE_SYSTEMCTL, os.stat(FAKE_SYSTEMCTL).st_mode | stat.S_IXUSR)
    assert shutil.which("systemctl") == FAKE_SYSTEMCTL, shutil.which("systemctl")


def set_state(unit, state):
    with open(os.path.join(FAKE_DIR, unit + ".state"), "w") as f:
        f.write(state)


def calls():
    try:
        with open(os.path.join(FAKE_DIR, "argv.log")) as f:
            return [json.loads(line) for line in f]
    except OSError:
        return []


def clear_calls():
    with open(os.path.join(FAKE_DIR, "argv.log"), "w"):
        pass


def stop_daemon():
    try:
        with open(os.path.join(FAKE_DIR, DAEMON_UNIT + ".pid")) as f:
            pid = int(f.read())
    except (OSError, ValueError):
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.killpg(pid, signal.SIGKILL)


def run(**kw):
    """launch.run() with TM-3's recording opener: (exit code, opened, printed text)."""
    opened, out = [], io.StringIO()
    kw.setdefault("deadline_s", 60.0)
    code = launch.run(repo=ROOT, base=BASE, opener=opened.append, state=STATE, out=out,
                      **{"headless": None, **kw})
    return code, opened, out.getvalue()


def ensure_daemon_up():
    """Each test's own precondition: the real staged daemon answers, started (when it does not
    yet) the way IT-5 starts it, through the fake's `start`."""
    set_state(BALANCER_UNIT, "active")
    if launch.probe(BASE).answering:
        return
    set_state(DAEMON_UNIT, "inactive")
    os.environ["FAKE_DAEMON"] = "real"
    code, _, text = run()
    assert code == 0, text


def no_restart_ever():
    assert not any("restart" in argv for argv in calls()), calls()


def it5_a_down_daemon_is_started_then_the_dashboard_opened():
    stop_daemon()
    set_state(BALANCER_UNIT, "active")
    set_state(DAEMON_UNIT, "inactive")
    os.environ["FAKE_DAEMON"] = "real"
    clear_calls()
    code, opened, text = run()
    assert code == 0, text
    assert opened == [PAGE_URL], (opened, text)
    started = [a for a in calls() if "start" in a]
    assert started == [["--user", "start", BALANCER_UNIT],      # D-3: with the daemon, first
                       ["--user", "start", DAEMON_UNIT]], calls()
    no_restart_ever()


def it5_current_opens_only_and_fast_and_a_stale_daemon_is_not_restarted():
    ensure_daemon_up()
    clear_calls()
    t0 = time.monotonic()
    code, opened, text = run()
    elapsed = time.monotonic() - t0
    assert code == 0 and opened == [PAGE_URL], (code, opened, text)
    assert elapsed <= 5.0, elapsed
    verbs = {argv[1] for argv in calls()}
    assert "show" in verbs and verbs <= READ_VERBS, calls()   # facts only: no start, no restart
    no_restart_ever()


def ec12_headless_prints_the_url_and_opens_nothing():
    ensure_daemon_up()
    code, opened, text = run(headless="no display here (DISPLAY and WAYLAND_DISPLAY unset)")
    assert code == 0 and opened == [], (code, opened)
    assert PAGE_URL in text and launch.headless_hint(PAGE_URL) in text, text
    assert f"ssh -L {PORT}:127.0.0.1:{PORT} " in text and "igorlmctl status" in text, text


def h2_an_answering_daemon_opens_the_dashboard_despite_a_foreign_unit():
    """H2: the daemon unit's ExecStart points at another checkout (so nothing here can start
    or restart it), but the real staged daemon answers: the dashboard opens, nothing is
    started, and the foreign unit is still reported."""
    ensure_daemon_up()
    os.environ["FAKE_DAEMON_UNIT_REPO"] = "/home/u/IgorLM-other"
    try:
        clear_calls()
        code, opened, text = run()
    finally:
        os.environ.pop("FAKE_DAEMON_UNIT_REPO", None)
    assert code == 0 and opened == [PAGE_URL], (code, opened, text)
    assert "/home/u/IgorLM-other" in text, text
    verbs = {argv[1] for argv in calls()}
    assert "show" in verbs and verbs <= READ_VERBS, calls()


def fr11_a_daemon_that_never_answers_opens_the_failure_page():
    stop_daemon()
    set_state(DAEMON_UNIT, "inactive")
    os.environ["FAKE_DAEMON"] = "none"                     # start "succeeds", nothing listens
    clear_calls()
    t0 = time.monotonic()
    code, opened, text = run(deadline_s=1.5)
    assert code == 1, text
    assert time.monotonic() - t0 >= 1.5
    page = os.path.join(STATE, launch.ERROR_PAGE_NAME)
    assert opened == [page], (opened, text)
    with open(page, encoding="utf-8") as f:
        body = f.read()
    assert "did not answer" in body and "journalctl --user -u igorlm" in body, body
    assert ["--user", "start", DAEMON_UNIT] in calls(), calls()
    no_restart_ever()


def fr11_a_failed_start_names_the_step_without_waiting_out_the_deadline():
    set_state(DAEMON_UNIT, "inactive")
    os.environ["FAKE_START_FAIL"] = DAEMON_UNIT
    try:
        t0 = time.monotonic()
        code, opened, text = run(deadline_s=30.0)
        elapsed = time.monotonic() - t0
    finally:
        os.environ.pop("FAKE_START_FAIL", None)
    page = os.path.join(STATE, launch.ERROR_PAGE_NAME)
    assert code == 1 and opened == [page], (code, opened, text)
    assert elapsed < 10.0, elapsed
    with open(page, encoding="utf-8") as f:
        body = f.read()
    assert "start " + DAEMON_UNIT in body and "failed" in body, body


# ---- IT-8 (feature_dashboard FR-22): the launch scan ------------------------------------------
SCAN_API = "/settings/api/history-scan"
CADENCE_API = "/settings/api/history-scan/cadence"


def stage_transcripts(files, rows=40, result_lines=20):
    """Real settled main transcripts under the staged ~/.claude/projects, enough that a cold
    scan outlives the launcher's return."""
    import datetime as dt

    def iso(t):
        return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat().replace("+00:00", "Z")
    proj = os.path.join(os.environ["HOME"], ".claude", "projects", "-w")
    os.makedirs(proj, exist_ok=True)
    t0 = time.time() - 3 * 86400
    for k in range(files):
        rows_out = []
        for i in range(rows):
            tid = f"toolu_l{k}_{i:04d}"
            rows_out.append({"type": "assistant", "cwd": "/w", "timestamp": iso(t0 + i),
                             "message": {"id": "msg_" + tid, "model": "claude-opus-5-5",
                                         "content": [{"type": "tool_use", "id": tid,
                                                      "name": "Read",
                                                      "input": {"file_path": f"/w/f{i}.py"}}],
                                         "usage": {"input_tokens": 10, "output_tokens": 5}}})
            rows_out.append({"type": "user", "timestamp": iso(t0 + i + 0.5),
                             "message": {"content": [{"type": "tool_result",
                                                      "tool_use_id": tid,
                                                      "content": "line\n" * result_lines}]}})
        path = os.path.join(proj, f"l{k:04d}.jsonl")
        with open(path, "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows_out))
        os.utime(path, (t0 + 3600, t0 + 3600))


def scan_doc(client):
    got = client.get(SCAN_API)
    assert got.ok, got
    return got.data


def wait_scan_idle(client, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        doc = scan_doc(client)
        if not doc["running"]:
            return doc
        time.sleep(0.1)
    raise AssertionError(f"the history scan still runs after {timeout} s")


def daemon_pid():
    with open(os.path.join(FAKE_DIR, DAEMON_UNIT + ".pid")) as f:
        return int(f.read())


def it8_the_launcher_starts_a_history_scan_and_does_not_wait_for_it():
    stage_transcripts(250)
    ensure_daemon_up()
    client = settings_client.Client(PORT, timeout=10)
    runs = wait_scan_idle(client)["job"]["runs"]
    code, opened, text = run()
    assert code == 0 and len(opened) == 1, (code, opened, text)
    assert opened[0].startswith(BASE + "/dashboard"), opened
    assert "history scan started" in text, text
    assert scan_doc(client)["running"] is True, "the launcher waited for the scan to end"
    doc = wait_scan_idle(client)
    job = doc["job"]
    assert job["runs"] == runs + 1 and job["outcome"] == "ok", job
    assert job["pid"] and job["pid"] != daemon_pid(), "the scan ran in the daemon's process"
    no_restart_ever()


def it8_with_the_cadence_off_the_launcher_starts_no_scan():
    ensure_daemon_up()
    client = settings_client.Client(PORT, timeout=10)
    wait_scan_idle(client)
    assert client.post(CADENCE_API, {"mode": "off"}).ok
    try:
        runs = scan_doc(client)["job"]["runs"]
        code, opened, text = run()
        assert code == 0 and len(opened) == 1, (code, opened, text)
        assert "history scan is off" in text, text
        time.sleep(0.3)
        doc = scan_doc(client)
        assert doc["job"]["runs"] == runs and not doc["running"], doc
    finally:
        assert client.post(CADENCE_API, {"mode": "4"}).ok


install_fake()
st.run([it5_a_down_daemon_is_started_then_the_dashboard_opened,
        it5_current_opens_only_and_fast_and_a_stale_daemon_is_not_restarted,
        ec12_headless_prints_the_url_and_opens_nothing,
        h2_an_answering_daemon_opens_the_dashboard_despite_a_foreign_unit,
        fr11_a_daemon_that_never_answers_opens_the_failure_page,
        fr11_a_failed_start_names_the_step_without_waiting_out_the_deadline,
        it8_the_launcher_starts_a_history_scan_and_does_not_wait_for_it,
        it8_with_the_cadence_off_the_launcher_starts_no_scan],
       cleanup=[stop_daemon, lambda: shutil.rmtree(FAKE_DIR, True)])
