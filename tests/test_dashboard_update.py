#!/usr/bin/env python3
"""feature_dashboard Phase 9 (FR-51, FR-52, EC-50, EC-51): Home's Update button's routes, on the
REAL daemon app and the real Dashboard handlers (TM-9, TM-6).

Pinned:

  * T-92: GET and POST /settings/api/update are in settings_page.ROUTES (one path, both
    methods) and in settings_client.API_ROUTES, and behind the guard: a foreign Host, a
    forwarded request and a cross-site request are refused for both; a POST with a foreign
    Origin, no token or a non-JSON body is refused too; none of them starts anything or writes
    the update record. Only the token refusal's text says "token" (the page reloads on it);
    no answer of the update routes does,
  * FR-52 idle: with no update record, GET answers {"state": "idle", "log_tail": "",
    "refused_reason": null, "changed_files": [], "unit": null, "pending": [...]}, and runs no
    systemctl and no systemd-run,
  * FR-51 refusals (409, nothing started): a daemon systemd did not start; a checkout with no
    upstream, or one that is not behind it; a restart or a stop pending; an update already
    running. A body whose "stash" is not a bool is 400. A log that cannot be written is 503,
  * T-91 / TM-9: a unit-managed daemon on a checkout behind its upstream answers 202 {"unit"}
    and runs exactly service_control.transient_argv() for `<repo>/bin/igorlmctl update`
    (`--stash` when asked): a transient user unit, outside the daemon's own cgroup, whose output
    goes to the update log in the state dir. The record names the unit,
  * FR-52 running and pending: while the unit runs (its status cannot be read and its log has
    not ended) GET is "running"; "pending" lists the commits `HEAD..@{u}` brings as
    {"sha", "subject"}, read from a staged upstream after a local fetch (no network),
  * EC-51: while an update runs, POST /settings/api/restart and /settings/api/stop are 409 "an
    update is running", Home's Stop is unavailable with that reason, and systemctl is never
    asked to restart or stop anything,
  * after the restart: a NEW Dashboard (a new daemon process: new boot_id, the same state dir)
    reads the same run; once the log ends with update's last line it is "done" (refused, with
    the changed files, for update's refusal), the outcome is kept in the record, and Restart and
    Stop are no longer refused for it.

  * the SSH agent (coordinator request after the laptop run, 2026-11-19): the update unit gets
    SSH_AUTH_SOCK and SSH_AGENT_PID from the user manager's environment (`systemctl --user
    show-environment`, asked first), else from the daemon's own; with neither and an ssh
    origin, the update log and GET's "fetch_note" say "may not reach origin (no SSH agent in
    IgorLM's environment): the update stops if its fetch cannot reach origin (last fetched
    <time>)" (bug_update_fetch_failure FR-8, RT-12), and GET carries "fetched_at" (FETCH_HEAD's
    mtime, never a failed fetch's),
  * POST /settings/api/update/check {}: guarded, in API_ROUTES; it runs `git fetch --quiet
    origin` for the checkout (30 s at most, the same agent, never a prompt) and answers 200
    {"pending", "behind", "fetched_at"}, or 503 with git's reason (its first meaningful stderr
    line); 409 while an update runs. Its fetches here are of staged local repositories only,
  * RT-10 (bug_update_fetch_failure FR-5, FR-6, EC-9, EC-10): a failed check is remembered: GET
    carries "fetch_error" (the check's reason) until a check works again; a new Dashboard (a
    restarted daemon) still says the last fetch failed from the empty FETCH_HEAD; Update when
    not behind adds "; the last fetch failed: <reason>" to its 409. TM-6 and TM-9 are used
    exactly as above: a check runs no new systemctl or systemd-run call.

MOCKING (RULE 5): TM-9, APPROVED by the user 2026-11-19 (Phase 9 addendum): a fake `systemd-run`
first on PATH that only records its argv and exits 0. TM-6, APPROVED by the user 2026-11-19
(Phase 7 addendum), used as tests/test_dashboard_stop_order.py uses it: a fake `systemctl` first
on PATH that records every argv, answers `show` for the staged daemon unit with the MainPID the
test names (this process, which runs the daemon app and the Dashboard in process, or another
one), answers `is-enabled` for the staged units, exits 0 for a `--no-block stop` of staged units,
and refuses (exit 64) every other call, including `show` of the update unit, which the real code
then reads as "status unknown". Why fakes: the real systemd-run would start `igorlmctl update`
(a git pull, the installer and a restart of the live units), and the real systemctl would answer
for the live units; the hard rules forbid both in tests. The test checks that PATH resolves both
names to the fakes before anything runs. Nothing else is doubled: the daemon is
igorlm/server.py's own app, the Dashboard, the guard and service_control are the real code,
and the checkout behind its upstream is a real staged pair of git repositories.

On Windows nothing stands in for the service manager, and the suite is run INSIDE a real unit
(tests/unit_fixture.py run_inside()): this file is started again as the main process of a real
supervisor under a daemon unit name of the suite's own, so the Dashboard's "is this the unit's
main process" is true because it is. What is real there, and what is read instead of the
recorded calls:

  * an update's run is a REAL transient run (service_control.run_transient(): a supervisor of
    its own, outside this process's job) of the staged clone's `bin/igorlmctl.cmd update`. That
    launcher is a stand-in the staged clone carries (tests/standin.py): it records its
    arguments and its environment and then waits until the test lets it end. The real
    igorlmctl is never the launcher of a staged clone, and the run's unit is named by
    update_job and lives in the suite's throwaway service directory;
  * "what was run" is what the stand-in recorded (update_runs(), run_environment()), which is
    the command after `--` and the `--setenv` values of the Linux call; "running" is the
    run's real state; a run is ended (end_runs()) where the Linux case goes on to read a log
    that has ended, since there the unit's state cannot be read at all;
  * "a daemon its unit did not start" is this process asked about another unit's name
    (checked before the request is sent);
  * the exact systemd-run argument vector, and the user manager's environment being asked
    first, are systemd's and are asserted only where the manager is systemd.

HERMETIC, as tests/test_dashboard_autostart.py: balancer_stage.stage() points HOME and the
config files into a throwaway directory before anything is imported; no `lms` exists; LM
Studio, the balancer and the vision port are closed ports; the unit names are staged ones only
the fakes answer for.

Run: .venv/bin/python tests/test_dashboard_update.py (from the repo root)
"""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench_fixture as fx  # noqa: E402
import unit_fixture as uf  # noqa: E402

if uf.TASKS and not uf.inside():
    # Windows: the suite runs as the main process of a real daemon unit (module docstring).
    # Nothing below is staged in this outer process.
    sys.exit(uf.run_inside(os.path.abspath(__file__), "tm9"))

import balancer_stage as st  # noqa: E402
import ctl_fixture  # noqa: E402
import standin  # noqa: E402

FILES = st.stage("igorlm-dash-update-")
FILES.write_toml(st.toml_engine("local", st.closed_url(), "test-local-model"))
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-dash-update")
# Inside a real unit (Windows) the names are the ones run_inside() made and started.
DAEMON_UNIT = os.environ["IGORLM_DAEMON_UNIT"] if uf.inside() else "igorlm-test-tm9.service"
BALANCER_UNIT = (os.environ["IGORLM_BALANCER_UNIT"] if uf.inside()
                 else "igorlm-test-tm9-balancer.service")
OTHER_UNIT = "IgorLM-test-another-daemon-unit.service"     # a unit that never ran anything
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_CLEW_MCP": os.path.join(_NOWHERE, "clew-mcp"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-dash-update-lms-"),
    "IGORLM_DAEMON_UNIT": DAEMON_UNIT,
    "IGORLM_BALANCER_UNIT": BALANCER_UNIT,
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
    "IGORLM_HISTORY_SCAN": "0",
    "IGORLM_SKIP_SERVICES": "1",      # should an igorlmctl ever run from here: no real unit
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_CTX", "IGORLM_CHAT_PARALLEL",
           "IGORLM_LMS_WAKE_GATE", "IGORLM_BALANCER_PORT", "IGORLM_FOOTER",
           "IGORLM_LEDGER", "IGORLM_LMSTUDIO_AUTOSTART", "XDG_STATE_HOME",
           "CLEW_STATE_HOME", "SSH_AUTH_SOCK", "SSH_AGENT_PID"):    # the agent: staged per test
    os.environ.pop(_k, None)

FAKE_DIR = tempfile.mkdtemp(prefix="igorlm-dash-update-fake-")
FAKE_BIN = os.path.join(FAKE_DIR, "bin")
FAKE_SYSTEMCTL = os.path.join(FAKE_BIN, "systemctl")
FAKE_SYSTEMD_RUN = os.path.join(FAKE_BIN, "systemd-run")
SYSTEMCTL_LOG = os.path.join(FAKE_DIR, "systemctl.log")
RUN_LOG = os.path.join(FAKE_DIR, "systemd-run.log")
os.environ.update({"PATH": FAKE_BIN + os.pathsep + os.environ.get("PATH", ""),
                   "FAKE_DIR": FAKE_DIR, "FAKE_DAEMON_UNIT": DAEMON_UNIT,
                   "FAKE_UNITS": f"{BALANCER_UNIT} {DAEMON_UNIT}"})

# TM-6's fake systemctl, as tests/test_dashboard_stop_order.py has it. It answers only for the
# two staged unit names, records every argv, and never runs the real systemctl.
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

# TM-9's fake systemd-run: it only records its argv (one JSON list per call) and exits 0.
FAKE_SYSTEMD_RUN_SOURCE = r'''#!{python}
import json, os, sys
with open(os.path.join(os.environ["FAKE_DIR"], "systemd-run.log"), "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
'''


def _install(path, source):
    with open(path, "w") as f:
        f.write(source.format(python=sys.executable))
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)


def install_fakes():
    os.makedirs(FAKE_BIN, exist_ok=True)
    _install(FAKE_SYSTEMCTL, FAKE_SYSTEMCTL_SOURCE)
    _install(FAKE_SYSTEMD_RUN, FAKE_SYSTEMD_RUN_SOURCE)
    assert shutil.which("systemctl") == FAKE_SYSTEMCTL, shutil.which("systemctl")
    assert shutil.which("systemd-run") == FAKE_SYSTEMD_RUN, shutil.which("systemd-run")


if uf.SYSTEMD:
    install_fakes()               # before the daemon app exists: nothing can reach the real ones

from igorlm import balancer as bal  # noqa: E402
from igorlm import dashboard_api  # noqa: E402
from igorlm import perf_job  # noqa: E402
from igorlm import server  # noqa: E402
from igorlm import service_control as sc  # noqa: E402
from igorlm import settings_client as sclient  # noqa: E402
from igorlm import settings_page as sp  # noqa: E402
import settings_daemon as sd  # noqa: E402
try:
    from igorlm import update_job as uj    # noqa: E402
except ImportError as _exc:                # the red phase: every test fails on its own
    print(f"update_job not importable: {_exc}")
    uj = None

BAL_SRV, BAL_BASE = st.serve(bal.Handler)
os.environ["IGORLM_BALANCER"] = BAL_BASE + "/v1"
server.BALANCER = BAL_BASE + "/v1"
DAEMON = sd.Daemon(server.server)
HOST = DAEMON.host
os.environ["IGORLM_DAEMON_PORT"] = str(DAEMON.port)
UPDATE = "/settings/api/update"
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
       "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main"]
STAGE = tempfile.mkdtemp(prefix="igorlm-dash-update-git-")
STATE_DIR = os.path.join(os.environ["HOME"], ".local", "state", "igorlm")
CHANGING = {"start", "stop", "restart", "kill", "enable", "disable"}


# ---- the fakes' staged state and logs ---------------------------------------------------------
def set_mainpid(pid=None):
    """Whose main process the daemon unit's is: this process (None) or another one. Under the
    fake, the MainPID it answers. Inside a real unit this process IS the unit's main process,
    so "another one" is this process asked about a unit that did not start it."""
    with open(os.path.join(FAKE_DIR, "mainpid"), "w") as f:
        f.write(str(os.getpid() if pid is None else pid))
    if uf.inside():
        os.environ["IGORLM_DAEMON_UNIT"] = DAEMON_UNIT if pid is None else OTHER_UNIT
        assert sc.managed_self().managed is (pid is None), sc.managed_self()


# ---- Windows: the staged clone's launcher is a stand-in, and the run is real ------------------
RUNS_LOG = os.path.join(FAKE_DIR, "update-runs.jsonl")
RELEASE = os.path.join(FAKE_DIR, "let-the-update-runs-end")
# The stand-in `igorlmctl`: one JSON line (its own path, its arguments, its environment), then
# it waits until the test lets it end. It runs in the environment the run was given, which is
# not this suite's, so the two paths it needs are written into it.
LAUNCHER_SOURCE = f"""
import json, os, sys, time
with open({RUNS_LOG!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps({{"launcher": os.path.abspath(__file__), "argv": sys.argv[1:],
                        "env": dict(os.environ)}}) + chr(10))
deadline = time.monotonic() + 600
while not os.path.exists({RELEASE!r}) and time.monotonic() < deadline:
    time.sleep(0.05)
"""
RUN_WAIT_S = 30.0
_running = []                     # the units of the update runs started and not yet ended


def end_runs():
    """Let every update run this suite started end, and wait until none is left (Windows; on
    Linux no run is ever started: the fake systemd-run only records)."""
    if not uf.inside() or not _running:
        return
    with open(RELEASE, "w"):
        pass
    try:
        deadline = time.monotonic() + RUN_WAIT_S
        for unit in _running:
            while sc.transient_status(unit).active:
                assert time.monotonic() < deadline, f"{unit} did not end"
                time.sleep(0.05)
        del _running[:]
    finally:
        os.remove(RELEASE)


def update(dash, body):
    """dash.update(body). On Windows a 202 is a real run: it is noted for end_runs(), and
    this returns once its stand-in launcher has recorded that it started."""
    before = len(_jsonl(RUNS_LOG))
    reply = dash.update(body)
    if reply[0] == 202 and uf.inside():
        _running.append(reply[1]["unit"])
        deadline = time.monotonic() + RUN_WAIT_S
        while len(_jsonl(RUNS_LOG)) <= before:
            assert time.monotonic() < deadline, "the update's run did not start its launcher"
            time.sleep(0.05)
    return reply


def update_runs():
    """The command of each update run since clear_logs(), in order: [launcher, arguments...].
    Linux: the words after `--` of each recorded systemd-run call. Windows: what the staged
    clone's stand-in launcher recorded when the real run started it."""
    if uf.inside():
        # the stand-in's source lies beside the `.cmd` shim the run was given
        return [[os.path.splitext(r["launcher"])[0] + ".cmd", *r["argv"]]
                for r in _jsonl(RUNS_LOG)]
    return [call[call.index("--") + 1:] for call in run_calls()]


def run_environment():
    """The environment the last update run was given: the `--setenv` values of the recorded
    systemd-run call; on Windows the environment its stand-in launcher really had."""
    if uf.inside():
        return _jsonl(RUNS_LOG)[-1]["env"]
    return setenv_of(run_calls()[-1])


def _jsonl(path):
    try:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return []


def run_calls():
    return _jsonl(RUN_LOG)


def systemctl_calls():
    return [c["argv"] for c in _jsonl(SYSTEMCTL_LOG)]


def clear_logs():
    end_runs()
    for path in (RUN_LOG, SYSTEMCTL_LOG, RUNS_LOG):
        with open(path, "w"):
            pass


def changes():
    """The logged systemctl calls that would start, stop or change a unit."""
    return [a for a in systemctl_calls() if CHANGING & set(a)]


def clear_record(state_dir=STATE_DIR):
    for name in (uj.RECORD_FILE, uj.RECORD_FILE + ".bak", uj.LOG_FILE):
        path = os.path.join(state_dir, name)
        if os.path.exists(path):
            os.remove(path)


# ---- a staged checkout behind its upstream (local git only) -----------------------------------
def git(repo, *args):
    r = subprocess.run(GIT + ["-C", repo, *args], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, (args, r.stderr)
    return r.stdout.strip()


def commit(repo, name, subject):
    with open(os.path.join(repo, name), "w") as f:
        f.write(name + "\n")
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", subject)


def staged_behind(n=2):
    """(clone, the commits it lacks as [(sha, subject)], oldest last) — a clone of a staged
    origin, `n` commits behind after a local fetch."""
    base = tempfile.mkdtemp(prefix="pair-", dir=STAGE)
    origin, clone = os.path.join(base, "origin"), os.path.join(base, "clone")
    os.makedirs(origin)
    git(origin, "init", "-q")
    commit(origin, "a.txt", "first")
    subprocess.run(GIT + ["clone", "-q", origin, clone], check=True, capture_output=True,
                   timeout=30)
    for i in range(n):
        commit(origin, f"n{i}.txt", f"feat(x) - new {i}")
    git(clone, "fetch", "-q", "origin")
    if uf.inside():           # the launcher an update of this clone runs: the stand-in
        os.makedirs(os.path.join(clone, "bin"))
        made = standin.program(os.path.join(clone, "bin"), "igorlmctl", LAUNCHER_SOURCE)
        assert made == ctl_fixture.launcher(clone), (made, ctl_fixture.launcher(clone))
    lacks = [tuple(line.split("\t", 1)) for line in
             git(clone, "log", "--format=%h%x09%s", "HEAD..@{u}").splitlines()]
    return clone, lacks


def dashboard(repo, *, delay_s=3600.0, state_dir=None):
    """The real Dashboard for a daemon on `repo` with systemd as its control port (this
    process's pid is the staged MainPID); `delay_s` keeps a queued restart from ever running."""
    ident = dashboard_api.identity("boot-" + os.urandom(4).hex(), repo, git(repo, "rev-parse",
                                                                             "--short", "HEAD"))
    return dashboard_api.Dashboard(ident, lambda: perf_job.Runner("/nonexistent/report.html",
                                                                  ident.boot_id),
                                   dashboard_api.SYSTEMD, lambda: None, delay_s=delay_s,
                                   update_dir=state_dir)


# ---- requests -----------------------------------------------------------------------------------
def request(method, path, host=HOST, **kw):
    return sd.request(DAEMON.port, method, path, host, **kw)


def token():
    import re
    status, _h, body = request("GET", "/settings")
    assert status == 200, status
    m = re.search(rb'name="igorlm-token" content="([^"]+)"', body)
    assert m, "the page embeds the token"
    return m.group(1).decode()


def post(payload, tok=None, host=HOST, origin=None, ctype="application/json", headers=None,
         raw=None, path=UPDATE):
    return request("POST", path, host=host, origin=origin or f"http://{host}", ctype=ctype,
                   token=token() if tok is None else tok,
                   body=raw if raw is not None else json.dumps(payload).encode(),
                   headers=headers)


def no_token_word(reply):
    status, payload = reply
    assert "token" not in json.dumps(payload).lower(), (status, payload)
    return reply


# ---- the tests ----------------------------------------------------------------------------------
def tm9_the_fakes_are_the_systemctl_and_systemd_run_on_path():
    if not uf.SYSTEMD:
        raise fx.Skip("there is no stand-in for the service manager on this system: this "
                      "suite runs inside a real unit (tests/unit_fixture.py run_inside())")
    assert shutil.which("systemctl") == FAKE_SYSTEMCTL, shutil.which("systemctl")
    assert shutil.which("systemd-run") == FAKE_SYSTEMD_RUN, shutil.which("systemd-run")


def t92_the_update_path_is_a_guarded_get_and_post():
    assert sp.ROUTES.get(UPDATE) == "GET POST", sp.ROUTES.get(UPDATE)
    assert UPDATE in sclient.API_ROUTES
    clear_logs()
    clear_record()
    set_mainpid()
    tok = token()
    for method in ("GET", "POST"):
        def send(host=HOST, headers=None, method=method):
            if method == "POST":
                return post({"stash": False}, tok=tok, host=host, headers=headers)
            return request("GET", UPDATE, host=host, headers=headers)
        cases = {"foreign Host": send(host="evil.example:1236"),
                 "X-Forwarded-For": send(headers={"X-Forwarded-For": "127.0.0.1"}),
                 "cross-site": send(headers={"Sec-Fetch-Site": "cross-site"})}
        if method == "POST":
            cases["foreign Origin"] = post({"stash": False}, tok=tok,
                                           origin="http://evil.example")
            cases["no token"] = post({"stash": False}, tok="")
        for label, (status, h, body) in cases.items():
            assert status == 403, (method, label, status, body[:300])
            assert h.get("x-frame-options") == "DENY", (method, label, h)
            said = json.loads(body)["error"]
            assert ("token" in said.lower()) == (label == "no token"), (label, said)
    status, _h, body = post(None, tok=tok, ctype="text/plain", raw=b"stash")
    assert status == 415, (status, body[:300])
    assert update_runs() == [], "a refused request starts nothing"
    assert not os.path.exists(uj.record_path(STATE_DIR)), "and writes no record"


def fr52_with_no_record_get_is_idle_and_runs_nothing():
    clear_logs()
    clear_record()
    status, _h, body = request("GET", UPDATE)
    assert status == 200, (status, body[:300])
    got = json.loads(body)
    assert {k: v for k, v in got.items()
            if k not in ("pending", "fetched_at", "fetch_note", "fetch_error")} \
        == {"state": "idle", "log_tail": "", "refused_reason": None, "changed_files": [],
            "unit": None, "failed_reason": None}, got
    assert isinstance(got["pending"], list), got
    assert update_runs() == [], update_runs()
    assert all(a == ["--user", "show-environment"] for a in systemctl_calls()), \
        "at most the read-only look for an SSH agent"
    assert set(got) >= {"fetched_at", "fetch_note", "fetch_error"}, got


def fr51_a_daemon_systemd_did_not_start_is_refused_over_http():
    clear_logs()
    clear_record()
    set_mainpid(1)                                  # another MainPID: this daemon is unmanaged
    try:
        status, _h, body = post({"stash": False})
    finally:
        set_mainpid()
    assert status == 409, (status, body[:300])
    said = json.loads(body)["error"]
    asked_about = OTHER_UNIT if uf.inside() else DAEMON_UNIT
    assert "not started by " + asked_about in said and "token" not in said.lower(), said
    assert update_runs() == [], "nothing started"


def fr51_a_checkout_with_no_upstream_or_not_behind_is_refused():
    clear_logs()
    clear_record()
    solo = tempfile.mkdtemp(prefix="solo-", dir=STAGE)
    git(solo, "init", "-q")
    commit(solo, "a.txt", "first")
    status, payload = no_token_word(dashboard(solo).update({"stash": False}))
    assert status == 409 and "upstream" in payload["error"], (status, payload)
    current, _lacks = staged_behind(0)
    status, payload = no_token_word(dashboard(current).update({"stash": False}))
    assert status == 409 and "up to date" in payload["error"], (status, payload)
    assert update_runs() == [], "nothing started"
    status, payload = dashboard(current).update({"stash": "yes"})
    assert status == 400 and "stash" in payload["error"], (status, payload)


def fr51_a_pending_restart_or_stop_refuses_the_update():
    clear_logs()
    clear_record()
    set_mainpid()
    clone, _lacks = staged_behind()
    dash = dashboard(clone)
    assert dash.restart()[0] == 202
    status, payload = no_token_word(dash.update({"stash": False}))
    assert status == 409 and payload["error"] == dashboard_api.ALREADY_RESTARTING, payload
    dash = dashboard(clone)
    assert dash.stop()[0] == 202
    status, payload = no_token_word(dash.update({"stash": False}))
    assert status == 409 and payload["error"] == dashboard_api.ALREADY_STOPPING, payload
    assert update_runs() == [] and changes() == [], (update_runs(), changes())


def tm9_an_update_runs_in_a_transient_unit_and_ec51_refuses_restart_and_stop():
    clear_logs()
    clear_record()
    set_mainpid()
    clone, lacks = staged_behind(2)
    dash = dashboard(clone)
    status, payload = no_token_word(update(dash, {"stash": False}))
    assert status == 202 and set(payload) == {"unit"}, (status, payload)
    unit = payload["unit"]
    assert uj.valid_unit(unit), unit
    log = uj.log_path(STATE_DIR)
    if uf.SYSTEMD:
        want = sc.transient_argv(unit, [ctl_fixture.launcher(clone), "update"],
                                 log_path=log, description=uj.DESCRIPTION,
                                 properties=uj.properties(),
                                 env=uj.environment(os.environ.get("PATH", ""),
                                                    os.path.expanduser("~")))
        assert run_calls() == [want[1:]], (run_calls(), want)
        assert "--collect" in want and f"--unit={unit}" in want, want
    else:                     # a real run, in a unit of its own, outside this process's job
        status_now = sc.transient_status(unit)
        assert status_now.active and status_now.error is None, status_now
        assert "inside the caller's job" not in uj.read_record(STATE_DIR).get("message", "")
    assert update_runs() == [[ctl_fixture.launcher(clone), "update"]], update_runs()
    assert uj.read_record(STATE_DIR)["unit"] == unit, uj.read_record(STATE_DIR)
    # FR-52: the unit's status cannot be read (TM-6 refuses it) and the log has not ended.
    # (On Windows the status is read, and says the run is active.)
    got = dash.update_state()
    assert got["state"] == "running" and got["unit"] == unit, got
    assert got["pending"] == [{"sha": s, "subject": t} for s, t in lacks], (got, lacks)
    assert len(got["pending"]) == 2 and got["refused_reason"] is None, got
    assert unit in got["log_tail"], got["log_tail"]
    # A second click, and EC-51: Restart and Stop while it runs.
    status, payload = no_token_word(dash.update({"stash": False}))
    assert status == 409 and payload["error"] == dashboard_api.UPDATE_RUNNING, payload
    assert dashboard_api.UPDATE_RUNNING == "an update is running"
    for action in (dash.restart, dash.stop, dash.stop_all):
        status, payload = no_token_word(action())
        assert status == 409 and payload["error"] == "an update is running", (action, payload)
    home = dash.home()
    assert home["power"]["stop"] == {"available": False, "reason": "an update is running",
                                     "pending": False, "error": None}, home["power"]
    assert len(update_runs()) == 1 and changes() == [], (update_runs(), changes())


def fr52_a_new_daemon_after_the_restart_reads_done_and_frees_restart():
    # Carries on from the run above: the update restarted IgorLM, so a new process reads it.
    end_runs()                # Windows: the real run has ended, as it has once it wrote this
    rec = uj.read_record(STATE_DIR)
    assert rec and rec.get("final") is None, rec
    log = uj.log_path(STATE_DIR)
    with open(log, "a", encoding="utf-8", newline="\n") as f:   # as igorlmctl writes its lines
        f.write("  restarting units\n  updated (was 3245479)\n")
    clone = os.path.dirname(os.path.dirname(rec["command"][0]))
    after = dashboard(clone)
    got = after.update_state()
    assert got["state"] == "done" and got["unit"] == rec["unit"], got
    assert got["log_tail"].endswith("  updated (was 3245479)"), got["log_tail"]
    assert uj.read_record(STATE_DIR)["final"] == {"state": "done"}, "the outcome is kept"
    clear_logs()
    assert after.update_state()["state"] == "done"
    assert not [a for a in systemctl_calls() if rec["unit"] + ".service" in a], \
        "a settled run is not asked about again"
    assert after.home()["power"]["stop"]["available"] is True


def fr52_a_refusal_shows_the_files_and_stash_runs_update_stash():
    clear_logs()
    clear_record()
    set_mainpid()
    clone, _lacks = staged_behind(1)
    dash = dashboard(clone)
    assert update(dash, {"stash": False})[0] == 202
    end_runs()                # Windows: the real run has ended, as it has once it refused
    with open(uj.log_path(STATE_DIR), "a", encoding="utf-8", newline="\n") as f:
        f.write(f"── update ({clone})\n"
                "  REFUSING: you have local changes that a pull could clobber:\n"
                "     M igorlm/settings_page.py\n"
                "    ?? laptop-notes.txt\n"
                "  either send them back   : igorlmctl contribute -m 'what changed'\n"
                "  or set them aside first : igorlmctl update --stash\n")
    got = dash.update_state()
    assert got["state"] == "refused", got
    assert got["refused_reason"] == "you have local changes that a pull could clobber", got
    assert got["changed_files"] == ["igorlm/settings_page.py", "laptop-notes.txt"], got
    status, payload = no_token_word(update(dash, {"stash": True}))
    assert status == 202, (status, payload)
    last = update_runs()[-1]
    assert last == [ctl_fixture.launcher(clone), "update", "--stash"], last
    assert dash.update_state()["state"] == "running", "the new run's log starts afresh"


def fr51_a_log_that_cannot_be_written_is_503():
    clear_logs()
    set_mainpid()
    clone, _lacks = staged_behind(1)
    blocked = os.path.join(STAGE, "state-is-a-file")
    with open(blocked, "w") as f:
        f.write("not a directory\n")
    status, payload = no_token_word(dashboard(clone, state_dir=blocked).update({"stash": False}))
    assert status == 503 and payload["error"], (status, payload)
    assert update_runs() == [], "nothing started"


# ---- the SSH agent, the fetch note, and Check for updates ---------------------------------------
CHECK = "/settings/api/update/check"
SSH_ORIGIN = "ssh://git.example.invalid/owner/IgorLM.git"     # never contacted: nothing fetches


def setenv_of(argv):
    return {a.split("=", 2)[1]: a.split("=", 2)[2] for a in argv if a.startswith("--setenv=")}


def with_agent(sock):
    """Set (or, with None, unset) this process's SSH_AUTH_SOCK and SSH_AGENT_PID: the daemon's
    own environment, the fallback when the user manager has no agent (TM-6 refuses
    `show-environment`, so the manager's environment reads as unknown here)."""
    for key in ("SSH_AUTH_SOCK", "SSH_AGENT_PID"):
        os.environ.pop(key, None)
    if sock:
        os.environ.update({"SSH_AUTH_SOCK": sock, "SSH_AGENT_PID": "4242"})


def fetch_the_update_unit_gets_the_ssh_agent():
    clear_logs()
    clear_record()
    set_mainpid()
    clone, _lacks = staged_behind(1)
    git(clone, "remote", "set-url", "origin", SSH_ORIGIN)
    saved = os.environ.get("SSH_AUTH_SOCK"), os.environ.get("SSH_AGENT_PID")
    try:
        with_agent("/run/user/1000/test-agent.sock")
        dash = dashboard(clone)
        assert update(dash, {"stash": False})[0] == 202
        env = run_environment()
        # (a variable set to nothing does not reach a Windows program: there it is absent)
        assert env.get("GIT_ASKPASS", "") == "" and env["GIT_TERMINAL_PROMPT"] == "0", env
        assert uf.inside() or "GIT_ASKPASS" in env, env
        assert "GIT_SSH_COMMAND" not in env, env
        assert env["SSH_AUTH_SOCK"] == "/run/user/1000/test-agent.sock", env
        assert env["SSH_AGENT_PID"] == "4242", env
        got = dash.update_state()
        assert got["fetch_note"] is None, "an agent: no note"
        if uf.SYSTEMD:
            assert ["--user", "show-environment"] in systemctl_calls(), \
                "the user manager's environment is asked first"
    finally:
        with_agent(None)
        if saved[0]:
            os.environ["SSH_AUTH_SOCK"] = saved[0]
        if saved[1]:
            os.environ["SSH_AGENT_PID"] = saved[1]


def fetch_with_no_agent_the_log_and_the_answer_say_so():
    if uf.inside() and "SSH_AUTH_SOCK" in sc.manager_environment()[0]:
        raise fx.Skip("this user's logon environment names an SSH agent, which every update "
                      "run is given: 'no agent' cannot be staged for a real run here (under "
                      "the stand-in for systemctl the manager's environment reads as unknown)")
    clear_logs()
    clear_record()
    set_mainpid()
    clone, _lacks = staged_behind(1)
    git(clone, "remote", "set-url", "origin", SSH_ORIGIN)
    saved = os.environ.get("SSH_AUTH_SOCK"), os.environ.get("SSH_AGENT_PID")
    try:
        with_agent(None)
        dash = dashboard(clone)
        idle_note = dash.update_state()["fetch_note"]
        assert idle_note and idle_note.startswith(
            "may not reach origin (no SSH agent in IgorLM's environment): the update stops "
            "if its fetch cannot reach origin (last fetched "), idle_note    # RT-12
        assert update(dash, {"stash": False})[0] == 202
        assert "SSH_AUTH_SOCK" not in run_environment()
        got = dash.update_state()
        assert got["fetch_note"] == idle_note, got
        assert idle_note in got["log_tail"], got["log_tail"]
        stamp = got["fetched_at"]
        assert isinstance(stamp, float) and abs(stamp - time.time()) < 600, got
    finally:
        if saved[0]:
            os.environ["SSH_AUTH_SOCK"] = saved[0]
        if saved[1]:
            os.environ["SSH_AGENT_PID"] = saved[1]


def check_the_route_is_a_guarded_post():
    assert sp.ROUTES.get(CHECK) == "POST", sp.ROUTES.get(CHECK)
    assert CHECK in sclient.API_ROUTES
    tok = token()
    cases = {"foreign Host": post({}, tok=tok, host="evil.example:1236", path=CHECK),
             "X-Forwarded-For": post({}, tok=tok, headers={"X-Forwarded-For": "127.0.0.1"},
                                     path=CHECK),
             "cross-site": post({}, tok=tok, headers={"Sec-Fetch-Site": "cross-site"},
                                path=CHECK),
             "foreign Origin": post({}, tok=tok, origin="http://evil.example", path=CHECK),
             "no token": post({}, tok="", path=CHECK)}
    for label, (status, _h, body) in cases.items():
        assert status == 403, (label, status, body[:300])
    status, _h, body = post(None, tok=tok, ctype="text/plain", raw=b"x", path=CHECK)
    assert status == 415, (status, body[:300])
    # No valid POST here: the staged daemon's checkout is this repository, whose origin is a
    # real remote, and a check fetches it. The handler is tested on staged repositories below.


def check_fetches_origin_and_answers_the_fresh_pending_list():
    clear_logs()
    clear_record()
    clone, lacks = staged_behind(1)
    origin = git(clone, "remote", "get-url", "origin")
    commit(origin, "later.txt", "feat(x) - fetched by the check")
    dash = dashboard(clone)
    assert len(dash.update_state()["pending"]) == 1, "before the check: the last fetch's view"
    status, payload = no_token_word(dash.check_updates({}))
    assert status == 200 and set(payload) == {"pending", "behind", "fetched_at"}, payload
    assert payload["behind"] == 2 and len(payload["pending"]) == 2, payload
    assert payload["pending"][0]["subject"] == "feat(x) - fetched by the check", payload
    assert abs(payload["fetched_at"] - time.time()) < 60, payload
    assert dash.update_state()["fetched_at"] == payload["fetched_at"]
    assert update_runs() == [] and changes() == [], "a check starts and restarts nothing"


def check_a_failed_fetch_is_503_with_gits_reason():
    clone, _lacks = staged_behind(1)
    git(clone, "remote", "set-url", "origin", os.path.join(STAGE, "gone.git"))
    status, payload = no_token_word(dashboard(clone).check_updates({}))
    assert status == 503 and payload["error"] and "\n" not in payload["error"], payload
    assert "does not appear to be a git repository" in payload["error"], payload
    assert "and the repository exists." not in payload["error"], payload


def rt10_a_failed_check_is_remembered_until_a_check_works():
    clear_logs()
    clear_record()
    set_mainpid()
    clone, _lacks = staged_behind(0)                    # current as of a fetch just now
    origin = git(clone, "remote", "get-url", "origin")
    dash = dashboard(clone)
    assert dash.update_state()["fetch_error"] is None, "a good fetch: no error"
    git(clone, "remote", "set-url", "origin", os.path.join(STAGE, "gone-rt10.git"))
    status, payload = no_token_word(dash.check_updates({}))
    reason = payload.get("error")
    assert status == 503 and reason and "does not appear to be a git repository" in reason, \
        payload
    got = dash.update_state()
    assert got["fetch_error"] == reason, got
    assert got["fetched_at"] is None or abs(got["fetched_at"] - time.time()) > 600, \
        ("the failed attempt is not a fetch", got)
    status, payload = no_token_word(dash.update({"stash": False}))         # EC-9
    assert status == 409 and "up to date" in payload["error"] and \
        payload["error"].endswith("; the last fetch failed: " + reason), payload
    restarted = dashboard(clone).update_state()                              # EC-10
    assert restarted["fetch_error"] == dashboard_api.FETCH_FAILED_TEXT == \
        "the last fetch of origin failed", restarted
    git(clone, "remote", "set-url", "origin", origin)
    status, payload = no_token_word(dash.check_updates({}))
    assert status == 200, payload
    got = dash.update_state()
    assert got["fetch_error"] is None and abs(got["fetched_at"] - time.time()) < 60, got
    assert dashboard(clone).update_state()["fetch_error"] is None
    assert update_runs() == [] and changes() == [], "a check starts and restarts nothing"


def check_and_update_never_overlap():
    clear_logs()
    clear_record()
    set_mainpid()
    clone, _lacks = staged_behind(1)
    dash = dashboard(clone)
    assert dash._check_lock.acquire(blocking=False)     # a check in progress (its fetch)
    try:
        status, payload = no_token_word(dash.update({"stash": False}))
        assert status == 409 and payload["error"] == dashboard_api.CHECK_RUNNING, payload
        status, payload = no_token_word(dash.check_updates({}))
        assert status == 409 and payload["error"] == dashboard_api.CHECK_RUNNING, payload
    finally:
        dash._check_lock.release()
    assert update_runs() == [], "no update started during the check"
    assert dash._updater.claim()                        # an update being started (the gate's L1)
    try:
        status, payload = no_token_word(dash.check_updates({}))
        assert status == 409 and payload["error"] == dashboard_api.UPDATE_RUNNING, payload
    finally:
        dash._updater.release()


def check_is_refused_while_an_update_runs():
    clear_logs()
    clear_record()
    set_mainpid()
    clone, _lacks = staged_behind(1)
    dash = dashboard(clone)
    assert update(dash, {"stash": False})[0] == 202
    status, payload = no_token_word(dash.check_updates({}))
    assert status == 409 and payload["error"] == dashboard_api.UPDATE_RUNNING, payload
    end_runs()
    clear_record()


TESTS = [tm9_the_fakes_are_the_systemctl_and_systemd_run_on_path,
         t92_the_update_path_is_a_guarded_get_and_post,
         fr52_with_no_record_get_is_idle_and_runs_nothing,
         fr51_a_daemon_systemd_did_not_start_is_refused_over_http,
         fr51_a_checkout_with_no_upstream_or_not_behind_is_refused,
         fr51_a_pending_restart_or_stop_refuses_the_update,
         tm9_an_update_runs_in_a_transient_unit_and_ec51_refuses_restart_and_stop,
         fr52_a_new_daemon_after_the_restart_reads_done_and_frees_restart,
         fr52_a_refusal_shows_the_files_and_stash_runs_update_stash,
         fr51_a_log_that_cannot_be_written_is_503,
         fetch_the_update_unit_gets_the_ssh_agent,
         fetch_with_no_agent_the_log_and_the_answer_say_so,
         check_the_route_is_a_guarded_post,
         check_fetches_origin_and_answers_the_fresh_pending_list,
         check_a_failed_fetch_is_503_with_gits_reason,
         rt10_a_failed_check_is_remembered_until_a_check_works,
         check_and_update_never_overlap,
         check_is_refused_while_an_update_runs]

if __name__ == "__main__":
    fx.run(TESTS, cleanup=(end_runs, DAEMON.stop, BAL_SRV.shutdown,
                           lambda: shutil.rmtree(FAKE_DIR, True),
                           lambda: shutil.rmtree(STAGE, True)))
