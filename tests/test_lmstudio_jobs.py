#!/usr/bin/env python3
"""Tests for igorlm/lmstudio_jobs.py, the LM Studio management job and its maintenance hold
(plan feature_lmstudio_management, Phase 2: Tasks 2.2-2.4; T-24's runner half, T-26's file
half, T-37, T-38, TM-1, TM-2, TM-3, EC-5, EC-6, EC-7, EC-8, EC-15, EC-16, EC-17, IT-7's wait).

The job: one per machine (a lifetime flock and a persisted record), a table-driven state
machine waiting-idle -> holding -> running -> restarting -> reloading -> verifying -> done, the
hold file that makes the healer's launch_plan answer "held", long verbs in a launcher with a
bound (a transient systemd unit on Linux, a process group elsewhere and in these tests), and
the one restart-and-reload sequence: hold, quit, the step, release, launch, kick, verify.

MOCKING (RULE 5), exactly the three the user approved on 2026-11-22, and TM-C1:
  * TM-1 (a fake `lms`): t_tm1_. A stand-in program in a temp dir (tests/standin.py: started
    by path on Linux and on Windows), named by the lms_bin port, that records its argv and
    answers like `lms daemon update` would; the real lms is never run.
  * TM-2 (a stand-in LM Studio process): t_tm2_. A harmless sleeping process (this
    interpreter); the quit port ends it and the launch port starts a new one. Where the
    system lets a running program's file be deleted (Linux: /proc then shows " (deleted)",
    as dashboard TM-8) the stand-in is a copy of the interpreter at a temp path, deleted
    while it runs, and restart_needed() is asserted on what the system reports.
  * TM-3 (a fake LM Studio HTTP server): t_tm3_. A loopback http.server answering
    /api/v1/models, first with no loaded instance, then with one.
  * TM-C1 (APPROVED 2026-11-24, feature_igorlm_bench Phase C2): tmc1_. The bench session job
    kind through the real Runner, its ports (and the session's prepare/unload_chat/load/restore/
    diffs ports) as in-test lambdas over _ports(); the route's Service over the same Runner.
  * RTM-02 (APPROVED 2026-11-27, bug_bench_host_ram_and_dead_session, extends TM-C1): rtm02_.
    TM-C1's Service and session lambdas, the precheck the real refusal() over facts carrying a
    meminfo text (this incident's host): begin is refused before any unload, no hold written.
feature_shared_lmstudio_keeper Phase 6's T-K40 (the maintenance window record) adds no double:
real files in a temp dir, the clock passed in.
bug_keeper_lease_laptop_lows adds t_standing_window_is_open_or_still_to_come, with no double.
feature_shared_lmstudio_keeper Phase 4 adds no double: the L1 gate test passes a plain
lms_gate port (and an lms_bin that does not exist), the contention and notice tests use TM-C1's
session lambdas and a plain `others`/`log` port on the route's Service.
Everything else is real: the runner, its flock, its record and hold files in temp state dirs,
real sleeping children for the bound (T-38), and plain functions as the other ports. No
systemd-run, no systemctl, no LM Studio, no live port.

The long verbs these tests run are this interpreter with a one-line program (_py, _sleep):
the same command on Linux and on Windows, where there is no `sh` or `sleep` to start. A
child that must be shown gone records its pid in a file, and the test asks the host layer
whether that process still runs (hostprocs.running_since): the same question on both.
WT-1..WT-3 run the service manager's launcher (TransientLauncher) for real where this host's
manager can be driven from a test: on Windows, with throwaway units named IgorLM-test-...
(tests/service_fixture.py); on Linux they are skipped, saying why (a transient systemd unit
of the developer's own user manager is tests/live_*'s business, as before).

Run: python3 tests/test_lmstudio_jobs.py (from the repo root)
"""
import copy
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import standin  # noqa: E402
from igorlm import lmstudio  # noqa: E402
from igorlm import lmstudio_app  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
try:
    from igorlm import lmstudio_jobs as lj  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"lmstudio_jobs not importable: {_exc}")
    lj = None

FAST = {"poll_s": 0.05, "quiet_s": 0.2, "idle_wait_s": 5.0, "verify_s": 3.0, "hold_s": 60.0,
        "limit_s": 10.0}
BUSY = {"inflight_local": 2}


def _py(source, *args):
    """A long verb's argv: this interpreter running `source` (no shell on either system)."""
    return (sys.executable, "-c", source, *map(str, args))


def _sleep(seconds):
    return _py("import sys, time; time.sleep(float(sys.argv[1]))", seconds)


# A leader with a stubborn member (T-38, H1): it writes its pid to argv[1] and starts a child
# that ignores SIGTERM, writes its own pid to argv[2] and sleeps; the leader waits for it.
STUBBORN = """
import os, signal, subprocess, sys, time
if sys.argv[3:] == ["child"]:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with open(sys.argv[2], "w") as f:
        f.write(str(os.getpid()))
    time.sleep(60)
else:
    with open(sys.argv[1], "w") as f:
        f.write(str(os.getpid()))
    subprocess.call([sys.executable, __file__, sys.argv[1], sys.argv[2], "child"])
"""


def _stubborn(d):
    """(argv, the leader's pid file, the child's pid file) of a STUBBORN verb under `d`."""
    script = os.path.join(d, "stubborn.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(STUBBORN)
    verb, child = os.path.join(d, "verb.pid"), os.path.join(d, "child.pid")
    return (sys.executable, script, verb, child), verb, child


def _pid_in(path, timeout=10.0):
    """The pid a stand-in wrote to `path`, waited for."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with open(path) as f:
                text = f.read().strip()
            if text:
                return int(text)
        except OSError:
            pass
        time.sleep(0.02)
    raise AssertionError(f"no pid was written to {path}")


def _gone(pid, timeout=5.0):
    """Whether `pid` stops running within `timeout` (a process that has exited but was not
    collected yet is gone too)."""
    deadline = time.monotonic() + timeout
    while hostprocs.running_since(pid) is not None and time.monotonic() < deadline:
        time.sleep(0.02)
    return hostprocs.running_since(pid) is None


def _private(path):
    """The file is this user's alone, where the system keeps permission bits."""
    return not hostfiles.MODES_ENFORCED or stat.S_IMODE(os.stat(path).st_mode) == 0o600


class Calls:
    """The order the restart ports were called in, and what the hold said at each call."""

    def __init__(self, state_dir):
        self.state_dir = state_dir
        self.seen = []

    def note(self, name, result=(True, "ok")):
        held = lj.active_hold(self.state_dir, time.time()) is not None
        self.seen.append((name, held))
        return result


def _restart(calls, running=lambda: True, launch=(True, "LM Studio's API answers"),
             checks=None, quit_result=(True, "quit")):
    return lj.RestartPorts(
        running=running,
        quit=lambda: calls.note("quit", quit_result),
        unload=lambda: calls.note("unload"),
        launch=lambda: calls.note("launch", launch),
        kick=lambda: calls.note("kick", None),
        checks=checks or (lambda: [calls.note("verify")]))


def _ports(state_dir, snapshot=lambda: {}, calls=None, launcher=None, lms_bin="lms",
           wake=True, applies=True, lms_calls=None, **restart):
    calls = calls or Calls(state_dir)

    def lms(*args, timeout):
        if lms_calls is None:
            raise AssertionError(f"no lms call expected here: {args}")
        lms_calls.append(args)
        return 0, "ok"
    return lj.Ports(state_dir=lambda: state_dir, snapshot=snapshot, wake_gate_on=lambda: wake,
                    applies=lambda: applies, lms=lms, lms_bin=lambda: lms_bin,
                    launcher=launcher or lj.LocalLauncher(), restart=_restart(calls, **restart))


def _done(runner, timeout=10):
    assert runner.wait(timeout), "the job did not end in time"
    return runner.job()


# ---- the hold (Task 2.2, T-26's file half, EC-6) ----------------------------------------------
def t26_the_hold_file_live_expired_corrupt_and_released():
    with tempfile.TemporaryDirectory() as d:
        now = time.time()
        assert lj.active_hold(d, now) is None
        lj.write_hold(d, "updating LM Studio", "job1", now + 60)
        hold = lj.active_hold(d, now)
        assert hold["reason"] == "updating LM Studio" and hold["job"] == "job1", hold
        assert _private(os.path.join(d, lj.HOLD_FILE))
        assert lj.active_hold(d, now + 61) is None, "an expired hold is ignored"
        lj.release_hold(d, "another-job")
        assert lj.active_hold(d, now) is not None, "only its own job releases a hold"
        lj.release_hold(d, "job1")
        assert lj.active_hold(d, now) is None and not os.path.exists(
            os.path.join(d, lj.HOLD_FILE))
        for body in ("{nope", "[]", json.dumps({"until": "soon", "reason": "x"}),
                     json.dumps({"reason": "x"})):
            with open(os.path.join(d, lj.HOLD_FILE), "w") as f:
                f.write(body)
            assert lj.active_hold(d, now) is None, body


def ec6_a_stale_hold_is_named_once_by_doctor_then_removed():
    with tempfile.TemporaryDirectory() as d:
        now = time.time()
        assert lj.hold_doctor_lines(d, now) == []
        lj.write_hold(d, "restarting LM Studio", "job1", now + 60)
        live = lj.hold_doctor_lines(d, now)
        assert len(live) == 1 and "HELD" in live[0] and "restarting" in live[0], live
        stale = lj.hold_doctor_lines(d, now + 120)
        assert len(stale) == 1 and "stale" in stale[0], stale
        assert lj.hold_doctor_lines(d, now + 121) == [], "named once"


def t25_launch_plan_answers_held_before_backoff():
    """T-25 (FR-15), the pure half: a held fact stops the healer and A1 alike; the hold rule
    comes right after not-applicable, so it precedes not-installed, disabled and backoff."""
    F = lmstudio.LaunchFacts
    base = F(kind="desktop-app", applies=True, running=False, api_up=False, session_ok=True,
             autostart=True, due=True, next_at=0.0)
    assert lmstudio.launch_plan(base) == "launch-app"
    held = base._replace(held="updating LM Studio")
    assert lmstudio.launch_plan(held) == "held"
    assert lmstudio.launch_plan(held._replace(due=False, next_at=99.0)) == "held"
    assert lmstudio.launch_plan(held._replace(kind=None)) == "held"
    assert lmstudio.launch_plan(held._replace(applies=False)) == "not-applicable"
    assert lmstudio.launch_plan(held._replace(api_up=True)) == "none"
    detail = lmstudio.plan_detail("held", {}, 0.0, "/h", "updating LM Studio")
    assert "being updated by IgorLM (updating LM Studio)" in detail, detail
    assert "back shortly" in detail, detail
    assert F().held is None, "the default is not held"


# ---- the runner ---------------------------------------------------------------------------------
def t37_one_job_per_machine():
    """T-37 (NFR-3): a second start while the flock is held is refused, from this Runner and
    from another one on the same state dir (another process)."""
    with tempfile.TemporaryDirectory() as d:
        r = lj.Runner(_ports(d, snapshot=lambda: BUSY), **FAST)
        r.start(lj.Spec("M6", "Restart LM Studio", restart=True), lj.WHEN_IDLE)
        assert r.job()["state"] == lj.WAITING_IDLE
        other = lj.Runner(_ports(d), **FAST)
        for runner in (r, other):
            try:
                runner.start(lj.Spec("M6", "Restart LM Studio", restart=True), lj.WHEN_IDLE)
            except lj.Refused as e:
                assert "a job runs" in str(e) or "already" in str(e), e
            else:
                raise AssertionError("a second job started")
        r.stop()
        job = _done(r)
        assert job["state"] == lj.INTERRUPTED, job


def t24_now_is_refused_busy_with_the_reasons_and_writes_nothing():
    """T-24, the runner half (FR-14): "Now" while busy is refused with the reasons; no record
    and no lock are left. (The dialog's setup_actions half joins in Phase 3.)"""
    with tempfile.TemporaryDirectory() as d:
        r = lj.Runner(_ports(d, snapshot=lambda: {"inflight_local": 2, "vision_busy": True}),
                      **FAST)
        try:
            r.start(lj.Spec("M6", "Restart LM Studio", restart=True), lj.NOW)
        except lj.Refused as e:
            assert "busy" in str(e) and "2 calls" in str(e) and "vision" in str(e), e
        else:
            raise AssertionError("Now ran while busy")
        assert r.job() is None and lj.read_record(d) is None


def ec8_view_only_and_wake_gate_off_are_refused_before_any_port():
    """EC-8 (FR-15) and T-28's runner half (FR-18)."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        for kw, text in (({"wake": False}, "IGORLM_LMS_WAKE_GATE"),
                         ({"applies": False}, "view-only")):
            r = lj.Runner(_ports(d, calls=calls, **kw), **FAST)
            try:
                r.start(lj.Spec("M6", "Restart LM Studio", restart=True), lj.NOW)
            except lj.Refused as e:
                assert text in str(e), e
            else:
                raise AssertionError(f"started with {kw}")
        assert calls.seen == [] and lj.read_record(d) is None


def t_refuses_an_elevating_argv():
    """NFR-7: the runner never runs sudo, pkexec, doas, su or runas, whatever a spec says."""
    with tempfile.TemporaryDirectory() as d:
        r = lj.Runner(_ports(d), **FAST)
        for argv in (("sudo", "apt", "install", "./x.deb"), ("/usr/bin/pkexec", "x"),
                     ("doas", "x"), ("su", "-c", "x"), ("runas", "x")):
            try:
                r.start(lj.Spec("X", "x", argv=argv, long=True, disruptive=False), lj.NOW)
            except lj.Refused as e:
                assert "elevat" in str(e), e
            else:
                raise AssertionError(argv)


def it7_when_idle_waits_for_a_quiet_window_then_runs():
    """IT-7's wait (FR-14, D-M6) and EC-7: busy samples keep it waiting; it runs within a poll
    of a whole quiet window."""
    with tempfile.TemporaryDirectory() as d:
        busy = {"on": True}
        calls = Calls(d)
        r = lj.Runner(_ports(d, calls=calls, snapshot=lambda: (
            {"catalog_job_running": True} if busy["on"] else {})), **FAST)
        r.start(lj.Spec("M6", "Restart LM Studio", restart=True, reload=True), lj.WHEN_IDLE)
        time.sleep(0.5)
        job = r.job()
        assert job["state"] == lj.WAITING_IDLE and calls.seen == [], (job, calls.seen)
        assert any("catalog" in b for b in job["busy"]), job
        t0 = time.monotonic()
        busy["on"] = False
        job = _done(r)
        assert job["state"] == lj.DONE, job
        assert time.monotonic() - t0 < FAST["quiet_s"] + 1.0
        assert [n for n, _h in calls.seen] == ["quit", "launch", "kick", "verify"], calls.seen


def t_idle_wait_is_bounded():
    with tempfile.TemporaryDirectory() as d:
        r = lj.Runner(_ports(d, snapshot=lambda: BUSY), **dict(FAST, idle_wait_s=0.3))
        r.start(lj.Spec("M6", "Restart LM Studio", restart=True), lj.WHEN_IDLE)
        job = _done(r)
        assert job["state"] == lj.FAILED and "idle" in job["error"], job
        assert lj.active_hold(d, time.time()) is None, "nothing was held"


def t38_a_long_verb_past_its_bound_kills_its_process_group():
    """T-38 (NFR-4): a sleeping child (under the launcher's wrapper) past the bound:
    failed(timeout), and no process of its tree is left: not the wrapper (the handle), not
    the verb, not the child the verb started."""
    with tempfile.TemporaryDirectory() as d:
        launcher = lj.LocalLauncher()
        r = lj.Runner(_ports(d, launcher=launcher), **dict(FAST, limit_s=1.5))
        argv, verb, child = _stubborn(d)
        r.start(lj.Spec("X", "a long verb", argv=argv, long=True, disruptive=False), lj.NOW)
        pids = [_pid_in(verb), _pid_in(child)]
        job = _done(r, 20)
        assert job["state"] == lj.FAILED and job["error"].startswith("timeout"), job
        for pid in (int(job["handle"]), *pids):
            assert _gone(pid), f"process {pid} of the verb's tree is still alive"


def ec17_a_long_verb_that_succeeds_with_nothing_to_restart_is_done():
    with tempfile.TemporaryDirectory() as d:
        r = lj.Runner(_ports(d), **FAST)
        r.start(lj.Spec("X", "say", argv=_py("print('already up to date')"), long=True,
                        disruptive=False), lj.NOW)
        job = _done(r)
        assert job["state"] == lj.DONE and "already up to date" in job["log_tail"], job
        r.start(lj.Spec("X", "fail", argv=_py("import sys; print('boom'); sys.exit(3)"),
                        long=True, disruptive=False), lj.NOW)
        job = _done(r)
        assert job["state"] == lj.FAILED and "exit 3" in job["error"], job
        assert "boom" in job["log_tail"], job


def t_quick_verbs_go_through_the_lms_port():
    with tempfile.TemporaryDirectory() as d:
        seen = []
        r = lj.Runner(_ports(d, lms_calls=seen), **FAST)
        r.start(lj.Spec("M1", "Check for runtime updates", argv=("lms", "runtime", "get",
                                                                 "--list"),
                        disruptive=False), lj.NOW)
        assert _done(r)["state"] == lj.DONE
        assert seen == [("runtime", "get", "--list")], seen


def t_tm1_a_long_lms_verb_runs_the_lms_binary_the_port_names():
    """TM-1 (approved 2026-11-22): a fake `lms` (a stand-in program in a temp dir) stands in
    for `lms daemon update`; it records its argv. The real lms is never run."""
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "bin"))
        record = os.path.join(d, "argv.txt")
        fake = standin.program(os.path.join(d, "bin"), "lms", (
            "import sys\n"
            f"open({record!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
            "print('llmster is already up to date')\n"))
        state = os.path.join(d, "state")
        r = lj.Runner(_ports(state, lms_bin=fake), **FAST)
        r.start(lj.Spec("M5", "Update LM Studio", argv=("lms", "daemon", "update"), long=True,
                        disruptive=False), lj.NOW)
        job = _done(r)
        assert job["state"] == lj.DONE, job
        with open(record) as f:
            assert f.read().split() == ["daemon", "update"]
        assert "already up to date" in job["log_tail"], job


STANDIN_APP = "import time; time.sleep(300)"


def _standin(d):
    """TM-2: a stand-in app process. Returns (process, exe).

    Linux: `exe` is a copy of this interpreter's binary at a temp path (a copy runs on its
    own there), started and waited for until /proc names it, so the caller can delete it
    while it runs and /proc then says " (deleted)" (as dashboard TM-8). Windows: a running
    program's file cannot be deleted, and python.exe does not start without the files
    beside it, so the stand-in is the interpreter itself and `exe` is None: the "replaced on
    disk" fact has no stand-in there (tests/test_lmstudio_app.py's t18 covers the rule)."""
    if WINDOWS:
        return subprocess.Popen([sys.executable, "-c", STANDIN_APP], stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL), None
    exe = os.path.join(d, "LM-Studio", "lm-studio")
    os.makedirs(os.path.dirname(exe), exist_ok=True)
    shutil.copy(os.path.realpath(sys.executable), exe)
    proc = subprocess.Popen([exe, "-c", STANDIN_APP], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and hostprocs.exe(proc.pid) != exe:
        time.sleep(0.02)
    return proc, exe


def t_tm2_restart_and_reload_holds_quits_releases_launches_kicks_and_verifies_in_order():
    """TM-2 (approved 2026-11-22; FR-11, FR-15, FR-16, Task 2.4): a stand-in app (_standin:
    its exe replaced on disk where the system allows that); Quit runs while the hold is
    live, the hold is released before the launch, then the kick and the verify; launch_plan
    answers "held" while the hold is live."""
    with tempfile.TemporaryDirectory() as d:
        state = os.path.join(d, "state")
        proc, exe = _standin(d)
        apps = {"proc": proc}
        try:
            if exe is not None:
                os.unlink(exe)
                assert lmstudio_app.restart_needed([hostprocs.exe(proc.pid)], exe)
            calls = Calls(state)
            plans = []

            def quit_app():
                plans.append(lmstudio.launch_plan(lmstudio.LaunchFacts(
                    kind="desktop-app", running=False,
                    held=(lj.active_hold(state, time.time()) or {}).get("reason"))))
                apps["proc"].terminate()
                apps["proc"].wait(5)
                return calls.note("quit")

            def launch():
                apps["proc"], _exe = _standin(d)
                return calls.note("launch")

            ports = _ports(state, calls=calls, running=lambda: apps["proc"].poll() is None)
            ports = ports._replace(restart=ports.restart._replace(quit=quit_app, launch=launch))
            r = lj.Runner(ports, **FAST)
            r.start(lj.Spec("M6", "Restart LM Studio onto the new version", restart=True,
                            reload=True), lj.NOW)
            job = _done(r)
            assert job["state"] == lj.DONE, job
            assert calls.seen == [("quit", True), ("launch", False), ("kick", False),
                                  ("verify", False)], calls.seen
            assert plans == ["held"], plans
            assert proc.poll() is not None, "the old stand-in was quit"
            assert apps["proc"].poll() is None, "a new one runs"
            assert lj.active_hold(state, time.time()) is None
        finally:
            for p in (proc, apps["proc"]):
                if p.poll() is None:
                    p.kill()
                    p.wait(5)


def ec15_a_restart_with_lm_studio_not_running_is_a_plain_launch():
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r = lj.Runner(_ports(d, calls=calls, running=lambda: False), **FAST)
        r.start(lj.Spec("M6", "Restart LM Studio", restart=True, reload=True), lj.NOW)
        assert _done(r)["state"] == lj.DONE
        assert [n for n, _h in calls.seen] == ["launch", "kick", "verify"], calls.seen


def ec16_a_launch_that_fails_ends_failed_with_the_hold_released():
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r = lj.Runner(_ports(d, calls=calls, launch=(False, "backing off")), **FAST)
        r.start(lj.Spec("M6", "Restart LM Studio", restart=True, reload=True), lj.NOW)
        job = _done(r)
        assert job["state"] == lj.FAILED and "backing off" in job["error"], job
        assert lj.active_hold(d, time.time()) is None
        calls2 = Calls(d)
        r2 = lj.Runner(_ports(d, calls=calls2, quit_result=(False, "SIGKILL refused")), **FAST)
        r2.start(lj.Spec("M6", "Restart LM Studio", restart=True), lj.NOW)
        job = _done(r2)
        assert job["state"] == lj.FAILED and "SIGKILL refused" in job["error"], job
        assert lj.active_hold(d, time.time()) is None, "a failed quit releases the hold"


class _FakeLMStudio(BaseHTTPRequestHandler):
    """TM-3: /api/v1/models with the approved model, loaded once `loaded` is set."""
    loaded = threading.Event()

    def do_GET(self):  # noqa: N802 - http.server's name
        if self.path != "/api/v1/models":
            self.send_error(404)
            return
        inst = [{"id": "qwen3.6-35b-a3b", "config": {"context_length": 172032}}] \
            if self.loaded.is_set() else []
        body = json.dumps({"models": [{"type": "llm", "key": "qwen3.6-35b-a3b",
                                       "loaded_instances": inst}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def _get_json(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def t_tm3_verify_waits_for_the_approved_model_on_the_fake_lm_studio():
    """TM-3 (approved 2026-11-22; FR-16): verify polls /api/v1/models until the approved model
    has a loaded instance; never loaded within the bound: failed(verify)."""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLMStudio)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with tempfile.TemporaryDirectory() as d:
            _FakeLMStudio.loaded.clear()
            checks = lj.api_checks(base, "qwen3.6-35b-a3b", _get_json)
            ok = [c[0] for c in checks()]
            assert ok == [True, False], checks()
            r = lj.Runner(_ports(d, checks=checks), **FAST)
            r.start(lj.Spec("M6", "Restart LM Studio", restart=True, reload=True), lj.NOW)
            threading.Timer(0.4, _FakeLMStudio.loaded.set).start()
            job = _done(r)
            assert job["state"] == lj.DONE, job
            _FakeLMStudio.loaded.clear()
            r.dismiss()
            r = lj.Runner(_ports(d, checks=checks), **dict(FAST, verify_s=0.4))
            r.start(lj.Spec("M6", "Restart LM Studio", restart=True, reload=True), lj.NOW)
            job = _done(r)
            assert job["state"] == lj.FAILED and job["error"].startswith("verify"), job
            assert "qwen3.6-35b-a3b" in job["error"], job
            down = lj.api_checks("http://127.0.0.1:9", "qwen3.6-35b-a3b", _get_json)()
            assert down[0][0] is False and "not answering" in down[0][1], down
    finally:
        srv.shutdown()
        srv.server_close()


# ---- resume (EC-5) ------------------------------------------------------------------------------
def _seed(state_dir, **job):
    os.makedirs(state_dir, exist_ok=True)
    now = time.time()
    record = dict({"id": "seeded", "action": "M6", "label": "Restart LM Studio", "argv": [],
                   "long": False, "disruptive": True, "restart": True, "reload": True,
                   "unload": False, "when": lj.WHEN_IDLE, "started_at": now, "updated_at": now,
                   "error": None, "detail": "", "busy": [], "handle": None, "log": None,
                   "log_tail": "", "previous": None, "steps": []}, **job)
    with open(os.path.join(state_dir, lj.JOB_FILE), "w") as f:
        json.dump({"schema": lj.SCHEMA, "job": record}, f)


def ec5_a_daemon_restart_resumes_waiting_reattaches_running_and_finishes_restarting():
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        _seed(d, state=lj.WAITING_IDLE)
        r = lj.Runner(_ports(d, calls=calls), **FAST)
        r.resume()
        assert _done(r)["state"] == lj.DONE
        assert [n for n, _h in calls.seen] == ["quit", "launch", "kick", "verify"]
    with tempfile.TemporaryDirectory() as d:          # re-attach to a long verb still running
        calls = Calls(d)
        launcher = lj.LocalLauncher()
        log = os.path.join(d, "lmstudio-job.log")
        verb = _py("import time; time.sleep(0.5); print('reattached')")
        started = launcher.start(verb, log, 10.0)
        assert started.ok, started
        _seed(d, state=lj.RUNNING, argv=list(verb), long=True, disruptive=False,
              restart=False, reload=False, handle=started.handle, log=log)
        r = lj.Runner(_ports(d, calls=calls, launcher=lj.LocalLauncher()), **FAST)
        r.resume()
        job = _done(r)
        assert job["state"] == lj.DONE and "reattached" in job["log_tail"], job
    with tempfile.TemporaryDirectory() as d:          # a quick step died with the daemon
        _seed(d, state=lj.RUNNING, argv=["lms", "runtime", "get", "--list"], restart=False,
              reload=False, disruptive=False)
        r = lj.Runner(_ports(d), **FAST)
        r.resume()
        job = _done(r)
        assert job["state"] == lj.INTERRUPTED and "restarted" in job["error"], job
    with tempfile.TemporaryDirectory() as d:          # finish the sequence from the record
        calls = Calls(d)
        lj.write_hold(d, "Restart LM Studio", "seeded", time.time() + 60)
        _seed(d, state=lj.RESTARTING)
        r = lj.Runner(_ports(d, calls=calls), **FAST)
        r.resume()
        assert _done(r)["state"] == lj.DONE
        assert [n for n, _h in calls.seen] == ["launch", "kick", "verify"], calls.seen
        assert lj.active_hold(d, time.time()) is None


def t_stop_dismiss_and_the_record_survive_and_say_why():
    """stop() only while waiting or during a download's long verb (never mid-restart);
    dismiss() only a finished job; the record is schema 1, mode 0600."""
    with tempfile.TemporaryDirectory() as d:
        r = lj.Runner(_ports(d), **FAST)
        try:
            r.stop()
        except lj.NotAllowed:
            pass
        else:
            raise AssertionError("stop with no job")
        r.start(lj.Spec("X", "slow", argv=_sleep(30), long=True, disruptive=False),
                lj.NOW)
        time.sleep(0.2)
        r.stop()
        job = _done(r)
        assert job["state"] == lj.INTERRUPTED, job
        with open(os.path.join(d, lj.JOB_FILE)) as f:
            assert json.load(f)["schema"] == lj.SCHEMA
        assert _private(os.path.join(d, lj.JOB_FILE))
        r.dismiss()
        assert r.job() is None
        assert lj.disturbing({"state": lj.RESTARTING}) and not lj.disturbing(
            {"state": lj.WAITING_IDLE}) and not lj.disturbing(None)
        assert lj.rollback_target({"previous": {"name": "a", "version": "1.0"}}) == ("a", "1.0")
        assert lj.rollback_target({"previous": None}) is None


def t_the_state_table_names_every_arrow():
    """NFR-6: the job's transitions are a table; an event with no arrow changes nothing."""
    assert lj.step(lj.WAITING_IDLE, "quiet").state == lj.HOLDING
    assert lj.step(lj.HOLDING, "held").state == lj.RUNNING
    assert lj.step(lj.RUNNING, "restart").state == lj.RESTARTING
    assert lj.step(lj.RESTARTING, "launched").state == lj.RELOADING
    assert lj.step(lj.RELOADING, "kicked").state == lj.VERIFYING
    assert lj.step(lj.VERIFYING, "verified").state == lj.DONE
    bad = lj.step(lj.DONE, "quiet")
    assert bad.state == lj.DONE and bad.note.startswith("illegal"), bad
    assert lj.step(lj.RESTARTING, "stop").note, "no stop mid-restart"


# ---- the quality gate's regressions (2026-11-22: C1, H1, M1, M2, M3, LOWs) -----------------------
def rg_c1_a_stop_that_lands_during_the_last_sample_never_reaches_a_disruptive_step():
    """C1: stop() accepted in waiting-idle while the snapshot runs must end the job there; no
    quit, and a disruptive running job cannot be stopped at all."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        box = {}

        def snapshot():
            if "runner" in box and not box.get("stopped") and box["runner"].job():
                box["stopped"] = True
                box["runner"].stop()
            return {}
        r = lj.Runner(_ports(d, calls=calls, snapshot=snapshot), **dict(FAST, quiet_s=0.0))
        box["runner"] = r
        r.start(lj.Spec("M5", "Update LM Studio", argv=_sleep(5), long=True,
                        restart=True), lj.WHEN_IDLE)
        job = _done(r)
        assert job["state"] == lj.INTERRUPTED and calls.seen == [], (job, calls.seen)
    with tempfile.TemporaryDirectory() as d:
        r = lj.Runner(_ports(d), **FAST)
        r.start(lj.Spec("M5", "Update LM Studio", argv=_sleep(1), long=True,
                        restart=True), lj.NOW)
        deadline = time.monotonic() + 5
        while (r.job() or {}).get("state") != lj.RUNNING and time.monotonic() < deadline:
            time.sleep(0.02)
        try:
            r.stop()
        except lj.NotAllowed:
            pass
        else:
            raise AssertionError("a disruptive running job was stopped")
        assert _done(r)["state"] == lj.DONE
    assert lj.step(lj.RUNNING, "stop").note, "no plain stop while running"


def rg_h1_the_kill_reaches_a_child_that_ignores_sigterm():
    """H1 / T-38 variant: the leader dies on the stop request (SIGTERM on Linux), a child
    ignoring it is still ended (SIGKILL); nothing of the tree is left. Stopped by the user
    here (stop()), where T-38 lets the bound do it."""
    with tempfile.TemporaryDirectory() as d:
        r = lj.Runner(_ports(d), **dict(FAST, limit_s=30.0))
        argv, verb, child = _stubborn(d)
        r.start(lj.Spec("X", "stubborn", argv=argv, long=True, disruptive=False), lj.NOW)
        pids = [_pid_in(verb), _pid_in(child)]
        began = time.monotonic()
        r.stop()
        job = _done(r, 15)
        assert job["state"] == lj.INTERRUPTED, job
        assert time.monotonic() - began < 2 * lj.KILL_GRACE_S + 3, "the kill is bounded"
        for pid in (int(job["handle"]), *pids):
            assert _gone(pid), f"process {pid} outlived the stop"


def rg_m1_a_failure_after_quit_starts_lm_studio_again():
    """M1: LM Studio was quit, then the step failed: the healer's launch runs once, after the
    hold is released."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r = lj.Runner(_ports(d, calls=calls), **FAST)
        r.start(lj.Spec("M5", "Update LM Studio", argv=_py("import sys; sys.exit(4)"), long=True,
                        restart=True, reload=True), lj.NOW)
        job = _done(r)
        assert job["state"] == lj.FAILED and "exit 4" in job["error"], job
        assert calls.seen == [("quit", True), ("launch", False)], calls.seen
        assert "started again" in job["detail"], job
        calls2 = Calls(d)
        r2 = lj.Runner(_ports(d, calls=calls2), **FAST)
        r2.start(lj.Spec("M6", "Restart LM Studio", restart=True), lj.NOW)
        job = _done(r2)
        assert job["state"] == lj.DONE and job["steps"][-1] == "no_reload", job
        assert [n for n, _h in calls2.seen] == ["quit", "launch"], calls2.seen


def rg_m2_an_unreadable_unit_is_retried_then_stopped_and_failed():
    """M2: TransientLauncher on a host without systemd (service_control answers "unsupported"
    and runs nothing): not ended for the first reads, then failed once it gave up."""
    t = lj.TransientLauncher(platform="darwin")
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "x.log")
        seen = [t.status("igorlm-lmstudio-job-x", log) for _ in range(t.STATUS_ERRORS_MAX)]
        assert [e.done for e in seen] == [False] * (t.STATUS_ERRORS_MAX - 1) + [True], seen
        assert not seen[-1].ok and "stopped" in seen[-1].detail, seen[-1]


def rg_m3_a_start_waits_for_the_previous_daemons_job_to_be_taken_over():
    with tempfile.TemporaryDirectory() as d:
        _seed(d, state=lj.RUNNING, argv=list(_sleep(1)), long=True, handle="99999999",
              disruptive=False, restart=False, reload=False)
        r = lj.Runner(_ports(d), **FAST)
        try:
            r.start(lj.Spec("M6", "Restart LM Studio", restart=True), lj.NOW)
        except lj.Refused as e:
            assert "taken over" in str(e), e
        else:
            raise AssertionError("started over an unresumed job")
        assert lj.read_record(d)["id"] == "seeded"


def rg_lows_elevation_anywhere_spec_shape_and_variant_keys():
    assert lj.elevating(("env", "sudo", "x")) and not lj.elevating(("lms", "daemon", "update"))
    with tempfile.TemporaryDirectory() as d:
        r = lj.Runner(_ports(d), **FAST)
        try:
            r.start(lj.Spec("X", "x", restart=True, disruptive=False), lj.NOW)
        except lj.Refused as e:
            assert "disruptive" in str(e), e
        else:
            raise AssertionError("a non-disruptive restart started")

    def get(_url, _timeout):
        return {"models": [{"key": "qwen3-vl-4b-instruct@q4_k_m", "loaded_instances": [{}]}]}
    assert lj.api_checks("http://x", "qwen3-vl-4b-instruct@q4_k_m", get)()[1][0] is True
    assert lj.api_checks("http://x", "qwen3-vl-4b-instruct", get)()[1][0] is True
    assert lj.api_checks("http://x", "qwen3-vl-4b-instruct@q8_0", get)()[1][0] is False


def rg_m7_a_resume_whose_relaunch_raises_still_frees_the_lock():
    """Re-gate MEDIUM: an interrupted quick step that had quit LM Studio is relaunched at
    resume; a launch port that raises is recorded, and the job lock is free afterwards."""
    with tempfile.TemporaryDirectory() as d:
        _seed(d, state=lj.RUNNING, argv=["lms", "runtime", "get", "--list"], steps=["quit"],
              restart=True, reload=False)

        def boom():
            raise OSError("no healer here")
        ports = _ports(d)
        ports = ports._replace(restart=ports.restart._replace(launch=boom))
        r = lj.Runner(ports, **FAST)
        r.resume()
        job = r.job()
        assert job["state"] == lj.INTERRUPTED and "no healer here" in job["detail"], job
        fd = r._take_lock()
        assert fd is not None, "the job lock is still held"
        os.close(fd)


def rg_quit_that_raises_still_relaunches():
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)

        def bad_quit():
            calls.note("quit")
            raise RuntimeError("quit blew up")
        ports = _ports(d, calls=calls)
        ports = ports._replace(restart=ports.restart._replace(quit=bad_quit))
        r = lj.Runner(ports, **FAST)
        r.start(lj.Spec("M6", "Restart LM Studio", restart=True), lj.NOW)
        job = _done(r)
        assert job["state"] == lj.FAILED and "quit blew up" in job["error"], job
        assert [n for n, _h in calls.seen] == ["quit", "launch"], calls.seen


def rg_merge_h1_a_catalog_identifier_autoload_model_verifies_by_instance_id():
    """Merge re-gate H1: since catalog slice 3b the healer's autoload model is often the catalog
    identifier, which LM Studio lists as an instance id under the model key."""
    def get(_url, _timeout):
        return {"models": [{"key": "qwen3.6-35b-a3b",
                            "loaded_instances": [{"id": "host-qwen3.6-35b-a3b"}]}]}
    assert lj.api_checks("http://x", "host-qwen3.6-35b-a3b", get)()[1][0] is True
    assert lj.api_checks("http://x", "qwen3.6-35b-a3b", get)()[1][0] is True
    assert lj.api_checks("http://x", "other-qwen3.6-35b-a3b", get)()[1][0] is False


def rg_merge_m1_resume_keeps_the_lock_until_its_relaunch_returns():
    """Merge re-gate M1: while resume's relaunch runs, the job lock is still held, so no new
    job can start and then be overwritten by the old record."""
    with tempfile.TemporaryDirectory() as d:
        _seed(d, state=lj.RUNNING, argv=["lms", "runtime", "get", "--list"], steps=["quit"],
              restart=True, reload=False)
        seen = {}

        def launch():
            other = lj.Runner(_ports(d), **FAST)
            try:
                other.start(lj.Spec("X", "x", argv=("lms", "x"), disruptive=False), lj.NOW)
            except lj.Refused as e:
                seen["refused"] = str(e)
            return True, "started"
        ports = _ports(d)
        ports = ports._replace(restart=ports.restart._replace(launch=launch))
        r = lj.Runner(ports, **FAST)
        r.resume()
        assert "refused" in seen, "a job started while resume still finished the old one"
        job = r.job()
        assert job["id"] == "seeded" and job["state"] == lj.INTERRUPTED, job


# ---- TM-C1: the bench session (feature_igorlm_bench, comparison track Phase C2) ---------------
# TM-C1 (APPROVED by the user 2026-11-24): the bench job kind through the real Runner, with its
# ports as in-test lambdas over the house helper _ports() (and the session's own five ports as
# lambdas beside them). The Runner, its flock, its record and its hold file are real.
try:
    from igorlm import bench_session as bs  # noqa: E402
except ImportError as _exc:                    # the red phase: every TM-C1 test fails on its own
    print(f"bench_session not importable: {_exc}")
    bs = None

BEFORE = {"files": {"backends.toml": "a" * 64}, "instances": [], "vision": "cpu"}


class Session:
    """TM-C1's session ports: each call is noted (with the hold's state at that moment) in the
    shared Calls, and answers what the test chose."""

    def __init__(self, calls, prepare=None, load=(True, "box-x is loaded at its pins"),
                 restore=(True, "nothing to unload; 1 file put back"), diffs=()):
        self.calls, self.load_result, self.restore_result = calls, load, restore
        self.prepare_result = prepare if prepare is not None else (
            {"before": BEFORE, "chat": "box-chat", "saved": [], "files": {}}, "")
        self.diffs_result = list(diffs)

    def _load(self, _session):
        if isinstance(self.load_result, Exception):
            self.calls.note("load")
            raise self.load_result
        return self.calls.note("load", self.load_result)

    def ports(self):
        c = self.calls
        return lj.SessionPorts(
            prepare=lambda _s, _job: c.note("prepare", self.prepare_result),
            unload_chat=lambda _s: c.note("unload_chat"),
            load=self._load,
            restore=self._restore,
            diffs=lambda _s: c.note("diffs", list(self.diffs_result)),
            kick=lambda: c.note("session_kick", None))

    def _restore(self, _session):
        """restore_result, or the next of a list of results (a retried restore)."""
        if isinstance(self.restore_result, list):
            return self.calls.note("restore", self.restore_result.pop(0))
        return self.calls.note("restore", self.restore_result)


def _bench_runner(d, calls, session, snapshot=lambda: {}, **knobs):
    ports = _ports(d, calls=calls, snapshot=snapshot)._replace(session=session.ports())
    return lj.Runner(ports, **dict(FAST, **knobs))


def _spec(lease_s=60.0, max_s=None, size="quick"):
    return bs.session_spec("entry-x", "box-x", size, lease_s=lease_s, max_s=max_s)


def _until(pred, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError("the condition did not hold in time")


def _loaded(r):
    job = r.job() or {}
    return job.get("state") == lj.RUNNING and "loaded" in job.get("steps", [])


def _names(calls):
    return [n for n, _h in calls.seen]


def tmc1_begin_holds_unloads_loads_runs_and_end_restores():
    """FR-C10, FR-C12: prepare (no hold yet) -> hold -> unload the chat -> load X -> running;
    end -> restore under the hold -> release -> kick the healer -> verify -> done."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r = _bench_runner(d, calls, Session(calls))
        job = r.start(_spec(), lj.WHEN_IDLE)
        _until(lambda: _loaded(r))
        hold = lj.active_hold(d, time.time())
        s = r.job()["session"]
        assert hold["kind"] == bs.HOLD_KIND and hold["entry"] == "entry-x", hold
        assert hold["job"] == job["id"] and hold["ends_by"] == s["ends_by"], (hold, s)
        assert s["ends_by"] - s["began_at"] == bs.MAX_S["quick"], s
        assert s["before"] == BEFORE and s["identifier"] == "box-x", s
        r.end_session(job["id"])
        done = _done(r)
        assert done["state"] == lj.DONE, done
        assert calls.seen == [("prepare", False), ("unload_chat", True), ("load", True),
                              ("restore", True), ("session_kick", False),
                              ("diffs", False)], calls.seen
        assert done["session"]["restore"] == {"ok": True, "diffs": []}, done["session"]
        assert done["session"]["ended_by"] == "end" and done["session"]["ended_at"], done
        assert lj.active_hold(d, time.time()) is None


class Wall:
    """The runner's wall clock moved forward on demand (Runner's `wall` knob): a lease runs
    out when the test says, not when a loaded machine happens to get there."""

    def __init__(self):
        self.skew = 0.0

    def __call__(self):
        return time.time() + self.skew


def tmc1_renew_extends_the_hold_and_keeps_the_session():
    """FR-C11: renew moves the hold's `until` (and the lease) forward; a session renewed past
    its first lease keeps running; renew names only its own session."""
    with tempfile.TemporaryDirectory() as d:
        calls, wall = Calls(d), Wall()
        r = _bench_runner(d, calls, Session(calls), wall=wall)
        job = r.start(_spec(lease_s=60), lj.WHEN_IDLE)
        _until(lambda: _loaded(r))
        first = lj.active_hold(d, time.time())["until"]
        wall.skew = 50.0
        r.renew(job["id"])                           # the lease now ends at +110 s
        wall.skew = 100.0                            # past the first lease, inside the renewed
        time.sleep(10 * FAST["poll_s"])
        assert r.job()["state"] == lj.RUNNING, "renewed past the first lease: still running"
        assert lj.active_hold(d, time.time())["until"] >= first + 50.0
        try:
            r.renew("not-this-one")
        except lj.NotAllowed:
            pass
        else:
            raise AssertionError("renew of another session")
        r.end_session(job["id"])
        assert _done(r)["state"] == lj.DONE


def tmc1_ec1_a_lapsed_lease_restores():
    """EC-C1: the CLI died (no renew): the lease runs out and the daemon restores, under a
    live hold."""
    with tempfile.TemporaryDirectory() as d:
        calls, wall = Calls(d), Wall()
        r = _bench_runner(d, calls, Session(calls), wall=wall)
        r.start(_spec(lease_s=60), lj.WHEN_IDLE)
        _until(lambda: _loaded(r))
        wall.skew = 61.0                             # no renew came: the lease ran out
        done = _done(r)
        assert done["state"] == lj.DONE and done["session"]["ended_by"] == "lease_lapsed", done
        assert ("restore", True) in calls.seen, f"restored under a live hold: {calls.seen}"
        assert "session_kick" in _names(calls), calls.seen
        assert lj.active_hold(d, time.time()) is None


def tmc1_ec13_max_s_restores_and_renew_is_then_refused():
    """NFR-C3, EC-C13: the session's maximum ends it even while renewed; renew is refused
    from then on (the CLI stops the run as interrupted)."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        restoring = threading.Event()
        session = Session(calls)
        gate = threading.Event()

        def restore(_s):
            restoring.set()
            gate.wait(5)
            return calls.note("restore", (True, "ok"))
        ports = session.ports()._replace(restore=restore)
        r = lj.Runner(_ports(d, calls=calls)._replace(session=ports), **FAST)
        job = r.start(_spec(lease_s=60, max_s=0.4), lj.WHEN_IDLE)
        assert restoring.wait(5), "the maximum started the restore"
        try:
            r.renew(job["id"])
        except lj.NotAllowed as e:
            assert "restor" in str(e), e
        else:
            raise AssertionError("renew while restoring")
        gate.set()
        done = _done(r)
        assert done["state"] == lj.DONE and done["session"]["ended_by"] == "max_reached", done
        try:
            r.renew(job["id"])
        except lj.NotAllowed:
            pass
        else:
            raise AssertionError("renew of a finished session")


def _seed_session(d, state, steps, session=None):
    session = dict({"entry": "entry-x", "identifier": "box-x", "size": "quick",
                    "lease_s": 60.0, "max_s": 3600.0}, **(session or {}))
    _seed(d, state=state, action="bench", label="benchmarking entry-x", restart=False,
          reload=True, unload=True, session=session, steps=steps)


def tmc1_ec2_a_daemon_restart_mid_session_restores():
    """EC-C2: resume() treats a bench session that was running as lapsed and restores it; one
    that never got past preparing is interrupted with nothing to restore."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        now = time.time()
        lj.write_hold(d, "benchmarking entry-x", "seeded", now + 60,
                      extra={"kind": bs.HOLD_KIND, "entry": "entry-x", "ends_by": now + 3600})
        _seed_session(d, lj.RUNNING, ["quiet", "held", "loaded"],
                      {"before": BEFORE, "chat": "box-chat", "saved": [], "files": {},
                       "began_at": now - 30, "ends_by": now + 3600})
        r = _bench_runner(d, calls, Session(calls))
        r.resume()
        done = _done(r)
        assert done["state"] == lj.DONE and done["session"]["ended_by"] == "lease_lapsed", done
        assert "restarted" in done["session"]["end_detail"], done["session"]
        assert calls.seen == [("restore", True), ("session_kick", False),
                              ("diffs", False)], calls.seen
        assert lj.active_hold(d, time.time()) is None
    for state, steps in ((lj.HOLDING, ["quiet"]), (lj.WAITING_IDLE, [])):
        with tempfile.TemporaryDirectory() as d:
            calls = Calls(d)
            _seed_session(d, state, steps)
            r = _bench_runner(d, calls, Session(calls))
            r.resume()
            job = r.job()
            assert job["state"] == lj.INTERRUPTED and "restarted" in job["error"], job
            assert calls.seen == [], f"nothing was changed, so nothing is restored: {calls.seen}"


def tmc1_ec2_a_restart_after_the_lease_still_restores_under_a_hold():
    """H1: a daemon down longer than the lease (the hold file expired) still restores with a
    live hold, so the gate stays shut while X is unloaded."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        now = time.time()
        lj.write_hold(d, "benchmarking entry-x", "seeded", now - 5,
                      extra={"kind": bs.HOLD_KIND, "entry": "entry-x", "ends_by": now + 3600})
        _seed_session(d, lj.RUNNING, ["quiet", "held", "loaded"],
                      {"before": BEFORE, "chat": "box-chat", "saved": [], "files": {},
                       "began_at": now - 900, "ends_by": now + 3600})
        r = _bench_runner(d, calls, Session(calls))
        r.resume()
        assert _done(r)["state"] == lj.DONE
        assert calls.seen[0] == ("restore", True), calls.seen


def tmc1_a_restore_is_retried_before_it_fails():
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        session = Session(calls, restore=[(False, "lms ps could not be read"), (True, "ok")])
        r = _bench_runner(d, calls, session)
        job = r.start(_spec(), lj.WHEN_IDLE)
        _until(lambda: _loaded(r))
        r.end_session(job["id"])
        assert _done(r)["state"] == lj.DONE
        assert _names(calls).count("restore") == 2, calls.seen


def tmc1_an_end_during_prepare_unloads_nothing_and_restores():
    """L2: `end` that arrives while the session prepares: no chat unload, no load; the
    restore (of nothing changed) runs and the job ends."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        box = {}
        session = Session(calls)

        def prepare(_s, job_id):
            box["r"].end_session(job_id)
            return calls.note("prepare", session.prepare_result)
        ports = _ports(d, calls=calls)._replace(session=session.ports()._replace(
            prepare=prepare))
        r = box["r"] = lj.Runner(ports, **FAST)
        r.start(_spec(), lj.WHEN_IDLE)
        done = _done(r)
        assert done["state"] == lj.DONE and done["session"]["ended_by"] == "end", done
        assert "unload_chat" not in _names(calls) and "load" not in _names(calls), calls.seen
        assert ("restore", True) in calls.seen and lj.active_hold(d, time.time()) is None


def tmc1_a_failed_restore_step_ends_failed_with_the_hold_released():
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r = _bench_runner(d, calls, Session(calls, restore=(False, "lms unload box-x failed")))
        job = r.start(_spec(), lj.WHEN_IDLE)
        _until(lambda: _loaded(r))
        r.end_session(job["id"])
        done = _done(r)
        assert done["state"] == lj.FAILED and done["error"] == "restore: lms unload box-x failed", \
            done
        assert lj.active_hold(d, time.time()) is None, "a failed restore still releases the hold"
        assert "session_kick" not in _names(calls), calls.seen


def tmc1_ec4_x_fails_to_load_restores_and_fails():
    """EC-C4: X does not load: the restore runs at once; the session fails, naming why."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r = _bench_runner(d, calls, Session(calls, load=(False, "out of GPU memory")))
        r.start(_spec(), lj.WHEN_IDLE)
        done = _done(r)
        assert done["state"] == lj.FAILED and "out of GPU memory" in done["error"], done
        assert _names(calls) == ["prepare", "unload_chat", "load", "restore", "session_kick",
                                 "diffs"]
        assert done["session"]["restore"] == {"ok": True, "diffs": []}, done["session"]
        assert done["session"]["ended_by"] == "swap_failed", done["session"]


def tmc1_a_restore_that_does_not_verify_fails_naming_the_differences():
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r = _bench_runner(d, calls, Session(calls, diffs=["instance box-x was not loaded "
                                                          "before"]), verify_s=0.3)
        job = r.start(_spec(), lj.WHEN_IDLE)
        _until(lambda: _loaded(r))
        r.end_session(job["id"])
        done = _done(r)
        assert done["state"] == lj.FAILED and "box-x was not loaded before" in done["error"], done
        assert done["session"]["restore"] == {
            "ok": False, "diffs": ["instance box-x was not loaded before"]}, done["session"]


def tmc1_refused_when_held_touches_nothing():
    """FR-C14 re-checked once LM Studio is idle: a refusal writes no hold and unloads nothing."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r = _bench_runner(d, calls, Session(calls, prepare=(None, "hand-loaded is loaded")))
        r.start(_spec(), lj.WHEN_IDLE)
        done = _done(r)
        assert done["state"] == lj.FAILED and done["error"] == "refused: hand-loaded is loaded"
        assert calls.seen == [("prepare", False)], calls.seen


def tmc1_end_while_waiting_for_idle_touches_nothing():
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r = _bench_runner(d, calls, Session(calls), snapshot=lambda: BUSY)
        job = r.start(_spec(), lj.WHEN_IDLE)
        assert r.job()["state"] == lj.WAITING_IDLE
        r.end_session(job["id"])
        done = _done(r)
        assert done["state"] == lj.INTERRUPTED and calls.seen == [], (done, calls.seen)


def tmc1_an_internal_error_mid_session_still_restores():
    """A bug in a session step must not leave X loaded: the worker's failure path restores."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r = _bench_runner(d, calls, Session(calls, load=RuntimeError("boom")))
        r.start(_spec(), lj.WHEN_IDLE)
        done = _done(r)
        assert done["state"] == lj.FAILED and "boom" in done["error"], done
        assert _names(calls)[-2:] == ["restore", "session_kick"], calls.seen
        assert lj.active_hold(d, time.time()) is None


def tmc1_management_jobs_are_unchanged_by_the_session_arrows():
    """RT-C1's table half: no management arrow moved; the new ones lead to restoring."""
    for state in (lj.HOLDING, lj.RUNNING):
        for event in ("end", "lease_lapsed", "max_reached", "swap_failed"):
            assert lj.step(state, event).state == lj.RESTORING, (state, event)
    assert lj.step(lj.RESTORING, "restored").state == lj.RELOADING
    assert lj.step(lj.RESTORING, "restore_failed").state == lj.FAILED
    assert lj.step(lj.HOLDING, "refused").state == lj.FAILED
    assert lj.step(lj.VERIFYING, "session_failed").state == lj.FAILED
    assert lj.step(lj.RUNNING, "done").state == lj.DONE
    assert lj.step(lj.RUNNING, "timeout").state == lj.FAILED
    assert lj.RESTORING in lj.NON_TERMINAL and lj.disturbing({"state": lj.RESTORING})


# ---- TM-C1: the session route's service over the same Runner -------------------------------------
def _service(d, calls, verdict=None, applies=True):
    verdict = verdict or (bs.Verdict(bs.SWAP, ""), "box-x")
    ports = _ports(d, calls=calls, applies=applies)._replace(session=Session(calls).ports())
    r = lj.Runner(ports, **FAST)
    return r, bs.Service(r, precheck=lambda _entry, **_kw: verdict)


def tmc1_service_begin_status_renew_end():
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r, svc = _service(d, calls)
        assert svc.status() == {"session": None, "job": None}
        code, body = svc.act({"action": "begin", "entry": "entry-x", "size": "full"})
        assert code == 202 and body["swapped"] is True and body["identifier"] == "box-x", body
        assert body["lease_s"] == bs.LEASE_S and body["renew_s"] == bs.RENEW_S, body
        assert body["max_s"] == bs.MAX_S["full"], body
        sid = body["session_id"]
        _until(lambda: svc.status()["session"]["ready"])
        st = svc.status()["session"]
        assert st["session_id"] == sid and st["entry"] == "entry-x" and st["ends_by"], st
        assert st["lease_until"] > time.time(), st
        assert svc.act({"action": "renew", "session": sid})[0] == 200
        assert svc.act({"action": "renew", "session": "nope"})[0] == 409
        code, body = svc.act({"action": "end", "session": sid})
        assert code == 200, body
        _done(r)
        st = svc.status()["session"]
        assert st["state"] == lj.DONE and st["restore"] == {"ok": True, "diffs": []}, st
        assert svc.act({"action": "end", "session": sid})[0] == 200, "end is idempotent"


def tmc1_service_refusals_and_bad_bodies():
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r, svc = _service(d, calls, (bs.Verdict(bs.REFUSE, "hand-loaded is loaded"), "box-x"))
        code, body = svc.act({"action": "begin", "entry": "entry-x", "size": "quick"})
        assert code == 409 and body["error"] == "hand-loaded is loaded", body
        assert r.job() is None and calls.seen == [], "refused before anything ran"
        for bad in ({"action": "begin", "entry": "entry-x", "size": "huge"},
                    {"action": "begin", "size": "quick"}, {"action": "fly"}, {},
                    {"action": "renew"}):
            assert svc.act(bad)[0] == 400, bad
    with tempfile.TemporaryDirectory() as d:
        r, svc = _service(d, Calls(d), (bs.Verdict(bs.NO_SWAP, "box-x is already loaded"),
                                        "box-x"))
        code, body = svc.act({"action": "begin", "entry": "entry-x", "size": "quick"})
        assert code == 200 and body["swapped"] is False and body["session_id"] is None, body
        assert r.job() is None
    with tempfile.TemporaryDirectory() as d:
        r, svc = _service(d, Calls(d), applies=False)
        code, body = svc.act({"action": "begin", "entry": "entry-x", "size": "quick"})
        assert code == 409 and body["error"] == lj.VIEW_ONLY, body
    with tempfile.TemporaryDirectory() as d:                 # EC-C6: a management job runs
        calls = Calls(d)
        r, svc = _service(d, calls)
        busy = lj.Runner(_ports(d, snapshot=lambda: BUSY), **FAST)
        busy.start(lj.Spec("M6", "Restart LM Studio", restart=True), lj.WHEN_IDLE)
        code, body = svc.act({"action": "begin", "entry": "entry-x", "size": "quick"})
        assert code == 409 and body["error"] == lj.JOB_RUNS, body
        st = svc.status()
        assert st["session"] is None and st["job"]["action"] == "M6", st
        busy.stop()
        _done(busy)


# ---- RTM-02 (bug_bench_host_ram_and_dead_session Phase 2): TM-C1 extended ---------------------
# RTM-02 (APPROVED by the user 2026-11-27, plan § User decisions: extends TM-C1): the session
# route's Service over the real Runner with TM-C1's session lambdas, its precheck the REAL
# refusal() over facts whose meminfo text is this incident's host (MemAvailable 16,500 MiB of
# 62,430, swap 0 of 8,192 MiB free) and whose host need is 14,700 MiB.
INCIDENT_MEMINFO = ("MemTotal:       63928320 kB\nMemAvailable:   16896000 kB\n"
                    "SwapTotal:       8388608 kB\nSwapFree:              0 kB\n")


def _low_memory_facts():
    from igorlm import bench_host as bh
    from igorlm import catalog
    entry = copy.deepcopy(catalog.entry("qwen3.6-35b-a3b-ud-iq3xxs-172k"))
    return bs.Facts(entry=entry, identifier="box-x", ps_rows=[], chat="box-chat",
                    chat_load=(172032, 1), vision_ids=(), hold=None, files_why="",
                    vram=(catalog.FITS, ""), entry_id=entry["id"], meminfo=INCIDENT_MEMINFO,
                    psi=None, host_need=bh.HostNeed(14700))


def rtm02_a_begin_refused_on_host_memory_unloads_nothing_and_writes_no_hold():
    """RTM-02 (FR-8, OD-6): begin is refused on the host-memory row before anything runs (no
    prepare, no unload, no hold file); the refusal names MemAvailable, SwapFree and the need.
    With "host_check": false the precheck is asked without the row, the session starts and
    carries the override (so the idle-time recheck skips it too), and begin's notice says the
    check is off."""
    low, seen = _low_memory_facts(), []

    def precheck(_entry, host_check=True, **_kw):
        seen.append(host_check)
        return bs.refusal(low._replace(host_check=host_check)), "box-x"
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r = lj.Runner(_ports(d, calls=calls)._replace(session=Session(calls).ports()), **FAST)
        svc = bs.Service(r, precheck=precheck)
        code, body = svc.act({"action": "begin", "entry": low.entry_id, "size": "quick"})
        assert code == 409 and body.get("refused") is True, (code, body)
        for words in ("16500 MiB available", "needs about 14700 MiB of host RAM",
                      "only 0 MiB of 8192 MiB swap is free"):
            assert words in body["error"], (words, body["error"])
        assert r.job() is None and calls.seen == [], "refused before anything ran"
        assert lj.active_hold(d, time.time()) is None and seen == [True]
        code, body = svc.act({"action": "begin", "entry": low.entry_id, "size": "quick",
                              "host_check": False})
        assert code == 202 and seen == [True, False], (code, body, seen)
        assert "host memory check is off" in body.get("notice", ""), body
        _until(lambda: _loaded(r))
        assert r.job()["session"]["host_check"] is False, r.job()["session"]
        r.end_session(body["session_id"])
        assert _done(r)["state"] == lj.DONE


# ---- feature_shared_lmstudio_keeper Phase 4 (plain ports, TM-C1's session lambdas) ---------------
def t_l1_a_long_lms_verb_waits_for_the_strict_gate():
    """Deferral L1: a long `lms` verb runs only when the lms_gate port lets it (the shared
    role's strict gate: LM Studio's API answers). The refused verb is never started: the lms
    binary the port names does not exist, so a start would fail with another text."""
    with tempfile.TemporaryDirectory() as d:
        why = "LM Studio's API is not answering and another system owns LM Studio here"
        ports = _ports(d, lms_bin=os.path.join(d, "no-such-lms"))._replace(lms_gate=lambda: why)
        r = lj.Runner(ports, **FAST)
        r.start(lj.Spec("M2", "Download a runtime", argv=("lms", "runtime", "get", "x"),
                        long=True, disruptive=False), lj.NOW)
        job = _done(r)
        assert job["state"] == lj.FAILED and job["error"] == why, job
        assert not job.get("handle"), "nothing was started"
        assert lj.Ports._field_defaults["lms_gate"]() is None, "the default gate is open"


def tmk_a_contended_session_records_its_notes_and_still_verifies():
    """FR-K17: a changed foreign set is recorded in session.restore["contended"]; the restore
    is ok (diffs empty), never a failed one. Without notes the record is exactly as before."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        notes = ["contended: instance someone-else was not loaded before"]
        session = Session(calls)
        ports = _ports(d, calls=calls)._replace(
            session=session.ports()._replace(contention=lambda _s: list(notes)))
        r = lj.Runner(ports, **FAST)
        job = r.start(_spec(), lj.WHEN_IDLE)
        _until(lambda: _loaded(r))
        r.end_session(job["id"])
        done = _done(r)
        assert done["state"] == lj.DONE, done
        assert done["session"]["restore"] == {"ok": True, "diffs": [], "contended": notes}, done
        assert lj.SessionPorts._field_defaults["contention"]({}) == []


def tmk_the_bench_hold_carries_the_other_callers_notice():
    """FR-K20: a shared-role session's hold names the chat instance other callers lose, once
    the chat was unloaded (prepare found it loaded); doctor's hold lines then add the notice.
    A session without `others` (the own role) writes the hold as before."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        others = {"chat": "box-chat", "jit": False}
        r = _bench_runner(d, calls, Session(calls))
        job = r.start(bs.session_spec("entry-x", "box-x", "quick", others=others), lj.WHEN_IDLE)
        _until(lambda: _loaded(r))
        hold = lj.active_hold(d, time.time())
        assert hold["others"] == others, hold
        lines = lj.hold_doctor_lines(d, time.time())
        assert len(lines) == 2 and lines[1] == "lm studio  : " + lj.others_line(hold), lines
        assert "box-chat is unloaded until about" in lines[1], lines
        r.end_session(job["id"])
        assert _done(r)["state"] == lj.DONE
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r = _bench_runner(d, calls, Session(calls))
        job = r.start(_spec(), lj.WHEN_IDLE)
        _until(lambda: _loaded(r))
        hold = lj.active_hold(d, time.time())
        assert "others" not in hold and len(lj.hold_doctor_lines(d, time.time())) == 1, hold
        r.end_session(job["id"])
        _done(r)


def tmk_service_begin_prints_and_journals_the_notice():
    """FR-K20: begin's 202 carries the notice and the journal gets it, before anything is
    unloaded; without the others port (the own role) begin's answer is as before."""
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        ports = _ports(d, calls=calls)._replace(session=Session(calls).ports())
        r = lj.Runner(ports, **FAST)
        journal = []
        svc = bs.Service(r, precheck=lambda _entry, **_kw: (bs.Verdict(bs.SWAP, ""), "box-x"),
                         others=lambda: {"chat": "box-chat", "jit": False}, log=journal.append)
        code, body = svc.act({"action": "begin", "entry": "entry-x", "size": "quick"})
        assert code == 202, body
        assert body["notice"].startswith("box-chat is unloaded until about "), body
        assert "HTTP 400 'model not found' (JIT is off)" in body["notice"], body
        assert journal == [f"igorlm: bench session {body['session_id']}: {body['notice']}"], \
            journal
        assert r.job()["session"]["others"] == {"chat": "box-chat", "jit": False}
        svc.act({"action": "end", "session": body["session_id"]})
        _done(r)
    with tempfile.TemporaryDirectory() as d:
        calls = Calls(d)
        r, svc = _service(d, calls)
        code, body = svc.act({"action": "begin", "entry": "entry-x", "size": "quick"})
        assert code == 202 and "notice" not in body, body
        assert "others" not in r.job()["session"], r.job()["session"]
        svc.act({"action": "end", "session": body["session_id"]})
        _done(r)


# ---- feature_shared_lmstudio_keeper Phase 6: the maintenance window (T-K40, FR-K31) ----------
W0 = 1_800_000_000.0


def t_k40_the_maintenance_window_record():
    """T-K40: one bounded record beside the user hold. Open for 2 h; 13 h, a start 25 h ahead
    and a missing reason are refused (and leave the open window as it was); active() before
    `from`, inside and after `until`; close; a corrupt, oversized, symlinked or odd file is no
    window. Real files in a temp dir, the clock passed in."""
    assert lj is not None, "igorlm/lmstudio_jobs.py"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, lj.WINDOW_FILE)
        w = lj.open_window(d, W0, 2 * 3600, "maintainer OK for a bench")
        assert (w.start, w.until, w.reason, w.opened_at) == (
            W0, W0 + 7200, "maintainer OK for a bench", W0), w
        with open(path) as f:
            assert json.load(f) == {"schema": 1, "from": W0, "until": W0 + 7200,
                                    "reason": "maintainer OK for a bench", "opened_at": W0}
        assert _private(path)
        for kw in (dict(seconds=13 * 3600, reason="x"), dict(seconds=3600, reason=""),
                   dict(seconds=3600, reason="   "), dict(seconds=3600, reason="x" * 201),
                   dict(seconds=3600, reason="bad\x1b[31m"), dict(seconds=0, reason="x"),
                   dict(seconds=True, reason="x"), dict(seconds="3600", reason="x"),
                   dict(seconds=3600, reason="x", start=W0 + 25 * 3600),
                   dict(seconds=3600, reason="x", start=W0 - 3600)):
            try:
                lj.open_window(d, W0, **kw)
                raise AssertionError(f"accepted {kw}")
            except ValueError as e:
                assert str(e), kw
        assert lj.read_window(d) == w, "a refused open leaves the window as it was"
        assert lj.active_window(d, W0 + 7199) == w and lj.active_window(d, W0 + 7200) is None
        later = lj.open_window(d, W0, 3600, "after the backup", start=W0 + 3600)
        assert lj.active_window(d, W0) is None, "before from"
        assert lj.active_window(d, W0 + 3600) == later and lj.active_window(d, W0 + 7199) == later
        assert lj.active_window(d, W0 + 7200) is None, "after until"
        assert lj.window_span(d, W0) == (W0 + 3600, W0 + 7200), "a coming window is a span"
        assert lj.window_span(d, W0 + 7200) is None, "an ended window is none"
        assert "after the backup" in lj.window_text(later, W0)
        assert lj.window_journal("opened", later, W0).startswith("igorlm: maintenance window ")
        tomorrow = lj.Window(W0 + 86400, W0 + 86400 + 60, "r", W0)
        assert time.strftime("%Y-%m-%d", time.localtime(W0 + 86400)) in \
            lj.window_text(tomorrow, W0), "a time on another day carries its date"
        for kw in (dict(seconds=3600, start=float("nan")), dict(seconds=10 ** 400),
                   dict(seconds=3600, start=10 ** 400), dict(seconds=3600, start=-10 ** 400)):
            try:
                lj.open_window(d, W0, reason="x", **kw)
                raise AssertionError(f"accepted {kw}")
            except ValueError:
                pass
        assert lj.read_window(d) == later, "a refused open leaves the window as it was"
        assert lj.close_window(d, W0) == later and not os.path.exists(path)
        assert lj.close_window(d, W0) is None, "nothing to close"
        for body in ("not json", json.dumps([1]), json.dumps({"schema": 2, "from": W0,
                     "until": W0 + 60, "reason": "x", "opened_at": W0}),
                     json.dumps({"schema": 1, "from": W0, "until": W0, "reason": "x",
                                 "opened_at": W0}),
                     json.dumps({"schema": 1, "from": W0, "until": W0 + 13 * 3600,
                                 "reason": "x", "opened_at": W0}),
                     json.dumps({"schema": 1, "from": W0, "until": W0 + 60, "reason": "",
                                 "opened_at": W0}),
                     json.dumps({"schema": 1, "from": True, "until": W0 + 60, "reason": "x",
                                 "opened_at": W0}),
                     json.dumps({"schema": 1, "from": W0, "until": W0 + 60, "reason": "x",
                                 "opened_at": W0, "pad": "y" * 5000}),
                     # coordinator M-1: a 400-digit integer fits in 4 KiB and is no window
                     json.dumps({"schema": 1, "from": 10 ** 400, "until": W0 + 60,
                                 "reason": "x", "opened_at": W0}),
                     json.dumps({"schema": 1, "from": W0, "until": W0 + 60, "reason": "x",
                                 "opened_at": 10 ** 400})):
            with open(path, "w") as f:
                f.write(body)
            assert lj.read_window(d) is None and lj.active_window(d, W0 + 1) is None, body[:60]
        os.unlink(path)
        real = os.path.join(d, "elsewhere.json")
        with open(real, "w") as f:
            json.dump({"schema": 1, "from": W0, "until": W0 + 60, "reason": "x",
                       "opened_at": W0}, f)
        os.symlink(real, path)
        assert lj.read_window(d) is None, "a symlink is never followed"
        assert lj.close_window(d, W0) is None and not os.path.lexists(path), \
            "close removes the link, never its target"
        assert os.path.exists(real)


def t_standing_window_is_open_or_still_to_come():
    """bug_keeper_lease_laptop_lows L-K8c: standing_window() is the window open or still to
    come at `now` (now < until), the one window_open names as replaced; None for no record,
    a corrupt one, or a window that has ended. Real files in a temp dir, the clock passed in."""
    with tempfile.TemporaryDirectory() as d:
        assert lj.standing_window(d, W0) is None, "no record"
        w = lj.open_window(d, W0, 600, "maintainer OK", W0 + 3600)
        assert lj.standing_window(d, W0) == w, "still to come"
        assert lj.standing_window(d, w.until - 1) == w, "open"
        assert lj.standing_window(d, w.until) is None, "ended: until is exclusive"
        with open(os.path.join(d, lj.WINDOW_FILE), "w") as f:
            f.write("{not json")
        assert lj.standing_window(d, W0) is None, "a corrupt record is no window"


# ---- the service manager's launcher, for real (Windows: Task Scheduler's supervisor) ------------
class Skip(Exception):
    """A test that cannot run on this host; printed as SKIP with its reason, never a pass."""


_STAGE = None


def _stage():
    """This suite's throwaway service directory (tests/service_fixture.py), made once: the
    supervisors' state goes there, never to the user's own state directory, and every unit
    is named IgorLM-test-p<this pid>-..., which _close_stage() proves gone."""
    global _STAGE
    import service_fixture as sf
    if not WINDOWS:
        raise Skip(sf.NOT_HERE + "; on Linux a transient unit would be the developer's own "
                   "systemd user manager's (tests/live_lmstudio_launch.py is the live check)")
    if _STAGE is None:
        _STAGE = sf.Stage()
    return _STAGE, lj.TransientLauncher(unit_prefix=f"{sf.PREFIX}p{os.getpid()}-job-")


def _close_stage():
    global _STAGE
    stage, _STAGE = _STAGE, None
    if stage is not None:
        stage.close()


def wt1_a_long_verb_in_a_transient_unit_records_its_output_and_exit_code():
    """WT-1 (D-M9 a; the path server.py's _lmstudio_job_ports takes wherever a service
    manager is): the real Runner over the real TransientLauncher. A verb that succeeds is
    done with its output in the log; one that exits 3 is failed("exit 3"); both ran under
    the wrapper (igorlm/marked_run.py), in a unit of their own that is gone afterwards."""
    _stage_, launcher = _stage()
    with tempfile.TemporaryDirectory() as d:
        r = lj.Runner(_ports(d, launcher=launcher), **dict(FAST, limit_s=30.0))
        r.start(lj.Spec("X", "say", argv=_py("print('already up to date')"), long=True,
                        disruptive=False), lj.NOW)
        job = _done(r, 30)
        assert job["state"] == lj.DONE and "already up to date" in job["log_tail"], job
        assert f"{lj.EXIT_MARK} 0" in job["log_tail"], job
        unit = job["handle"]
        assert unit.startswith("IgorLM-test-"), unit
        assert not lj.service_control.transient_status(unit).active, "the unit ended"
        r.start(lj.Spec("X", "fail", argv=_py("import sys; print('boom'); sys.exit(3)"),
                        long=True, disruptive=False), lj.NOW)
        job = _done(r, 30)
        assert job["state"] == lj.FAILED and "exit 3" in job["error"], job
        assert "boom" in job["log_tail"], job


def wt2_a_transient_verb_past_its_bound_is_stopped_with_its_whole_tree():
    """WT-2 (NFR-4): a verb past its bound is stopped, by the job's own bound (failed:
    timeout) or by the unit's RuntimeMaxSec, which is the same number of seconds and may
    fire first (failed: ended without recording an exit code, naming the time limit). Either
    way the wrapper, the verb and the child it started (which ignores a polite stop) are all
    gone."""
    _stage_, launcher = _stage()
    with tempfile.TemporaryDirectory() as d:
        r = lj.Runner(_ports(d, launcher=launcher), **dict(FAST, limit_s=3.0))
        argv, verb, child = _stubborn(d)
        r.start(lj.Spec("X", "a long verb", argv=argv, long=True, disruptive=False), lj.NOW)
        pids = [_pid_in(verb, 20), _pid_in(child, 20)]
        job = _done(r, 40)
        assert job["state"] == lj.FAILED, job
        assert job["error"].startswith("timeout") or "time limit" in job["error"], job
        for pid in pids:
            assert _gone(pid, 20), f"process {pid} of the unit is still alive"
        deadline = time.monotonic() + 20         # the stop is queued: the unit ends after it
        while lj.service_control.transient_status(job["handle"]).active \
                and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not lj.service_control.transient_status(job["handle"]).active, "the unit ended"


def wt3_a_new_runner_reattaches_to_a_transient_verb_by_its_unit_name():
    """WT-3 (EC-5, D-M9 a): a verb started in a transient unit is found again by a NEW
    launcher object from the handle in the record alone (what a restarted daemon has), and
    the job ends done with the verb's output."""
    _stage_, launcher = _stage()
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "lmstudio-job.log")
        verb = _py("import time; time.sleep(1.5); print('reattached')")
        started = launcher.start(verb, log, 30.0)
        assert started.ok, started
        _seed(d, state=lj.RUNNING, argv=list(verb), long=True, disruptive=False,
              restart=False, reload=False, handle=started.handle, log=log)
        again = lj.TransientLauncher(unit_prefix="IgorLM-test-unused-")
        assert again.status(started.handle, log) == lj.Ended(False, False, "running")
        r = lj.Runner(_ports(d, launcher=again), **dict(FAST, limit_s=30.0))
        r.resume()
        job = _done(r, 30)
        assert job["state"] == lj.DONE and "reattached" in job["log_tail"], job


TESTS = [t26_the_hold_file_live_expired_corrupt_and_released,
         t_k40_the_maintenance_window_record,
         t_standing_window_is_open_or_still_to_come,
         ec6_a_stale_hold_is_named_once_by_doctor_then_removed,
         t25_launch_plan_answers_held_before_backoff,
         t37_one_job_per_machine,
         t24_now_is_refused_busy_with_the_reasons_and_writes_nothing,
         ec8_view_only_and_wake_gate_off_are_refused_before_any_port,
         t_refuses_an_elevating_argv,
         it7_when_idle_waits_for_a_quiet_window_then_runs,
         t_idle_wait_is_bounded,
         t38_a_long_verb_past_its_bound_kills_its_process_group,
         ec17_a_long_verb_that_succeeds_with_nothing_to_restart_is_done,
         t_quick_verbs_go_through_the_lms_port,
         t_tm1_a_long_lms_verb_runs_the_lms_binary_the_port_names,
         t_tm2_restart_and_reload_holds_quits_releases_launches_kicks_and_verifies_in_order,
         ec15_a_restart_with_lm_studio_not_running_is_a_plain_launch,
         ec16_a_launch_that_fails_ends_failed_with_the_hold_released,
         t_tm3_verify_waits_for_the_approved_model_on_the_fake_lm_studio,
         ec5_a_daemon_restart_resumes_waiting_reattaches_running_and_finishes_restarting,
         t_stop_dismiss_and_the_record_survive_and_say_why,
         t_the_state_table_names_every_arrow,
         rg_c1_a_stop_that_lands_during_the_last_sample_never_reaches_a_disruptive_step,
         rg_h1_the_kill_reaches_a_child_that_ignores_sigterm,
         rg_m1_a_failure_after_quit_starts_lm_studio_again,
         rg_m2_an_unreadable_unit_is_retried_then_stopped_and_failed,
         rg_m3_a_start_waits_for_the_previous_daemons_job_to_be_taken_over,
         rg_lows_elevation_anywhere_spec_shape_and_variant_keys,
         rg_m7_a_resume_whose_relaunch_raises_still_frees_the_lock,
         rg_quit_that_raises_still_relaunches,
         rg_merge_h1_a_catalog_identifier_autoload_model_verifies_by_instance_id,
         rg_merge_m1_resume_keeps_the_lock_until_its_relaunch_returns,
         tmc1_begin_holds_unloads_loads_runs_and_end_restores,
         tmc1_renew_extends_the_hold_and_keeps_the_session,
         tmc1_ec1_a_lapsed_lease_restores,
         tmc1_ec13_max_s_restores_and_renew_is_then_refused,
         tmc1_ec2_a_daemon_restart_mid_session_restores,
         tmc1_ec2_a_restart_after_the_lease_still_restores_under_a_hold,
         tmc1_a_restore_is_retried_before_it_fails,
         tmc1_an_end_during_prepare_unloads_nothing_and_restores,
         tmc1_a_failed_restore_step_ends_failed_with_the_hold_released,
         tmc1_ec4_x_fails_to_load_restores_and_fails,
         tmc1_a_restore_that_does_not_verify_fails_naming_the_differences,
         tmc1_refused_when_held_touches_nothing,
         tmc1_end_while_waiting_for_idle_touches_nothing,
         tmc1_an_internal_error_mid_session_still_restores,
         tmc1_management_jobs_are_unchanged_by_the_session_arrows,
         tmc1_service_begin_status_renew_end,
         tmc1_service_refusals_and_bad_bodies,
         rtm02_a_begin_refused_on_host_memory_unloads_nothing_and_writes_no_hold,
         t_l1_a_long_lms_verb_waits_for_the_strict_gate,
         tmk_a_contended_session_records_its_notes_and_still_verifies,
         tmk_the_bench_hold_carries_the_other_callers_notice,
         tmk_service_begin_prints_and_journals_the_notice,
         wt1_a_long_verb_in_a_transient_unit_records_its_output_and_exit_code,
         wt2_a_transient_verb_past_its_bound_is_stopped_with_its_whole_tree,
         wt3_a_new_runner_reattaches_to_a_transient_verb_by_its_unit_name]

if __name__ == "__main__":
    failed = skipped = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Skip as why:
                skipped += 1
                print(f"SKIP {t.__name__}: {why}")
            except Exception as e:                       # report every failure, keep going
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        try:
            _close_stage()
        except AssertionError as e:
            failed += 1
            print(f"FAIL (cleanup): {e}")
    ran = len(TESTS) - skipped
    print(f"{ran - failed}/{ran} passed" + (f", {skipped} SKIPPED (see above)" if skipped else ""))
    sys.exit(1 if failed else 0)
