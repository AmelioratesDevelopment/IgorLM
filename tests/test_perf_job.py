#!/usr/bin/env python3
"""Tests for igorlm/perf_job.py: the daemon's single-flight performance report job
(feature_dashboard Task 1.2; FR-7, FR-8, NFR-1, EC-2, EC-4, EC-5, EC-11).

The runner starts `performance.py --html PATH --no-open --progress --wait 5` as a child
process, follows its perf_progress lines, kills it at its time limit, and keeps the job's
state (in memory and in performance-job.json). Only one build runs at a time in the daemon;
the cross-process lock stays performance.py's own.

  * T-05 (perf_job half): structural, perf_job never imports the report modules into the
    daemon (no performance, cost or effectiveness import; no refresh/gather/background_scan).
  * T-07: two start() calls, the second from another thread, spawn exactly one child (a real
    performance.py on staged hermetic data); the second answers already=True.
  * T-09: a real build passes through `running` (step i/n parsed) to `done`, and the stamped
    report a reader sees stays the old one, byte for byte, until the final atomic write.
  * T-10: outcome(): the report child's exit cases (ported 1:1 from the rule the removed
    desktop indicator used), plus exit 3 as busy.
  * EC-11: a real busy run: another process holds PATH.lock, the real child waits its 5 s and
    exits 3, and the job ends `busy` with the child's message.
  * EC-2: a job file left `running` by another daemon (another boot_id) reads `interrupted`.
  * T-101 (feature_dashboard FR-60): the real build also writes performance-report.json next
    to the report, atomically: gather()'s dict with the 30-day series, the file the
    Performance tab's cards render from.
  * TM-2 (APPROVED by the user, feature_dashboard "User decisions" U-6): a stand-in builder
    child given through Runner's `argv` parameter: a small Python script that prints scripted
    perf_progress lines, sleeps, and exits 0/1/3 or hangs. It is the ONLY test double in this
    suite: it checks progress parsing, `timed_out` after a 1 s limit with the child killed,
    `failed` with the message, `busy` on 3, and that the stamped report stays untouched.

Hermetic: the staging of tests/test_performance_refresh.py (imported for its fixtures) points
HOME and every IGORLM_* path into a temp tree before any igorlm import, so nothing here
reads ~/.claude, ~/.config/igorlm or ~/.local/state.

Run: python3 tests/test_perf_job.py
"""
import ast
import datetime as dt
import json
import os
import sys
import tempfile
import textwrap
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_performance_refresh as prf  # noqa: E402  (stages HOME and IGORLM_* first)

from igorlm import ledger_stats as ls  # noqa: E402
from igorlm import performance as perf  # noqa: E402
try:
    from igorlm import perf_job as pj  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"perf_job not importable: {_exc}")
    pj = None

PERF_JOB = os.path.join(ROOT, "igorlm", "perf_job.py")
BOOT = "boot-test-0001"
TIMEOUT_MSG = ("The report was still running after 15 minutes and was stopped. Run "
               "`igorlmctl performance --html` in a terminal to see why.")


# ---- fixtures ------------------------------------------------------------------------------
def tmpdir():
    return tempfile.mkdtemp(dir=prf.SAFE, prefix="job-")


def stamped_report(d):
    """A finished (stamped) report file in `d`, as a reader would find it."""
    path = os.path.join(d, "performance-report.html")
    prf.write(path, "<!doctype html><html><body>old report\n"
              + perf.stamp_for(30, "a" * 40) + "\n</body></html>\n")
    return path


def runner(d, report, **kw):
    """A Runner whose job file lives in `d`."""
    return pj.Runner(report, BOOT, job_file=os.path.join(d, "performance-job.json"), **kw)


def stand_in(d, body):
    """TM-2: the stand-in builder child, a Python script running `body`. Returns its argv."""
    script = os.path.join(d, "stand_in.py")
    prf.write(script, "import sys, time\n" + textwrap.dedent(body))
    return [sys.executable, script]


def finished(r, timeout=60):
    assert r.wait(timeout), f"the job did not finish within {timeout} s: {r.job()}"
    return r.job()


def gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def job_file(d):
    with open(os.path.join(d, "performance-job.json")) as f:
        return json.load(f)


# ---- T-05: no report module in the daemon ---------------------------------------------------
HEAVY_MODULES = {"performance", "cost", "effectiveness"}
HEAVY_NAMES = {"refresh", "gather", "background_scan"}


def t05_perf_job_never_imports_the_report_modules():
    with open(PERF_JOB) as f:
        tree = ast.parse(f.read(), filename=PERF_JOB)
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names = {a.name.split(".")[-1] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            names = {a.name for a in n.names} | {(n.module or "").split(".")[-1]}
        else:
            continue
        assert not names & (HEAVY_MODULES | HEAVY_NAMES), (n.lineno, names)
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    used |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not used & HEAVY_NAMES, used & HEAVY_NAMES


def t05_dashboard_state_never_runs_the_report_in_the_daemon():
    """Evaluator L4: dashboard_state imports performance for its stamp only; it never calls
    the build (refresh, gather) or the history scan."""
    path = os.path.join(ROOT, "igorlm", "dashboard_state.py")
    with open(path) as f:
        tree = ast.parse(f.read(), filename=path)
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    used |= {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert not used & HEAVY_NAMES, used & HEAVY_NAMES


def t05_the_child_argv_is_the_unattended_progress_run():
    argv = pj.child_argv("/x/report.html")
    assert argv == [sys.executable, os.path.join(ROOT, "igorlm", "performance.py"), "--html",
                    "/x/report.html", "--no-open", "--progress", "--wait", "5"], argv


# ---- T-10: outcome() -----------------------------------------------------------------------
def t10_outcome_maps_every_exit_and_adds_busy():
    cases = [  # (code, last, killed) -> (state, message)
        ((-9, ("progress", 2, 6, "x"), True), (pj.TIMED_OUT, TIMEOUT_MSG)),
        ((0, ("done", "/r.html"), True), (pj.TIMED_OUT, TIMEOUT_MSG)),
        ((0, ("done", "/r.html"), False), (pj.DONE, None)),
        ((0, None, False), (pj.DONE, None)),
        ((1, ("done", "/r.html"), False),
         (pj.FAILED, "no section of the report could be computed")),
        ((1, ("error", "ValueError: boom"), False), (pj.FAILED, "ValueError: boom")),
        ((1, ("error", "boom (and the error page could not be written: x)"), False),
         (pj.FAILED, "boom (and the error page could not be written: x)")),
        ((-1, ("error", "could not start the report: e (the page could not be written)"), False),
         (pj.FAILED, "could not start the report: e (the page could not be written)")),
        ((1, ("progress", 3, 6, "x"), False),
         (pj.FAILED, "The report exited with code 1 before writing its page.")),
        ((-11, None, False),
         (pj.FAILED, "The report exited with code -11 before writing its page.")),
        ((3, ("error", "another performance run is in progress"), False),
         (pj.BUSY, "another performance run is in progress")),
        ((3, None, False), (pj.BUSY, pj.BUSY_TEXT)),
    ]
    for (code, last, killed), (state, message) in cases:
        got = pj.outcome(code, last, killed)
        assert (got.state, got.message) == (state, message), (code, last, killed, got)


def t10_the_time_limit_is_named_in_the_message():
    assert pj.TIMEOUT_S == 900
    assert pj.outcome(-9, None, True, limit_s=1).message.startswith(
        "The report was still running after 1 second and"), pj.outcome(-9, None, True, limit_s=1)
    assert "after 2 minutes" in pj.outcome(-9, None, True, limit_s=120).message


# ---- T-07 / T-09: the real child ------------------------------------------------------------
_built = [False]


def real_world(d):
    """The staged world, and a first stamped report built in it by the real child."""
    if not _built[0]:
        prf.world()
        _built[0] = True
    report = os.path.join(d, "performance-report.html")
    r = runner(d, report)
    assert not r.start().already
    job = finished(r, 300)
    assert job["state"] == pj.DONE, job
    assert perf.read_stamp(report), "the first build stamps the report"
    return report


def t07_two_starts_from_two_threads_spawn_one_child():
    d = tmpdir()
    report = real_world(d)
    r = runner(d, report)
    gate, results = threading.Barrier(2), []

    def click():
        gate.wait()
        results.append(r.start())

    threads = [threading.Thread(target=click) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(s.already for s in results) == [False, True], results
    assert results[0].job["id"] == results[1].job["id"], results
    assert results[0].job["pid"] == results[1].job["pid"] and results[0].job["pid"], results
    assert finished(r, 300)["state"] == pj.DONE
    again = r.start()                                   # a finished job does not block the next
    assert not again.already and again.job["id"] != results[0].job["id"], again
    assert finished(r, 300)["state"] == pj.DONE


def t09_a_real_build_runs_through_its_steps_and_keeps_the_old_report_until_the_end():
    d = tmpdir()
    report = real_world(d)
    with open(report, "rb") as f:
        old = f.read()
    r = runner(d, report)
    reader, index_lock = prf.Reader(report), prf.Held(prf.ENV["IGORLM_USAGE_INDEX"])
    steps = []
    reader.start()
    try:
        started = r.start()
        assert started.job["state"] == pj.RUNNING, started
        assert job_file(d)["state"] == pj.RUNNING and job_file(d)["boot_id"] == BOOT
        deadline = time.monotonic() + 1.0             # the usage catch-up waits on our flock
        while time.monotonic() < deadline:
            j = r.job()
            if j["step"] and (j["step"], j["steps"]) not in steps:
                steps.append((j["step"], j["steps"]))
            time.sleep(0.01)
        index_lock.release()
        job = finished(r, 300)
    finally:
        index_lock.release()
        reader.stop.set()
        reader.join()
    assert job["state"] == pj.DONE and job["message"] is None, job
    assert steps and all(n == len(perf.STEPS) for _i, n in steps), steps
    assert job_file(d)["state"] == pj.DONE
    with open(report, "rb") as f:
        new = f.read()
    assert perf.read_stamp(report), "the new report is stamped"
    texts = [t.encode("utf-8") for t in reader.reads]
    assert len(texts) >= 20, len(texts)
    first_new = next((i for i, t in enumerate(texts) if t != old), len(texts))
    assert all(t == old for t in texts[:first_new]), "the old report stayed byte-identical"
    assert all(t == new for t in texts[first_new:]), "the only other page seen is the new report"


def t101_a_real_build_writes_the_report_and_its_data_beside_it():
    d = tmpdir()
    report = real_world(d)
    data_file = os.path.join(d, "performance-report.json")
    assert perf.data_path_for(report) == data_file
    assert os.path.isfile(data_file), sorted(os.listdir(d))
    with open(data_file, encoding="utf-8") as f:
        data = json.load(f)
    assert {"generated_at", "window_days", "run", "headline", "claude_use", "igorlm",
            "overflow", "coverage", "errors"} <= set(data), sorted(data)
    assert data["window_days"] == 30 and data["errors"] == [], data["errors"]
    rows = ls.read_rows(prf.ENV["IGORLM_LEDGER"])
    today = dt.date.today()
    assert data["igorlm"]["per_tool_daily"] == ls.per_tool_daily(rows, 30, today)
    assert data["headline"]["savings_daily"] == ls.savings_daily(rows, 30, today)
    assert sum(x["calls"] for x in data["headline"]["savings_daily"]) == 3, "the staged ledger"
    assert os.path.getmtime(data_file) <= os.path.getmtime(report), "the data lands first"
    leftovers = sorted(n for n in os.listdir(d) if n not in (
        "performance-report.html", "performance-report.json", "performance-report.html.lock",
        "performance-job.json", "performance-job.json.bak"))
    assert leftovers == [], f"an atomic write leaves no temp file: {leftovers}"
    r = runner(d, report)                                 # a second build replaces it whole
    assert not r.start().already
    assert finished(r, 300)["state"] == pj.DONE
    with open(data_file, encoding="utf-8") as f:
        again = json.load(f)
    assert again["igorlm"]["per_tool_daily"] == data["igorlm"]["per_tool_daily"]


def ec11_a_build_held_by_another_process_ends_busy():
    d = tmpdir()
    report = real_world(d)
    with open(report, "rb") as f:
        old = f.read()
    held = prf.Held(report)                       # a real flock on PATH.lock: "a terminal run"
    try:
        r = runner(d, report)
        r.start()
        job = finished(r, 60)
    finally:
        held.release()
    assert job["state"] == pj.BUSY, job
    assert job["message"] == "another performance run is in progress", job
    with open(report, "rb") as f:
        assert f.read() == old


# ---- EC-2: a job left running by another daemon -------------------------------------------
def ec02_a_running_job_from_another_boot_reads_interrupted():
    d = tmpdir()
    path = os.path.join(d, "performance-job.json")
    prf.write(path, json.dumps({"id": "j1", "boot_id": "an-older-daemon", "pid": 123,
                                "state": "running", "started": 1.0, "ended": None,
                                "step": 2, "steps": 6, "label": "x", "message": None}))
    job = runner(d, os.path.join(d, "r.html")).job()
    assert job["state"] == pj.INTERRUPTED and job["message"] == pj.INTERRUPTED_TEXT, job
    assert job["id"] == "j1", job
    assert job_file(d)["state"] == pj.INTERRUPTED
    done = dict(job_file(d), state="done", message=None)
    prf.write(path, json.dumps(done))
    assert runner(d, os.path.join(d, "r.html")).job()["state"] == pj.DONE, \
        "a finished job from before the restart is shown as it ended"


def ec02_no_job_file_is_idle():
    d = tmpdir()
    job = runner(d, os.path.join(d, "r.html")).job()
    assert job["state"] == pj.IDLE and job["id"] is None, job


# ---- TM-2: the stand-in builder child (APPROVED, U-6) ----------------------------------------
def tm2_progress_lines_are_parsed_while_the_child_runs():
    d = tmpdir()
    report = stamped_report(d)
    argv = stand_in(d, """
        print("progress 1/6 check the indexes", flush=True)
        print("a warning line the runner ignores", flush=True)
        print("progress 3/6 effectiveness index: catch up or rebuild", flush=True)
        time.sleep(1.5)
        print("done " + sys.argv[0], flush=True)
        """)
    r = runner(d, report, argv=argv)
    r.start()
    deadline, seen = time.monotonic() + 10, None
    while time.monotonic() < deadline:
        j = r.job()
        if j["step"] == 3:
            seen = j
            break
        time.sleep(0.02)
    assert seen and seen["state"] == pj.RUNNING and seen["steps"] == 6, seen
    assert seen["label"] == "effectiveness index: catch up or rebuild", seen
    assert finished(r)["state"] == pj.DONE


def tm2_a_hanging_child_is_killed_at_the_limit_and_times_out():
    d = tmpdir()
    report = stamped_report(d)
    with open(report, "rb") as f:
        old = f.read()
    argv = stand_in(d, """
        print("progress 1/6 check the indexes", flush=True)
        time.sleep(600)
        """)
    r = runner(d, report, argv=argv, limit_s=1)
    t0 = time.monotonic()
    pid = r.start().job["pid"]
    job = finished(r, 30)
    assert time.monotonic() - t0 < 10, "killed at about the 1 s limit"
    assert job["state"] == pj.TIMED_OUT, job
    assert job["message"] == pj.outcome(-9, None, True, limit_s=1).message, job
    assert gone(pid), "the child was killed"
    with open(report, "rb") as f:
        assert f.read() == old


def tm2_a_failing_child_fails_with_its_message():
    d = tmpdir()
    report = stamped_report(d)
    with open(report, "rb") as f:
        old = f.read()
    argv = stand_in(d, """
        print("progress 2/6 Claude usage index: catch up or rebuild", flush=True)
        print("error OSError: disk full", flush=True)
        sys.exit(1)
        """)
    r = runner(d, report, argv=argv)
    r.start()
    job = finished(r)
    assert job["state"] == pj.FAILED and job["message"] == "OSError: disk full", job
    assert job["ended"] and job["ended"] >= job["started"], job
    assert job_file(d)["state"] == pj.FAILED
    with open(report, "rb") as f:
        assert f.read() == old


def tm2_exit_3_is_busy_with_the_childs_message():
    d = tmpdir()
    report = stamped_report(d)
    with open(report, "rb") as f:
        old = f.read()
    argv = stand_in(d, """
        print("error another performance run is in progress", flush=True)
        sys.exit(3)
        """)
    r = runner(d, report, argv=argv)
    r.start()
    job = finished(r)
    assert job["state"] == pj.BUSY, job
    assert job["message"] == "another performance run is in progress", job
    with open(report, "rb") as f:
        assert f.read() == old


def tm2_a_child_that_cannot_start_fails_at_once():
    d = tmpdir()
    report = stamped_report(d)
    r = runner(d, report, argv=[os.path.join(d, "no-such-interpreter")])
    started = r.start()
    assert not started.already
    job = finished(r, 5)
    assert job["state"] == pj.FAILED and "could not start the report" in job["message"], job


def tm2_an_argv_popen_refuses_fails_at_once_and_does_not_stick():
    """Evaluator M2: Popen raising something other than OSError (a NUL in the argv is a
    ValueError) must end the job, never leave it `running` with every Refresh joining it."""
    d = tmpdir()
    r = runner(d, stamped_report(d), argv=[sys.executable, "-c", "pass\0"])
    r.start()
    job = finished(r, 5)
    assert job["state"] == pj.FAILED and "could not start the report" in job["message"], job
    assert not r.start().already, "the next Refresh starts a build"


TESTS = [t05_perf_job_never_imports_the_report_modules,
         t05_the_child_argv_is_the_unattended_progress_run,
         t10_outcome_maps_every_exit_and_adds_busy,
         t10_the_time_limit_is_named_in_the_message,
         ec02_a_running_job_from_another_boot_reads_interrupted,
         ec02_no_job_file_is_idle,
         tm2_progress_lines_are_parsed_while_the_child_runs,
         tm2_a_hanging_child_is_killed_at_the_limit_and_times_out,
         tm2_a_failing_child_fails_with_its_message,
         tm2_exit_3_is_busy_with_the_childs_message,
         tm2_a_child_that_cannot_start_fails_at_once,
         tm2_an_argv_popen_refuses_fails_at_once_and_does_not_stick,
         t05_dashboard_state_never_runs_the_report_in_the_daemon,
         t07_two_starts_from_two_threads_spawn_one_child,
         t09_a_real_build_runs_through_its_steps_and_keeps_the_old_report_until_the_end,
         ec11_a_build_held_by_another_process_ends_busy,
         t101_a_real_build_writes_the_report_and_its_data_beside_it]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
