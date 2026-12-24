"""The daemon's performance report job: one build at a time, as a child process
(feature_dashboard Task 1.2; FR-7, FR-8, NFR-1).

The Performance tab's Refresh asks `Runner.start()` for a build. The runner spawns
`performance.py --html PATH --no-open --progress --wait 5` (D-11: never inside the daemon,
whose memory a rebuild would bloat), follows the child's perf_progress lines, kills it at its
time limit (900 s), and keeps the job's state in memory and in
`<state>/performance-job.json` (atomic, statefile).

Two layers keep builds single-flight, each with its own job:

  * in this process, `Runner.start()` holds the job lock, so a second click, tab or window
    joins the running job instead of starting a child;
  * across processes, performance.py's own `PATH.lock` (unchanged): a build held by the
    report timer or a terminal run makes the child exit 3, and the job ends `busy`.

`--no-open` makes the child's run unattended, so it never replaces a stamped report with a
progress, error or all-failed page, and its final write is atomic: the old report stays shown
until the new one is stamped.

A job file left `running` by another daemon process (another `boot_id`: the daemon was
restarted, and systemd killed the child with the unit's cgroup) reads `interrupted`.

outcome() is the one copy of the rule that turns the child's exit into a result.

Stdlib only, plus briefing_log, perf_progress and statefile: this module never imports the
report modules.
"""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from typing import Any, NamedTuple

from igorlm import briefing_log
from igorlm import perf_progress
from igorlm import statefile
from igorlm.hostos import files as hostfiles

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PERFORMANCE_SCRIPT = os.path.join(REPO, "igorlm", "performance.py")
TIMEOUT_S = 900                 # 15 minutes, as systemd/igorlm-report.service gives a run
LOCK_WAIT_S = 5                 # the child's --wait for another run's PATH.lock
JOB_FILE = "performance-job.json"

IDLE, RUNNING, DONE, FAILED = "idle", "running", "done", "failed"
TIMED_OUT, BUSY, INTERRUPTED = "timed_out", "busy", "interrupted"
STATES = (IDLE, RUNNING, DONE, FAILED, TIMED_OUT, BUSY, INTERRUPTED)
BUSY_TEXT = "another build is running: this tab shows its report when it is done"
INTERRUPTED_TEXT = "the last build was interrupted by a restart: press Refresh"
NO_SECTION_TEXT = "no section of the report could be computed"


class Outcome(NamedTuple):
    """How a finished build ended: one of STATES, and the message to show (None when done)."""
    state: str
    message: str | None


class Started(NamedTuple):
    """start()'s answer: the job (a snapshot), and True when it was already running."""
    job: dict
    already: bool


# ---- the rule: the child's exit -> a result --------------------------------------------------
def _span(limit_s: float) -> str:
    if limit_s >= 60 and limit_s % 60 == 0:
        return f"{int(limit_s // 60)} minutes"
    return f"{limit_s:g} second" + ("" if limit_s == 1 else "s")


def _failure_message(code: int, last: tuple | None, killed: bool, limit_s: float) -> str | None:
    """The failure message for a child's exit, or None when it wrote the report (exit 0 or a
    `done` line) and was not killed."""
    if killed:
        return (f"The report was still running after {_span(limit_s)} and was stopped. "
                "Run `igorlmctl performance --html` in a terminal to see why.")
    if code == 0 or (last and last[0] == "done"):
        return None
    if last and last[0] == "error":
        return last[1]
    return f"The report exited with code {code} before writing its page."


def outcome(code: int, last: tuple | None, killed: bool,
            limit_s: float = TIMEOUT_S) -> Outcome:
    """The job's end state and message for a child that exited with `code`.

    Exit 3 is `busy`: another process held the report's lock. A dashboard never frames the
    child's error page, so every failure carries its message.

    Args:
        code: the child's exit code (-1 when it could not be started).
        last: the last perf_progress.parse() event the child printed, or None.
        killed: True when the child was killed at its time limit.
        limit_s: that limit, named in the timeout message.
    """
    message = _failure_message(code, last, killed, limit_s)
    if killed:
        return Outcome(TIMED_OUT, message)
    if code == 0:
        return Outcome(DONE, None)
    if code == 3:
        return Outcome(BUSY, last[1] if last and last[0] == "error" else BUSY_TEXT)
    return Outcome(FAILED, message or NO_SECTION_TEXT)   # None: a `done` line, every section failed


# ---- the child and the job file ---------------------------------------------------------------
def child_argv(report_path: str) -> list[str]:
    """The build: performance.py on this interpreter, unattended, with progress lines."""
    return [sys.executable, PERFORMANCE_SCRIPT, "--html", report_path, "--no-open",
            "--progress", "--wait", str(LOCK_WAIT_S)]


def job_path(state_dir: str | None = None) -> str:
    """<state>/performance-job.json (state_dir() under the current HOME by default)."""
    return os.path.join(state_dir or briefing_log.state_dir(), JOB_FILE)


def _idle(boot_id: str) -> dict:
    return {"id": None, "boot_id": boot_id, "pid": None, "state": IDLE, "started": None,
            "ended": None, "step": None, "steps": None, "label": None, "message": None}


def _read_job(path: str) -> dict | None:
    """The job file's job, or None when it is absent, unreadable or not a job."""
    try:
        doc = json.loads(hostfiles.read_replaced(path).decode("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("state") not in STATES:
        return None
    return doc


def _write(path: str, job: dict) -> None:
    """Persist `job` atomically; a job file that cannot be written costs only the notice a
    restarted daemon gives, so it is logged, never raised."""
    try:
        statefile.save_state(path, job)
    except OSError as e:
        print(f"igorlm: performance job file not written: {e}", file=sys.stderr)


class Runner:
    """The daemon's one performance report job (single-flight in this process).

    Args:
        report_path: the report the child writes (dashboard_state.report_path()).
        boot_id: this daemon process's identity; a `running` job file with another one was
            left by a daemon that is gone, and reads `interrupted`.
        argv: the child's command line; child_argv(report_path) by default.
        limit_s: the child is killed after this many seconds.
        job_file: where the job is kept; job_path() by default.
        cwd: the child's working directory (the repository root).
    """

    def __init__(self, report_path: str, boot_id: str, *, argv: Sequence[str] | None = None,
                 limit_s: float = TIMEOUT_S, job_file: str | None = None,
                 cwd: str = REPO) -> None:
        self.report_path = report_path
        self.boot_id = boot_id
        self.limit_s = limit_s
        self.cwd = cwd
        self._argv = list(argv) if argv is not None else child_argv(report_path)
        self._file = job_file or job_path()
        self._lock = threading.Lock()
        self._finished = threading.Event()
        self._finished.set()
        self._job = self._recover()

    # ---- the public surface ----
    def job(self) -> dict:
        """A snapshot of the current (or last) job."""
        with self._lock:
            return dict(self._job)

    def start(self) -> Started:
        """Start a build unless one runs; then answer the running job and already=True."""
        with self._lock:
            if self._job["state"] == RUNNING:
                return Started(dict(self._job), True)
            self._job = dict(_idle(self.boot_id), id=secrets.token_hex(8), state=RUNNING,
                             started=time.time())
            self._finished.clear()
            try:
                child = subprocess.Popen(self._argv, cwd=self.cwd, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         text=True, encoding="utf-8", errors="replace")
            except (OSError, ValueError, TypeError) as e:   # ValueError: a NUL in the argv
                why = f"could not start the report: {e} (the page could not be written)"
                self._end(outcome(-1, ("error", why), False, self.limit_s))
                return Started(dict(self._job), False)
            self._job["pid"] = child.pid
            self._save()
            threading.Thread(target=self._follow, args=(child,), name="perf-job",
                             daemon=True).start()
            return Started(dict(self._job), False)

    def wait(self, timeout: float | None = None) -> bool:
        """Block until no build runs (at most `timeout` s); True when none does."""
        return self._finished.wait(timeout)

    # ---- the worker ----
    def _follow(self, child: subprocess.Popen) -> None:
        """The child's progress lines, its time limit and its end (worker thread)."""
        killed = threading.Event()

        def kill() -> None:
            if child.poll() is None:
                killed.set()
                child.kill()

        timer = threading.Timer(self.limit_s, kill)
        timer.daemon = True
        timer.start()
        last = None
        try:
            last = self._read(child)
        finally:                            # the job ends whatever happened: never stuck running
            code = child.wait()             # the timer still bounds a child that stopped talking
            timer.cancel()
            child.stdout.close()
            with self._lock:
                self._end(outcome(code, last, killed.is_set(), self.limit_s))

    def _read(self, child: subprocess.Popen) -> tuple | None:
        """Follow the child's stdout to its end; the last perf_progress event, or None."""
        last = None
        try:
            for text in child.stdout:
                event = perf_progress.parse(text)
                if event:
                    last = event
                    if event[0] == "progress":
                        self._step(event)
        except OSError as e:
            last = ("error", f"lost the report's output: {e} (the page could not be written)")
        return last

    def _step(self, event: tuple) -> None:
        _kind, i, n, label = event
        with self._lock:
            self._job.update(step=i, steps=n, label=label)
            self._save()

    # ---- state (callers hold self._lock) ----
    def _end(self, result: Outcome) -> None:
        self._job.update(state=result.state, message=result.message, ended=time.time())
        self._save()
        self._finished.set()

    def _save(self) -> None:
        _write(self._file, self._job)

    def _recover(self) -> dict:
        """The job file's last job; one another daemon left running reads interrupted."""
        doc = _read_job(self._file)
        if doc is None:
            return _idle(self.boot_id)
        job: dict[str, Any] = dict(_idle(self.boot_id), **doc)
        if job["state"] == RUNNING and job.get("boot_id") != self.boot_id:
            job.update(state=INTERRUPTED, message=INTERRUPTED_TEXT)
            _write(self._file, job)
        return job
