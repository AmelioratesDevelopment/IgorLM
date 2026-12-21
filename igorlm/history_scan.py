#!/usr/bin/env python3
"""The daemon's history-scan scheduler (feature_dashboard Task 1.1: FR-9, NFR-1, U-8; Phase 6:
FR-20..FR-22).

Claude Code deletes transcripts after about 30 days, so the cost and effectiveness indexes
must be scanned before that happens. The http daemon checks about 120 s after it starts and
then every hour; when `effectiveness.due_for_scan()` says a scan is due at the chosen cadence
(scan_cadence: Off, 1, 2, 4 (default), 8, 12 or 24 h, re-read at every check, FR-20) it runs
`effectiveness.background_scan()`. With the cadence Off a check starts no child at all (FR-21).
After a failure it waits 6 h before trying again.

`OnDemand` is the scan the dashboard's run route asks for (the launcher's scan on app launch,
FR-22): one child now, unless one runs already (its own or the scheduler's) or the cadence is
Off; `trigger()` answers at once and never waits for the child.

The scan never runs in the daemon's process (NFR-1, D-11): a cold build reads every
transcript and can hold hundreds of MB. The `Scheduler` thread runs this module's `--once`
CLI as a child process with a 1800 s limit, reads its one JSON line from a pipe, and logs one
journal line. `due_for_scan` stays the only "is it due" rule, and the indexes' own locks
serialize this scan against any other scanner (a CLI run, or a second daemon), so an overlap
is a no-op.

CLI: ``python -m igorlm.history_scan --once [--every SECONDS | --now]`` prints one JSON
line (``{"due", "ok", "pid", "cost", "effectiveness"}``; the last two only when a scan ran, and
``"off": true`` when the cadence is Off) and exits 0 when ok (a scan that is not due is ok), 1
when not, 2 for a usage error. `--every` is the interval the scheduler read (so the parent and
the child agree on one reading); without it the child reads the cadence itself; `--now` scans
whatever the last scan (the on-demand scan; its caller has already honoured Off).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import IO, Any, Literal

from igorlm import scan_cadence
from igorlm.hostos import procs as hostprocs

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THREAD_NAME = "history-scan"
ON_DEMAND_THREAD = "history-scan-now"
ENV_SWITCH = "IGORLM_HISTORY_SCAN"              # "0" disables start() (tests, kill switch)
ENV_FIRST_S = "IGORLM_HISTORY_SCAN_FIRST_S"     # the first check's delay (IT-1 shortens it)
ENV_PYTHON = "IGORLM_HISTORY_SCAN_PYTHON"       # the child's interpreter (default: this one;
                                                # bug_daemon_slow_stop RT-8 names a sleeper)
JOURNAL_PREFIX = "igorlm: history scan"
STOP_JOIN_S = 10.0                              # how long stop() waits for the thread
_STDERR_TAIL = 300                              # chars of a crashed child's stderr logged

MAX_FIRST_S = 86400.0                           # a larger (or infinite) override is ignored

# Outcomes of one check. Everything but OK, NOT_DUE and SWITCHED_OFF backs off.
Outcome = Literal["ok", "not_due", "off", "busy", "failed", "crashed", "timeout"]
OK: Outcome = "ok"
NOT_DUE: Outcome = "not_due"
SWITCHED_OFF: Outcome = "off"                   # the cadence is Off: no child was started
BUSY: Outcome = "busy"                          # another scan child of this process runs
FAILED: Outcome = "failed"
CRASHED: Outcome = "crashed"
TIMEOUT: Outcome = "timeout"
_ON_SCHEDULE = frozenset({OK, NOT_DUE, SWITCHED_OFF, BUSY})

# What OnDemand.trigger() answers (the run route's "status").
Trigger = Literal["started", "already running", "off"]
STARTED: Trigger = "started"
ALREADY: Trigger = "already running"
TRIGGER_OFF: Trigger = "off"
USAGE = "usage: python -m igorlm.history_scan --once [--every SECONDS | --now]"


@dataclass(frozen=True)
class Timing:
    """The scheduler's waits, in seconds: the first check after start, the regular check, the
    wait after a failure, and the child's time limit."""
    first_s: float = 120.0
    every_s: float = 3600.0
    backoff_s: float = 6 * 3600.0
    limit_s: float = 1800.0


@dataclass(frozen=True)
class RunResult:
    """What one check produced: its outcome, the journal line (None when nothing ran), the
    child's pid and exit status (None when it never started)."""
    outcome: Outcome
    line: str | None
    pid: int | None = None
    returncode: int | None = None


def next_wait(timing: Timing, outcome: str | None) -> float:
    """Seconds until the next check: `first_s` before the first one (outcome None),
    `every_s` after an ok, not-due, switched-off or busy check, `backoff_s` after anything
    else."""
    if outcome is None:
        return timing.first_s
    return timing.every_s if outcome in _ON_SCHEDULE else timing.backoff_s


def child_argv(every_s: float | None = None, now: bool = False) -> list[str]:
    """The scan child's command line; it runs with `cwd` the repo root (NFR-1). `every_s` is
    the interval the parent read (`--every`), `now` scans whatever the last scan (`--now`).
    The interpreter is IGORLM_HISTORY_SCAN_PYTHON when set, else this process's own."""
    argv = [os.environ.get(ENV_PYTHON) or sys.executable, "-m", "igorlm.history_scan",
            "--once"]
    if now:
        return argv + ["--now"]
    return argv if every_s is None else argv + ["--every", f"{every_s:g}"]


def journal_line(result: Mapping[str, Any], ok: bool) -> str:
    """The journal line for a scan that ran, with the daemon's prefix:
    ``igorlm: history scan ok|FAILED: cost <status>; effectiveness <status> (<error>)``.
    `ok` is the scheduler's verdict (the child's "ok" and its exit status together)."""
    parts = []
    for name in ("cost", "effectiveness"):
        entry = result.get(name) or {}
        error = entry.get("error")
        parts.append(f"{name} {entry.get('status')}" + (f" ({error})" if error else ""))
    verdict = "ok" if ok else "FAILED"
    return f"{JOURNAL_PREFIX} {verdict}: " + "; ".join(parts)


def parse_result(stdout: str) -> dict[str, Any] | None:
    """The child's result: the last stdout line that is a JSON object with "ok", or None."""
    for line in reversed(stdout.splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and "ok" in value:
            return value
    return None


def _tail(text: str) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1][-_STDERR_TAIL:] if lines else "no output"


def _judge(proc: subprocess.Popen[str], out: str, err: str) -> RunResult:
    result = parse_result(out)
    if result is None:
        return RunResult(CRASHED, f"{JOURNAL_PREFIX} FAILED: child exited {proc.returncode} "
                                  f"without a result ({_tail(err)})", proc.pid, proc.returncode)
    if not result.get("due"):
        return RunResult(NOT_DUE, None, proc.pid, proc.returncode)
    ok = bool(result.get("ok")) and proc.returncode == 0
    return RunResult(OK if ok else FAILED, journal_line(result, ok), proc.pid, proc.returncode)


def run_child(limit_s: float, cwd: str = REPO, env: Mapping[str, str] | None = None,
              started: Callable[[subprocess.Popen[str] | None], None] | None = None,
              argv: list[str] | None = None) -> RunResult:
    """Run one `--once` child (`argv`, default child_argv()), kill it at `limit_s`, and judge
    what it printed. Never raises for a child that cannot start, crashes or overruns: each is
    an outcome. `started` is told the child once it runs and None once it has been reaped
    (Scheduler.stop kills it)."""
    try:
        proc = subprocess.Popen(argv or child_argv(), cwd=cwd,
                                env=None if env is None else dict(env),
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                errors="replace")
    except OSError as e:
        return RunResult(CRASHED, f"{JOURNAL_PREFIX} FAILED: child did not start "
                                  f"({type(e).__name__}: {e})")
    if started:
        started(proc)
    try:
        return _wait(proc, limit_s)
    finally:
        if started:
            started(None)


def _kill(child: subprocess.Popen[str]) -> None:
    """Stop the scan child now, through the host layer, so that its return code says "killed"
    on both systems (hostprocs.killed): Popen.kill() leaves exit code 1 on Windows, which is
    also what a scan that failed exits with. A child that has just exited is left alone."""
    if child.poll() is None:
        try:
            hostprocs.kill(child.pid)
        except OSError:                             # it has just exited
            pass


def _wait(proc: subprocess.Popen[str], limit_s: float) -> RunResult:
    with proc:
        try:
            out, err = proc.communicate(timeout=limit_s)
        except subprocess.TimeoutExpired:
            _kill(proc)
            proc.communicate()
            return RunResult(TIMEOUT, f"{JOURNAL_PREFIX} FAILED: killed after its "
                                      f"{limit_s:g} s limit", proc.pid, proc.returncode)
    return _judge(proc, out, err)


class ScanSlot:
    """This process's one scan child (FR-22's single flight, both ways): the Scheduler and
    OnDemand each claim the slot before they start a child and release it once the child is
    reaped, so neither starts a scan while the other's runs. Its lock is innermost: nothing
    is called while it is held."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held = False

    def claim(self) -> bool:
        """Take the slot: True when it was free, False when a scan child holds it."""
        with self._lock:
            if self._held:
                return False
            self._held = True
            return True

    def release(self) -> None:
        """Free the slot (its holder's child has been reaped, or never started)."""
        with self._lock:
            self._held = False

    def busy(self) -> bool:
        """True while a scan child holds the slot."""
        with self._lock:
            return self._held


SLOT = ScanSlot()                               # the daemon's; tests may give their own


class Scheduler:
    """One daemon thread that checks, runs a child scan when due, and waits by `next_wait`.

    The waits use threading.Event.wait, which runs on the monotonic clock, so a clock jump
    neither skips nor repeats a check (EC-19). `snapshot()` reports the last check. Each check
    reads the cadence first (`interval`, scan_cadence.current_interval_s by default): Off
    starts no child (outcome SWITCHED_OFF); otherwise the child is told that interval. A check
    that finds `slot` (SLOT) held by an on-demand scan starts nothing either (outcome BUSY).

    Attributes:
        timing: the waits and the child's limit.
    """

    def __init__(self, timing: Timing | None = None, cwd: str = REPO,
                 env: Mapping[str, str] | None = None, stream: IO[str] | None = None,
                 interval: Callable[[], float | None] | None = None,
                 slot: ScanSlot | None = None) -> None:
        self.timing = timing or Timing()
        self._cwd, self._env, self._stream = cwd, env, stream
        self._interval = interval or scan_cadence.current_interval_s
        self._slot = slot or SLOT
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._child: subprocess.Popen[str] | None = None
        self._state: dict[str, Any] = {"runs": 0, "outcome": None, "line": None, "pid": None,
                                       "returncode": None, "at": None,
                                       "next_wait_s": next_wait(self.timing, None)}

    def start(self) -> None:
        """Start the thread (once; a second call does nothing)."""
        with self._lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(target=self._loop, name=THREAD_NAME, daemon=True)
            self._thread.start()

    def stop(self, timeout: float = STOP_JOIN_S) -> None:
        """End the thread: kill a child scan that is running (the indexes are written
        atomically, so a killed scan loses only its own pass) and wait for the thread. Outside
        systemd nothing else would reap that child or enforce its limit."""
        self._stop.set()
        with self._lock:
            child = self._child
        if child is not None:
            _kill(child)
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def alive(self) -> bool:
        """True while the thread runs."""
        return self._thread is not None and self._thread.is_alive()

    def snapshot(self) -> dict[str, Any]:
        """A copy of the last check: runs, outcome, line, pid, returncode, at (epoch), and
        next_wait_s."""
        with self._lock:
            return dict(self._state)

    def _log(self, line: str) -> None:
        _log(self._stream, line)

    def running_child(self) -> subprocess.Popen[str] | None:
        """The child scan that is running now, or None."""
        with self._lock:
            return self._child

    def _running(self, child: subprocess.Popen[str] | None) -> None:
        with self._lock:
            self._child = child
            if child is not None and self._stop.is_set():
                _kill(child)                        # stop() ran just before this child started

    def _check(self) -> RunResult:
        try:
            every = self._interval()                # FR-20: read at every check, no restart
            if every is None:
                return RunResult(SWITCHED_OFF, None)
            if not self._slot.claim():              # an on-demand scan runs: it does this one
                return RunResult(BUSY, None)
        except Exception as e:                      # the thread must outlive any surprise
            return _scheduler_error(e)
        try:
            return run_child(self.timing.limit_s, self._cwd, self._env, self._running,
                             argv=child_argv(every_s=every))
        except Exception as e:
            return _scheduler_error(e)
        finally:
            self._slot.release()

    def _loop(self) -> None:
        wait = next_wait(self.timing, None)
        while not self._stop.wait(wait):
            result = self._check()
            if result.line and not self._stop.is_set():  # a kill by stop() is no failure
                self._log(result.line)
            wait = next_wait(self.timing, result.outcome)
            with self._lock:
                self._state.update(runs=self._state["runs"] + 1, outcome=result.outcome,
                                   line=result.line, pid=result.pid,
                                   returncode=result.returncode, at=time.time(),
                                   next_wait_s=wait)


def _log(stream: IO[str] | None, line: str) -> None:
    """One journal line on `stream` (stderr by default)."""
    try:
        print(line, file=stream or sys.stderr, flush=True)
    except (OSError, ValueError):                   # a closed journal must not stop the scans
        pass


def _scheduler_error(e: Exception) -> RunResult:
    return RunResult(CRASHED, f"{JOURNAL_PREFIX} FAILED: scheduler error "
                              f"({type(e).__name__}: {e})")


def switched_off(environ: Mapping[str, str] | None = None) -> bool:
    """True when IGORLM_HISTORY_SCAN=0 (tests, the kill switch) switches every scan off."""
    return (os.environ if environ is None else environ).get(ENV_SWITCH, "1") == "0"


class OnDemand:
    """The scan asked for now (FR-22: the run route, which the launcher calls on app launch).

    Single flight: `trigger()` claims the process's scan slot (SLOT, shared with the
    Scheduler) and starts one child (`--once --now`) on a thread of its own, answering at once;
    while the slot is held (this runner's child or the scheduler's) it answers ALREADY, and
    with the cadence Off (or the kill switch) TRIGGER_OFF, starting nothing. A cadence
    switched to Off while a child runs lets that child finish (EC-31); so does an Off chosen
    between trigger()'s cadence read and its start, the same race seen a moment earlier. The
    scan never runs in this process (NFR-1): the child is the same `--once` CLI the scheduler
    runs.

    Args:
        limit_s: the child's time limit (Timing.limit_s).
        cwd, env, stream: as Scheduler's.
        interval: the cadence reader (scan_cadence.current_interval_s); None means Off.
        slot: the scan slot shared with the Scheduler (SLOT).
    """

    def __init__(self, limit_s: float = Timing.limit_s, cwd: str = REPO,
                 env: Mapping[str, str] | None = None, stream: IO[str] | None = None,
                 interval: Callable[[], float | None] | None = None,
                 slot: ScanSlot | None = None) -> None:
        self._limit_s, self._cwd, self._env, self._stream = limit_s, cwd, env, stream
        self._interval = interval or scan_cadence.current_interval_s
        self._slot = slot or SLOT
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._child: subprocess.Popen[str] | None = None
        self._stopped = False
        self._state: dict[str, Any] = {"runs": 0, "outcome": None, "line": None, "pid": None,
                                       "returncode": None, "started": None, "at": None}

    def trigger(self, environ: Mapping[str, str] | None = None) -> Trigger:
        """Start one scan child now, unless the cadence is Off (TRIGGER_OFF) or a scan runs
        (ALREADY). Returns at once: STARTED means the child's thread is running."""
        if switched_off(environ) or self._interval() is None:
            return TRIGGER_OFF
        with self._lock:
            if self._stopped:
                return TRIGGER_OFF
            if not self._slot.claim():              # released by _run once the child is reaped
                return ALREADY
            self._state.update(started=time.time(), outcome=None, line=None, pid=None,
                               returncode=None, at=None)
            self._thread = threading.Thread(target=self._run, name=ON_DEMAND_THREAD,
                                            daemon=True)
            try:
                self._thread.start()
            except RuntimeError:                    # no thread: give the slot back
                self._slot.release()
                raise
        return STARTED

    def running(self) -> bool:
        """True while a scan child of this process runs, this runner's or the scheduler's."""
        return self._slot.busy()

    def alive(self) -> bool:
        """True while this runner's thread runs."""
        return self._thread is not None and self._thread.is_alive()

    def snapshot(self) -> dict[str, Any]:
        """A copy of the last on-demand scan: runs, outcome, line, pid, returncode, started
        and at (epoch times of its start and its end)."""
        with self._lock:
            return dict(self._state)

    def stop(self, timeout: float = STOP_JOIN_S) -> None:
        """Kill a running child and wait for its thread; trigger() starts nothing after."""
        with self._lock:
            self._stopped = True
            child, thread = self._child, self._thread
        if child is not None:
            _kill(child)
        if thread is not None:
            thread.join(timeout)

    def _running(self, child: subprocess.Popen[str] | None) -> None:
        with self._lock:
            self._child = child
            if child is not None and self._stopped:
                _kill(child)                        # stop() ran just before this child started

    def _run(self) -> None:
        try:
            try:
                result = run_child(self._limit_s, self._cwd, self._env, self._running,
                                   argv=child_argv(now=True))
            except Exception as e:                  # the thread must record any surprise
                result = _scheduler_error(e)
            with self._lock:
                stopped = self._stopped
            if result.line and not stopped:
                _log(self._stream, result.line)
            with self._lock:
                self._state.update(runs=self._state["runs"] + 1, outcome=result.outcome,
                                   line=result.line, pid=result.pid,
                                   returncode=result.returncode, at=time.time())
        finally:
            self._slot.release()                    # recorded first: idle means "it ended"


_scheduler: Scheduler | None = None
_scheduler_lock = threading.Lock()
_on_demand: OnDemand | None = None


def _seconds(environ: Mapping[str, str], name: str, default: float) -> float:
    try:
        value = float(environ.get(name, ""))
    except ValueError:
        return default
    return value if math.isfinite(value) and 0 <= value <= MAX_FIRST_S else default


def start(environ: Mapping[str, str] | None = None) -> Scheduler | None:
    """Start this process's one scheduler, unless IGORLM_HISTORY_SCAN=0. Called only from
    the http daemon (server.py); importing this module starts nothing. Returns the scheduler
    (the running one on a second call), or None when switched off."""
    global _scheduler
    environ = os.environ if environ is None else environ
    if switched_off(environ):
        return None
    with _scheduler_lock:
        if _scheduler is None or not _scheduler.alive():
            timing = Timing(first_s=_seconds(environ, ENV_FIRST_S, Timing.first_s))
            _scheduler = Scheduler(timing)
            _scheduler.start()
        return _scheduler


def current() -> Scheduler | None:
    """This process's scheduler, or None when start() has not run."""
    return _scheduler


def on_demand() -> OnDemand:
    """This process's one on-demand scan runner (made on first use; the run route's)."""
    global _on_demand
    with _scheduler_lock:
        if _on_demand is None:
            _on_demand = OnDemand()
        return _on_demand


def stop(timeout: float = STOP_JOIN_S) -> None:
    """Stop and forget this process's scheduler and on-demand runner (a no-op when none
    runs). Each kills its running child at once, then waits up to `timeout` for its thread
    (the daemon's exit passes a short one, so the second child's kill is not held up)."""
    global _scheduler, _on_demand
    with _scheduler_lock:
        if _scheduler is not None:
            _scheduler.stop(timeout)
            if not _scheduler.alive():          # never forget a thread that still runs
                _scheduler = None
        if _on_demand is not None:
            _on_demand.stop(timeout)
            if not _on_demand.alive():          # likewise: never forget a running child
                _on_demand = None


def _brief(entry: Mapping[str, Any]) -> dict[str, Any]:
    out = {"status": entry.get("status")}
    if entry.get("error"):
        out["error"] = entry["error"]
    return out


def once(every_s: float | None = None, now: bool = False) -> int:
    """The child's work: scan when due (at `every_s`, else at the cadence read now; always
    with `now`), print one JSON line, return the exit status. A cadence that is Off scans
    nothing and says "off" (FR-21)."""
    from igorlm import effectiveness             # only the child ever imports the scan
    result: dict[str, Any] = {"due": False, "ok": True, "pid": os.getpid()}
    interval = every_s if every_s is not None else scan_cadence.current_interval_s()
    if interval is None and not now:
        result["off"] = True
    elif now or effectiveness.due_for_scan(effectiveness.last_scan_time(), interval=interval):
        out = effectiveness.background_scan()
        result.update(due=True, ok=all(v.get("status") == "ok" for v in out.values()),
                      **{name: _brief(entry) for name, entry in out.items()})
    print(json.dumps(result), flush=True)
    return 0 if result["ok"] else 1


def _parse_args(args: list[str]) -> tuple[float | None, bool] | None:
    """(every_s, now) of `--once [--every SECONDS | --now]`, or None for anything else."""
    if args == ["--once"]:
        return None, False
    if args == ["--once", "--now"]:
        return None, True
    if len(args) != 3 or args[:2] != ["--once", "--every"]:
        return None
    try:
        every = float(args[2])
    except ValueError:
        return None
    return (every, False) if math.isfinite(every) and every > 0 else None


def main(argv: list[str] | None = None) -> int:
    """`--once [--every SECONDS | --now]` runs one check; anything else is a usage error
    (exit 2)."""
    parsed = _parse_args(sys.argv[1:] if argv is None else argv)
    if parsed is None:
        print(USAGE, file=sys.stderr)
        return 2
    return once(*parsed)


if __name__ == "__main__":
    sys.exit(main())
