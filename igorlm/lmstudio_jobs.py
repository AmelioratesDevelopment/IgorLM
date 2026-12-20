"""The LM Studio management job: one machine-wide mechanism that waits for LM Studio to be idle,
holds the healer off, runs one step, restarts and reloads, verifies, and survives a daemon
restart (feature_lmstudio_management Phase 2, Tasks 2.2-2.4; FR-14, FR-15, FR-16, NFR-3, NFR-4).

  Runner.start(spec, when)  one job per machine: a lifetime flock (lmstudio-job.lock) and a
                            persisted record (lmstudio-job.json, schema 1). Refused before any
                            port when the host is view-only, when the wake gate is off for a
                            disruptive job (EC-8: an `lms` call could wake LM Studio mid-update),
                            for an elevating argv (NFR-7), while another job runs, or, for
                            when="now", while lmstudio_busy.reasons() says LM Studio is in use
  the state table           waiting-idle -> holding -> running -> restarting -> reloading ->
                            verifying -> done, or failed / interrupted (_ARROWS, as
                            catalog_jobs; NFR-6)
  the hold                  <state>/lmstudio-hold.json {until, reason, job}, mode 0600: while it
                            is live, lmstudio.launch_plan answers "held", so neither the healer
                            nor A1 relaunches LM Studio mid-update. Released when the step ends
                            (before the healer's launch), fails, or expires
  the maintenance window    <state>/lmstudio-window.json {schema, from, until, reason, opened_at}
                            (feature_shared_lmstudio_keeper FR-K31): at most 12 h, at most 24 h
                            ahead, a reason required; while it is open a protected identifier
                            may be unloaded by a user-started action. A corrupt file is none
  restart-and-reload        the one sequence (Task 2.4): write the hold, quit LM Studio if it
                            runs (the desktop app through lmstudio_power's Quit, llmster with
                            `lms daemon down`: the quit port) or unload this machine's models,
                            run the step, release the hold, launch through the healer, kick the
                            healer's load of the approved profile, verify
  long verbs                in a Launcher, bounded (NFR-4, D-M9): TransientLauncher runs them in
                            a transient unit of the service manager through service_control (a
                            systemd user unit on Linux, a supervised run on Windows; it
                            survives a daemon restart, as update_job does), LocalLauncher in a
                            process tree of the daemon's own where there is no service manager.
                            Both wrap the argv (igorlm/marked_run.py, no shell) so the log's
                            last line records its exit code, and the job reads its outcome
                            from there
  resume()                  at daemon start: waiting-idle resumes, a long verb is re-attached
                            to by its handle, a quick step that died with the daemon is
                            interrupted, and a restart sequence is finished from the record
  the bench session         (feature_igorlm_bench Phase C2, FR-C10..FR-C12) a Spec with a
                            `session` runs its own steps over SessionPorts: holding prepares
                            (FR-C14 re-checked, the snapshot and the saved files persisted
                            before the hold), writes a `bench` hold and unloads the chat
                            model; running loads entry X and waits under a lease; `end`, a
                            lapsed lease, `max_s` or a swap failure lead to restoring (unload,
                            put files back), then the hold is released, the healer kicked and
                            the before/after snapshot verified. resume() restores a session
                            that was past preparing

Who calls it: the management actions (Phases 3-4) build the Specs; Phase 2 delivers the runner,
the hold and the sequence, wired in server.py and resumed at daemon start. Stdlib only.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import secrets
import shlex
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple, Protocol

from igorlm import lmstudio_busy
from igorlm import lms_variants
from igorlm import marked_run
from igorlm import service_control
from igorlm import statefile
from igorlm.hostos import files as hostfiles
from igorlm.hostos import locks
from igorlm.hostos import procs as hostprocs

WAITING_IDLE, HOLDING, RUNNING = "waiting-idle", "holding", "running"
RESTARTING, RELOADING, VERIFYING = "restarting", "reloading", "verifying"
RESTORING = "restoring"      # a bench session only (Phase C2): unload X, put files back
DONE, FAILED, INTERRUPTED, IDLE = "done", "failed", "interrupted", "idle"
NON_TERMINAL = (WAITING_IDLE, HOLDING, RUNNING, RESTARTING, RELOADING, VERIFYING, RESTORING)
TERMINAL = (DONE, FAILED, INTERRUPTED)
NOW, WHEN_IDLE, UNLOAD_FIRST = "now", "when-idle", "unload-first"
WHENS = (NOW, WHEN_IDLE, UNLOAD_FIRST)
JOB_FILE, LOCK_FILE, HOLD_FILE, LOG_FILE = (
    "lmstudio-job.json", "lmstudio-job.lock", "lmstudio-hold.json", "lmstudio-job.log")
SCHEMA, FILE_MODE = 1, 0o600
POLL_S = 2.0                 # the busy rule's sampling interval and the launcher's poll
QUIET_S = 10.0               # D-M6: a quiet window this long
IDLE_WAIT_S = 30 * 60.0      # D-M6: waiting for idle is bounded
VERIFY_S = 5 * 60.0          # the healer's load of the approved profile, then the verify
HOLD_S = 45 * 60.0           # a hold's expiry: bounds a crash (EC-5, EC-6)
LIMIT_S = 30 * 60.0          # D-M9: a long verb's bound (RuntimeMaxSec on Linux)
QUICK_TIMEOUT_S = 120.0      # quick verbs, as server._lms's default
KILL_GRACE_S = 2.0
LOG_TAIL_BYTES = 4096
UNIT_PREFIX = "igorlm-lmstudio-job-"
EXIT_MARK = marked_run.MARK      # "igorlm-exit:", the last line of a long verb's log
_EXIT_RE = re.compile(rf"^{EXIT_MARK} (-?\d+)$", re.M)
_ELEVATORS = frozenset({"sudo", "pkexec", "doas", "su", "runas", "osascript"})
VIEW_ONLY = ("view-only: IgorLM does not manage this LM Studio (no engine here uses it), so "
             "it changes nothing here")
WAKE_GATE_OFF = ("IGORLM_LMS_WAKE_GATE=0: an lms call could start LM Studio in the middle of "
                 "the update, so IgorLM does not start it")
JOB_RUNS = "a job runs: an LM Studio job is already running; wait for it to finish"
DAEMON_RESTARTED = "the IgorLM daemon restarted during this step; run it again"
SESSION_RESTARTED = "the IgorLM daemon restarted during the benchmark session"
# The events that end a bench session and lead to its restore (Phase C2, FR-C11).
SESSION_ENDS = ("end", "lease_lapsed", "max_reached", "swap_failed")
HOLD_EXTRA_KEYS = ("until", "reason", "job")
BENCH_HOLD = "bench"         # a bench session's hold kind (bench_session.active() reads it)
USER_HOLD = "user"           # the user's own hold (`igorlmctl lmstudio hold`, the keeper plan)
USER_HOLD_JOB = "user-hold"  # its job name in its document
# The user's hold lives in a file of its own, so a management job or a bench session (each of
# which writes and then removes HOLD_FILE) can never erase it mid-game, and it never erases theirs.
USER_HOLD_FILE = "lmstudio-user-hold.json"
USER_HOLD_EFFECT = ("IgorLM loads no model and the keeper stands down; `igorlmctl lmstudio "
                    "release` ends it")
LEASE_GRACE_S = 60.0         # a bench hold outlives its lease by this much: the worker's restore
                             # starts (and rewrites the hold) before the gate could open
RESTORE_TRIES = 3            # a session's restore is tried this often before it fails


# ---- the state machine (pure) -------------------------------------------------------------------
class Step(NamedTuple):
    """step()'s answer: the next state, the error text (None: none), and a note, non-empty only
    for an event the table has no arrow for (the state is then unchanged)."""
    state: str
    error: str | None
    note: str


def _arrows() -> dict[tuple[str, str], tuple[str, str | None]]:
    """(state, event) -> (next state, error template or None)."""
    a: dict[tuple[str, str], tuple[str, str | None]] = {}
    for s in NON_TERMINAL:
        a[(s, "error")] = (FAILED, "internal: {}")
        a[(s, "interrupted")] = (INTERRUPTED, "{}")
    a.update({
        (WAITING_IDLE, "stop"): (INTERRUPTED, "stopped: {}"),
        (WAITING_IDLE, "quiet"): (HOLDING, None),
        (WAITING_IDLE, "timeout"): (FAILED, "LM Studio did not become idle: {}"),
        (WAITING_IDLE, "unload_failed"): (FAILED, "unload: {}"),
        # Only a job that disturbs nothing (a download) is ever stopped while it runs: the
        # runner refuses "stop_download" for a disruptive one (never mid-select or mid-restart).
        (RUNNING, "stop_download"): (INTERRUPTED, "stopped: {}"),
        (HOLDING, "held"): (RUNNING, None),
        (HOLDING, "quit_failed"): (FAILED, "quit: {}"),
        (HOLDING, "unload_failed"): (FAILED, "unload: {}"),
        (RUNNING, "restart"): (RESTARTING, None),
        (RUNNING, "reload"): (RELOADING, None),
        (RUNNING, "done"): (DONE, None),
        (RUNNING, "step_failed"): (FAILED, "{}"),
        (RUNNING, "timeout"): (FAILED, "timeout: {}"),
        (RESTARTING, "launched"): (RELOADING, None),
        (RESTARTING, "launch_failed"): (FAILED, "LM Studio did not come back: {}"),
        (RELOADING, "kicked"): (VERIFYING, None),
        (RELOADING, "no_reload"): (DONE, None),           # a restart that reloads nothing
        (VERIFYING, "verified"): (DONE, None),
        (VERIFYING, "verify_failed"): (FAILED, "verify: {}"),
        # The bench session (Phase C2): none of these events is ever sent to a management job.
        (HOLDING, "refused"): (FAILED, "refused: {}"),
        (RESTORING, "restored"): (RELOADING, None),
        (RESTORING, "restore_failed"): (FAILED, "restore: {}"),
        (VERIFYING, "session_failed"): (FAILED, "{}"),
    })
    for s in (HOLDING, RUNNING):
        for event in SESSION_ENDS:
            a[(s, event)] = (RESTORING, None)
    return a


_ARROWS = _arrows()


def step(state: str, event: str, detail: str = "") -> Step:
    """The next state of a job in `state` on `event`; `detail` fills the error text."""
    arrow = _ARROWS.get((state, event))
    if arrow is None:
        return Step(state, None, f"illegal: {event!r} in state {state!r}")
    nxt, template = arrow
    return Step(nxt, None if template is None else template.format(detail), "")


def disturbing(record: Mapping | None) -> bool:
    """A job is past waiting-idle and not finished: LM Studio is held or being changed (the
    catalog's install refusal asks this, RT-3)."""
    return bool(record) and record.get("state") in NON_TERMINAL and \
        record.get("state") != WAITING_IDLE


def rollback_target(record: Mapping | None) -> tuple[str, str] | None:
    """(name, version) of the selection a job recorded before it changed it, or None (the
    inventory's rollback mark; Phase 3's select writes it)."""
    prev = (record or {}).get("previous")
    if isinstance(prev, Mapping) and isinstance(prev.get("name"), str) and \
            isinstance(prev.get("version"), str):
        return prev["name"], prev["version"]
    return None


def elevating(argv: Sequence[str]) -> bool:
    """NFR-7: the argv names an elevation tool anywhere (`env sudo ...` too): never run,
    whatever a spec says."""
    return any(os.path.basename(str(a)) in _ELEVATORS for a in argv)


# ---- the hold (Task 2.2) -------------------------------------------------------------------------
def hhmm(epoch: float) -> str:
    """Local "HH:MM" of `epoch` (every hold line's clock time)."""
    return time.strftime("%H:%M", time.localtime(epoch))


def _hold_path(state_dir: str, name: str = HOLD_FILE) -> str:
    return os.path.join(state_dir, name)


def _read_hold(state_dir: str, name: str = HOLD_FILE) -> dict | None:
    try:
        with open(_hold_path(state_dir, name), encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("until"), (int, float)) or \
            isinstance(doc.get("until"), bool):
        return None
    return doc


def write_hold(state_dir: str, reason: str, job: str, until: float,
               extra: Mapping[str, Any] | None = None) -> None:
    """Hold the healer off until `until` (epoch seconds) for `reason`. `extra` adds fields a
    kind of hold carries (a bench session's {"kind": "bench", "entry", "ends_by"}); it never
    replaces until, reason or job."""
    os.makedirs(state_dir, exist_ok=True)
    doc = {k: v for k, v in (extra or {}).items() if k not in HOLD_EXTRA_KEYS}
    doc.update(until=until, reason=reason, job=job)
    statefile.save_text(_hold_path(state_dir), json.dumps(doc), FILE_MODE)


def hold_extra(doc: Mapping) -> dict:
    """The fields of a hold document beyond until, reason and job (write_hold's `extra`)."""
    return {k: v for k, v in doc.items() if k not in HOLD_EXTRA_KEYS}


def active_hold(state_dir: str, now: float) -> dict | None:
    """The live hold {until, reason, job}, or None: no file, a corrupt one, or an expired one
    (ignored once `until` passes: a job that died cannot hold LM Studio down for good)."""
    doc = _read_hold(state_dir)
    return doc if doc is not None and now < doc["until"] else None


def release_hold(state_dir: str, job: str | None = None) -> None:
    """Remove the hold; with `job`, only that job's hold."""
    doc = _read_hold(state_dir)
    if job is not None and doc is not None and doc.get("job") != job:
        return
    with contextlib.suppress(FileNotFoundError):
        os.unlink(_hold_path(state_dir))


def write_user_hold(state_dir: str, reason: str, until: float) -> None:
    """The user's hold until `until` (epoch seconds), in its own file (USER_HOLD_FILE)."""
    os.makedirs(state_dir, exist_ok=True)
    doc = {"until": until, "reason": reason, "job": USER_HOLD_JOB, "kind": USER_HOLD}
    statefile.save_text(_hold_path(state_dir, USER_HOLD_FILE), json.dumps(doc), FILE_MODE)


def active_user_hold(state_dir: str, now: float) -> dict | None:
    """The user's live hold, or None (no file, a corrupt one, or an expired one)."""
    doc = _read_hold(state_dir, USER_HOLD_FILE)
    return doc if doc is not None and now < doc["until"] else None


def release_user_hold(state_dir: str) -> bool:
    """Remove the user's hold file. True when the hold was still live (an expired file is
    removed too, but there was nothing to release)."""
    live = active_user_hold(state_dir, time.time()) is not None
    try:
        os.unlink(_hold_path(state_dir, USER_HOLD_FILE))
    except FileNotFoundError:
        return False
    return live


# ---- the maintenance window (feature_shared_lmstudio_keeper Task 6.2, FR-K31) -------------------
# One bounded record beside the user hold: while it is open, IgorLM may unload a protected
# identifier when a user-started action asks (bench, Free until needed, a management job;
# lmstudio_owner.unload_refusal). It never starts or stops anything itself.
WINDOW_FILE = "lmstudio-window.json"
WINDOW_SCHEMA = 1
WINDOW_MAX_S = 12 * 3600.0          # a window is at most this long
WINDOW_AHEAD_S = 24 * 3600.0        # and begins at most this far ahead (--at)
WINDOW_PAST_S = 60.0                # a start this far back is "now" (--at HH:MM this minute)
WINDOW_REASON_MAX = 200             # NFR-K12: no surface echoes more than this
WINDOW_FILE_MAX = 4096


class Window(NamedTuple):
    """An open or coming maintenance window: from `start` to `until` (exclusive), epoch s."""
    start: float
    until: float
    reason: str
    opened_at: float


def _seconds_ok(value: object) -> bool:
    """A finite number of seconds. A JSON integer too large for a float (10**400 fits in the
    4 KiB cap) is not one: math.isfinite raises OverflowError on it, so it is invalid."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _reason_ok(value: object) -> bool:
    return (isinstance(value, str) and bool(value.strip()) and len(value) <= WINDOW_REASON_MAX
            and value.isprintable())


def window_problem(now: float, seconds: object, reason: object, start: object = None) -> str:
    """Why a window of `seconds` from `start` (None: now) may not be opened at `now`, or "".
    Pure."""
    if not _seconds_ok(seconds) or not 0 < seconds <= WINDOW_MAX_S:
        return f"the window's length must be above 0 and at most {int(WINDOW_MAX_S) // 3600} h"
    if not _reason_ok(reason):
        return (f"a reason is required: one printable line of at most {WINDOW_REASON_MAX} "
                "characters (who said OK, and for what)")
    if start is not None and not _seconds_ok(start):
        return "the start must be a time (epoch seconds)"
    if start is not None and start < now - WINDOW_PAST_S:
        return "the start is in the past"
    if start is not None and start > now + WINDOW_AHEAD_S:
        return f"the start may be at most {int(WINDOW_AHEAD_S) // 3600} h ahead"
    return ""


def _window_from(doc: object) -> Window | None:
    """The Window a parsed file holds, or None when anything is off (then there is none)."""
    if not isinstance(doc, dict) or doc.get("schema") != WINDOW_SCHEMA:
        return None
    start, until, opened = doc.get("from"), doc.get("until"), doc.get("opened_at")
    if not (_seconds_ok(start) and _seconds_ok(until) and _seconds_ok(opened)):
        return None
    if not 0 < until - start <= WINDOW_MAX_S or not _reason_ok(doc.get("reason")):
        return None
    return Window(float(start), float(until), doc["reason"], float(opened))


def read_window(state_dir: str) -> Window | None:
    """The window record, or None: no file, a symlink (never followed), not a regular file,
    over WINDOW_FILE_MAX bytes, or anything a valid record does not hold (NFR-K12)."""
    path = _hold_path(state_dir, WINDOW_FILE)
    try:
        if os.path.islink(path):        # where the open itself cannot refuse a link (Windows)
            return None
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)   # a FIFO never blocks
                     | getattr(os, "O_NONBLOCK", 0) | hostfiles.O_BINARY)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as f:
        try:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return None
            raw = f.read(WINDOW_FILE_MAX + 1)
        except OSError:
            return None
    if len(raw) > WINDOW_FILE_MAX:
        return None
    try:
        return _window_from(json.loads(raw.decode("utf-8")))
    except ValueError:
        return None


def open_window(state_dir: str, now: float, seconds: float, reason: str,
                start: float | None = None) -> Window:
    """Write the window from `start` (None: now) for `seconds`, replacing any other.

    Raises:
        ValueError: window_problem()'s reason; nothing is written.
    """
    problem = window_problem(now, seconds, reason, start)
    if problem:
        raise ValueError(problem)
    begin = max(float(now if start is None else start), float(now))
    w = Window(begin, begin + float(seconds), reason.strip(), float(now))
    os.makedirs(state_dir, exist_ok=True)
    doc = {"schema": WINDOW_SCHEMA, "from": w.start, "until": w.until, "reason": w.reason,
           "opened_at": w.opened_at}
    statefile.save_text(_hold_path(state_dir, WINDOW_FILE), json.dumps(doc), FILE_MODE)
    return w


def standing_window(state_dir: str, now: float) -> Window | None:
    """The window that is open or still to come at `now` (now < until), or None: no record,
    an invalid one, or a window that has ended."""
    w = read_window(state_dir)
    return w if w is not None and now < w.until else None


def window_span(state_dir: str, now: float) -> tuple[float, float] | None:
    """(from, until) of a window that is open or still to come at `now`; None otherwise. The
    unload refusal and bench begin read it (lmstudio_owner.window_open / window_covers)."""
    w = standing_window(state_dir, now)
    return (w.start, w.until) if w is not None else None


def active_window(state_dir: str, now: float) -> Window | None:
    """The window open at `now` (from <= now < until), or None."""
    w = read_window(state_dir)
    return w if w is not None and w.start <= now < w.until else None


def close_window(state_dir: str, now: float) -> Window | None:
    """Remove the window file (a link is removed, never followed). The window that was open
    or still to come, or None when there was none to close."""
    w = standing_window(state_dir, now)
    try:
        os.unlink(_hold_path(state_dir, WINDOW_FILE))
    except FileNotFoundError:
        return None
    return w


def clock_text(epoch: float, now: float) -> str:
    """HH:MM on `now`'s day, else "YYYY-MM-DD HH:MM" (a window may start tomorrow)."""
    same = time.localtime(epoch)[:3] == time.localtime(now)[:3]
    return hhmm(epoch) if same else time.strftime("%Y-%m-%d %H:%M", time.localtime(epoch))


def window_text(w: Window, now: float) -> str:
    """The status line of a window: "maintenance window open until 21:30 (<reason>)" or
    "maintenance window from 20:00 until 22:00 (<reason>)" while it is still to come (a time
    on another day carries its date)."""
    when = (f"open until {clock_text(w.until, now)}" if w.start <= now
            else f"from {clock_text(w.start, now)} until {clock_text(w.until, now)}")
    return f"maintenance window {when} ({w.reason})"


def window_journal(event: str, w: Window, now: float) -> str:
    """The journal line of a window `event` (opened, scheduled, replaced, closed): "igorlm:
    maintenance window opened: 20:00-22:00 (<reason>)" (a time on another day carries its
    date)."""
    return (f"igorlm: maintenance window {event}: {clock_text(w.start, now)}-"
            f"{clock_text(w.until, now)} ({w.reason})")


def session_ends(doc: Mapping) -> float:
    """When a bench session's hold says the session ends: its `ends_by` (the session's
    maximum), else the hold's own `until` (the lease)."""
    ends = doc.get("ends_by")
    return ends if isinstance(ends, (int, float)) and not isinstance(ends, bool) \
        else doc["until"]


def bench_line(doc: Mapping) -> str:
    """FR-C16's one line for a bench session's hold: "benchmark session: <entry>, ends by
    HH:MM" (doctor and the session status)."""
    return f"benchmark session: {doc.get('entry') or '?'}, ends by {hhmm(session_ends(doc))}"


def benchmarking_text(entry: str, ends: float) -> str:
    """What an IgorLM call says while a bench session holds LM Studio (FR-C15; the gate's
    text and FR-K20's notice quote it)."""
    return f"IgorLM is benchmarking {entry} on this machine until about {hhmm(ends)}"


def others_text(others: Mapping, ends: float, entry: str) -> str:
    """FR-K20 (feature_shared_lmstudio_keeper): what the OTHER callers of the chat instance see
    while a shared-role session has it unloaded. `others` is {"chat": identifier, "jit": LM
    Studio's Just-in-Time setting (True / False / None: not read)}."""
    jit = others.get("jit")
    if jit is True:
        effect = ("make LM Studio load it again beside the benchmarked model (JIT is on), "
                  "which takes GPU memory from the run")
    elif jit is False:
        effect = "get HTTP 400 'model not found' (JIT is off)"
    else:
        effect = ("get HTTP 400 'model not found' unless JIT loading is on (LM Studio's setting "
                  "could not be read)")
    return (f"{others.get('chat') or '?'} is unloaded until about {hhmm(ends)}. Other callers of "
            f"it (containers, LM Link peers) {effect}; IgorLM calls get "
            f"'{benchmarking_text(entry, ends)}'.")


def others_line(doc: Mapping) -> str | None:
    """FR-K20's notice for a bench hold that carries `others` (doctor and Home, while the
    session holds), else None."""
    others = doc.get("others")
    if not isinstance(others, Mapping):
        return None
    return others_text(others, session_ends(doc), doc.get("entry") or "?")


def hold_text(doc: Mapping) -> str:
    """What a live hold says to an IgorLM call and to the keeper (feature_shared_lmstudio_keeper
    FR-K15): "LM Studio is held by the user (gaming) until 21:30", a bench session's line, or
    "LM Studio is held for maintenance (<reason>) until HH:MM"."""
    when = hhmm(doc["until"])
    if doc.get("kind") == BENCH_HOLD:
        return bench_line(doc)
    if doc.get("kind") == USER_HOLD:
        why = doc.get("reason") or "no reason given"
        return f"LM Studio is held by the user ({why}) until {when}"
    return f"LM Studio is held for maintenance ({doc.get('reason') or '?'}) until {when}"


def hold_doctor_lines(state_dir: str, now: float) -> list[str]:
    """Doctor's hold lines: the user's live hold (feature_shared_lmstudio_keeper FR-K15), then
    a live job hold, or a stale one (its job died), named once and then removed (EC-6). A live
    bench session's hold is named as the session (FR-C16)."""
    user = active_user_hold(state_dir, now)
    lines = ([f"lm studio  : HELD by the user until {hhmm(user['until'])} "
              f"({user.get('reason') or '?'}): {USER_HOLD_EFFECT}"] if user else [])
    return lines + _job_hold_lines(state_dir, now)


def _job_hold_lines(state_dir: str, now: float) -> list[str]:
    doc = _read_hold(state_dir)
    if doc is None:
        return []
    when = hhmm(doc["until"])
    if now < doc["until"] and doc.get("kind") == BENCH_HOLD:
        others = others_line(doc)
        return [f"lm studio  : {bench_line(doc)}: every IgorLM tool call fails loud until "
                "it ends", *([f"lm studio  : {others}"] if others else [])]
    if now < doc["until"]:
        return [f"lm studio  : HELD by IgorLM until {when} ({doc.get('reason') or '?'}): "
                "the healer does not relaunch it until the job releases the hold"]
    release_hold(state_dir, doc.get("job"))
    return [f"lm studio  : a stale maintenance hold ({doc.get('reason') or '?'}, expired "
            f"{when}) was ignored and is now removed"]


# ---- launchers (long verbs, D-M9) ----------------------------------------------------------------
class Launched(NamedTuple):
    """A launcher's start: whether it runs, its handle (a unit name or a process group id), and
    the launcher's message."""
    ok: bool
    handle: str
    detail: str


class Ended(NamedTuple):
    """A launcher's status: whether the verb ended, whether it succeeded, and why."""
    done: bool
    ok: bool
    detail: str


class Launcher(Protocol):
    """Runs one long verb and reports on it by handle (so a new daemon can re-attach)."""

    def start(self, argv: Sequence[str], log_path: str, limit_s: float) -> Launched: ...

    def status(self, handle: str, log_path: str) -> Ended: ...

    def stop(self, handle: str) -> None: ...


def wrap(argv: Sequence[str]) -> list[str]:
    """`argv` under the wrapper that appends its exit code to the log as the last line
    (igorlm/marked_run.py, run by this interpreter: no shell, so the same on every system)."""
    return [sys.executable, os.path.abspath(marked_run.__file__), *argv]


def exit_from_log(text: str) -> int | None:
    """The exit code wrap() recorded last, or None when none is recorded."""
    found = _EXIT_RE.findall(text or "")
    return int(found[-1]) if found else None


def log_tail(path: str | None, limit: int = LOG_TAIL_BYTES) -> str:
    """The end of a log file (never the whole file), "" when it cannot be read."""
    if not path:
        return ""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - limit))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


NO_EXIT_CODE = "it ended without recording an exit code"


def _outcome(log_path: str) -> Ended:
    code = exit_from_log(log_tail(log_path))
    if code is None:
        return Ended(True, False, NO_EXIT_CODE)
    return Ended(True, code == 0, "exit 0" if code == 0 else f"exit {code}")


def _kill_group(proc: subprocess.Popen) -> None:
    """The one place this module stops a process: a long verb's own process tree (NFR-4),
    which LocalLauncher started with hostprocs.start_tree, so it holds nothing else. The
    whole tree is asked first where the system can ask (SIGTERM to the group on Linux), and
    whoever is left KILL_GRACE_S later (one that ignores it) is ended; the leader is reaped
    (hostprocs.end_tree: Windows cannot ask a tree with no window, and ends it at once)."""
    hostprocs.end_tree(proc, KILL_GRACE_S)


# Every local verb this process started and has not seen end, by handle (the leader's pid).
# One table for every LocalLauncher of the process: a handle is "ours" exactly while this
# process holds its Popen, whichever launcher object is asked.
_LOCAL_VERBS: dict[str, subprocess.Popen] = {}


class LocalLauncher:
    """A long verb in its own process tree (a daemon child): where no service manager is
    available, and in tests. A daemon restart ends it with the daemon (D-M9 b)."""

    def __init__(self) -> None:
        self._procs = _LOCAL_VERBS

    def start(self, argv: Sequence[str], log_path: str, limit_s: float) -> Launched:
        try:
            with open(log_path, "ab") as log:
                proc = hostprocs.start_tree(wrap(argv), stdin=subprocess.DEVNULL, stdout=log,
                                            stderr=subprocess.STDOUT)
        except OSError as e:
            return Launched(False, "", f"could not start {argv[0]}: {e}")
        self._procs[str(proc.pid)] = proc
        return Launched(True, str(proc.pid), f"pid {proc.pid}")

    def _alive(self, handle: str) -> bool:
        """The verb's leader still runs (reaped when it ended). A handle this process did not
        start, or has already seen end, reads as ended: a daemon restart ends a local verb
        (D-M9 b), and a bare pid may have been reused by another process."""
        proc = self._procs.get(handle)
        return proc is not None and proc.poll() is None

    def status(self, handle: str, log_path: str) -> Ended:
        if not handle.isdigit():
            return Ended(True, False, f"not a process handle: {handle!r}")
        if self._alive(handle):
            return Ended(False, False, "running")
        self._procs.pop(handle, None)
        return _outcome(log_path)

    def stop(self, handle: str) -> None:
        """Stop the verb's whole process tree (_kill_group: asked first, then ended; the
        leader is reaped). A handle this process did not start is never signalled (its pid
        may belong to someone else now)."""
        proc = self._procs.pop(handle, None)
        if proc is not None:
            _kill_group(proc)


class TransientLauncher:
    """A long verb in a transient unit of the service manager (service_control.run_transient:
    a systemd user unit on Linux, a supervised run on Windows), outside the daemon's cgroup
    (its Job Object), so an IgorLM restart or update never reaches it (D-M9 a). The manager
    ends it at RuntimeMaxSec; the job stops it at its own bound too."""

    STATUS_ERRORS_MAX = 5           # consecutive unreadable statuses before it is given up

    def __init__(self, platform: str | None = None, unit_prefix: str = UNIT_PREFIX) -> None:
        self._platform = platform
        self._prefix = unit_prefix          # a test names its throwaway units apart
        self._errors: dict[str, int] = {}

    def start(self, argv: Sequence[str], log_path: str, limit_s: float) -> Launched:
        unit = self._prefix + time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
        out = service_control.run_transient(
            unit, wrap(argv), log_path=log_path, description="IgorLM LM Studio job",
            properties=(f"RuntimeMaxSec={int(limit_s)}",), platform=self._platform)
        return Launched(out.ok, unit, out.message)

    def status(self, handle: str, log_path: str) -> Ended:
        st = service_control.transient_status(handle, platform=self._platform)
        if st.error:
            n = self._errors[handle] = self._errors.get(handle, 0) + 1
            if n < self.STATUS_ERRORS_MAX:
                return Ended(False, False, f"its unit could not be read ({st.error})")
            self.stop(handle)               # never leave a verb running behind a free slot
            return Ended(True, False, f"its unit could not be read {n} times: {st.error}; "
                                      f"it was stopped")
        self._errors.pop(handle, None)
        if st.active:
            return Ended(False, False, "running")
        ended = _outcome(log_path)
        if ended.detail == NO_EXIT_CODE:
            return Ended(True, False, "it ended without recording an exit code (its service "
                                      "manager may have stopped it at its time limit)")
        return ended

    def stop(self, handle: str) -> None:
        service_control.stop_units([handle], platform=self._platform)


# ---- verify (FR-16) ------------------------------------------------------------------------------
def _has_instance(model: object, name: str) -> bool:
    """An /api/v1/models record has a loaded instance of `name`: its model key (a key@quant
    variant either way), or since catalog slice 3b an instance id, which is what the healer's
    autoload model is once it comes from the catalog (the catalog identifier,
    catalog._v1_config's match)."""
    if not isinstance(model, dict) or not model.get("loaded_instances"):
        return False
    key = str(model.get("key") or "")
    if lms_variants.same_model(key, name) or lms_variants.same_model(name, key):
        return True
    return any(isinstance(i, dict) and i.get("id") == name for i in model["loaded_instances"])


def api_checks(base_url: str, model_key: str,
               get_json: Callable[[str, float], Any]) -> Callable[[], list[tuple[bool, str]]]:
    """The verify checks Phase 2 makes: LM Studio's API answers, and the healer's chat model has
    a loaded instance (by model key or instance id, any device: _has_instance()).

    Catalog slice 3b is merged (integration/pilot 2798740), so the "is it LOCAL" check is now
    possible without a new reader: catalog.instance_view(entry, identifier, `lms ps --json`
    rows) answers local / peer:<device> / absent / unknown, and setup_check's S15 (state_of's
    IN_LIST or file_instances) is the verdict to re-evaluate after a restart. The healer's load
    the kick starts is 3b's pinned load (catalog.load_plan through server._load_spec). Phase 3
    adds those checks here, with the engine's runtime directory and S12's tier
    (catalog.runtime_match); Phase 2 does not build them."""
    def checks() -> list[tuple[bool, str]]:
        try:
            doc = get_json(base_url.rstrip("/") + "/api/v1/models", 5.0)
        except (OSError, ValueError) as e:
            return [(False, f"LM Studio's API is not answering: {e}"),
                    (False, f"{model_key} is not loaded")]
        models = doc.get("models") if isinstance(doc, dict) else None
        loaded = any(_has_instance(m, model_key) for m in models or ())
        return [(True, "LM Studio's API answers"),
                (loaded, f"{model_key} is loaded" if loaded else f"{model_key} is not loaded")]
    return checks


# ---- the runner ---------------------------------------------------------------------------------
class Spec(NamedTuple):
    """What one job does.

    Attributes:
        action: The action id (A4, M1-M7).
        label: What the dialog and the record call it.
        argv: The step; argv[0] "lms" is LM Studio's CLI. () for none (a plain restart).
        long: The step runs in a Launcher with a bound (else the gated quick lms port).
        disruptive: Waits for idle and holds the healer (FR-14, FR-15).
        restart: Quit LM Studio before the step and launch it after (M5, M6).
        reload: Kick the healer's load and verify afterwards (FR-16).
        unload: Unload this machine's models before the step (the select path, M7).
        session: A bench session (Phase C2): {entry, identifier, size, lease_s, max_s}
            (bench_session.session_spec builds it). The job then runs the session's own steps
            over Ports.session, and the other flags only describe it.
    """
    action: str
    label: str
    argv: tuple[str, ...] = ()
    long: bool = False
    disruptive: bool = True
    restart: bool = False
    reload: bool = False
    unload: bool = False
    session: Mapping[str, Any] | None = None


class RestartPorts(NamedTuple):
    """The restart-and-reload sequence's ports (server.py wires them).

    Attributes:
        running: () -> an LM Studio process is alive (EC-15: no Quit when none is).
        quit: () -> (ok, detail): lmstudio_power's Quit (desktop) or `lms daemon down`.
        unload: () -> (ok, detail): this machine's models only (lms_variants.is_local).
        launch: () -> (ok, detail): the healer's launch, server._ensure_lmstudio(force=True).
        kick: () -> None: start the healer's load of the approved profile.
        checks: () -> [(ok, detail)]: the verify checks (api_checks()).
    """
    running: Callable[[], bool]
    quit: Callable[[], tuple[bool, str]]
    unload: Callable[[], tuple[bool, str]]
    launch: Callable[[], tuple[bool, str]]
    kick: Callable[[], None]
    checks: Callable[[], list[tuple[bool, str]]]


class SessionPorts(NamedTuple):
    """A bench session's ports (server.py wires them; feature_igorlm_bench FR-C10..FR-C13).
    Each takes the job's session dict.

    Attributes:
        prepare: (session, job id) -> (state, "") or (None, refusal): FR-C14 re-checked now
            that LM Studio is idle, then the snapshot ("before"), the autoload chat instance
            ("chat", None when none is loaded) and the copies of the files the swap may write
            ("saved"). Nothing in LM Studio is changed.
        unload_chat: (session) -> (ok, detail): unload the local chat instance (a no-op when
            none was loaded).
        load: (session) -> (ok, detail): load entry X through the healer's one catalog load
            path and check it is loaded at its pins.
        restore: (session) -> (ok, detail): unload X and every local instance that is new or
            changed since "before", then put back every saved file (FR-C12 steps 1-2).
        diffs: (session) -> [difference]: bench_session.diff_live(before, a snapshot now).
        kick: () -> None: the healer's load of the autoload model, a follower kick that runs
            even when a resolution (which skipped load-chat during the session) is in flight.
        contention: (session) -> ["contended: ..."]: bench_session.contention(before, now),
            the foreign instances that changed on a shared host (feature_shared_lmstudio_keeper
            FR-K17); recorded beside the restore, never a failure. [] by default.
    """
    prepare: Callable[[Mapping, str], tuple[dict | None, str]]
    unload_chat: Callable[[Mapping], tuple[bool, str]]
    load: Callable[[Mapping], tuple[bool, str]]
    restore: Callable[[Mapping], tuple[bool, str]]
    diffs: Callable[[Mapping], list[str]]
    kick: Callable[[], None]
    contention: Callable[[Mapping], list[str]] = lambda _session: []


class Ports(NamedTuple):
    """The runner's ports (server.py wires them).

    Attributes:
        state_dir: () -> the state directory (record, lock, hold, log).
        snapshot: () -> lmstudio_busy's snapshot of what uses LM Studio now.
        wake_gate_on: () -> IGORLM_LMS_WAKE_GATE is not "0".
        applies: () -> IgorLM manages this host's LM Studio (not view-only).
        lms: (*args, timeout=) -> (rc, output): the gated, bounded server._lms (quick verbs).
        lms_bin: () -> the lms executable a long verb runs.
        launcher: the Launcher for long verbs.
        restart: the RestartPorts.
        session: the SessionPorts, or None: then a bench session is refused.
        lifecycle_refusal: (action) -> why IgorLM may not restart or update LM Studio here
            (another system owns it, feature_shared_lmstudio_keeper FR-K4), or None.
        lms_gate: () -> why a long `lms` verb may not start now (the shared role's strict
            gate: LM Studio's API must answer, feature_shared_lmstudio_keeper FR-K6), or None.
    """
    state_dir: Callable[[], str]
    snapshot: Callable[[], Mapping]
    wake_gate_on: Callable[[], bool]
    applies: Callable[[], bool]
    lms: Callable[..., tuple[int, str]]
    lms_bin: Callable[[], str]
    launcher: Launcher
    restart: RestartPorts
    session: SessionPorts | None = None
    lifecycle_refusal: Callable[[str], str | None] = lambda _action: None
    lms_gate: Callable[[], str | None] = lambda: None


_LIFECYCLE_VERBS = frozenset({("daemon", "up"), ("daemon", "down"), ("daemon", "update"),
                              ("server", "start"), ("server", "stop")})


def lifecycle_action(spec: Spec) -> str | None:
    """What lifecycle action a job takes on LM Studio itself (FR-K4): "restarting LM Studio"
    for a restart, "`lms daemon update`" etc. for a step that starts, stops or updates it,
    else None (a model or runtime verb, a bench session). Pure."""
    if spec.restart:
        return "restarting LM Studio"
    argv = tuple(spec.argv)
    if argv[:1] == ("lms",) and argv[1:3] in _LIFECYCLE_VERBS:
        return f"`{' '.join(argv[:3])}`"
    return None


class Refused(Exception):
    """A job was not started; the message says why."""


class NotAllowed(Exception):
    """stop() or dismiss() does not apply to the job as it is."""


def _log(msg: str) -> None:
    print(f"igorlm: lmstudio job: {msg}", flush=True)


class Runner:
    """The one LM Studio management job slot of this machine (module docstring). The timing
    knobs default to the plan's values; tests pass small ones."""

    def __init__(self, ports: Ports, *, poll_s: float = POLL_S, quiet_s: float = QUIET_S,
                 idle_wait_s: float = IDLE_WAIT_S, verify_s: float = VERIFY_S,
                 hold_s: float = HOLD_S, limit_s: float = LIMIT_S,
                 clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time) -> None:
        self.ports = ports
        self.poll_s, self.quiet_s, self.idle_wait_s = poll_s, quiet_s, idle_wait_s
        self.verify_s, self.hold_s, self.limit_s = verify_s, hold_s, limit_s
        self._clock, self._wall = clock, wall
        self._write = threading.RLock()           # the record's writes in this process
        self._stop = threading.Event()
        self._workers = threading.Condition()
        self._active = 0
        self._owned: str | None = None
        self._lease_until: float | None = None   # a bench session's lease (wall clock)
        self._end = False                         # a bench session's `end` was asked for

    # ---- the public verbs ----
    def job(self) -> dict | None:
        """The persisted job, or None."""
        return read_record(self.ports.state_dir())

    def start(self, spec: Spec, when: str = WHEN_IDLE) -> dict:
        """Start one job (module docstring for the refusals). Returns its first record.

        Raises:
            Refused: with the reason; nothing was written and no port was called.
        """
        self._refusal(spec, when)
        with self._write:
            fd = self._take_lock()
            if fd is None:
                raise Refused(JOB_RUNS)
            try:
                self._unresumed()
                reasons = lmstudio_busy.reasons(self.ports.snapshot()) if spec.disruptive \
                    else []
                if when == NOW and reasons:
                    raise Refused("busy: " + "; ".join(reasons))
                job = self._new_job(spec, when, reasons)
                self._save(job)
            except BaseException:
                os.close(fd)
                raise
            self._end = False
            self._lease_until = (self._wall() + float(spec.session["lease_s"])
                                 if spec.session is not None else None)
            self._spawn(job, fd)
        return dict(job)

    def renew(self, job_id: str) -> dict:
        """Extend a bench session's lease (FR-C11) by its lease_s from now, and the hold's
        `until` with it once the hold is written. Returns the record.

        Raises:
            NotAllowed: `job_id` is not this daemon's running session, or it is ending.
        """
        with self._write:
            job = self._session_job(job_id)
            if job["state"] not in (WAITING_IDLE, HOLDING, RUNNING) or self._end:
                raise NotAllowed(f"the benchmark session is {job['state']}: it ended and is "
                                 f"being restored, so it cannot be renewed")
            self._lease_until = self._wall() + float(job["session"]["lease_s"])
            sd = self.ports.state_dir()
            hold = _read_hold(sd)
            if hold is not None and hold.get("job") == job_id:
                write_hold(sd, hold.get("reason") or job["label"], job_id,
                           self._lease_until + LEASE_GRACE_S, hold_extra(hold))
            return job

    def end_session(self, job_id: str) -> dict:
        """End a bench session (the CLI's `end`): while waiting for idle it stops there;
        otherwise the worker restores. A finished session is answered as it is (idempotent).

        Raises:
            NotAllowed: `job_id` is not this daemon's session.
        """
        with self._write:
            job = self.job()
            if job is not None and job.get("id") == job_id and job["state"] in TERMINAL:
                return job
            job = self._session_job(job_id)
            if job["state"] == WAITING_IDLE:
                self._stop.set()
            else:
                self._end = True
            return job

    def lease_until(self) -> float | None:
        """The running bench session's lease end (wall clock), or None."""
        with self._write:
            return self._lease_until if self._owned is not None else None

    def _session_job(self, job_id: str) -> dict:
        """The record of this daemon's live bench session `job_id` (under self._write).

        Raises:
            NotAllowed: there is no such session here.
        """
        job = self.job()
        if job is None or job.get("id") != job_id or job.get("session") is None or \
                job["state"] in TERMINAL or self._owned != job_id:
            raise NotAllowed("no such benchmark session is running here (it ended, or the "
                             "daemon restarted and restored it)")
        return job

    def stop(self) -> None:
        """Stop a job that is waiting for idle, or a non-disruptive long verb (a download);
        never mid-hold or mid-restart.

        Raises:
            NotAllowed: nothing here may be stopped now.
        """
        with self._write:                 # the worker moves states under this lock too
            job = self.job()
            state = job["state"] if job else IDLE
            stoppable = state == WAITING_IDLE or (state == RUNNING and not job.get("disruptive"))
            if not stoppable or self._owned != job.get("id"):
                raise NotAllowed(f"there is nothing to stop now (the job is {state}; stop "
                                 f"applies while waiting for LM Studio to be idle, or during a "
                                 f"download)")
            self._stop.set()

    def dismiss(self) -> None:
        """Clear a finished job.

        Raises:
            NotAllowed: the job is still running.
        """
        with self._write:
            job = self.job()
            if job is not None and job["state"] in NON_TERMINAL:
                raise NotAllowed(f"only a finished job can be dismissed; this one is "
                                 f"{job['state']}")
            self._save(None)

    def resume(self) -> None:
        """Take over a persisted unfinished job once, at daemon start (EC-5). Never raises."""
        try:
            with self._write:
                job = self.job()
                if job is None or job["state"] not in NON_TERMINAL:
                    return
                fd = self._take_lock()
                if fd is None:
                    _log("resume: another process holds the job")
                    return
                job = self._resumed_or_close(job, fd)
                if self._attach(job):
                    self._spawn(job, fd)
                    return
            # A quick step died with the daemon. The flock stays held until _finish returns
            # (it may relaunch LM Studio, outside the record lock), so no new job can start
            # and then have its record overwritten by this one.
            try:
                if job["state"] not in TERMINAL:
                    job = self._move(job, "interrupted", DAEMON_RESTARTED)
                self._finish(job)
            finally:
                os.close(fd)
        except Exception as e:  # noqa: BLE001 - resume runs in a boot thread and must not die
            _log(f"resume failed: {e!r}")

    def _resumed_or_close(self, job: dict, fd: int) -> dict:
        """A bench session's resume decision (_resumed_session); any other job unchanged. The
        lock's fd is closed when that decision raises, so the slot is never stuck."""
        if job.get("session") is None:
            return job
        try:
            return self._resumed_session(job)
        except BaseException:
            os.close(fd)
            raise

    @staticmethod
    def _attach(job: Mapping) -> bool:
        """resume() takes the job over in a worker: a long verb with a handle, or any
        unfinished state but a quick step's RUNNING (that one died with the daemon)."""
        if job["state"] in TERMINAL:
            return False
        return bool(job.get("long") and job.get("handle")) or job["state"] != RUNNING

    def _resumed_session(self, job: dict) -> dict:
        """EC-C2: a session the daemon restarted under. One that never got past preparing (no
        "before" in its record) changed nothing: interrupted. One past it is treated as lapsed
        (RUNNING, or HOLDING after its snapshot) and restored; a restore under way goes on."""
        session = job["session"]
        if job["state"] == WAITING_IDLE or (job["state"] == HOLDING and "before" not in session):
            return self._move(job, "interrupted", DAEMON_RESTARTED)
        if job["state"] in (HOLDING, RUNNING):
            return self._session_ended(job, "lease_lapsed", SESSION_RESTARTED)
        if job["state"] == RESTORING:      # the hold may have expired during the outage
            self._hold_session(job["id"], job["label"], session, self._wall() + self.hold_s)
        return job

    def wait(self, timeout: float | None = None) -> bool:
        """Block until no worker runs here (at most `timeout` s); True when none does."""
        with self._workers:
            return self._workers.wait_for(lambda: self._active == 0, timeout)

    # ---- refusals, lock, record ----
    def _refusal(self, spec: Spec, when: str) -> None:
        if when not in WHENS:
            raise Refused(f"unknown when {when!r}: one of {', '.join(WHENS)}")
        if not self.ports.applies():
            raise Refused(VIEW_ONLY)
        self._argv_refusal(spec)
        if not spec.disruptive and (spec.restart or spec.reload or spec.unload):
            raise Refused("internal: a restart, reload or unload must be disruptive (it waits "
                          "for idle and holds the healer)")
        self._session_refusal(spec)
        if spec.disruptive and not self.ports.wake_gate_on():
            raise Refused(WAKE_GATE_OFF)

    def _argv_refusal(self, spec: Spec) -> None:
        """What the step itself may not do: an elevating command, or a lifecycle action on an
        LM Studio another system owns (FR-K4: refused before any hold is written).

        Raises:
            Refused: either.
        """
        if elevating(spec.argv):
            raise Refused(f"IgorLM never runs an elevating command ({spec.argv[0]})")
        action = lifecycle_action(spec)
        refused = self.ports.lifecycle_refusal(action) if action else None
        if refused:
            raise Refused(refused)

    def _session_refusal(self, spec: Spec) -> None:
        """A bench session needs the session ports and must be disruptive.

        Raises:
            Refused: it has neither.
        """
        if spec.session is not None and (self.ports.session is None or not spec.disruptive):
            raise Refused("internal: a benchmark session needs the session ports and must be "
                          "disruptive")

    def _unresumed(self) -> None:
        """Refuse while a previous daemon's unfinished job has not been taken over yet."""
        old = self.job()
        if old is not None and old["state"] in NON_TERMINAL and old.get("id") != self._owned:
            raise Refused("an unfinished LM Studio job from before IgorLM restarted has not "
                          "been taken over yet; try again shortly")

    def _take_lock(self) -> int | None:
        """The lifetime lock's fd, taken non-blocking; None when anyone holds it.

        Raises:
            Refused: the state directory is not writable.
        """
        folder = self.ports.state_dir()
        try:
            os.makedirs(folder, exist_ok=True)
            fd = os.open(os.path.join(folder, LOCK_FILE), os.O_RDWR | os.O_CREAT, FILE_MODE)
        except OSError as e:
            raise Refused(f"the state directory is not writable: {folder} "
                          f"({e.strerror or e})") from e
        try:
            locks.acquire(fd)
        except OSError:
            os.close(fd)
            return None
        return fd

    def _save(self, job: dict | None) -> None:
        statefile.save_state(os.path.join(self.ports.state_dir(), JOB_FILE),
                             {"schema": SCHEMA, "job": job}, FILE_MODE)

    def _new_job(self, spec: Spec, when: str, reasons: list[str]) -> dict:
        now = self._wall()
        first = WAITING_IDLE if spec.disruptive else RUNNING
        return dict(spec._asdict(), argv=list(spec.argv), id=secrets.token_hex(6), when=when,
                    state=first, started_at=now, updated_at=now, error=None, detail="",
                    busy=reasons, handle=None, log=None, log_tail="", previous=None, steps=[])

    def _move(self, job: dict, event: str, detail: str = "") -> dict:
        """Apply `event` and persist.

        Raises:
            RuntimeError: the table has no such arrow (the worker then ends failed(internal),
                never loops on an unchanged state).
        """
        nxt = step(job["state"], event, detail)
        if nxt.note:
            raise RuntimeError(nxt.note)
        job = dict(job, state=nxt.state, updated_at=self._wall(),
                   steps=[*job.get("steps", []), event])
        if nxt.error is not None:
            job["error"] = nxt.error
        with self._write:
            self._save(job)
        return job

    def _finish(self, job: dict) -> None:
        """A finished job never leaves a hold behind, nor LM Studio down: a job that quit LM
        Studio and failed before its restart step asks the healer to launch it once. A bench
        session that failed past preparing and was never restored is restored first."""
        if job.get("session") is not None:
            job = self._session_safety_restore(job)
        release_hold(self.ports.state_dir(), job.get("id"))
        if job.get("session") is not None:
            self._session_safety_kick(job)
            return
        steps = job.get("steps") or []
        if job.get("state") not in (FAILED, INTERRUPTED) or "quit" not in steps or \
                "launched" in steps or "launch_failed" in steps:
            return
        try:
            ok, detail = self.ports.restart.launch()
        except Exception as e:  # noqa: BLE001 - the record must still say what happened
            ok, detail = False, repr(e)
        job = dict(job, detail=("LM Studio was started again after the failure: " if ok else
                                "LM Studio could not be started again after the failure: ")
                   + detail)
        with self._write:
            self._save(job)

    # ---- the worker ----
    def _spawn(self, job: dict, fd: int) -> None:
        self._stop.clear()
        self._owned = job.get("id")
        worker = threading.Thread(target=self._run, args=(dict(job), fd), name="lmstudio-job",
                                  daemon=True)
        with self._workers:
            try:
                worker.start()
            except BaseException as e:
                self._owned = None
                os.close(fd)
                with contextlib.suppress(OSError):
                    self._save(dict(job, state=FAILED, error=f"internal: the job's worker did "
                                                           f"not start ({e!r})"))
                raise
            self._active += 1

    def _run(self, job: dict, fd: int) -> None:
        try:
            try:
                while job["state"] in NON_TERMINAL:
                    job = self._advance(job)
            except Exception as e:  # noqa: BLE001 - the one slot must never stick
                job = self._move(self.job() or job, "error", repr(e))
            finally:
                self._finish(job)
        finally:
            if self._owned == job.get("id"):
                self._owned = None
            os.close(fd)
            with self._workers:
                self._active -= 1
                self._workers.notify_all()

    def _advance(self, job: dict) -> dict:
        if job.get("session") is not None:
            handler = {WAITING_IDLE: self._wait_idle, HOLDING: self._session_hold,
                       RUNNING: self._session_run, RESTORING: self._session_restore,
                       RELOADING: self._session_kick,
                       VERIFYING: self._session_verify}[job["state"]]
        else:
            handler = {WAITING_IDLE: self._wait_idle, HOLDING: self._hold,
                       RUNNING: self._step, RESTARTING: self._relaunch,
                       RELOADING: self._kick, VERIFYING: self._verify}[job["state"]]
        return handler(job)

    def _wait_idle(self, job: dict) -> dict:
        """D-M6: sample the busy rule every poll until a whole quiet window, bounded."""
        if job.get("when") == UNLOAD_FIRST and "unloaded" not in job.get("steps", []):
            ok, detail = self.ports.restart.unload()
            if not ok:
                return self._move(job, "unload_failed", detail)
            job = dict(job, detail=detail, steps=[*job.get("steps", []), "unloaded"])
        samples: list[tuple[float, list[str]]] = []
        deadline = self._clock() + self.idle_wait_s
        while True:
            now = self._clock()
            reasons = lmstudio_busy.reasons(self.ports.snapshot())
            samples = [s for s in samples if s[0] >= now - 2 * self.quiet_s] + [(now, reasons)]
            moved = self._idle_verdict(job, samples)
            if moved is not None:
                return moved
            if now >= deadline:
                return self._move(job, "timeout", "; ".join(reasons) or "busy")
            if reasons != job.get("busy"):
                job = dict(job, busy=reasons)
                with self._write:
                    self._save(job)
            time.sleep(self.poll_s)

    def _idle_verdict(self, job: dict, samples: list[tuple[float, list[str]]]) -> dict | None:
        """The idle wait's decision under self._write (stop() decides under it too, so no
        race): stopped, a session's lease that ran out, a quiet window, or None (wait on)."""
        with self._write:
            if self._stop.is_set():
                return self._move(job, "stop", "while waiting for LM Studio to be idle")
            if self._lease_lapsed(job):
                return self._move(job, "stop", "the benchmark session's lease ran out while "
                                               "waiting for LM Studio to be idle")
            if lmstudio_busy.quiet(samples, self.quiet_s):
                self._stop.clear()
                return self._move(job, "quiet")
        return None

    def _hold(self, job: dict) -> dict:
        """Write the hold, then quit LM Studio (a restart) or unload this machine's models."""
        sd = self.ports.state_dir()
        write_hold(sd, job["label"], job["id"], self._wall() + self.hold_s)
        rp = self.ports.restart
        if job.get("restart") and rp.running():
            job = dict(job, steps=[*job.get("steps", []), "quit"])
            with self._write:             # persisted first: a quit that raises still relaunches
                self._save(job)
            try:
                ok, detail = rp.quit()
            except Exception as e:  # noqa: BLE001 - a failed quit is the job's failure
                ok, detail = False, repr(e)
            if not ok:
                return self._move(job, "quit_failed", detail)
        elif job.get("unload"):
            ok, detail = rp.unload()
            if not ok:
                return self._move(job, "unload_failed", detail)
        return self._move(job, "held")

    def _after_step(self, job: dict) -> dict:
        if job.get("restart"):
            return self._move(job, "restart")
        if job.get("reload"):
            release_hold(self.ports.state_dir(), job["id"])
            return self._move(job, "reload")
        return self._move(job, "done")

    def _step(self, job: dict) -> dict:
        argv = list(job.get("argv") or ())
        if not argv:
            return self._after_step(job)
        if job.get("long"):
            return self._long(job, argv)
        if argv[0] != "lms":
            return self._move(job, "step_failed", f"a quick step must be an lms verb: {argv}")
        rc, out = self.ports.lms(*argv[1:], timeout=QUICK_TIMEOUT_S)
        job = dict(job, log_tail=out[-LOG_TAIL_BYTES:])
        if rc != 0:
            return self._move(job, "step_failed", f"`{shlex.join(argv)}` failed (rc={rc}): "
                                                  f"{out.strip()[-300:]}")
        return self._after_step(job)

    def _long(self, job: dict, argv: list[str]) -> dict:
        """Start (or re-attach to) the long verb and poll it to its end, within the bound."""
        launcher = self.ports.launcher
        if not job.get("handle"):
            if argv[0] == "lms":
                refused = self.ports.lms_gate()    # L1: the strict gate, as the quick verbs
                if refused:
                    return self._move(job, "step_failed", refused)
                argv[0] = self.ports.lms_bin()
            log = os.path.join(self.ports.state_dir(), LOG_FILE)
            with contextlib.suppress(FileNotFoundError):
                os.unlink(log)
            started = launcher.start(argv, log, self.limit_s)
            if not started.ok:
                return self._move(job, "step_failed", started.detail)
            job = dict(job, handle=started.handle, log=log, run_started_at=self._wall())
            with self._write:
                self._save(job)
        ran_s = self._wall() - job.get("run_started_at", self._wall())   # before a resume
        return self._poll_long(job, self._clock() + max(0.0, self.limit_s - ran_s))

    def _poll_long(self, job: dict, deadline: float) -> dict:
        launcher = self.ports.launcher
        while True:
            ended = launcher.status(job["handle"], job["log"])
            job = dict(job, log_tail=log_tail(job["log"]))
            if ended.done:
                if not ended.ok:
                    return self._move(job, "step_failed", f"{job['label']}: {ended.detail}")
                return self._after_step(job)
            if self._stop.is_set() and not job.get("disruptive"):
                launcher.stop(job["handle"])
                return self._move(job, "stop_download", f"{job['label']} was stopped")
            if self._clock() >= deadline:
                launcher.stop(job["handle"])
                return self._move(job, "timeout", f"{job['label']} did not finish within "
                                                  f"{self.limit_s:g} s")
            time.sleep(self.poll_s)

    def _relaunch(self, job: dict) -> dict:
        """Release the hold, then the healer's launch (Task 2.4's order)."""
        release_hold(self.ports.state_dir(), job["id"])
        ok, detail = self.ports.restart.launch()
        if not ok:
            return self._move(job, "launch_failed", detail)
        return self._move(dict(job, detail=detail), "launched")

    def _kick(self, job: dict) -> dict:
        if not job.get("reload"):
            return self._move(job, "no_reload")
        self.ports.restart.kick()
        return self._move(job, "kicked")

    def _verify(self, job: dict) -> dict:
        """Poll the verify checks until all pass, within VERIFY_S (the healer's load)."""
        deadline = self._clock() + self.verify_s
        while True:
            results = self.ports.restart.checks()
            failing = [d for ok, d in results if not ok]
            if not failing:
                return self._move(dict(job, detail="; ".join(d for _ok, d in results)),
                                  "verified")
            if self._clock() >= deadline:
                return self._move(job, "verify_failed", "; ".join(failing))
            time.sleep(self.poll_s)

    # ---- the bench session (feature_igorlm_bench Phase C2) ----
    def _lease_lapsed(self, job: Mapping) -> bool:
        """A session's lease ran out (the CLI stopped renewing); always False for any other
        job. A session with no lease in this process (one resumed) counts as lapsed."""
        if job.get("session") is None:
            return False
        return self._lease_until is None or self._wall() >= self._lease_until

    def _session_end_event(self, job: Mapping) -> tuple[str, str] | None:
        """(event, detail) when a running session ends now, else None (under self._write)."""
        if self._end:
            return "end", "the benchmark ended the session"
        if self._lease_lapsed(job):
            return "lease_lapsed", "the lease ran out: the bench CLI stopped renewing it"
        session = job["session"]
        ends = session.get("ends_by")
        if ends is not None and self._wall() >= ends:
            return "max_reached", (f"the session reached its maximum length "
                                   f"({float(session['max_s']):g} s)")
        return None

    def _session_ended(self, job: dict, event: str, detail: str) -> dict:
        """Record why the session ended (a swap failure is also its error), keep the hold for
        the whole restore (HOLD_S from now: a lapsed lease must not open the gate while X is
        still loaded), and move to the restore."""
        session = dict(job["session"], ended_by=event, end_detail=detail)
        if event == "swap_failed":
            session["error"] = detail
        with self._write:
            self._hold_session(job["id"], job["label"], session, self._wall() + self.hold_s)
            return self._move(dict(job, session=session), event)

    def _hold_session(self, job_id: str, label: str, session: Mapping, until: float) -> None:
        """Write (or rewrite) the bench hold of session `job_id` until `until`."""
        write_hold(self.ports.state_dir(), label, job_id, until,
                   {"kind": BENCH_HOLD, "entry": session["entry"],
                    "ends_by": session.get("ends_by"),
                    **({"others": session["others"]}
                       if session.get("others") and session.get("chat") else {})})

    def _session_hold(self, job: dict) -> dict:
        """FR-C10: prepare (FR-C14 re-checked; the snapshot, the chat instance and the saved
        files are persisted before anything changes), write the bench hold, unload the chat
        instance."""
        with self._write:
            ended = self._session_end_event(job)
        if ended:
            return self._move(job, "interrupted", f"the session ended before LM Studio was "
                                                  f"held: {ended[1]}")
        state, why = self.ports.session.prepare(job["session"], job["id"])
        if state is None:
            return self._move(job, "refused", why)
        now = self._wall()
        session = dict(job["session"], **state, began_at=now,
                       ends_by=now + float(job["session"]["max_s"]))
        job = dict(job, session=session)
        with self._write:
            self._save(job)              # "before" is on disk before anything changes
            ended = self._session_end_event(job)
            if ended:                    # ended while preparing: restore the saved nothing
                return self._session_ended(job, *ended)
            lease = self._lease_until or now + float(session["lease_s"])
            self._hold_session(job["id"], job["label"], session, lease + LEASE_GRACE_S)
        ok, detail = self.ports.session.unload_chat(session)
        if not ok:
            return self._session_ended(job, "swap_failed", f"unload: {detail}")
        return self._move(dict(job, detail=detail), "held")

    def _session_run(self, job: dict) -> dict:
        """Load X once, then wait under the lease until the session ends (FR-C11)."""
        if "loaded" not in job.get("steps", []):
            with self._write:
                ended = self._session_end_event(job)
            if ended:
                return self._session_ended(job, *ended)
            with self._write:              # a load may take minutes: the gate stays shut
                self._hold_session(job["id"], job["label"], job["session"],
                                   max(self._lease_until or 0.0, self._wall() + self.hold_s))
            ok, detail = self.ports.session.load(job["session"])
            with self._write:
                self._hold_session(job["id"], job["label"], job["session"],
                                   (self._lease_until or self._wall()) + LEASE_GRACE_S)
            if not ok:
                return self._session_ended(job, "swap_failed", f"load: {detail}")
            job = dict(job, detail=detail, steps=[*job.get("steps", []), "loaded"],
                       session=dict(job["session"], loaded_at=self._wall()))
            with self._write:
                self._save(job)
        while True:
            with self._write:
                ended = self._session_end_event(job)
                if ended:
                    return self._session_ended(job, *ended)
            time.sleep(self.poll_s)

    def _session_restore(self, job: dict) -> dict:
        """FR-C12 steps 1-3: unload X and anything new, put the files back (tried
        RESTORE_TRIES times, poll_s apart: LM Studio may be answering again), release the
        hold."""
        for attempt in range(RESTORE_TRIES):
            ok, detail = self.ports.session.restore(job["session"])
            if ok:
                break
            if attempt + 1 < RESTORE_TRIES:
                time.sleep(self.poll_s)
        if not ok:
            return self._move(job, "restore_failed", detail)
        release_hold(self.ports.state_dir(), job["id"])
        return self._move(dict(job, detail=detail), "restored")

    def _session_kick(self, job: dict) -> dict:
        """FR-C12 step 4: the healer loads the autoload model again, when one was loaded."""
        if job["session"].get("chat"):
            self.ports.session.kick()
        return self._move(job, "kicked")

    def _session_verify(self, job: dict) -> dict:
        """FR-C12 step 6: poll diff_live(before, now) until it is empty, within VERIFY_S (the
        healer's load and the vision reconcile take a while). The result is the record's
        session.restore {ok, diffs}, plus "contended" (the contention port's notes on a shared
        host, feature_shared_lmstudio_keeper FR-K17) when there are any."""
        deadline = self._clock() + self.verify_s
        while True:
            diffs = list(self.ports.session.diffs(job["session"]))
            if not diffs or self._clock() >= deadline:
                break
            time.sleep(self.poll_s)
        restore = {"ok": not diffs, "diffs": diffs}
        contended = list(self.ports.session.contention(job["session"]))
        if contended:
            restore["contended"] = contended
        session = dict(job["session"], restore=restore, ended_at=self._wall())
        job = dict(job, session=session)
        if diffs:
            return self._move(job, "verify_failed", "; ".join(diffs))
        if session.get("error"):
            return self._move(job, "session_failed", session["error"])
        return self._move(job, "verified")

    def _session_safety_restore(self, job: dict) -> dict:
        """A session that ended failed or interrupted after preparing, and whose restore never
        ran (an internal error, an interrupt), is restored here, so X never stays loaded."""
        steps = job.get("steps") or []
        if job.get("state") not in (FAILED, INTERRUPTED) or "before" not in job["session"] or \
                "restored" in steps or "restore_failed" in steps:
            return job
        try:
            ok, detail = self.ports.session.restore(job["session"])
        except Exception as e:  # noqa: BLE001 - the record must still say what happened
            ok, detail = False, repr(e)
        job = dict(job, steps=[*steps, "restored" if ok else "restore_failed"],
                   detail=("restored after the failure: " if ok else
                           "the restore after the failure failed: ") + detail)
        with self._write, contextlib.suppress(OSError):    # the hold is released regardless
            self._save(job)
        return job

    def _session_safety_kick(self, job: dict) -> None:
        """After _session_safety_restore (the hold is released by then): the healer's load."""
        steps = job.get("steps") or []
        if "restored" in steps and "kicked" not in steps and job["session"].get("chat"):
            try:
                self.ports.session.kick()
            except Exception as e:  # noqa: BLE001 - _finish must end; the next call heals
                _log(f"the healer kick after a session's restore failed: {e!r}")


def read_record(state_dir: str) -> dict | None:
    """The persisted job (schema 1), or None when there is none or the file is unreadable."""
    try:
        with open(os.path.join(state_dir, JOB_FILE), encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return None
    job = doc.get("job") if isinstance(doc, dict) and doc.get("schema") == SCHEMA else None
    states = (*NON_TERMINAL, *TERMINAL)
    return job if isinstance(job, dict) and job.get("state") in states else None
