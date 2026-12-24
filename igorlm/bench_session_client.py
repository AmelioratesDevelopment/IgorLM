"""The bench CLI's client of the daemon bench session (feature_igorlm_bench Phase C3, Tasks
C3.1, C3.3 and C3.4; FR-C9, FR-C11, FR-C16, FR-C17, EC-C13, EC-C14).

`igorlmctl bench --profile ID --target staged` measures catalog entry X, which the DAEMON
loads for it: the daemon owns every LM Studio load (NFR-C5), so this module only holds the
session's lease. It speaks C2's route, POST/GET /settings/api/bench/session, through
settings_client.Client (loopback, the Settings token, never a proxy):

  * begin {"action": "begin", "entry", "size": "quick" | "full"} (plus "host_check": false
    for `--host-memory-check off`, bug_bench_host_ram_and_dead_session OD-6; a default begin
    carries no such key): 202 a session started (the
    daemon waits for LM Studio to be idle, holds it, unloads the chat model and loads X);
    200 {"swapped": false}: X is already loaded at its pins, no session is needed; 409 a
    refusal, shown word for word (C3.4); a 404 (or no JSON answer) where the Settings API
    itself answers is a daemon older than the route (EC-C14);
  * the lease is renewed every `renew_s` (120 s) from a thread, from the moment begin answers,
    so a long idle wait never lapses it; a renew refused with 409 means the session ended
    (its maximum, or the daemon restarted and restored it: EC-C13): `on_lost` is told once and
    the run stops as interrupted (the default sends this process SIGTERM, which
    bench_cli._interruptible() turns into KeyboardInterrupt);
  * GET is polled until the session is ready (X loaded) or finished. A job that finished
    "refused: ... no session is needed" (X loaded between begin and prepare) is no swap;
  * end {"action": "end", "session"} runs in `__exit__` (a normal end, a RunError, Ctrl-C,
    SIGTERM through bench_cli._interruptible()) and from atexit, once; GET is then polled
    until the session is finished, for the restore's {ok, diffs}.

Session.block() is the run file's `session` block (FR-C17). resolve() turns `--profile ID`
(an approved profile id `<entry>/<gpu class>`, or a catalog entry id) into the chat entry,
refusing an unknown id, a vision entry and an entry with an unpinned load field (FR-C9,
EC-C15) before anything is asked of the daemon. identity_problem() is the probe check that
runs before the first task. status_text() and end_current() are `igorlmctl bench session
status|end` (FR-C16).

Stdlib only (NFR-5).
"""
from __future__ import annotations

import atexit
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

from igorlm import bench_session
from igorlm import catalog
from igorlm import lmstudio_jobs as lj
from igorlm import model_profiles
from igorlm import settings_client
from igorlm import version
from igorlm.hostos import procs as hostprocs

ROUTE = bench_session.ROUTE
STATE_ROUTE = "/settings/api/state"    # an old route every Settings API answers (EC-C14 probe)
POLL_S = 2.0                           # GET while waiting for ready or for the restore
READY_EXTRA_S = 20 * 60.0              # beyond the daemon's idle wait: X's load and its check
END_WAIT_S = 20 * 60.0                 # the restore: unload, files, the healer's reload, verify
NO_SESSION_NEEDED = "no session is needed"     # C2's no-swap reason, also as a refused job
NOT_FOUND = 404


class SessionError(Exception):
    """The session cannot be had or did not hold; the message is printed as it is."""


def _interrupt_main(_why: str) -> None:
    """The default `on_lost`: the system's stop signal (SIGTERM) to this process, delivered
    so that its own handler runs (hostprocs.signal_self). bench_cli holds every session
    inside its _interruptible(), whose own handler turns it into KeyboardInterrupt in the
    main thread (on Linux a real signal, which also ends a blocking wait; on Windows the
    handler runs when the main thread's current wait, at most a poll long, is over), so the
    run stops as interrupted; SIGINT is not used because a launcher may have set it to be
    ignored."""
    hostprocs.signal_self(hostprocs.stop_signals()[0])


def older_daemon(where: str) -> str:
    """EC-C14's refusal: the running daemon answers the Settings API but not the route."""
    return (f"this IgorLM ({where}) has no benchmark session: the running daemon is older "
            f"than this igorlmctl ({version.facts().version}); update first, or restart "
            f"IgorLM if it was just updated")


def _missing_route(client: settings_client.Client, result: settings_client.Result) -> bool:
    """True when the route's answer means an older daemon: a 404, or "something else is
    answering" (a non-JSON 404 is read so), while the Settings API itself answers."""
    if result.status == NOT_FOUND or (result.down and "not IgorLM" in result.error):
        return client.get(STATE_ROUTE).ok
    return False


def _route_error(client: settings_client.Client, result: settings_client.Result) -> str:
    if _missing_route(client, result):
        return older_daemon(client.where)
    return result.error or f"HTTP {result.status}"


# ---- --profile ID -> the catalog entry (FR-C9) ----------------------------------------------
def resolve(profile_id: str, entries: list[dict] | None = None) -> dict:
    """The chat entry `--profile profile_id` names: an approved profile id (`<entry>/<gpu
    class>`) or a catalog entry id.

    Raises:
        SessionError: no such id, not a chat entry, or a load field left unpinned (EC-C15).
    """
    pool = catalog.load()[0] if entries is None else entries
    if "/" in profile_id:
        profile = model_profiles.profile_by_id(profile_id, pool)
        entry = catalog.entry(profile["entry"], pool) if profile else None
    else:
        entry = catalog.entry(profile_id, pool)
    if entry is None:
        raise SessionError(f"--profile {profile_id}: no catalog entry or approved profile has "
                           f"this id (`igorlmctl catalog list` shows them)")
    if entry.get("role") != "chat":
        raise SessionError(f"--profile {profile_id}: {entry['id']} is not a chat entry; the "
                           f"bench measures chat models")
    missing = bench_session.unpinned(entry)
    if missing:
        raise SessionError(f"--profile {profile_id}: {entry['id']} has unpinned load fields "
                           f"({', '.join(missing)}): only an entry with every load pin set can "
                           f"be benchmarked")
    return entry


def identity_problem(model: Mapping, entry_id: str) -> str:
    """Why the probed model is not the requested entry ("" when it is; FR-C17). Three
    refusals, kept apart (bug_bench_profile_probe_identity D2): the probe could not read the
    model (bench_probe's `unknown`), the instance is not loaded on this machine (no file),
    and another file is loaded."""
    got = model.get("entry_id")
    if got == entry_id:
        return ""
    if model.get("unknown"):
        return (f"the probe could not read which model LM Studio has loaded on this machine "
                f"({model['unknown']}), so it cannot confirm {entry_id}, the requested entry: "
                f"nothing was measured")
    if not model.get("file"):
        ident = model.get("identifier") or "the session's model"
        return (f"{ident} is not loaded on this machine (LM Studio lists no local instance "
                f"under that identifier), so the run cannot measure {entry_id}, the requested "
                f"entry: nothing was measured")
    loaded = f"catalog entry {got}" if got else f"{model['file']} (not a catalog model)"
    return (f"the loaded model is {loaded}, which is not {entry_id}, the requested entry: the "
            f"run would measure the wrong model")


# ---- the session ----------------------------------------------------------------------------
class Session:
    """One bench session's lease, as a context manager (module docstring).

    The end is delivered at most once and at least once: `finish()` resends it when an
    interrupt cuts the POST short (a second Ctrl-C), and the atexit backstop stays registered
    until the daemon has it. An interrupt while waiting for the restore is recorded
    (`interrupted`), never swallowed.

    Attributes:
        entry: the requested catalog entry id.
        size: "quick" or "full" (the session's maximum, OD-C9).
        swapped: True when the daemon swapped X in (a session runs); False for no swap.
        identifier: LM Studio's identifier of X (the staged chat model).
        session_id: the daemon's job id, or None without a session.
        detail: the daemon's no-swap reason ("" otherwise).
        ready: the status when X was ready ({} before; None for no swap).
        final: the status after the session ended, or None.
        lost: why the lease was lost (EC-C13, or the session's maximum is near), or None.
        note: what the end could not learn (no answer, still restoring), or None.
        interrupted: an interrupt arrived while the session was being ended.
        notice: the daemon's notice of a shared host (feature_shared_lmstudio_keeper: the
            room check's number and its source, then FR-K20's other-callers text), or None;
            handed to `on_notice` once, before the wait for X.
        host_check: False asks begin to skip its host-memory row (OD-6).
    """

    def __init__(self, client: settings_client.Client, entry: str, size: str, *,
                 on_lost: Callable[[str], None] | None = None, poll_s: float = POLL_S,
                 on_notice: Callable[[str], None] | None = None, host_check: bool = True):
        self.client, self.entry, self.size = client, entry, size
        self.host_check = host_check
        self.on_lost = on_lost or _interrupt_main
        self.on_notice = on_notice or (lambda _text: None)
        self.notice: str | None = None
        self.poll_s = poll_s
        self.swapped = False
        self.identifier: str | None = None
        self.session_id: str | None = None
        self.detail = ""
        self.ready: dict | None = {}
        self.final: dict | None = None
        self.lost: str | None = None
        self.note: str | None = None
        self.interrupted = False
        self._begin: dict = {}
        self._stop = threading.Event()
        self._renewer: threading.Thread | None = None
        self._ended = threading.Lock()      # guards _finished, and the renewer's on_lost call
        self._finished = False              # the end was requested (finish() ran)
        self._delivered = False             # the daemon answered the end (or cannot be asked)

    # -- the context ------------------------------------------------------------------------
    def __enter__(self) -> Session:
        self._start()
        if not self.swapped:
            return self
        try:
            self._wait_ready()
        except BaseException:
            self.finish()
            raise
        return self

    def __exit__(self, *_exc: Any) -> bool:
        self.finish()
        return False

    @property
    def restore(self) -> dict | None:
        """The restore's {ok, diffs} once the session ended, else None."""
        return (self.final or {}).get("restore")

    @property
    def ends_by(self) -> float | None:
        """When the daemon ends the session at the latest (wall clock), when known."""
        return (self.ready or {}).get("ends_by")

    def block(self) -> dict:
        """The run file's `session` block (FR-C17). `error` is the end's failure (the restore
        could not run) and `lost` why the lease was lost, both read by bench_validity
        (bug_bench_host_ram_and_dead_session FR-2)."""
        seen = self.final or self.ready or {}
        return {"id": self.session_id, "requested": self.entry, "swapped": self.swapped,
                "identifier": self.identifier, "began_at": seen.get("began_at"),
                "ended_at": seen.get("ended_at"), "ended_by": seen.get("ended_by"),
                "restore": seen.get("restore") if self.final else None,
                "error": (self.final or {}).get("error"), "lost": self.lost}

    # -- begin and ready --------------------------------------------------------------------
    def _start(self) -> None:
        body = {"action": "begin", "entry": self.entry, "size": self.size}
        if not self.host_check:
            body["host_check"] = False
        r = self.client.post(ROUTE, body)
        if not r.ok:
            if r.data.get("refused"):
                raise SessionError(f"the daemon refused the benchmark session: {r.error}")
            raise SessionError(_route_error(self.client, r))
        self.identifier = r.data.get("identifier")
        self.detail = r.data.get("detail") or ""
        if not r.data.get("swapped"):
            self.ready = None
            return
        self._begin = dict(r.data)
        self.swapped, self.session_id = True, r.data.get("session_id")
        self.notice = r.data.get("notice") or None
        if self.notice:
            self.on_notice(self.notice)
        atexit.register(self._backstop)
        self._renewer = threading.Thread(target=self._renew_loop, name="bench-lease",
                                         daemon=True)
        self._renewer.start()

    def _status(self) -> dict | None:
        """This session's GET status, None when the daemon reports another or none.

        Raises:
            SessionError: the route did not answer.
        """
        r = self.client.get(ROUTE)
        if not r.ok:
            raise SessionError(f"the benchmark session's status: {_route_error(self.client, r)}")
        s = r.data.get("session")
        return s if isinstance(s, dict) and s.get("session_id") == self.session_id else None

    def _wait_ready(self) -> None:
        """Poll until X is ready; a finished "no session is needed" job is no swap.

        Raises:
            SessionError: the session ended or vanished before X was ready, or it took longer
                than the daemon's idle wait plus READY_EXTRA_S.
        """
        bound = float(self._begin.get("idle_wait_s") or lj.IDLE_WAIT_S) + READY_EXTRA_S
        deadline = time.monotonic() + bound
        while time.monotonic() < deadline:
            s = self._status()
            if s is None:
                raise SessionError(f"the daemon no longer reports benchmark session "
                                   f"{self.session_id}")
            if s.get("ready"):
                self.ready = s
                return
            if self._finished_without_swap(s):
                return
            if s.get("state") in lj.TERMINAL or s.get("ended_by") or self.lost:
                why = (s.get("error") or s.get("end_detail") or s.get("detail")
                       or s.get("ended_by") or self.lost)
                raise SessionError(f"the benchmark session ended before the run: {why}")
            time.sleep(self.poll_s)
        raise SessionError(f"the benchmark session was not ready within {bound / 60:.0f} min")

    def _finished_without_swap(self, s: Mapping) -> bool:
        """C2's LOW: X was loaded between begin and prepare, so the job ended "refused: ... no
        session is needed". Nothing was swapped, held or saved: no swap, nothing to end."""
        if s.get("state") not in lj.TERMINAL or NO_SESSION_NEEDED not in (s.get("error") or ""):
            return False
        with self._ended:
            self.swapped, self.ready, self.detail = False, None, s["error"]
            self.session_id = None
            self._finished = self._delivered = True
        self._stop.set()
        atexit.unregister(self._backstop)
        return True

    # -- the lease ----------------------------------------------------------------------------
    def _renew_loop(self) -> None:
        every = float(self._begin.get("renew_s") or bench_session.RENEW_S)
        while not self._stop.wait(every):
            ends = (self.ready or {}).get("ends_by")
            if isinstance(ends, (int, float)) and time.time() >= ends - every:
                self._lose(f"the session reaches its maximum length at "
                           f"{time.strftime('%H:%M', time.localtime(ends))}: the run stops "
                           f"before the daemon ends it")
                return
            r = self.client.post(ROUTE, {"action": "renew", "session": self.session_id})
            if r.status == 409:                   # EC-C13: it ended and is being restored
                self._lose(r.error or "the benchmark session ended")
                return
            # no answer: the next renew tries again; a lapsed lease restores on the daemon

    def _lose(self, why: str) -> None:
        """Tell on_lost once, unless the end is already under way (then it would only cut the
        end short)."""
        with self._ended:
            if self._finished:
                return
            self.on_lost(why)        # first: the main thread's interrupt, then the reason
            self.lost = why

    # -- end ------------------------------------------------------------------------------------
    def finish(self) -> None:
        """End the session once and read its restore (idempotent)."""
        with self._ended:
            if self._finished or not self.swapped:
                return
            self._finished = True
        self._stop.set()                  # the renewer stops; a late 409 no longer counts
        try:
            r = self._post_end()
            if r.status == 409:
                self._refused_end(r)
            elif not self._delivered:
                self.note = (f"the end was not delivered ({r.error}); the daemon restores once "
                             f"the lease runs out")
            else:
                self._wait_end()
        except KeyboardInterrupt:
            self.interrupted = True
            self.note = ("interrupted while the daemon restores; `igorlmctl bench session "
                         "status` shows when it is done" if self._delivered else
                         "the end was interrupted; it is sent again as this program exits")

    def _post_end(self) -> settings_client.Result:
        """POST end; an interrupt during the POST sends it again (end is idempotent), and
        the third gives up and is raised (the atexit backstop still sends it)."""
        body = {"action": "end", "session": self.session_id}
        for attempt in range(3):
            try:
                r = self.client.post(ROUTE, body)
            except KeyboardInterrupt:
                self.interrupted = True
                if attempt == 2:
                    raise
                continue
            self._delivered = not r.down
            if self._delivered:
                atexit.unregister(self._backstop)
            return r
        raise AssertionError("unreachable")                 # pragma: no cover

    @property
    def backstop_pending(self) -> bool:
        """The end has not reached the daemon yet: the atexit backstop sends it."""
        return self.swapped and not self._delivered

    def _backstop(self) -> None:
        """atexit: send the end if it never reached the daemon (no wait for the restore)."""
        if self.swapped and not self._delivered:
            self._finished = True
            self._stop.set()
            self.client.post(ROUTE, {"action": "end", "session": self.session_id})

    def _refused_end(self, r: settings_client.Result) -> None:
        """A 409 on end: the session is not this daemon's running one (it finished, or a
        restarted daemon restored it). One look at its status, no 20-minute wait."""
        try:
            s = self._status()
        except SessionError as e:
            self.note = f"the daemon refused the end: {r.error} ({e})"
            return
        if s is not None and s.get("state") in lj.TERMINAL:
            self.final = s
        else:
            self.note = f"the daemon refused the end: {r.error}"

    def _wait_end(self) -> None:
        """Poll until the session is finished (its restore), bounded by END_WAIT_S. An
        interrupt is raised to finish(), which records it."""
        deadline = time.monotonic() + END_WAIT_S
        while time.monotonic() < deadline:
            try:
                s = self._status()
            except SessionError as e:
                self.note = str(e)
                return
            if s is None:
                self.note = (f"the daemon no longer reports benchmark session "
                             f"{self.session_id}; `igorlmctl doctor` shows its state")
                return
            if s.get("state") in lj.TERMINAL:
                self.final = s
                return
            time.sleep(self.poll_s)
        self.note = ("the daemon is still restoring; `igorlmctl bench session status` "
                     "shows when it is done")


# ---- what the CLI prints ----------------------------------------------------------------------
def restore_line(restore: Mapping | None) -> str:
    """One line for a restore result: ok, or every difference it left (FR-C17)."""
    if restore is None:
        return "restore: not known"
    contended = "; ".join(str(c).removeprefix("contended: ")
                          for c in restore.get("contended") or ())
    tail = (f"; contended: {contended} (not IgorLM's instances: left as they are)"
            if contended else "")
    if restore.get("ok"):
        return "restore: ok (the state before the session is back)" + tail
    diffs = "; ".join(str(d) for d in restore.get("diffs") or ()) or "no detail"
    return (f"RESTORE NOT EXACT: the benchmark session left differences: {diffs} "
            f"(`igorlmctl doctor` shows the live state){tail}")


def hold_of(s: Mapping) -> dict:
    """A session status in the hold shape lmstudio_jobs.bench_line() reads."""
    return {"entry": s.get("entry"), "ends_by": s.get("ends_by"),
            "until": s.get("lease_until") or time.time()}


def _line(s: Mapping) -> str:
    """lmstudio_jobs.bench_line(), FR-C16's one line builder, over a status."""
    return lj.bench_line(hold_of(s))


def status_text(client: settings_client.Client) -> str:
    """`igorlmctl bench session status`.

    Raises:
        SessionError: the route did not answer (EC-C14 named).
    """
    r = client.get(ROUTE)
    if not r.ok:
        raise SessionError(_route_error(client, r))
    s, job = r.data.get("session"), r.data.get("job")
    if s and s.get("state") not in lj.TERMINAL:
        return f"{_line(s)} (session {s.get('session_id')}, {s.get('state')})"
    if job:
        return (f"no benchmark session; an LM Studio job runs: {job.get('label')} "
                f"({job.get('state')})")
    if s:
        return (f"no benchmark session; the last one ({s.get('entry')}) is {s.get('state')}, "
                f"{restore_line(s.get('restore'))}")
    return "no benchmark session"


def end_current(client: settings_client.Client, poll_s: float = POLL_S) -> tuple[bool, str]:
    """`igorlmctl bench session end`: (restore ok or nothing to end, the text). A refused
    end or one whose restore could not be read is (False, why).

    Raises:
        SessionError: the route did not answer.
    """
    r = client.get(ROUTE)
    if not r.ok:
        raise SessionError(_route_error(client, r))
    s = r.data.get("session")
    if not s or s.get("state") in lj.TERMINAL:
        return True, "no benchmark session to end"
    session = Session(client, s.get("entry") or "?", s.get("size") or "quick", poll_s=poll_s)
    session.swapped, session.session_id = True, s.get("session_id")
    session.finish()
    if session.final is None:
        return False, f"ended {s.get('session_id')}; {session.note}"
    restore = session.restore
    return (bool(restore and restore.get("ok")),
            f"ended {s.get('session_id')} ({s.get('entry')}); {restore_line(restore)}")
