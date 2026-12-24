"""The keeper lease: the signal that tells another system's watchdog that IgorLM's model
keeper is alive and in charge of reloading the chat model (feature_shared_lmstudio_keeper
Phase 7: FR-K23..FR-K25, FR-K28's lease part; the contract is the plan's A.5, "watchdog
contract v1").

WHY THIS EXISTS. On a shared host the owner's watchdog reloads the chat model by itself, so
two keepers would race over one model. The watchdog defers its reloads only while this file
says IgorLM's keeper is in charge, and takes over when the file says `released`, goes stale or
disappears. So the lease must never claim more than the keeper delivers:

  * it is written only at the keeper Driver's lifecycle points: Driver.start() and
    Driver.stop() (run by the daemon's start-up and shutdown), the end of every tick, before a
    load or reload, and again before that load's one retry (the load path's `before_retry`
    port, on the keeper's own thread: the retry's `loading` lease is counted from the retry's
    start, so it never lapses mid-load); never by a heartbeat thread, so a hung keeper lets
    its lease expire. After a release, stop writes nothing: the release stands;
  * it is a pure projection (lease_doc()) of the keeper's state record (keeper.fresh_state()):
    the record's pid, start and verdict fields are copied, never re-derived;
  * its expiry is "when the next record is due + TICK_BOUND_S + LEASE_SLACK_S" (A.4.3), never
    more than LEASE_MAX_S ahead;
  * a write that fails is journaled once per distinct error and surfaced (Writer.error), never
    redirected to another location.

THE HANDSHAKE (Phase 8, FR-K26/FR-K27): a lease partner (a conflicting unit that may defer)
stops counting as conflicting only while the watchdog's acknowledgement (read_ack(): no
link, at most 4 KiB, owned by the administrator or this user) names the current claim, is
fresh within ack_ttl_s and says deferring, and the keeper's last lease write succeeded
(handshake(); Writer.handshake() in the keeper's process, file_handshake() from the files
elsewhere). The
one predicate that asks it is server._conflicting_now() (lmstudio_owner.undeferred). A live
handshake ends the claiming period; a lost one starts a new one, released after ack_ttl_s and
retried after CLAIM_RETRY_S. The surfaces read the lease and the ack files (lease_view(),
lease_line(), view_fact(): FR-K33). It is called "keeper lease" throughout so it never reads
as bench_session's session LEASE.

THE FILES ARE A BOUNDARY. A lease or an ack that this module reads may have been put there
by someone else, so each is read through the host layer (igorlm.hostos.paths), which keeps
the same promises on both systems by each system's own means:

  never through a link     Linux: O_NOFOLLOW. Windows: the path is opened as itself and
                           refused when it is a reparse point (a symbolic link, a junction).
  never a wait             a FIFO (Linux) or a pipe or device (Windows) at the path opens at
                           once, is not a regular file, and is refused before it is read.
  whose file it is         the owner of the file that was opened (not of the path) is this
                           user or the system's administrator: root on Linux; Administrators,
                           SYSTEM or TrustedInstaller on Windows.
  at most DOC_MAX bytes    one bounded read, the same code on both.

Who may WRITE the lease is the directory's matter. Linux: `igorlm/` (0755) under the user's
runtime directory, which the system makes 0700; the file is 0644. Windows has no mode bits
(FILE_MODE and DIR_MODE do nothing there), and IgorLM sets no access rule of its own: the
system gives what IgorLM creates the access list of the directory above (marked as inherited
or copied from it, as that system does) and its creator as owner, which is the user, or the
Administrators group when IgorLM runs elevated (owner_problem() accepts both). The default
directory is IgorLM's state directory under the user profile, whose list admits the user,
SYSTEM and administrators. A configured `file` elsewhere is as private as the directory it
names, on both systems. Linux's runtime directory is in memory, so a reboot
removes the lease; on Windows the file is on disk and a reboot leaves it: what remains is an
expired lease (stale to a watchdog, "not written since ..." on IgorLM's own surfaces) until
the daemon's next start writes a new one, and never a lease in charge past its own expiry.

Without `[lmstudio.lease]` in backends.toml no Writer exists and nothing here runs (NFR-K9).
Stdlib only.
"""
from __future__ import annotations

import errno
import json
import math
import os
import secrets
import stat
import threading
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from igorlm import keeper
from igorlm import lmstudio_jobs
from igorlm import lmstudio_owner
from igorlm import statefile
from igorlm.hostos import files as hostfiles
from igorlm.hostos import paths as hostpaths
from igorlm.hostos import procs as hostprocs

SCHEMA = 1
KIND = "igorlm-keeper-lease"
ACK_KIND = "igorlm-keeper-lease-ack"
DIR_NAME = "igorlm"                    # the one directory IgorLM creates (never its parent)
FILE_NAME = "keeper-lease.json"
DIR_MODE = 0o755                       # (mode bits: Linux; see "Who may WRITE" above)
FILE_MODE = 0o644                      # the watchdog (root) reads it; nobody else needs to write
DOC_MAX = 4096                         # bytes, the lease and the ack alike (FR-K24, FR-K27)
REASON_MAX = 200                       # printable characters (NFR-K12)
ACK_FUTURE_S = 60.0                    # an ack written further ahead is invalid (EC-K14)

# A.4.3: expires_at = (when the next record is due) + TICK_BOUND_S + LEASE_SLACK_S.
TICK_BOUND_S = 120.0                   # one tick's bounded reads (a test pins it against server)
LEASE_SLACK_S = 60.0
NEXT_TICK_MAX_S = keeper.KEEP_TICK_S * (1 + keeper.JITTER)     # the longest jittered wait: 66 s
RESTART_GRACE_S = 300.0                # a clean stop: the next daemon claims within this
LEASE_MAX_S = 1800.0                   # the contract's limit on expires_at - written_at
CLAIM_RETRY_S = 900.0                  # FR-K26: an unacknowledged claim is retried after this
# One keeper load or reload, step by step, each bounded by its named timeout in server.py:
# _load_chat(unload_first=True), then _chat_load_with_recovery with its one vision eviction and
# retry. The `loading` lease is published before the load and again before the retry, so each
# lease covers one attempt: the steps up to the retry's publish, or the retry and what follows
# it, whichever is longer (LOAD_ATTEMPT_BOUND_S, 1,326 s: a `loading` lease is 1,506 s, under
# LEASE_MAX_S). The whole action (ACTION_BOUND_S, 2,346 s) is above LEASE_MAX_S, which is why
# the retry refreshes the lease (user decision 2026-11-30). test_keeper_lease pins both
# against server.py's values.
ATTEMPT_STEPS_S: Mapping[str, float] = {
    "the GPU placement lock (GPU_LOCK_WAIT_S)": 120.0,
    "lms unload of the drifted chat identifier (_lms_unload_each)": 60.0,
    "the VRAM release wait (VRAM_RELEASE_S)": 3.0,
    "lms ps: the action-time confirm of a REST verdict (Driver.recheck, FR-K36)": 60.0,
    "lms load (_chat_load_once)": 900.0,
    "lms ps: is it loaded (_chat_model_loaded)": 60.0,
    "lms ps: the recovery plan (_gpu_recovery_plan)": 60.0,
    "lms unload of the vision instance (_evict_vision)": 60.0,
    "the VRAM release wait after the eviction": 3.0,
}
RETRY_STEPS_S: Mapping[str, float] = {
    "the retried lms load": 900.0,
    "lms ps: is it loaded, after the retry": 60.0,
    "lms ps: the resident models, after a second failure": 60.0,
}
ACTION_STEPS_S: Mapping[str, float] = {**ATTEMPT_STEPS_S, **RETRY_STEPS_S}
ACTION_BOUND_S = sum(ACTION_STEPS_S.values())
LOAD_ATTEMPT_BOUND_S = max(sum(ATTEMPT_STEPS_S.values()), sum(RETRY_STEPS_S.values()))

STARTING, CLAIMING, KEEPING, LOADING, HELD, STOPPING, RELEASED = (
    "starting", "claiming", "keeping", "loading", "held", "stopping", "released")
_RELEASE_RULES = {"ineligible": "keeper off", "no-target": "keeper off", "cap": "keeper fault"}
_HELD_RULES = frozenset({"held", "freed"})
# The keeper record's fields the lease copies verbatim (bug_keeper_tick_not_recorded): the
# lease adds no pid or start stamp of its own (T-K47).
RECORD_FIELDS = ("keeper_pid", "keeper_started", "keeper_start_ticks", "tick", "verdict", "rule",
                 "unit", "first_by", "error", "error_at")


class LeaseError(Exception):
    """A lease that cannot be written where it must be (no fallback location, EC-K13)."""


class Claim(NamedTuple):
    """The writer's claim: the only state the lease has of its own (Task 7.2).

    Attributes:
        id: 16 random hex characters, new at every Driver.start() and after every release.
        seq: the writes within this claim so far.
        claiming_since: when the lease began saying `claiming` (0: it does not).
        retry_at: after a claim timed out, no new claim before this (0: none).
        acked: the keeper read a live handshake for this claim on the tick being published
            (Writer.handshake(record=True), then at(LEASE_TICK)): it ends the claiming period.
            Every tick that did not read one publishes with it cleared, so a claiming period
            lasts at most ack_ttl_s unless a live handshake is read on that tick.
    """
    id: str = ""
    seq: int = 0
    claiming_since: float = 0.0
    retry_at: float = 0.0
    acked: bool = False


class LeaseState(NamedTuple):
    """lease_state()'s answer: the state (A.4.2's table), the reason the watchdog may log,
    the hold's end when known, and a timed-out claim's retry time (0: none)."""
    state: str
    reason: str
    hold_until: float | None = None
    retry_at: float = 0.0

    @property
    def in_charge(self) -> bool:
        """True for every state but `released` (A.4.2): the watchdog defers."""
        return self.state != RELEASED


class Publish(NamedTuple):
    """One publish: the lifecycle point (keeper.LEASE_*), when, the kept models, the expiry
    already published (stop never shortens it) and an open maintenance window's end."""
    point: str
    now: float
    models: list[dict[str, Any]]
    prior_expires: float = 0.0
    window_until: float | None = None


# ---- pure ---------------------------------------------------------------------------------------
def lease_path(cfg: lmstudio_owner.LeaseConfig, env: Mapping[str, str], uid: Any) -> str:
    """Where the lease lives (FR-K23): the configured `file`, else
    `$XDG_RUNTIME_DIR/igorlm/keeper-lease.json`, else (unset, empty or not absolute)
    `igorlm/keeper-lease.json` under the user's runtime directory as the system has it
    (hostpaths.runtime_dir): `/run/user/<uid>` on Linux; on Windows `.local/state` under the
    user profile, so the lease lies in IgorLM's state directory there. `uid` is this user's
    identity (hostprocs.me()). Pure: nothing is created here."""
    if cfg.file:
        return cfg.file
    runtime = env.get("XDG_RUNTIME_DIR") or ""
    if not hostpaths.absolute(runtime):      # the one rule, whatever the Python: on Windows a
        runtime = hostpaths.runtime_dir(uid, env)    # path with no drive is not absolute
    return os.path.join(runtime, DIR_NAME, FILE_NAME)


def _bounded(text: object) -> str:
    """One printable line of at most REASON_MAX characters (NFR-K12)."""
    line = " ".join(str(text or "").split())
    return "".join(c for c in line if c.isprintable())[:REASON_MAX]


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


STAMP_MAX = float(2 ** 33)          # epoch seconds: past any real clock, inside time_t


def _stamp(value: object) -> bool:
    """An epoch a surface can print (keeper.hhmmss): finite and 0 <= value < STAMP_MAX."""
    return _finite(value) and 0 <= value < STAMP_MAX


def _finite(value: object) -> bool:
    """A number a timestamp can be: not a bool, not NaN or infinite, and not an integer too
    large for a float (json parses all of them; math.isfinite raises on the last)."""
    if not _number(value):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def partner_releases(claim: Claim, cfg: lmstudio_owner.LeaseConfig, now: float) -> bool:
    """True when a check at `now` that stands down beside a lease partner publishes
    `released` (_conflicting_state's test, shared with Writer.handshake's outlook so the two
    never disagree): the retry wait has not passed, or the claiming period is over
    ack_ttl_s. Pure."""
    if now < claim.retry_at:
        return True
    return now - (claim.claiming_since or now) > cfg.ack_ttl_s


def _conflicting_state(record: Mapping, cfg: lmstudio_owner.LeaseConfig, claim: Claim,
                       now: float) -> LeaseState:
    """The lease beside an active conflicting unit: released for a non-partner (FR-K12
    stands), else claiming until ack_ttl_s has passed without a live handshake (then released
    and retried after CLAIM_RETRY_S)."""
    unit = record.get("unit") or "a conflicting unit"
    if unit not in cfg.partners:
        return LeaseState(RELEASED, f"{unit} is active and is not a [lmstudio.lease] partner")
    if now < claim.retry_at:
        return LeaseState(RELEASED, f"{unit} has not acknowledged the keeper lease; the next "
                                    f"claim at {lmstudio_jobs.hhmm(claim.retry_at)}",
                          retry_at=claim.retry_at)
    since = claim.claiming_since or now
    # a conflicting tick means the partner did not defer on it, so the timer always runs
    # here, whatever an earlier tick acknowledged (H1: never `claiming` for ever)
    if partner_releases(claim, cfg, now):
        retry = now + CLAIM_RETRY_S
        return LeaseState(RELEASED, f"{unit} has not acknowledged the keeper lease within "
                                    f"{cfg.ack_ttl_s} s; the next claim at "
                                    f"{lmstudio_jobs.hhmm(retry)}", retry_at=retry)
    return LeaseState(CLAIMING, f"waiting for {unit} to acknowledge the keeper lease (claimed "
                                f"{int(now - since)} s ago)")


def lease_state(point: str, record: Mapping, cfg: lmstudio_owner.LeaseConfig, claim: Claim,
                now: float) -> LeaseState:
    """A.4.2's state table over a lifecycle point and the keeper record it publishes. Pure.

    start -> starting; stop -> stopping; before a load -> loading. At a tick: ineligible, no
    target and the hourly cap's fault -> released (OD-K16); held or freed -> held; an active
    conflicting unit -> claiming or released (_conflicting_state); every other verdict ->
    keeping (the keeper acts when needed, or its stand-down is transient)."""
    detail = record.get("detail") or ""
    if point == keeper.LEASE_START:
        return LeaseState(STARTING, "keeper started; first check by "
                                    f"{keeper.hhmmss(_first_by(record, now))}")
    if point == keeper.LEASE_STOP:
        return LeaseState(STOPPING, "IgorLM is stopping; a restart claims again before this "
                                    "lease expires")
    if point == keeper.LEASE_LOADING:
        return LeaseState(LOADING, detail or "a keeper load is running")
    rule = record.get("rule")
    if rule in _RELEASE_RULES:
        return LeaseState(RELEASED, f"{_RELEASE_RULES[rule]}: {detail}")
    if rule == "conflicting":
        return _conflicting_state(record, cfg, claim, now)
    reason = f"keeper {record.get('verdict')}: {detail}"
    if rule in _HELD_RULES:
        until = record.get("until")
        return LeaseState(HELD, reason, hold_until=float(until) if _number(until) else None)
    return LeaseState(KEEPING, reason)


def _first_by(record: Mapping, now: float) -> float:
    """The start record's first check, or the longest jittered wait when it is missing."""
    first_by = record.get("first_by")
    return float(first_by) if _number(first_by) and first_by > now else now + NEXT_TICK_MAX_S


def expiry(point: str, record: Mapping, now: float, prior: float = 0.0) -> float:
    """expires_at for a publish at `point` (A.4.3, NFR-K10). Pure.

    start: first_by + TICK_BOUND_S + LEASE_SLACK_S; a tick (or a release): now + the longest
    jittered wait + both; before a load or its retry: now + LOAD_ATTEMPT_BOUND_S + both;
    stop: now + RESTART_GRACE_S, or the longer lease already published (a load in flight).
    Never more than LEASE_MAX_S after `now`."""
    margin = TICK_BOUND_S + LEASE_SLACK_S
    due = {keeper.LEASE_START: lambda: _first_by(record, now) + margin,
           keeper.LEASE_LOADING: lambda: now + LOAD_ATTEMPT_BOUND_S + margin,
           keeper.LEASE_STOP: lambda: max(now + RESTART_GRACE_S, prior)}
    at = due.get(point, lambda: now + NEXT_TICK_MAX_S + margin)()
    return min(at, now + LEASE_MAX_S)


def lease_doc(record: Mapping, ls: LeaseState, claim: Claim, pub: Publish) -> dict[str, Any]:
    """The lease document (A.4.2, contract v1's W1 fields): the lease-only fields, then the
    keeper record's RECORD_FIELDS copied verbatim (None where the record has none). Pure."""
    doc: dict[str, Any] = {
        "schema": SCHEMA, "kind": KIND, "claim": claim.id, "seq": claim.seq,
        "written_at": float(pub.now),
        "expires_at": float(expiry(pub.point, record, pub.now, pub.prior_expires)),
        "in_charge": ls.in_charge, "state": ls.state, "reason": _bounded(ls.reason),
        "models": list(pub.models), "hold_until": ls.hold_until,
        "window_until": pub.window_until,
        # when this claiming period began (FR-K33's "claimed N s ago" from the file alone);
        # null in every other state. An optional field: contract v1 readers ignore it (W1)
        "claimed_at": (claim.claiming_since or None) if ls.state == CLAIMING else None}
    doc.update({k: record.get(k) for k in RECORD_FIELDS})
    return doc


def window_until(state_dir: str, now: float) -> float | None:
    """The lease's `window_until` (FR-K31): the end of the maintenance window open at `now`
    (lmstudio_jobs.active_window: from <= now < until), else None, as for no window, one
    still to come, or a corrupt record. One bounded read of the window file."""
    w = lmstudio_jobs.active_window(state_dir, now)
    return w.until if w is not None else None


def models_of(target: keeper.Target | None) -> list[dict[str, Any]]:
    """The identifiers the keeper is in charge of: its target, or none."""
    if target is None:
        return []
    return [{"identifier": target.identifier, "context": target.ctx, "parallel": target.par}]


def handshake(ack: Mapping | None, claim_id: str, now: float, ttl: float,
              wrote_ok: bool) -> tuple[bool, str]:
    """(live, why not) of the handshake (FR-K26): the last lease write succeeded and the ack
    (read_ack()) is at most `ttl` old, names `claim_id` and says deferring. Pure."""
    if not wrote_ok:
        return False, "the keeper lease could not be written"
    if ack is None:
        return False, lmstudio_owner.NOT_ACKNOWLEDGED
    age = now - float(ack["written_at"])
    if age > ttl:
        return False, f"acknowledgement {int(age)} s old"
    if ack.get("claim") != claim_id:
        return False, "acknowledged another claim"
    if not ack["deferring"]:
        return False, f"says it is not deferring: {_bounded(ack.get('reason'))}"
    return True, ""


def _ack_problem(doc: object, now: float) -> str:
    """Why a parsed ack is not a valid contract-v1 ack ("" when it is)."""
    if not isinstance(doc, dict):
        return "not a JSON object"
    if doc.get("schema") != SCHEMA or doc.get("kind") != ACK_KIND:
        return "not an igorlm-keeper-lease-ack of schema 1"
    written = doc.get("written_at")
    if not _finite(written):
        return "written_at is not a number"
    if written > now + ACK_FUTURE_S:
        return "written_at is in the future"
    if not isinstance(doc.get("deferring"), bool):
        return "deferring is not true or false"
    if doc.get("claim") is not None and not isinstance(doc.get("claim"), str):
        return "claim is not a string"
    return ""


def owner_problem(owner: Any, uid: Any) -> str:
    """Why a file that `owner` owns may not be read as a lease or an ack by the user `uid`,
    or "" when it may (FR-K27). Both are identities as the host layer gives them (a uid on
    Linux, a SID on Windows; `owner` None: it could not be read). The file must belong to
    `uid` or to the system's administrator: root on Linux; on Windows the Administrators
    group, SYSTEM or TrustedInstaller.

    On Windows a person's own files have one of two owners, and both pass for that person:
    their own identity, or, when the program that made the file ran elevated (an
    administrator's prompt, or an administrator with UAC off), the Administrators group. So
    an IgorLM that runs elevated reads the lease it wrote, an IgorLM that does not reads a
    file the same person wrote elevated, and either reads what a service wrote. As on Linux
    with root, a file an administrator made passes for every user. Pure."""
    if owner is None:
        return "its owner could not be read"
    if owner == uid or hostpaths.administrator(owner):
        return ""
    return (f"owned by {hostpaths.owner_text(owner)}, not by {hostpaths.owner_text(uid)} or "
            "the system's administrator")


def _read_capped(path: str, uid: Any) -> bytes:
    """The bytes of a regular file at `path`, not through a link, owned by the system's
    administrator (root) or by the user `uid` (an identity as hostprocs.me() gives it), of at
    most DOC_MAX bytes (FR-K27). The file is opened once (hostpaths.open_nofollow: never
    through a link, never waiting) and every check is made on what was opened.

    Raises:
        LeaseError: why it may not be read.
        OSError: it could not be opened (FileNotFoundError: none).
    """
    # The lease file is replaced atomically by its writer: a refused open is tried again.
    fd = hostfiles.retry_refused(lambda: hostpaths.open_nofollow(path))
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise LeaseError("not a regular file")
        refused = owner_problem(hostpaths.opened_owner(f.fileno()), uid)
        if refused:
            raise LeaseError(refused)
        raw = f.read(DOC_MAX + 1)
    if len(raw) > DOC_MAX:
        raise LeaseError(f"larger than {DOC_MAX} bytes")
    return raw


def read_ack(path: str, uid: Any, now: float) -> tuple[dict | None, str]:
    """(the ack, "") or (None, why) for the watchdog's acknowledgement at `path` (FR-K27,
    NFR-K12): an invalid ack is no ack. `uid`: this user's identity (hostprocs.me())."""
    try:
        raw = _read_capped(path, uid)
    except FileNotFoundError:
        return None, "no acknowledgement file"
    except (LeaseError, OSError) as e:
        return None, _bounded(f"acknowledgement not read: {e}")
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, "acknowledgement not read: not JSON"
    why = _ack_problem(doc, now)
    return (None, _bounded(f"acknowledgement invalid: {why}")) if why else (doc, "")


def _lease_problem(doc: object) -> str:
    """Why a parsed lease is not one this module wrote ("" when it is): the fields the
    surfaces and file_handshake() read."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or doc.get("kind") != KIND:
        return "not an igorlm-keeper-lease of schema 1"
    if not isinstance(doc.get("claim"), str) or not isinstance(doc.get("in_charge"), bool):
        return "claim or in_charge missing"
    if not all(_stamp(doc.get(k)) for k in ("written_at", "expires_at")):
        return "written_at or expires_at is not an epoch"
    if doc.get("claimed_at") is not None and not _stamp(doc.get("claimed_at")):
        return "claimed_at is not an epoch"
    return ""


def read_lease(path: str, uid: Any) -> tuple[dict | None, str]:
    """(the lease, "") or (None, why) for the keeper lease at `path`, read as the ack is
    (_read_capped: no link, at most DOC_MAX bytes, owned by the administrator or `uid`): what
    a process without the Writer knows of it (doctor, Home, setup, a bench begin)."""
    try:
        raw = _read_capped(path, uid)
    except FileNotFoundError:
        return None, "no lease file"
    except (LeaseError, OSError) as e:
        return None, _bounded(f"lease not read: {e}")
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, "lease not read: not JSON"
    why = _lease_problem(doc)
    return (None, f"lease invalid: {why}") if why else (doc, "")


def file_handshake(cfg: lmstudio_owner.LeaseConfig, path: str, uid: Any,
                   now: float) -> tuple[bool, str]:
    """(live, why not) of the handshake from the files alone, for a process without the
    keeper's Writer: the lease file's claim, its write counted good while it has not expired
    (a keeper that stopped writing lets it expire), and the ack at cfg.ack_file."""
    doc, _why = read_lease(path, uid)
    if doc is None:
        return False, "no keeper lease is written"
    if not doc["in_charge"]:
        return False, RELEASED_WHY
    ack, _why = read_ack(cfg.ack_file, uid, now)
    return handshake(ack, doc["claim"], now, cfg.ack_ttl_s, now <= doc["expires_at"])


RELEASED_WHY = "the keeper lease is released"    # no ack revives a released claim (gate M1)
# the keeper runs here without a Writer: [lmstudio.lease] was added after the daemon started
UNWIRED = "restart IgorLM to apply the [lmstudio.lease] config (igorlmctl restart)"


# ---- the surfaces (FR-K33): one view, one line ------------------------------------------------
LEASE_LABEL = "lease      :"
IN_CHARGE, WAITING, NOT_WRITTEN = "in charge", "waiting", "not written"


class LeaseView(NamedTuple):
    """What the keeper lease says now, for the status lines and S18 (lease_view()).

    Attributes:
        kind: IN_CHARGE, WAITING, RELEASED or NOT_WRITTEN.
        text: FR-K33's wording, without the label or the path (it carries ages).
        partner: the lease partner the ack is from ("" without partners).
        why: why the handshake is not live ("" when it is, or when not asked).
        problem: S18's WARN for an ack that is stale or says it is not deferring, in words
            that do not change every tick ("" when there is none).
    """
    kind: str
    text: str
    partner: str = ""
    why: str = ""
    problem: str = ""


def _partner(cfg: lmstudio_owner.LeaseConfig, ack: Mapping | None) -> str:
    """The configured partner the ack's `unit` names (a bare unit name), else the first."""
    unit = ack.get("unit") if ack is not None else None
    named = [p for p in cfg.partners if isinstance(unit, str) and p.endswith(":" + unit)]
    return (named or list(cfg.partners) or [""])[0]


def _ack_problem_words(partner: str, ack: Mapping | None, claim_id: str, now: float,
                       ttl: int) -> str:
    """S18's stable words for an ack that is stale, or that names the claim and says it is
    not deferring; "" otherwise (none yet, or another claim: waiting for the next run)."""
    if ack is None:
        return ""
    if now - float(ack["written_at"]) > ttl:
        return f"{partner}'s acknowledgement is older than {ttl} s"
    if ack.get("claim") == claim_id and not ack["deferring"]:
        return f"{partner} says it is not deferring: {_bounded(ack.get('reason'))}"
    return ""


def lease_view(lease: tuple[Mapping | None, str], ack: Mapping | None,
               cfg: lmstudio_owner.LeaseConfig, now: float, error: str = "") -> LeaseView:
    """FR-K33's view of the keeper lease from the files (`lease`: read_lease()'s (doc, why);
    `ack`: read_ack()'s doc) and, in the keeper's own process, the Writer's last write
    `error`. Pure.

    not written: the write failed, there is no lease, or it expired; released: its reason;
    waiting: it is claiming beside a partner that has not acknowledged; in charge: with the
    deferring partner and the ack's age, or why no partner defers (none may be active)."""
    doc, why = lease
    if error:
        return LeaseView(NOT_WRITTEN, f"not written: {_bounded(error)}")
    if doc is None:
        return LeaseView(NOT_WRITTEN, f"not written: {why}")
    if now > float(doc["expires_at"]):
        return LeaseView(NOT_WRITTEN, f"not written since {keeper.hhmmss(doc['written_at'])}: "
                                      f"it expired at {keeper.hhmmss(doc['expires_at'])}")
    if not doc["in_charge"]:
        return LeaseView(RELEASED, f"released: {_bounded(doc.get('reason'))}")
    partner = _partner(cfg, ack)
    live, not_live = handshake(ack, doc["claim"], now, cfg.ack_ttl_s, True)
    problem = _ack_problem_words(partner, ack, doc["claim"], now, cfg.ack_ttl_s)
    if doc.get("state") == CLAIMING:
        unit = _bounded(doc.get("unit")) or partner
        since = doc.get("claimed_at")
        age = keeper.ago(now - float(since)) if _number(since) else "a moment ago"
        return LeaseView(WAITING, f"waiting for {unit} to acknowledge (claimed {age})", unit,
                         not_live, problem)
    claim = f"claim {doc['claim'][:4]}…"
    if live:
        age = keeper.ago(now - float(ack["written_at"]))
        return LeaseView(IN_CHARGE, f"in charge ({claim}, partner {partner} deferring, ack "
                                    f"{age})", partner)
    return LeaseView(IN_CHARGE, f"in charge ({claim}; no partner deferring: {not_live})",
                     partner, not_live, problem)


def lease_line(view: LeaseView, path: str) -> str:
    """The status lines' lease line (doctor, Home, `igorlmctl lmstudio keeper status`),
    naming the lease file once so it can be sent to the watchdog's admin."""
    return f"{LEASE_LABEL} {view.text}; lease file {path}"


def view_fact(view: LeaseView, cfg: lmstudio_owner.LeaseConfig) -> dict[str, Any]:
    """The view as setup's plain JSON fact (keeper.setup_fact's `lease`), with the partners."""
    return {**view._asdict(), "partners": list(cfg.partners)}


# ---- the file -----------------------------------------------------------------------------------
def _ensure_dir(path: str) -> None:
    """The lease's directory exists, or is made: only a missing `igorlm/` directory whose
    parent exists is created (0755). A missing parent is an error (EC-K12), never created.

    Raises:
        LeaseError: the directory, or its parent, does not exist.
        OSError: the directory could not be made.
    """
    d = os.path.dirname(path)
    if os.path.isdir(d):
        return
    parent = os.path.dirname(d)
    if os.path.basename(d) != DIR_NAME or not os.path.isdir(parent):
        missing = parent if os.path.basename(d) == DIR_NAME else d
        raise LeaseError(f"{missing} does not exist; IgorLM never creates it")
    try:
        os.mkdir(d, DIR_MODE)
    except FileExistsError:
        return
    if hostfiles.MODES_ENFORCED:
        os.chmod(d, DIR_MODE)          # mkdir's mode is masked by the umask


def publish(path: str, doc: Mapping[str, Any]) -> None:
    """Write `doc` to `path` atomically (statefile.save_text: a temp file in the same
    directory, fsync, os.replace), mode 0644, at most DOC_MAX bytes.

    Raises:
        LeaseError: the document is too large, or the directory is missing (_ensure_dir).
        OSError: the write failed (nothing is left behind, the old lease stays);
            PermissionError when this user may not create a file in the directory.
    """
    text = json.dumps(dict(doc), separators=(",", ":"))
    size = len(text.encode("utf-8"))
    if size > DOC_MAX:
        raise LeaseError(f"the lease document is {size} bytes (at most {DOC_MAX})")
    _ensure_dir(path)
    # Asked first, through the host layer's real access check: on Windows Python's tempfile
    # (the temporary file of the atomic write) answers a directory this user may not write
    # in by trying another name, 2**31 times, where Linux raises at once. The keeper would
    # hang in its publish instead of journaling the error (EC-K13).
    d = os.path.dirname(path)
    if hostpaths.writable(d) is False:
        raise PermissionError(errno.EACCES, "Permission denied", d)
    statefile.save_text(path, text, FILE_MODE, makedirs=False)


def _new_claim() -> str:
    return secrets.token_hex(8)


class Writer:
    """The keeper lease of one daemon: its claim, its seq and its last write (FR-K25).

    The keeper Driver calls at() at its four lifecycle points; the daemon calls release() once
    at boot where the keeper is not wanted (startup_release). The optional `window` port
    ((now) -> window_until(), or None) is read once per write, never when nothing is written.
    Thread-safe: stop() publishes from another thread than the tick's, and the lock is held
    only for one bounded local write, never across a load. After `stop`, nothing but a new
    `start` replaces the `stopping` lease (a load that returns during shutdown must not look
    like a live keeper)."""

    def __init__(self, cfg: lmstudio_owner.LeaseConfig, path: str,
                 log: Callable[[str], None], new_claim: Callable[[], str] = _new_claim,
                 window: Callable[[float], float | None] | None = None,
                 uid: Any = None) -> None:
        self.cfg = cfg
        self.path = path
        # who may own the ack (and the administrator): this user's identity
        self.uid = hostprocs.me() if uid is None else uid
        self._log = log
        self._new_claim = new_claim
        self._window = window
        self._window_error = ""          # a failing window port, journaled once per error
        self._lock = threading.Lock()
        self._claim = Claim()
        self._released = True            # no lease in charge yet: the first one makes a claim
        self._stopped = False
        self._expires = 0.0              # the last expiry published (stop never shortens it)
        self._error = ""
        self._written = False
        self._tick_ack = False           # a live handshake the keeper read for this tick

    @property
    def wrote_ok(self) -> bool:
        """The last write succeeded (FR-K26's first condition)."""
        with self._lock:
            return self._written and not self._error

    @property
    def error(self) -> str:
        """The last write's error, "" after a success (the surfaced error of EC-K13)."""
        with self._lock:
            return self._error

    def handshake(self, now: float, record: bool = True,
                  tick: float | None = None) -> tuple[bool, str]:
        """(live, why not) of the handshake for the current claim (FR-K26): one read of the
        ack file (read_ack(), outside the lock), judged with the last write's result; never
        live while the lease is released (gate M1: a released claim waits for its retry).
        `record` (the keeper's tick: server._conflicting_now(keeper=True)) keeps the answer
        for this tick's publish, where it becomes Claim.acked and is then spent; a bench or
        setup read (record=False) only answers, so it never acknowledges a tick.

        On the keeper's own check (`record`) a reason that is not live describes the lease
        this check's publish writes (bug_keeper_lease_laptop_lows L-K8b): "released" on the
        check that releases a timed-out claim, "has not acknowledged" on the check that claims
        again. `tick` is that check's clock (None: `now`); the ack's age stays judged on
        `now`. A bench or setup read describes the lease as it stands."""
        ack, _why = read_ack(self.cfg.ack_file, self.uid, now)
        with self._lock:
            if self._released and self._written:    # released: no ack revives it (gate M1)
                live, why = False, RELEASED_WHY
            else:
                live, why = handshake(ack, self._claim.id, now, self.cfg.ack_ttl_s,
                                      self._written and not self._error)
            if record:
                why = self._outlook(live, why, now if tick is None else tick)
                self._tick_ack = live
        return live, why

    def _outlook(self, live: bool, why: str, at: float) -> str:
        """The keeper check's reason for the lease its publish at `at` writes beside a partner
        that does not defer (partner_releases, as _conflicting_state decides); under
        self._lock. A live handshake, a lease never written and a failed last write keep
        `why` (that failure cannot be foreseen: EC-B6)."""
        if live or not self._written:
            return why
        releases = partner_releases(self._claim, self.cfg, at)
        if self._released:
            return RELEASED_WHY if releases else lmstudio_owner.NOT_ACKNOWLEDGED
        return RELEASED_WHY if releases and not self._error else why

    def at(self, point: str, record: Mapping, target: keeper.Target | None, now: float) -> bool:
        """Publish the lease for the lifecycle `point` (keeper.LEASE_*) over the keeper record
        just saved. True when written. Never raises for a write that fails (it is journaled
        once and kept in `error`)."""
        with self._lock:
            if point == keeper.LEASE_TICK:
                # acknowledged only by a live handshake read for this tick, then spent: a tick
                # that read none (an unreadable partner, a skipped read) lets the timer run
                self._claim = self._claim._replace(acked=self._tick_ack)
                self._tick_ack = False
            if point == keeper.LEASE_START:
                self._claim, self._released, self._stopped = Claim(), True, False
                self._expires, self._tick_ack = 0.0, False
            elif self._stopped:
                return False
            elif point == keeper.LEASE_STOP and self._released:
                # a released lease stays released: stopping would take control back from
                # the watchdog for a keeper that is going away (gate H1)
                self._stopped = True
                return False
            ls = lease_state(point, record, self.cfg, self._claim, now)
            return self._write(record, ls, Publish(point, now, models_of(target),
                                                   self._expires))

    def release(self, reason: str, now: float) -> bool:
        """Publish one `released` lease with `reason` and no models (startup_release)."""
        with self._lock:
            return self._write({}, LeaseState(RELEASED, reason),
                               Publish(keeper.LEASE_TICK, now, []))

    def _write(self, record: Mapping, ls: LeaseState, pub: Publish) -> bool:
        """Advance the claim for `ls`, then write the document; under self._lock."""
        if ls.in_charge and self._released:
            self._claim = Claim(id=self._new_claim(), retry_at=self._claim.retry_at)
        retry_at = ls.retry_at or (self._claim.retry_at if self._claim.retry_at > pub.now
                                   else 0.0)
        self._claim = self._claim._replace(
            id=self._claim.id or self._new_claim(), seq=self._claim.seq + 1,
            claiming_since=_claiming_since(ls, record, self._claim, pub.now),
            retry_at=retry_at)
        self._released = not ls.in_charge
        self._stopped = pub.point == keeper.LEASE_STOP
        pub = pub._replace(window_until=self._window_now(pub))
        doc = lease_doc(record, ls, self._claim, pub)
        try:
            publish(self.path, doc)
        except (LeaseError, OSError) as e:
            self._failed(str(e))
            return False
        except Exception as e:          # json over an odd record value: a failed write too
            self._failed(f"{type(e).__name__}: {e}")
            return False
        self._expires = doc["expires_at"]
        self._succeeded()
        return True

    def _window_now(self, pub: Publish) -> float | None:
        """window_until for this write, through the `window` port; a port that fails is no
        window (the lease is still written), journaled once per distinct error."""
        if self._window is None:
            return pub.window_until
        try:
            until = self._window(pub.now)
        except Exception as e:          # a window read never stops a publish
            text = f"{type(e).__name__}: {e}"
            if text != self._window_error:
                self._journal(f"igorlm: keeper lease window not read: {text}; "
                              "window_until is null")
            self._window_error = text
            return None
        self._window_error = ""
        return until

    def _failed(self, text: str) -> None:
        """One journal line per distinct error (EC-K13), not one per tick while it lasts."""
        if text != self._error:
            self._journal(f"igorlm: keeper lease not written ({self.path}): {text}")
        self._error = text

    def _succeeded(self) -> None:
        if self._error:
            self._journal(f"igorlm: keeper lease written again ({self.path})")
        elif not self._written:
            self._journal(f"igorlm: keeper lease at {self.path}")
        self._error, self._written = "", True

    def _journal(self, line: str) -> None:
        try:
            self._log(line)
        except Exception:               # a journal that cannot be written never stops a publish
            pass


def _claiming_since(ls: LeaseState, record: Mapping, claim: Claim, now: float) -> float:
    """When the claim began waiting for its acknowledgement (gate M3): kept across in-charge
    stand-downs between claiming ticks (a hold, the API down), so they neither restart the
    ack_ttl_s timer nor skip the retry; ended by a release, by a live handshake (Phase 8) or
    by a tick where the keeper acts with no partner in its way. Pure."""
    if ls.state == CLAIMING:
        return claim.claiming_since or now
    if claim.acked:
        return 0.0
    if ls.in_charge and record.get("verdict") == keeper.STAND_DOWN:
        return claim.claiming_since
    return 0.0


def startup_release(writer: Writer, *, wanted: bool, why: str, now: float) -> bool:
    """At daemon start, with the lease configured: where the keeper is not wanted, write one
    `released` lease ("the keeper is not running here: <why>"), so the watchdog hands nothing
    to a keeper that will not run (FR-K25). Where it is wanted the Driver publishes; nothing is
    written here. True when a lease was written."""
    if wanted:
        return False
    return writer.release(f"the keeper is not running here: {why}", now)
