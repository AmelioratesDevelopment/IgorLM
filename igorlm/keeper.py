"""The model keeper: keep IgorLM's chat model loaded at its context and parallel, without any
IgorLM call (feature_shared_lmstudio_keeper Phase 3: FR-K11..FR-K16, M1, M7).

WHY THIS EXISTS. On a host whose LM Studio another system owns (the shared role), nothing but
that system's watchdog kept the chat model loaded: when it went away, an OOM or a hand unload
left every other caller of the identifier with HTTP 400 until an IgorLM call happened to heal
it. The keeper is a daemon thread that checks once a minute and loads through the healer's one
load path. It is built so it cannot become the next outage:

  * it NEVER starts, wakes, quits, restarts or signals LM Studio: with the API down it stands
    down and runs no `lms` at all (the owner, or the call-driven healer, owns starting it);
  * it stands down for every hold (IgorLM's management, bench and user holds, a management
    job, another system's hold file), a conflicting keeper unit that is active, a busy owner
    unit, "Free until needed", a healer resolution in progress, and a game on the GPU while
    the model is absent (the watchdog's 2026-08-12 lesson: never while the model is loaded);
  * a failed load backs off 1 -> 2 -> 5 -> 15 -> 30 min, at most MAX_LOADS_PER_HOUR loads are
    tried in any rolling hour, and both survive a daemon restart (the state file);
  * no completion probe (OD-K6): with parallel 1 a probe would delay a real caller.

Shape: a pure first-match rule table, decide(facts), over one facts snapshot whose costly
facts (lms ps, nvidia-smi, systemctl) are read only when a rule needs them (missing()), and a
thin Driver over injected ports (server.py wires them). Stdlib only.

A keeper action that blocks writes its own "in progress" record first: before a load or reload
the state file says LOADING (loading()), so doctor, Home, `igorlmctl lmstudio keeper` and
setup's S18, which all read the file, never show the tick before while `lms load` runs
(bug_cli_help_keeper_tick_lows BUG B). The result record replaces it when the load ends.

Where another system owns LM Studio (feature_shared_lmstudio_keeper FR-K36), the chat verdict
comes from LM Studio's REST listing (rest_rows over one bounded GET), so a tick there runs no
`lms` at all; `lms ps` runs only on the action path, under the GPU lock, to confirm a load or a
reload (confirm_refusal). A lease partner counts as conflicting only while its handshake with
the keeper lease is not live (the conflicting fact carries why: keeper_lease, Phase 8).

The keeper records its own lifecycle in the same file (bug_keeper_tick_not_recorded): a start
record when its thread starts (started(): pid, start time, when the first check is due), a
failed check (failed()), and the unit a stand-down names. The surfaces say only what that
record verifies (pending(), keeper_alive()): no keeper runs, it started and checks by HH:MM:SS,
or its last verdict; never an inference from the configuration.
"""
from __future__ import annotations

import functools
import json
import os
import random
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple

from igorlm import bench_probe
from igorlm import lmstudio_jobs
from igorlm import lmstudio_owner
from igorlm import lms_variants
from igorlm import statefile
from igorlm.hostos import files as hostfiles
from igorlm.hostos import procs as hostprocs

KEEP_TICK_S = 60.0                       # FR-K11: one check a minute, independent of calls
JITTER = 0.10                            # +- 10 % so several hosts never tick in step
BACKOFF_S = (60, 120, 300, 900, 1800)    # FR-K13: after the 1st, 2nd ... failed load (cap)
MAX_LOADS_PER_HOUR = 3                   # NFR-K5: a 14 GB read each; the watchdog's own cap
HOUR_S = 3600.0
GPU_BUSY_MIB = 1024                      # FR-K12: other VRAM above this while absent = a game
STREAK_WARN = 30                         # FR-K13: involuntary stand-downs in a row -> WARN
STALE_TICKS = 3                          # a last tick older than this many ticks is stale
STATE_FILE = "lmstudio-keeper.json"
FREED_FILE = "lmstudio-freed.json"
FILE_MODE = 0o600
THREAD_NAME = "igorlm-keeper"
USER_HOLD_MAX_S = 24 * 3600              # a user hold is bounded, as every hold is
REASON_MAX = 120
ERROR_MAX = 300                          # a recorded failed check's text (failed())
OWNER_BUSY = ("activating", "deactivating", "reloading")
OFF, HEALTHY, STAND_DOWN, LOAD, RELOAD, BACKOFF, FAULT = (
    "off", "healthy", "stand-down", "load", "reload", "backoff", "fault")
LOADING = "loading"                      # a load or reload is running (the file only, BUG B)
INVOLUNTARY = frozenset({"owner-busy", "gpu-busy"})      # FR-K13's streak counts these
FREED_TEXT = ('"Free until needed" unloaded the models; the next IgorLM call loads the chat '
              "model again")
# The keeper lease's publish points (feature_shared_lmstudio_keeper Phase 7, keeper_lease.py):
# the Driver hands its `lease` port the record it just saved at each of them.
LEASE_START, LEASE_TICK, LEASE_LOADING, LEASE_STOP = "start", "tick", "loading", "stop"


class _Unread:
    """The value of a fact not read yet (missing() names it; decide() refuses it)."""

    def __repr__(self) -> str:
        return "UNREAD"


UNREAD: Any = _Unread()


class Target(NamedTuple):
    """The chat instance to keep: the autoload identifier, its context and parallel (the
    healer's _chat_load_settings), the exact `lms load` it would run (for doctor), and whether
    the identifier is protected (lmstudio_owner.is_protected: FR-K30's fact; IgorLM never
    unloads it to repair drift)."""
    identifier: str
    ctx: int | None
    par: int | None
    load: str
    protected: bool = False


class KeeperFacts(NamedTuple):
    """One tick's snapshot. The fields from api_up on are read only when a rule needs them
    (UNREAD until then).

    Attributes:
        now: epoch seconds.
        eligible / why_off: the role and the keeper setting allow the keeper (eligible()).
        owner: LM Studio's owner ("system:<unit>", "igorlm" ...), for the texts.
        target: the chat instance to keep, or None (no autoload chat model).
        freed: the "Free until needed" marker is set.
        backoff_until: epoch seconds before which no load is tried (0: none).
        backoff_why: why the backoff runs when it is not a failed load (confirm_why), "".
        loads: epoch seconds of the load attempts kept in the state file.
        force: `igorlmctl lmstudio keeper --now` lets one attempt through backoff and cap.
        api_up: LM Studio's API answers (an HTTP GET; never `lms`).
        owner_state: the owner unit's ActiveState (read only), None without a unit.
        hold: the live hold's text, or (text, its end in epoch seconds or None when unknown),
            or None.
        resolving: the call-driven healer is resolving the chat stack now.
        conflicting: the first active conflicting_units ref that does not defer, or (ref, why
            it does not: lmstudio_owner.undeferred), or None.
        verdict: lms_variants.chat_instance_verdict() over `lms ps`, or over the REST
            listing where another system owns LM Studio (chat_reader, FR-K36).
        other_vram: MiB in use by what is not LM Studio, None when unknown.
    """
    now: float
    eligible: bool = True
    why_off: str = ""
    owner: str = lmstudio_owner.OWNER_IGORLM
    target: Target | None = None
    freed: bool = False
    backoff_until: float = 0.0
    backoff_why: str = ""
    loads: tuple[float, ...] = ()
    force: bool = False
    api_up: Any = UNREAD
    owner_state: Any = UNREAD
    hold: Any = UNREAD
    resolving: Any = UNREAD
    conflicting: Any = UNREAD
    verdict: Any = UNREAD
    other_vram: Any = UNREAD


class Decision(NamedTuple):
    """decide()'s answer: the verdict (OFF ... FAULT), its detail, the rule that matched, what
    a stand-down would do otherwise ("" when unknown), a backoff/fault deadline, and the unit
    a stand-down names verbatim as configured ("system:<unit>" for conflicting, the owner for
    owner-busy; "" otherwise: bug_keeper_tick_not_recorded)."""
    verdict: str
    detail: str
    rule: str
    would: str = ""
    until: float | None = None
    unit: str = ""


class Skip(Exception):
    """Raised by the Driver's recheck under the GPU placement lock: something now holds LM
    Studio, so the load is skipped (a stand-down, not a failure)."""


class ConfirmSkip(Skip):
    """The recheck's `lms ps` did not confirm the REST verdict (EC-K22): skipped like any
    Skip, and counted into the backoff (confirm_skipped), so a lasting disagreement does not
    run `lms ps` and write a loading record every tick."""


# ---- eligibility (OD-K4) ------------------------------------------------------------------------
def eligible(role: str, setting: str, problems: Iterable[str] = ()) -> tuple[bool, str]:
    """(may the keeper run, why / why not) for a host's role and its `[lmstudio] keeper`
    setting: "auto" is on for a shared host and off for an own one (no new loads on a desktop
    GPU without consent); "on" opts an own host in; a view-only host never keeps. An invalid
    table (`problems`) keeps it off: its conflicting_units and hold files are unknown, so the
    keeper could fight another keeper. Pure."""
    if tuple(problems):
        return False, "the [lmstudio] table in backends.toml is invalid (see the role line)"
    if setting == "off":
        return False, 'keeper = "off" in [lmstudio]'
    if role == lmstudio_owner.VIEW_ONLY:
        return False, ("view-only: no engine URL names this machine's LM Studio (it starts once "
                       "one does, after a restart)")
    if setting == "on":
        return True, 'on: keeper = "on" in [lmstudio]'
    if role == lmstudio_owner.SHARED:
        return True, "auto: a shared host"
    return False, 'own host: set [lmstudio] keeper = "on" to opt in'


# ---- the rule table (FR-K11, FR-K12; order: Architectural Analysis) ----------------------------
_hhmm = lmstudio_jobs.hhmm


def loads_in_hour(stamps: Iterable[float], now: float) -> int:
    """How many load attempts in `stamps` fall in the rolling hour before `now`. Pure."""
    return sum(1 for t in stamps if now - HOUR_S < t <= now)


def _ident(f: KeeperFacts) -> str:
    return f.target.identifier if f.target else "the chat model"


def _state(f: KeeperFacts) -> str:
    return f.verdict.state if isinstance(f.verdict, lms_variants.ChatVerdict) else ""


def _gpu_busy(f: KeeperFacts) -> bool:
    return isinstance(f.other_vram, int) and f.other_vram > GPU_BUSY_MIB


def _cap_detail(f: KeeperFacts) -> tuple[str, float]:
    recent = sorted(t for t in f.loads if f.now - HOUR_S < t <= f.now)
    next_at = (recent[0] if recent else f.now) + HOUR_S
    return (f"{len(recent)} loads in the last hour (cap {MAX_LOADS_PER_HOUR}); next allowed at "
            f"{_hhmm(next_at)}, or `igorlmctl lmstudio keeper --now`"), next_at


def _off_ineligible(f: KeeperFacts) -> Decision:
    return Decision(OFF, f.why_off, "ineligible")


def _off_no_target(_f: KeeperFacts) -> Decision:
    return Decision(OFF, "no chat model is configured for autoload", "no-target")


def _api_down(f: KeeperFacts) -> Decision:
    # the label `owner <configured ref>`, as where_text prints it (L-K8d, OD-3)
    return Decision(STAND_DOWN, f"LM Studio is not answering (owner {f.owner}); the keeper "
                                "never starts it", "api-down")


def _owner_busy(f: KeeperFacts) -> Decision:
    return Decision(STAND_DOWN, f"LM Studio's owner {lmstudio_owner.owner_text(f.owner)} is "
                                f"{f.owner_state}", "owner-busy", unit=f.owner)


def said(value: object) -> tuple[str, Any]:
    """(text, what rides along) of a fact that is a text or a (text, extra) pair: the hold's
    end beside its text, the handshake's reason beside the conflicting ref. Pure."""
    if isinstance(value, tuple):
        return str(value[0]), value[1]
    return str(value), None


def _held(f: KeeperFacts) -> Decision:
    # the hold's end rides along so the keeper lease's hold_until is set (Phase 7's M1)
    text, until = said(f.hold)
    return Decision(STAND_DOWN, text, "held", until=float(until) if _number(until) else None)


def _resolving(_f: KeeperFacts) -> Decision:
    return Decision(STAND_DOWN, "the healer is resolving the chat stack", "resolving")


def _conflicting(f: KeeperFacts) -> Decision:
    # OD-1 (b) of bug_keeper_tick_not_recorded: the configured ref verbatim, scope included;
    # a lease partner adds why its handshake is not live (FR-K26)
    ref, why = said(f.conflicting)
    return Decision(STAND_DOWN, f"{ref} is active" + (f" and {why}" if why else ""),
                    "conflicting", would_text(f), unit=ref)


def _unknown(f: KeeperFacts) -> Decision:
    return Decision(STAND_DOWN, f.verdict.detail, "unknown")


def _healthy(f: KeeperFacts) -> Decision:
    t = f.target
    return Decision(HEALTHY, f"{t.identifier} is loaded (context {t.ctx}, parallel {t.par})",
                    "ok")


def _freed(f: KeeperFacts) -> Decision:
    return Decision(STAND_DOWN, FREED_TEXT, "freed", would_text(f, skip=("freed",)))


def _backoff(f: KeeperFacts) -> Decision:
    why = f.backoff_why or "the last load failed"
    return Decision(BACKOFF, f"{why}; next try after {_hhmm(f.backoff_until)}", "backoff",
                    until=f.backoff_until)


def _fault(f: KeeperFacts) -> Decision:
    detail, next_at = _cap_detail(f)
    return Decision(FAULT, detail, "cap", until=next_at)


# setup's S18 detail for a gpu-busy stand-down: no live MiB figure, so the checklist's fingerprint
# does not change whenever another program's VRAM moves (doctor/Home/CLI keep the live figure).
GPU_BUSY_SETUP = (f"the GPU is busy (something that is not LM Studio holds over {GPU_BUSY_MIB} "
                  "MiB) and the chat model is not loaded")


def _gpu_busy_decision(f: KeeperFacts) -> Decision:
    return Decision(STAND_DOWN, f"the GPU is busy: {f.other_vram} MiB in use by something that is "
                                f"not LM Studio (over {GPU_BUSY_MIB}) and {_ident(f)} is not "
                                "loaded", "gpu-busy", would_text(f, skip=("freed", "gpu-busy")))


def _protected_drift(f: KeeperFacts) -> Decision:
    # FR-K30 / OD-K15: report only, even inside a window. The wording never says "unload"
    # (Task 6.3, A.11: a monitor greps the journal for unloads).
    return Decision(STAND_DOWN, f"{f.verdict.detail}; {_ident(f)} is protected, so IgorLM "
                                "leaves it loaded as it is: repair it in a maintenance window "
                                f"(`{lmstudio_owner.WINDOW_COMMAND}`)", "protected-drift")


def _drifted(f: KeeperFacts) -> bool:
    return _state(f) == lms_variants.CHAT_DRIFT


def _load(f: KeeperFacts) -> Decision:
    return Decision(LOAD, f.verdict.detail, "load")


def _reload(f: KeeperFacts) -> Decision:
    return Decision(RELOAD, f.verdict.detail, "reload")


class Rule(NamedTuple):
    """One row: `needs` the facts its test reads (read before it), `guard` an optional
    precondition over facts earlier rules already read (a false guard skips the rule without
    reading its needs), `test` and `make`."""
    name: str
    needs: tuple[str, ...]
    test: Callable[[KeeperFacts], bool]
    make: Callable[[KeeperFacts], Decision]
    guard: Callable[[KeeperFacts], bool] = lambda _f: True


# Stand-downs before the chat verdict run no lms; "conflicting" reads the verdict only to say
# what the keeper would do. GPU busy is absent-only, so nvidia-smi is read only then.
RULES: tuple[Rule, ...] = (
    Rule("ineligible", (), lambda f: not f.eligible, _off_ineligible),
    Rule("no-target", (), lambda f: f.target is None, _off_no_target),
    Rule("api-down", ("api_up",), lambda f: not f.api_up, _api_down),
    Rule("owner-busy", ("owner_state",), lambda f: f.owner_state in OWNER_BUSY, _owner_busy),
    Rule("held", ("hold",), lambda f: bool(f.hold), _held),
    Rule("resolving", ("resolving",), lambda f: bool(f.resolving), _resolving),
    Rule("conflicting", ("conflicting", "verdict"), lambda f: bool(f.conflicting), _conflicting),
    Rule("unknown", ("verdict",), lambda f: _state(f) == lms_variants.CHAT_UNKNOWN, _unknown),
    Rule("ok", ("verdict",), lambda f: _state(f) == lms_variants.CHAT_OK, _healthy),
    # FR-K30: before the backoff, the cap and reload, so the reason is the protection
    Rule("protected-drift", (), lambda f: _drifted(f) and f.target.protected, _protected_drift),
    Rule("freed", (), lambda f: f.freed and _state(f) == lms_variants.CHAT_ABSENT, _freed),
    Rule("backoff", (), lambda f: f.backoff_until > f.now and not f.force, _backoff),
    Rule("cap", (), lambda f: loads_in_hour(f.loads, f.now) >= MAX_LOADS_PER_HOUR
         and not f.force, _fault),
    Rule("gpu-busy", ("other_vram",), _gpu_busy, _gpu_busy_decision,
         guard=lambda f: _state(f) == lms_variants.CHAT_ABSENT),
    Rule("load", (), lambda f: _state(f) == lms_variants.CHAT_ABSENT, _load),
    Rule("reload", (), _drifted, _reload),
)
# What the keeper would do once a stand-down clears: the rules from the chat verdict on.
_MODEL_RULES = RULES[[r.name for r in RULES].index("unknown"):]


def _unread(f: KeeperFacts, names: Iterable[str]) -> tuple[str, ...]:
    return tuple(n for n in names if getattr(f, n) is UNREAD)


def missing(f: KeeperFacts) -> tuple[str, ...]:
    """The facts the first undecided rule needs and that are not read yet; () once a rule
    matches (so an early stand-down reads nothing more: NFR-K1, NFR-K3). Pure."""
    for rule in RULES:
        if not rule.guard(f):
            continue
        unread = _unread(f, rule.needs)
        if unread:
            return unread
        if rule.test(f):
            return ()
    return ()


def decide(f: KeeperFacts) -> Decision:
    """The first matching rule's decision (FR-K11). Pure.

    Raises:
        ValueError: a rule reached needs a fact that is still UNREAD (read missing() first).
    """
    for rule in RULES:
        if not rule.guard(f):
            continue
        unread = _unread(f, rule.needs)
        if unread:
            raise ValueError(f"keeper fact(s) not read: {', '.join(unread)}")
        if rule.test(f):
            return rule.make(f)
    return Decision(HEALTHY, "", "none")


def would_text(f: KeeperFacts, skip: tuple[str, ...] = ()) -> str:
    """What the keeper would do were the current stand-down gone (FR-K14), from the rules
    whose facts are read, `skip` (the stand-down being explained, and those before it) left
    out; "" when the chat verdict is unknown or unread."""
    if _state(f) in ("", lms_variants.CHAT_UNKNOWN):
        return ""
    for rule in _MODEL_RULES:
        if rule.name in skip or not rule.guard(f) or _unread(f, rule.needs):
            continue
        if rule.test(f):
            d = rule.make(f)
            return _short(d, f)
    return ""


def _short(d: Decision, f: KeeperFacts) -> str:
    if d.verdict == HEALTHY:
        return "healthy"
    if d.verdict == LOAD:
        return f"load {_ident(f)}"
    if d.verdict == RELOAD:
        return f"reload {_ident(f)} ({d.detail})"
    return f"{d.verdict} ({d.detail})"


def clears_freed(f: KeeperFacts) -> bool:
    """True when the freed marker should go: the chat instance is in VRAM again (ok, or
    loaded at another context: someone needed it, e.g. a JIT load on an own host). Pure."""
    return f.freed and _state(f) in (lms_variants.CHAT_OK, lms_variants.CHAT_DRIFT)


# ---- the chat verdict's rows (FR-K36) ------------------------------------------------------------
READ_REST, READ_PS = "rest", "lms ps"
# the shared role's unknown verdict when its REST read failed: it names what was read (no `lms`)
REST_UNREAD = "LM Studio's model listing (GET /api/v1/models) could not be read"


def chat_reader(role: lmstudio_owner.Role) -> str:
    """Where the keeper reads its chat verdict from (FR-K36, RCA N1): LM Studio's REST listing
    where another system owns LM Studio (lmstudio_owner.foreign_owned), so a tick there runs
    no `lms`; `lms ps` where IgorLM owns it (unchanged). Pure."""
    return READ_REST if lmstudio_owner.foreign_owned(role) else READ_PS


def _rest_instance_row(key: object, kind: object, inst: object) -> dict | None:
    """One loaded instance of a REST model record as an `lms ps` row, or None when it names
    no identifier. REST marks no instance as an LM Link peer's (A.11 Q5), so the row carries
    no deviceIdentifier: only the identifier tells ours apart, and the verdict matches it
    exactly, never by model key."""
    if not isinstance(inst, Mapping) or not isinstance(inst.get("id"), str):
        return None
    config = inst.get("config") if isinstance(inst.get("config"), Mapping) else {}
    row = {"type": kind, "identifier": inst["id"], "modelKey": key, "deviceIdentifier": None,
           "contextLength": config.get("context_length")}
    if "parallel" in config:            # missing (an embedding row): not checked (FR-K9)
        row["parallel"] = config["parallel"]
    return row


def rest_rows(doc: object) -> list[dict] | None:
    """The `lms ps`-shaped rows of a GET /api/v1/models document, for the one
    lms_variants.chat_instance_verdict() (FR-K36): one row per loaded instance, its `id` the
    identifier, `config.context_length` and `config.parallel` (when reported) its pins. None
    when the read failed or the document is not that listing (the verdict is then unknown,
    never absent: EC-K21). Pure."""
    models = doc.get("models") if isinstance(doc, Mapping) else None
    if not isinstance(models, list):
        return None
    rows = []
    for model in models:
        if not isinstance(model, Mapping):
            continue
        instances = model.get("loaded_instances")
        for inst in instances if isinstance(instances, list) else ():
            row = _rest_instance_row(model.get("key"), model.get("type"), inst)
            if row is not None:
                rows.append(row)
    return rows


# ---- other VRAM (Task 3.4) ----------------------------------------------------------------------
def other_vram_mib(used: int | None, apps: bench_probe.ComputeApps | None) -> int | None:
    """MiB in use by what is not LM Studio: nvidia-smi's total `memory.used` minus every LM
    Studio process in compute-apps (its engines, the embed model's included, and its other
    processes). A game's graphics context is not in compute-apps, so it stays in the
    difference. None when either reading is missing or an LM Studio process reports [N/A].
    Pure."""
    if used is None or apps is None:
        return None
    ours = [p.mib for p in apps.processes
            if bench_probe.process_role(p.name) in (bench_probe.ENGINE, bench_probe.LMSTUDIO)]
    if None in ours:
        return None
    return max(0, used - sum(ours))


# ---- the state file (Task 3.3) ------------------------------------------------------------------
def fresh_state() -> dict:
    """The state before any tick. The keeper's own lifecycle rides along
    (bug_keeper_tick_not_recorded): the stand-down's `unit`, the start record (`keeper_pid`,
    `keeper_started`, `keeper_start_ticks` with its `keeper_start_unit`, `first_by`) and the
    last failed check (`error`, `error_at`). They are additive: a file without them reads
    them as these defaults."""
    return {"schema": 1, "verdict": None, "rule": None, "detail": "", "would": "", "until": None,
            "since": 0.0, "tick": 0.0, "failures": 0, "backoff_until": 0.0, "loads": [],
            "streak": 0, "role": "", "owner": "", "load": "", "unit": "", "keeper_pid": 0,
            "keeper_started": 0.0, "keeper_start_ticks": 0, "keeper_start_unit": "",
            "first_by": 0.0, "error": "", "error_at": 0.0, "confirm_skips": 0}


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _seconds(value: object) -> float:
    """A recorded epoch as a float; 0.0 when it is missing or not a number (a hand-edited
    file degrades, as read_state() does for the keys it validates)."""
    return float(value) if _number(value) else 0.0


def _valid(doc: Mapping) -> bool:
    return (_number(doc.get("tick")) and _number(doc.get("backoff_until"))
            and isinstance(doc.get("failures"), int) and isinstance(doc.get("loads"), list)
            and all(_number(t) for t in doc["loads"])
            and isinstance(doc.get("streak", 0), int))


def read_state(path: str) -> dict:
    """The keeper's state at `path`, merged over fresh_state(); a missing, corrupt or odd
    file is a fresh state (the cap then starts empty, never an exception)."""
    try:
        doc = json.loads(hostfiles.read_replaced(path).decode("utf-8"))
    except (OSError, ValueError):
        return fresh_state()
    if not isinstance(doc, dict) or doc.get("schema") != 1 or not _valid(doc):
        return fresh_state()
    return {**fresh_state(), **doc}


def save_state(path: str, state: Mapping) -> None:
    """Write the state atomically (statefile.save_text: no .bak for a once-a-minute file)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    statefile.save_text(path, json.dumps(dict(state), separators=(",", ":")), FILE_MODE)


def backoff_s(failures: int) -> float:
    """FR-K13's wait after `failures` consecutive failed loads (>= 1). Pure."""
    return BACKOFF_S[min(max(failures, 1), len(BACKOFF_S)) - 1]


def confirm_why(skips: int) -> str:
    """The backoff's reason after `skips` confirm Skips in a row (EC-K22)."""
    return (f"lms ps did not confirm the REST listing {skips} time(s) in a row (a REST lag or a "
            "peer's instance)")


def confirm_skipped(state: Mapping, now: float) -> dict:
    """The state after a confirm Skip at `now` (gate L3): one more in a row, and the backoff
    after that many (BACKOFF_S); no attempt stamp, no failure counted. Pure."""
    new = dict(state)
    skips = int(state.get("confirm_skips") or 0) + 1
    new.update(confirm_skips=skips, backoff_until=now + backoff_s(skips))
    return new


def after_attempt(state: Mapping, ok: bool, now: float) -> dict:
    """The state after a load attempt at `now`: the stamp kept (an hour's worth), and the
    backoff reset on success or advanced on failure; the confirm Skips start again. Pure."""
    new = dict(state)
    new["confirm_skips"] = 0
    new["loads"] = [t for t in state.get("loads", ()) if now - t < HOUR_S] + [now]
    failures = 0 if ok else int(state.get("failures", 0)) + 1
    new["failures"] = failures
    new["backoff_until"] = 0.0 if ok else now + backoff_s(failures)
    return new


def journal_text(d: Decision) -> str:
    """FR-K14's greppable journal line for a decision."""
    return (f"igorlm: keeper -> {d.verdict}: {d.detail}"
            + (f"; would: {d.would}" if d.would else ""))


def record(state: Mapping, d: Decision, now: float, role: str, owner: str,
           load: str) -> tuple[dict, str | None]:
    """The state after deciding `d` at `now`, and the journal line, only when the verdict
    changed (verdict, rule or would) or the decision was an action (load / reload). A check
    that recorded clears the last failure (failed()). Pure."""
    new = dict(state)
    changed = (state.get("verdict"), state.get("rule"), state.get("would")) != \
        (d.verdict, d.rule, d.would)
    new.update(verdict=d.verdict, rule=d.rule, detail=d.detail, would=d.would, until=d.until,
               unit=d.unit, tick=now, role=role, owner=owner, load=load, error="", error_at=0.0,
               streak=int(state.get("streak", 0)) + 1 if d.rule in INVOLUNTARY else 0)
    if d.verdict == HEALTHY:            # the chat model is in place: the Skips start again
        new["confirm_skips"] = 0
    if changed:
        new["since"] = now
    action = d.verdict in (LOAD, RELOAD)
    return new, (journal_text(d) if changed or action else None)


def loading(state: Mapping, d: Decision, f: KeeperFacts, now: float) -> dict:
    """The record saved before the load or reload `d` runs (FR-5 of BUG B): verdict LOADING,
    rule load/reload, "loading <id> (context N, parallel P)", started and tick at `now`. The
    attempts, backoff, failures and streak are kept as they are: only the result counts. Pure.
    """
    t = f.target
    word = "reloading" if d.verdict == RELOAD else "loading"
    new = dict(state)
    new.update(verdict=LOADING, rule=d.verdict, detail=f"{word} {t.identifier} (context {t.ctx}, "
                                                       f"parallel {t.par})",
               would="", until=None, started=now, tick=now, since=now, owner=f.owner,
               load=t.load)
    return new


def started(state: Mapping, pid: int, now: float, first_by: float,
            start_ticks: int | None = None) -> dict:
    """The start record a keeper thread saves when it starts (bug_keeper_tick_not_recorded):
    its process `pid`, when it started and when its first check is due, and the process's own
    start as this system counts it (process_start_ticks(); 0 when unknown), which
    keeper_alive() compares exactly, with the name of the unit it is counted in
    (`keeper_start_unit`: this system's, see keeper_alive()). The verdict, tick, attempts and
    backoff stay as they are (they outlive a restart); a failure an earlier keeper recorded
    is cleared. Pure."""
    new = dict(state)
    new.update(keeper_pid=pid, keeper_started=now, keeper_start_ticks=start_ticks or 0,
               keeper_start_unit=hostprocs.STARTED_UNIT, first_by=first_by, error="",
               error_at=0.0)
    return new


def failed(state: Mapping, text: str, now: float) -> dict:
    """The state after a check that raised at `now`: `error` (one line, at most ERROR_MAX
    characters) and `error_at`; the last verdict and tick stay. Pure."""
    new = dict(state)
    new.update(error=" ".join(text.split())[:ERROR_MAX], error_at=now)
    return new


# ---- is the keeper that recorded the start alive? (OD-3 (a)) -----------------------------------
# The process facts come from the host layer (igorlm.hostos.procs: /proc on Linux, the
# process API on Windows), so the rule below is one rule on both systems.
#
# `keeper_start_ticks` is hostprocs.started() of the keeper's process: equal for the same
# process, different for another one that later got the same pid. The two systems count it in
# different units (clock ticks since boot on Linux, 100 ns since 1601 on Windows), and the
# value is written down, so `keeper_start_unit` beside it names the unit (the writer's
# hostprocs.STARTED_UNIT). A record with ticks and no unit was written before the unit was
# recorded, by a build that ran on Linux only: its ticks are Linux's (LEGACY_START_UNIT), so
# such a file keeps working after an update with nothing to migrate. A record in another
# system's unit is not about a process of this machine: its pid says nothing here, and
# keeper_alive() answers None (cannot tell), never a guess.
START_SLACK_S = 1.0           # Linux's boot time (hostprocs.started_at) is whole seconds
LEGACY_START_UNIT = hostprocs.BOOT_TICKS


def _positive_int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def process_start_ticks(pid: int) -> int | None:
    """`pid`'s start as this system counts it (hostprocs.started(): clock ticks since boot on
    Linux, 100 ns since 1601 on Windows), or None when the pid is gone or cannot be read. It
    never changes for a process and does not follow the wall clock, so the start record keeps
    it (gate M1 of bug_keeper_tick_not_recorded)."""
    return hostprocs.started(pid)


def start_unit(state: Mapping) -> str:
    """The unit a state record's `keeper_start_ticks` is counted in: the recorded
    `keeper_start_unit`; LEGACY_START_UNIT for ticks without one; "" for a record that holds
    neither (it carries no system's value: only a pid and a wall-clock start). Pure."""
    unit = state.get("keeper_start_unit")
    if isinstance(unit, str) and unit:
        return unit
    return LEGACY_START_UNIT if _positive_int(state.get("keeper_start_ticks")) else ""


def _started_by_wall_clock(pid: int, since: float) -> bool | None:
    """A record without start ticks (an older build, or a start that could not be read): the
    process's start on the wall clock (hostprocs.started_at) is not after `since`, give or
    take START_SLACK_S. A wall-clock step can fool it on Linux, which is why new records
    carry the ticks. None when the start cannot be read."""
    born = hostprocs.started_at(pid)
    return None if born is None else born <= since + START_SLACK_S


def keeper_alive(state: Mapping) -> bool | None:
    """Whether the keeper the state file's start record names still runs: its `keeper_pid`
    is a process that has not exited (a zombie has), and it is the same process (its start
    equals the recorded `keeper_start_ticks`; a reused pid has another). A record without
    ticks: then the pid must have begun no later than `keeper_started`. False without a start
    record or when the pid is gone; None where it cannot be told: the process may not be
    read, or the record was written on another kind of system (start_unit() is not this
    system's hostprocs.STARTED_UNIT). Reads process facts only (hostprocs): Home's files-only
    rule holds."""
    pid = _positive_int(state.get("keeper_pid"))
    if not pid:
        return False
    unit = start_unit(state)
    if unit and unit != hostprocs.STARTED_UNIT:
        return None
    ticks = hostprocs.running_since(pid)
    if ticks is None:
        gone = not hostprocs.alive(pid) or hostprocs.zombie(pid)
        return False if gone else None
    recorded = _positive_int(state.get("keeper_start_ticks"))
    if recorded:
        return ticks == recorded
    since = _seconds(state.get("keeper_started"))
    return True if not since else _started_by_wall_clock(pid, since)


# ---- the freed marker (FR-K15) ------------------------------------------------------------------
def _freed_path(state_dir: str) -> str:
    return os.path.join(state_dir, FREED_FILE)


def mark_freed(state_dir: str, now: float) -> None:
    """"Free until needed" ran: the keeper stands down until the chat model is needed again."""
    os.makedirs(state_dir, exist_ok=True)
    statefile.save_text(_freed_path(state_dir), json.dumps({"since": now}), FILE_MODE)


def is_freed(state_dir: str) -> bool:
    """True while the "Free until needed" marker is set."""
    return os.path.exists(_freed_path(state_dir))


def clear_freed(state_dir: str) -> None:
    """Remove the marker (the chat model was needed again); no marker is fine."""
    try:
        os.unlink(_freed_path(state_dir))
    except FileNotFoundError:
        pass


# ---- the user hold (FR-K15: the no-sudo replacement for a watchdog's hold file) ----------------
Reply = tuple[int, dict]


def _hold_problem(seconds: object, reason: object) -> str:
    if not _number(seconds) or not 0 < seconds <= USER_HOLD_MAX_S:
        return f"seconds must be a number above 0 and at most {USER_HOLD_MAX_S}"
    if not isinstance(reason, str) or len(reason) > REASON_MAX or not reason.isprintable():
        return f"reason must be one printable line of at most {REASON_MAX} characters"
    return ""


def user_hold(state_dir: str, now: float, seconds: object, reason: object = "") -> Reply:
    """Write (or renew) the user's hold for `seconds`: 200 {"text", "until"}; 400 for a bad
    duration or reason. It is a file of its own (lmstudio_jobs.USER_HOLD_FILE): a management
    job's or a bench session's hold neither replaces it nor is replaced by it."""
    reason = "" if reason is None else reason
    problem = _hold_problem(seconds, reason)
    if problem:
        return 400, {"error": problem}
    until = now + float(seconds)
    lmstudio_jobs.write_user_hold(state_dir, reason or "no reason given", until)
    doc = lmstudio_jobs.active_user_hold(state_dir, now) or {}
    return 200, {"text": f"{lmstudio_jobs.hold_text(doc)}: {lmstudio_jobs.USER_HOLD_EFFECT}",
                 "until": until}


def user_release(state_dir: str) -> Reply:
    """Remove the user's hold (only that one; a job's hold stays): 200 {"text"}."""
    if not lmstudio_jobs.release_user_hold(state_dir):
        return 200, {"text": "no user hold to release"}
    return 200, {"text": "user hold released: the keeper and the healer may load again"}


WINDOW_EFFECT = ("a protected model may be unloaded by a bench session, Free until needed or a "
                 "management job you start; the keeper still never unloads one")


def window_open(state_dir: str, now: float, body: Mapping, log: Callable[[str], None]) -> Reply:
    """POST {"action": "window", "seconds", "reason", "at"}: open, schedule (a start after
    now) or replace the maintenance window (FR-K31): 200 {"text", "window"} and one journal
    line ("opened" or "scheduled"); two when it replaces a window that is open or still to
    come, whose "replaced" line comes first and which the reply's last line names
    (bug_keeper_lease_laptop_lows L-K8c). 400 for a length over 12 h, a start over 24 h ahead
    or in the past, or no reason: nothing is journaled or replaced. It starts and stops
    nothing."""
    prior = lmstudio_jobs.standing_window(state_dir, now)       # read before the write
    try:
        w = lmstudio_jobs.open_window(state_dir, now, body.get("seconds"), body.get("reason"),
                                      body.get("at"))
    except ValueError as e:
        return 400, {"error": str(e)}
    if prior is not None:
        log(lmstudio_jobs.window_journal("replaced", prior, now))
    later = w.start > now
    log(lmstudio_jobs.window_journal("scheduled" if later else "opened", w, now))
    text = lmstudio_jobs.window_text(w, now)
    reply = f"{text}: {'scheduled; once it opens, ' if later else ''}{WINDOW_EFFECT}"
    if prior is not None:
        reply += f"\nreplaced: {lmstudio_jobs.window_text(prior, now)}"
    return 200, {"text": reply, "window": text}


def window_close(state_dir: str, now: float, log: Callable[[str], None]) -> Reply:
    """POST {"action": "window-close"}: close the window: 200 {"text"}, journaled when one was
    open or coming."""
    w = lmstudio_jobs.close_window(state_dir, now)
    if w is None:
        return 200, {"text": "no maintenance window to close"}
    log(lmstudio_jobs.window_journal("closed", w, now))
    return 200, {"text": "maintenance window closed: protected models are kept loaded again"}


def window_status(state_dir: str, now: float) -> str | None:
    """The window's status line for the keeper route's GET, or None when there is none."""
    w = lmstudio_jobs.standing_window(state_dir, now)
    return lmstudio_jobs.window_text(w, now) if w is not None else None


class Routes(NamedTuple):
    """The daemon's keeper surfaces for Settings and Home (server.py wires them): `home` () ->
    Home's {"lines"} or None, `status` () -> GET's payload, `act` (body) -> (status, payload)."""
    home: Callable[[], dict | None]
    status: Callable[[], dict]
    act: Callable[[dict], Reply]


# ---- doctor and Home (FR-K16) -------------------------------------------------------------------
LABEL, LOAD_LABEL = "keeper     :", "keeper load:"
WINDOW_LABEL = "window     :"             # the maintenance window's line (lmstudio_cli's too)


def _span(seconds: float) -> str:
    """A duration in words: "6 s", "3 min", "2 h"."""
    s = max(0, int(seconds))
    if s < 120:
        return f"{s} s"
    return f"{s // 60} min" if s < 7200 else f"{s // 3600} h"


def ago(seconds: float) -> str:
    """How long ago, in words: "40 s ago", "3 min ago" (the status lines and the lease line)."""
    return _span(seconds) + " ago"


def hhmmss(epoch: float) -> str:
    """`epoch` as local HH:MM:SS (when a keeper load started)."""
    return time.strftime("%H:%M:%S", time.localtime(epoch))


def _stale(age: float) -> bool:
    """True when a record `age` seconds old is older than STALE_TICKS ticks."""
    return age > STALE_TICKS * KEEP_TICK_S


def _when(age: float, gone: int = 0) -> str:
    """How long ago the last tick was, and "stale" when the keeper should have ticked since:
    naming the keeper's pid when it is known to be `gone`."""
    if not _stale(age):
        return ago(age)
    if gone:
        return ago(age) + f", stale: the daemon's keeper is not running (pid {gone} gone)"
    return ago(age) + ", stale: the daemon's keeper has not checked since"


# The keeper's thread state while none of its checks is recorded (bug_keeper_tick_not_recorded):
# one wording for doctor, Home, the CLI and setup's S18, from the start record, never inferred.
NO_KEEPER = ("no keeper runs in the daemon: it starts with the daemon only where the role "
             "allows; restart IgorLM (igorlmctl restart)")


def _checked(state: Mapping) -> bool:
    """True when the state holds a check by the keeper that last started: a verdict whose tick
    is not older than the start record (an older one is a previous daemon's)."""
    tick = _seconds(state.get("tick"))
    return bool(state.get("verdict")) and tick > 0 and tick >= _seconds(
        state.get("keeper_started"))


def pending(state: Mapping, alive: bool | None) -> str:
    """What is verified about the keeper while none of its checks is recorded, or "" once one
    is: NO_KEEPER without a start record or with its keeper gone (`alive` False), else when it
    started and when its first check is due. `alive` None (cannot tell) trusts a start
    record. Pure."""
    if _checked(state):
        return ""
    since = _seconds(state.get("keeper_started"))
    if alive is False or (not since and alive is None):
        return NO_KEEPER
    if not since:
        return "the keeper runs; its start was not recorded and no check is recorded yet"
    return f"started {hhmmss(since)}, first check by {hhmmss(_seconds(state.get('first_by')))}"


def _error_lines(state: Mapping) -> list[str]:
    """The WARN for a check that raised since the last recorded one (failed())."""
    error = state.get("error")
    if not error or not isinstance(error, str):
        return []
    return [f"  WARN: the last check failed at {hhmmss(_seconds(state.get('error_at')))}: "
            f"{error}"]


def _loading_line(state: Mapping, now: float, where: str) -> str:
    """The keeper line while a load runs: what, since when, how long, and stale when the
    keeper has not checked since (the daemon died during the load: EC-7k)."""
    started = _seconds(state.get("started")) or float(state["tick"])
    age = now - started
    stale = ", stale: the load has not finished and the keeper has not checked since" \
        if _stale(age) else ""
    return (f"{LABEL} {state.get('detail') or ''} since {hhmmss(started)} "
            f"({_span(age)}{stale}; {where})")


def _head(state: Mapping) -> str:
    """The verdict, its detail (not for healthy) and "would:"."""
    verdict, detail, would = state["verdict"], state.get("detail") or "", state.get("would")
    head = verdict + (f": {detail}" if detail and verdict != HEALTHY else "")
    return head + (f"; would: {would}" if would else "")


def where_text(role: str, owner: str) -> str:
    """The (role, owner) label of keeper status and the journal's start line: the configured
    owner ref verbatim ("igorlm", "system:lmstudio.service", "user:<unit>", "external"), as
    doctor's role line prints it (L-K8d, OD-4). Sentences use lmstudio_owner.owner_text. Pure."""
    return f"{role}, owner {owner}"


def status_lines(state: Mapping, *, role: str, owner: str, eligible: bool, why: str,
                 now: float, load: str, alive: bool | None = None,
                 lease: str = "") -> list[str]:
    """doctor's and Home's keeper lines: the verdict, its detail and "would:", how long ago
    the keeper last ticked, the role and owner, then the exact load it would run and a WARN
    after STREAK_WARN involuntary stand-downs in a row or after a failed check. A running
    load reads "loading <id> ... since HH:MM:SS (<age>; ...)" instead. Before the keeper's
    first check the line says what is verified (pending(): no keeper runs, or when it started
    and its first check is due). `alive` is the start record's keeper liveness (keeper_alive(),
    or the daemon's own thread); None: cannot tell. `lease` is the keeper lease's line
    (keeper_lease.lease_line, FR-K33; "" without [lmstudio.lease]), after the load line.
    Pure."""
    leased = [lease] if lease else []
    if not eligible:
        return [f"{LABEL} off — {why}"] + leased
    where = where_text(role, owner)
    tail = ([f"{LOAD_LABEL} {load}"] if load else []) + leased
    words = pending(state, alive)
    if words:
        lead = "on, but" if words == NO_KEEPER else "on —"
        return [f"{LABEL} {lead} {words} ({where})"] + tail + _error_lines(state)
    if state["verdict"] == LOADING:
        return [_loading_line(state, now, where)] + tail
    gone = _positive_int(state.get("keeper_pid")) if alive is False else 0
    lines = [f"{LABEL} {_head(state)} ({_when(now - float(state['tick']), gone)}; {where})"]
    lines += tail
    if state.get("rule") == "protected-drift":
        lines.append("  WARN: the chat model is loaded at another context or parallel and it is "
                     "protected, so the keeper leaves it until it is repaired in a maintenance "
                     f"window (`{lmstudio_owner.WINDOW_COMMAND}`)")
    streak = int(state.get("streak") or 0)
    if streak >= STREAK_WARN:
        lines.append(f"  WARN: the keeper has stood down {streak} ticks in a row "
                     f"({state.get('detail') or ''}); it loads nothing until that clears")
    return lines + _error_lines(state)


def merge_state(memory: Mapping | None, disk: Mapping) -> dict:
    """The state to tick from: the file's, with what this process last recorded folded in
    (M2 of the Phase 3 gate: when the state file cannot be written, the attempts, backoff and
    failures this process counted still hold). Pure."""
    if not memory:
        return dict(disk)
    merged = {**disk}
    merged["loads"] = sorted(set(disk.get("loads", ())) | set(memory.get("loads", ())))
    if (memory.get("tick") or 0) >= (disk.get("tick") or 0):   # this process recorded last
        merged["backoff_until"] = memory.get("backoff_until") or 0.0
        merged["failures"] = memory.get("failures") or 0
    return merged


# ---- setup's S17 and S18 (FR-K16, Phase 5) ------------------------------------------------------
def _setup_detail(state: Mapping) -> str:
    """The detail S18 shows: the recorded one, except a gpu-busy stand-down's fixed text
    (keyed on the rule code, never on the display text)."""
    if state.get("rule") == "gpu-busy":
        return GPU_BUSY_SETUP
    return state.get("detail") or ""


def setup_fact(role: lmstudio_owner.Role, cfg: lmstudio_owner.Config, *, owner_state: str | None,
               eligible: bool, why: str, state: Mapping, conflicting: str | None,
               now: float, alive: bool | None = None, lease: Mapping | None = None) -> dict:
    """The setup checklist's "owner" fact (setup_facts.extra), which S17 "LM Studio's owner"
    and S18 "Model keeper" judge, as plain JSON data. Pure.

    Args:
        role: the host's role, with the cgroup read even beside a configured owner.
        cfg: the [lmstudio] table.
        owner_state: the owner unit's ActiveState (read only), or None: not a unit, not asked
            (IgorLM owns LM Studio) or systemctl did not answer.
        eligible: keeper.eligible()'s answer; why: its reason.
        state: the keeper's state file (read_state()): its last recorded tick (a running
            load's "started" and a failed attempt's "until" ride along for S18).
        conflicting: the first active conflicting_units unit, or None.
        now: the wall clock the tick's age is judged against.
        alive: keeper_alive() over `state` (None: cannot tell). With the start record, the
            stand-down's unit and the last failed check, S18 says what was verified
            (bug_keeper_tick_not_recorded).
        lease: the keeper lease's view (keeper_lease.view_fact, FR-K33), None without
            [lmstudio.lease]: then the fact has no "lease" key (NFR-K9).
    """
    fact = {"role": role.name, "owner": role.owner, "configured_owner": cfg.owner,
            "why": role.why, "detected": role.detected, "configured": cfg.present,
            "problems": list(cfg.problems), "owner_state": owner_state,
            "conflicting_units": list(cfg.conflicting_units), "conflicting_active": conflicting,
            "keeper": {"eligible": eligible, "why": why, "verdict": state.get("verdict"),
                       "rule": state.get("rule"), "detail": _setup_detail(state),
                       "would": state.get("would") or "",
                       "tick": float(state.get("tick") or 0.0),
                       "streak": int(state.get("streak") or 0),
                       "until": state.get("until") if _number(state.get("until")) else None,
                       "started": _seconds(state.get("started")),
                       "unit": state.get("unit") or "", "since": _seconds(state.get("since")),
                       "keeper_pid": _positive_int(state.get("keeper_pid")),
                       "keeper_started": _seconds(state.get("keeper_started")),
                       "first_by": _seconds(state.get("first_by")), "alive": alive,
                       "error": state.get("error") or ""},
            "now": now}
    if lease is not None:
        fact["lease"] = dict(lease)
    return fact


# ---- the driver (Task 3.2) ----------------------------------------------------------------------
def _backoff_why(state: Mapping) -> str:
    """The backoff's reason from the state: confirm Skips (no failed load), else ""."""
    skips = int(state.get("confirm_skips") or 0)
    return confirm_why(skips) if skips and not state.get("failures") else ""


def _tick_wait() -> float:
    """The wait before the next check: KEEP_TICK_S +- JITTER."""
    return KEEP_TICK_S * random.uniform(1 - JITTER, 1 + JITTER)


class Ports(NamedTuple):
    """The daemon's side (server._keeper_ports(), the one wiring site).

    Attributes:
        eligibility: () -> (eligible, why, role name, owner).
        target: () -> the Target to keep, or None.
        api_up: () -> LM Studio's API answers (an HTTP GET, bounded).
        owner_state: (owner) -> the owner unit's ActiveState (read only), or None.
        hold: () -> the live hold (IgorLM's, a management job, an external hold file): its
            text, or (text, its end or None), or None.
        resolving: () -> a call-driven stack resolution runs now.
        conflicting: (now: the check's clock) -> the first active conflicting unit that does
            not defer, as a ref or (ref, why: server._conflicting_now, FR-K26), or None. The
            lease handshake's reason describes the lease this check publishes at `now`.
        ps_rows: () -> raw `lms ps --json` rows, None when the read failed (gated, strict).
            The own role's verdict, and the shared role's confirm before a load (FR-K36).
        other_vram: () -> other_vram_mib() now, or None.
        freed / clear_freed: the "Free until needed" marker.
        load: (reload, recheck[, before_retry]) -> (ok, detail): the healer's ONE load path
            under the GPU placement lock; `recheck()` runs inside the lock before `lms` and
            raises Skip. `before_retry()` (given only with a keeper lease) runs on this thread
            right before the load path's one retried load: it publishes `loading` again.
        state_path: () -> the state file's path.
        log: (line) -> None: the journal.
        clock: () -> epoch seconds.
        lease: (point, record, target, now) -> written: the keeper lease's publish port
            (keeper_lease.Writer.at), None without [lmstudio.lease] (then nothing is
            published: NFR-K9).
        rest_doc: () -> LM Studio's GET /api/v1/models document (one bounded HTTP GET), None
            when it failed: the shared role's chat verdict (rest_rows, FR-K36). None: the
            role reads ps_rows.
    """
    eligibility: Callable[[], tuple[bool, str, str, str]]
    target: Callable[[], Target | None]
    api_up: Callable[[], bool]
    owner_state: Callable[[str], str | None]
    hold: Callable[[], str | None]
    resolving: Callable[[], bool]
    conflicting: Callable[[float], str | tuple[str, str] | None]
    ps_rows: Callable[[], list | None]
    other_vram: Callable[[], int | None]
    freed: Callable[[], bool]
    clear_freed: Callable[[], None]
    load: Callable[..., tuple[bool, str]]
    state_path: Callable[[], str]
    log: Callable[[str], None]
    clock: Callable[[], float] = time.time
    lease: Callable[[str, Mapping, Target | None, float], bool] | None = None
    rest_doc: Callable[[], Any] | None = None


_CONFIRMS = {LOAD: lms_variants.CHAT_ABSENT, RELOAD: lms_variants.CHAT_DRIFT}


def confirm_refusal(verdict: lms_variants.ChatVerdict, action: str) -> str | None:
    """FR-K36's action-time check, where the tick's verdict came from REST: None when `lms
    ps` (LM Studio's local rows) agrees with what the action needs (absent for a load, drift
    for a reload), else why the keeper skips it (EC-K22: a REST lag, or a peer's row). Pure."""
    want = _CONFIRMS[action]
    if verdict.state == want:
        return None
    seen = verdict.state + (f" ({verdict.detail})" if verdict.detail else "")
    return (f"the check under the GPU lock (lms ps on this machine) says {seen}, not {want} as "
            f"the REST listing did; the keeper does not {action} now")


class Driver:
    """The keeper's thread: one tick() every KEEP_TICK_S (+- JITTER), acting on decide().

    One tick runs at a time (the tick lock); `run_now()` (the --now verb) sets a force for the
    next tick only and wakes the thread. stop() returns at once: the thread is a daemon thread and
    exits at its next wake (bug_daemon_slow_stop: no unbounded waits on shutdown)."""

    def __init__(self, ports: Ports) -> None:
        self.ports = ports
        self._tick_lock = threading.Lock()
        self._flag_lock = threading.Lock()
        self._force = False
        self._wake = threading.Event()
        self._stopping = False
        self._thread: threading.Thread | None = None
        self._state: dict | None = None          # what this process last recorded (M2)
        self._last_error = ""                    # a failing tick or save, journaled once
        self._record_error = ""                  # a failure that could not be recorded, once
        self._target: Target | None = None       # the kept target, for the keeper lease

    # -- the thread --
    def start(self) -> bool:
        """Start the thread once; False when it already runs. Before the thread starts, the
        state file gets its start record (started(): this pid, now, the first check's due
        time) and the journal says so, so every surface can verify that a keeper runs
        (bug_keeper_tick_not_recorded)."""
        with self._flag_lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stopping = False
            wait = _tick_wait()
            self._record_start(wait)
            self._publish_start()
            self._thread = threading.Thread(target=self._loop, args=(wait,), name=THREAD_NAME,
                                            daemon=True)
            self._thread.start()
            return True

    def _record_start(self, wait: float) -> None:
        """Save the start record, then journal it; best effort: a keeper whose start could not
        be recorded still runs (its checks record), and the reason is journaled once. The
        record is saved before the role is read, so a role read that fails costs only the
        journal line's role."""
        p = self.ports
        try:
            now = p.clock()
            path = p.state_path()
            pid = os.getpid()
            self._save(path, started(merge_state(self._state, read_state(path)), pid, now,
                                     now + wait, start_ticks=process_start_ticks(pid)))
        except Exception as e:          # never keep the keeper from starting
            self._log_error(f"igorlm: keeper start not recorded: {type(e).__name__}: {e}")
            return
        try:
            _ok, _why, role, owner = p.eligibility()
            where = where_text(role, owner)
        except Exception as e:          # the journal line only; its first tick says why
            where = f"role not read: {type(e).__name__}"
        try:
            p.log(f"igorlm: keeper started ({where}); first check by {hhmmss(now + wait)}")
        except Exception:               # a journal that cannot be written never stops the start
            pass

    def stop(self) -> None:
        """Ask the thread to exit at once (it is a daemon thread; nothing waits for it), then
        publish the `stopping` keeper lease: one bounded local write that takes no tick lock,
        so a load in flight never delays it (bug_daemon_slow_stop). After a released lease the
        writer writes nothing at stop: the release stands (keeper_lease.Writer.at)."""
        self._stopping = True
        self._wake.set()
        self._publish(LEASE_STOP)

    # -- the keeper lease (feature_shared_lmstudio_keeper Phase 7) --
    def _recorded(self) -> dict:
        """The state record as this process last saved it (the file, merged)."""
        return merge_state(self._state, read_state(self.ports.state_path()))

    def _publish_start(self) -> None:
        """Publish the `starting` lease over the start record, naming the target to keep: the
        watchdog defers it from the first second (a restart is never a gap)."""
        p = self.ports
        if p.lease is None:
            return
        try:
            self._target = p.target() if p.eligibility()[0] else None
        except Exception:               # the lease then names no model; its first tick does
            self._target = None
        self._publish(LEASE_START)

    def retry_publisher(self, record: Mapping) -> Callable[[], None]:
        """The load path's `before_retry` port: publish the `loading` lease over `record`
        again, its expiry counted from now, so a load that is retried never outlives its
        lease (keeper_lease.LOAD_ATTEMPT_BOUND_S). It runs on the keeper's thread, inside its
        load, through the one Writer; never a heartbeat."""
        return functools.partial(self._publish, LEASE_LOADING, record)

    def _retry_kwargs(self, record: Mapping) -> dict[str, Callable[[], None]]:
        """The load port's extra keyword: the retry publisher where a keeper lease is
        published, nothing otherwise (NFR-K9: the load call is as before)."""
        if self.ports.lease is None:
            return {}
        return {"before_retry": self.retry_publisher(record)}

    def _publish(self, point: str, state: Mapping | None = None) -> None:
        """Hand the lease port the record just saved at `point` (None: the record as saved,
        read here); best effort: the writer journals its own write errors, and anything else
        is journaled here once. Nothing here may end a start, a tick or a stop."""
        port = self.ports.lease
        if port is None:
            return
        try:
            port(point, self._recorded() if state is None else state, self._target,
                 self.ports.clock())
        except Exception as e:          # the lease never ends a start, a tick or a stop
            self._log_error(f"igorlm: keeper lease not published: {type(e).__name__}: {e}")

    def running(self) -> bool:
        """True while the thread runs and has not been asked to stop."""
        with self._flag_lock:
            return self._thread is not None and self._thread.is_alive() and not self._stopping

    def _loop(self, wait: float) -> None:
        """Wait `wait` (the first check's, drawn at start), tick, then KEEP_TICK_S +- JITTER."""
        while not self._stopping:
            self._wake.wait(wait)
            self._wake.clear()
            if self._stopping:
                return
            try:
                self.tick()
            # A tick that raises records failed() but publishes no keeper lease: the lease
            # then ages out, so the watchdog never defers to a keeper whose checks fail.
            except Exception as e:          # a worker thread: say why, never die silently
                text = f"{type(e).__name__}: {e}"
                self._log_error(f"igorlm: keeper tick failed: {text}")
                self._record_failure(text)
            wait = _tick_wait()

    def _record_failure(self, text: str) -> None:
        """Save a failed check into the state file (failed()), best effort: nothing here may
        end the thread. A record that cannot be saved is journaled once per distinct reason,
        apart from the tick's own error (so the two never alternate into one line a minute)."""
        p = self.ports
        try:
            path = p.state_path()
            save_state(path, failed(merge_state(self._state, read_state(path)), text, p.clock()))
        except Exception as e:          # the thread outlives an unwritable record
            line = f"igorlm: keeper failure not recorded: {type(e).__name__}: {e}"
            if line != self._record_error:
                self._record_error = line
                p.log(line)

    def _log_error(self, line: str) -> None:
        """Journal an error once, not once a minute while it lasts (L7 of the Phase 3 gate)."""
        if line != self._last_error:
            self._last_error = line
            self.ports.log(line)

    def run_now(self) -> None:
        """Let the next attempt through the backoff and the hourly cap, and tick now."""
        with self._flag_lock:
            self._force = True
        self._wake.set()

    def _take_force(self) -> bool:
        with self._flag_lock:
            force, self._force = self._force, False
            return force

    # -- one tick --
    def tick(self) -> Decision:
        """Gather the facts a decision needs, decide, act, record. Returns the decision."""
        with self._tick_lock:
            p = self.ports
            now = p.clock()
            ok, why, role, owner = p.eligibility()
            target = p.target() if ok else None
            self._target = target
            path = p.state_path()
            state = merge_state(self._state, read_state(path))
            # --now lasts one tick (M1 of the Phase 3 gate): a force that met a healthy tick
            # never lets a load through the cap hours later.
            rest = (chat_reader(lmstudio_owner.Role(role, owner, "")) == READ_REST
                    and p.rest_doc is not None)
            f = self._gather(KeeperFacts(
                now=now, eligible=ok, why_off=why, owner=owner, target=target,
                freed=p.freed() if ok else False, backoff_until=float(state["backoff_until"]),
                backoff_why=_backoff_why(state), loads=tuple(state["loads"]),
                force=self._take_force()), rest)
            d = decide(f)
            if clears_freed(f):
                p.clear_freed()
            if d.verdict in (LOAD, RELOAD):
                # BUG B: the file says LOADING while `lms load` blocks; the result replaces it
                in_progress = loading(state, d, f, now)
                self._save(path, in_progress)
                self._publish(LEASE_LOADING, in_progress)
                d, state = self._act(d, f, state, confirm=rest,
                                     extra=self._retry_kwargs(in_progress))
            state, line = record(state, d, now, role, owner, target.load if target else "")
            self._state = state
            self._save(path, state)
            self._publish(LEASE_TICK, state)
            if line:
                p.log(line)
            return d

    def _saved(self) -> None:
        """A tick that saved: an error seen before is journaled again if it comes back."""
        self._last_error = ""

    def _save(self, path: str, state: Mapping) -> None:
        """Persist the state; a failed write is journaled once (the memory copy still holds)."""
        try:
            save_state(path, state)
            self._saved()
        except OSError as e:
            self._log_error(f"igorlm: keeper state not saved ({path}): {e}; the backoff and "
                            "the hourly cap hold in memory until the daemon restarts")

    def _verdict(self, t: Target, rest: bool) -> lms_variants.ChatVerdict:
        """The chat verdict: over the REST listing's rows (rest_rows over the rest_doc port)
        where another system owns LM Studio, so a tick there runs no `lms` (FR-K36), and
        unknown naming that listing when it could not be read (EC-K21); over `lms ps`
        otherwise."""
        p = self.ports
        if not rest:
            return lms_variants.chat_instance_verdict(p.ps_rows(), t.identifier, t.ctx, t.par)
        rows = rest_rows(p.rest_doc())
        if rows is None:
            return lms_variants.ChatVerdict(lms_variants.CHAT_UNKNOWN, REST_UNREAD, None)
        return lms_variants.chat_instance_verdict(rows, t.identifier, t.ctx, t.par)

    def _readers(self, f: KeeperFacts, rest: bool) -> Mapping[str, Callable[[], Any]]:
        p, t = self.ports, f.target
        return {"api_up": p.api_up, "owner_state": lambda: p.owner_state(f.owner),
                "hold": p.hold, "resolving": p.resolving,
                "conflicting": lambda: p.conflicting(f.now),
                "verdict": lambda: self._verdict(t, rest),
                "other_vram": p.other_vram}

    def _gather(self, f: KeeperFacts, rest: bool = False) -> KeeperFacts:
        readers = self._readers(f, rest)
        need = missing(f)
        while need:
            f = f._replace(**{name: readers[name]() for name in need})
            need = missing(f)
        return f

    def recheck(self, confirm: tuple[str, Target] | None = None) -> None:
        """Run under the GPU placement lock right before `lms load`: a hold, a resolution or
        the freed marker that appeared while the keeper waited skips the load. `confirm`
        (action, target), where the tick's verdict came from REST: one gated `lms ps`
        (ps_rows, LM Studio's local rows) must agree (confirm_refusal, FR-K36), else skip.

        Raises:
            Skip: with the reason.
        """
        p = self.ports
        held = p.hold()
        why = said(held)[0] if held else None
        why = why or ("the healer is resolving the chat stack" if p.resolving() else None)
        why = why or (FREED_TEXT if p.freed() else None)
        if why:
            raise Skip(why)
        if confirm is not None:
            action, t = confirm
            verdict = lms_variants.chat_instance_verdict(p.ps_rows(), t.identifier, t.ctx, t.par)
            why = confirm_refusal(verdict, action)
            if why:
                raise ConfirmSkip(why)

    def _act(self, d: Decision, f: KeeperFacts, state: dict, confirm: bool = False,
             extra: Mapping[str, Any] | None = None) -> tuple[Decision, dict]:
        """Load (or reload) through the healer's path; a Skip is a stand-down that costs no
        attempt, anything else is an attempt that counts toward the cap. `confirm`: the
        verdict came from REST, so the recheck confirms it with `lms ps` first (FR-K36).
        `extra`: the load port's keyword arguments (_retry_kwargs)."""
        t = f.target
        check = self.recheck
        if confirm:
            check = functools.partial(self.recheck, (d.verdict, t))
        try:
            ok, detail = self.ports.load(d.verdict == RELOAD, check, **(extra or {}))
        except ConfirmSkip as e:
            state = confirm_skipped(state, f.now)
            return Decision(STAND_DOWN, str(e), "recheck", would=_short(d, f),
                            until=state["backoff_until"]), state
        except Skip as e:
            return Decision(STAND_DOWN, str(e), "recheck", would=_short(d, f)), state
        except Exception as e:          # M3: an attempt that raised still counts and backs off
            ok, detail = False, f"{type(e).__name__}: {e}"
        state = after_attempt(state, ok, f.now)
        verb = "reloaded" if d.verdict == RELOAD else "loaded"
        if ok:
            return d._replace(detail=f"{verb} {t.identifier} (context {t.ctx}, parallel "
                                     f"{t.par})"), state
        until = state["backoff_until"]
        return d._replace(detail=f"{d.verdict} of {t.identifier} failed: {detail[-300:]}; next "
                                 f"try after {_hhmm(until)}", until=until), state
