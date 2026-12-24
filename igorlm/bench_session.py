"""The daemon bench session's pure half, its one gate predicate and its route service
(feature_igorlm_bench, Model comparison track, Phase C2: FR-C10..FR-C16, NFR-C3).

  snapshot() / diff_live()   FR-C13: the live state a session must give back (file hashes,
                             this machine's `lms ps` instances reduced to identifier, model and
                             load fields, the vision placement word) and the named differences
                             between two snapshots. LM Studio's own bookkeeping (recent models,
                             logs) is out of scope, as the plan says
  to_unload()                FR-C12 step 1: the local instances that are new or changed
  refusal()                  FR-C14 over plain facts: one named reason, or "no swap" when X is
                             already loaded at its pins (EC-C7), or "swap"
  save_files() / put_back()  FR-C12 step 2: copies of the files the swap may write, and their
                             bytes (or their absence) put back
  active() / gate_text()     FR-C15: the ONE predicate both callers ask (server._tracked's tool
                             gate and the healer's _heal_plan): a live hold of kind "bench"
  session_spec()             the bench job's Spec; lmstudio_jobs.Runner runs it (Task C2.3)
  Service                    POST/GET /settings/api/bench/session (begin | renew | end; status)

On a SHARED LM Studio (feature_shared_lmstudio_keeper Phase 4, FR-K17..FR-K20), where another
system owns the process and loads instances of its own: the snapshot marks the instances that
are not IgorLM's (`owned`), diff_live() leaves them out and contention() names a change to
them, to_unload() never names them, EC-C16 applies to the own role only, vram_room() is the room
X has beside what stays loaded (X sized by measured_need(): its measured footprint in this
host's newest bench run of it, else its declared minimum; the refusal and begin's notice say
which), and an active conflicting keeper unit refuses begin. Without
those facts (an own host, no [lmstudio] table) every function decides as before.

In both roles begin also checks host memory (bug_bench_host_ram_and_dead_session FR-8): the
run's host need (host_need(): measured in a valid run, else bench_host's estimate) must fit
beside what stays, after the chat engine's RSS is freed, keeping OD-2's reserve; the rules
live in bench_host and the facts carry /proc texts only. An entry already loaded is checked
with its own engine's resident memory credited (EC-8, the user's M1 decision); begin's
"host_check": false (OD-6) skips the row and says so.

server.py wires the ports (the snapshot's files, `lms`, the catalog). Stdlib only.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple

from igorlm import bench_host
from igorlm import bench_probe
from igorlm import bench_validity
from igorlm import catalog
from igorlm import lms_variants
from igorlm import lmstudio_jobs as lj
from igorlm import lmstudio_owner
from igorlm import model_profiles
from igorlm.hostos import files as hostfiles

HOLD_KIND = lj.BENCH_HOLD
ACTION = "bench"
ROUTE = "/settings/api/bench/session"
LEASE_S = 600.0                                  # FR-C11: the hold's lease from the last renew
RENEW_S = 120.0                                  # FR-C11: how often the CLI renews
# FR-K32 (gate M1): a protected X is unloaded by the restore, which runs after ends_by, so the
# window must outlast the session by this much (ends_by is set after prepare; the restore's
# unload and file put-back follow it).
RESTORE_MARGIN_S = 15 * 60.0
MAX_S = {"quick": 3600.0, "full": 5 * 3600.0}    # OD-C9 (NFR-C3): then the daemon restores
IDLE_WAIT_S = lj.IDLE_WAIT_S                     # NFR-C3: the idle wait's bound
SESSION_DIR = "bench-session"                    # <state>/bench-session/<job id>/: saved files
PUT_BACK_MARK = "put-back"                       # in that folder once its files are back
ROW_FIELDS = ("identifier", "modelKey", "path", "contextLength", "parallel")
SWAP, NO_SWAP, REFUSE = "swap", "no-swap", "refuse"
VERIFY_HINT = "use Verify now in the Model catalog tab first"
PS_UNKNOWN = "lms ps could not be read, so the state to restore is not known"
ALLOWANCE_MIB = 1024                             # feature_vram_tiers OD-3: the desktop's room
CONTENDED = "contended"                          # FR-K17: a note on a changed foreign set


# ---- the snapshot (FR-C13) ----------------------------------------------------------------------
def _sha256(path: str) -> str | None:
    """The file's sha256, None when it is absent; an unreadable file is named as such (so it
    still compares equal only to itself)."""
    try:
        with open(path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except FileNotFoundError:
        return None
    except OSError as e:
        return f"unreadable ({e.strerror or e})"


def instances(ps_rows: Iterable | None) -> list[dict] | None:
    """This machine's loaded instances from RAW `lms ps --json` rows, each reduced to
    ROW_FIELDS (status, last use and queue are left out: they change on their own), sorted by
    identifier. None when the read failed (unknown, never "nothing loaded")."""
    if ps_rows is None:
        return None
    rows = [{k: r.get(k) for k in ROW_FIELDS} for r in ps_rows
            if lms_variants.is_local(r) and isinstance(r.get("identifier"), str)]
    return sorted(rows, key=lambda r: r["identifier"])


def snapshot(files: Mapping[str, str], ps_rows: Iterable | None, vision: str | None,
             owned: Iterable[str] | None = None) -> dict:
    """FR-C13's snapshot: {"files": {label: sha256 or None}, "instances": instances(ps_rows),
    "vision": the placement word}. `files` maps a label to a path (server._bench_files).

    `owned` (the shared role only, FR-K17): IgorLM's identifiers (lmstudio_owner.
    owned_identifiers); the snapshot then also carries "foreign", the sorted identifiers of
    the other local instances (None when `lms ps` was not read). Without it there is no
    "foreign" key and the snapshot is FR-C13's."""
    doc = {"files": {label: _sha256(path) for label, path in files.items()},
           "instances": instances(ps_rows), "vision": vision}
    if owned is not None:
        mine = set(owned)
        rows = doc["instances"]
        doc["foreign"] = (None if rows is None else
                          [r["identifier"] for r in rows if r["identifier"] not in mine])
    return doc


def _file_diffs(before: Mapping, after: Mapping) -> list[str]:
    out = []
    for label in sorted(set(before) | set(after)):
        was, now = before.get(label), after.get(label)
        if was == now:
            continue
        out.append(f"{label} appeared" if was is None else
                   f"{label} disappeared" if now is None else f"{label} changed")
    return out


def _instance_diffs(before: list | None, after: list | None) -> list[str]:
    if before is None or after is None:
        return [] if before == after else [f"the loaded instances are not known ({PS_UNKNOWN})"]
    was = {r["identifier"]: r for r in before}
    now = {r["identifier"]: r for r in after}
    out = [f"instance {i} is no longer loaded" for i in sorted(set(was) - set(now))]
    out += [f"instance {i} was not loaded before" for i in sorted(set(now) - set(was))]
    for i in sorted(set(was) & set(now)):
        out += [f"instance {i}: {k} {was[i].get(k)} -> {now[i].get(k)}"
                for k in ROW_FIELDS[1:] if was[i].get(k) != now[i].get(k)]
    return out


def _foreign(before: Mapping, after: Mapping) -> set[str]:
    """The identifiers either snapshot marks foreign (FR-K17); empty in the own role."""
    return set(before.get("foreign") or ()) | set(after.get("foreign") or ())


def _keep(rows: list | None, keep: Callable[[str], bool]) -> list | None:
    return None if rows is None else [r for r in rows if keep(r["identifier"])]


def diff_live(before: Mapping, after: Mapping) -> list[str]:
    """Every named difference between two snapshots; [] when the state was given back. The
    instances either snapshot marks foreign (the shared role) are left out: contention()
    names a change to them, which never fails a restore (FR-K17)."""
    foreign = _foreign(before, after)
    out = _file_diffs(before.get("files") or {}, after.get("files") or {})
    out += _instance_diffs(_keep(before.get("instances"), lambda i: i not in foreign),
                           _keep(after.get("instances"), lambda i: i not in foreign))
    if before.get("vision") != after.get("vision"):
        out.append(f"vision placement {before.get('vision')} -> {after.get('vision')}")
    return out


def began_shared(session: Mapping) -> bool:
    """A session whose snapshot was taken in the shared role (it carries "foreign"): its
    restore and verification then treat foreign instances as FR-K17 says, whatever the role
    is now."""
    return "foreign" in (session.get("before") or {})


def contention(before: Mapping, after: Mapping) -> list[str]:
    """FR-K17: each change to the foreign instances between two shared-role snapshots, as a
    "contended: ..." note (another program loaded, unloaded or reloaded its own instance
    during the session). [] in the own role (no "foreign" mark), when nothing changed, or
    when either `lms ps` was not read (diff_live names that)."""
    if "foreign" not in before:
        return []
    foreign = _foreign(before, after)
    was = _keep(before.get("instances"), lambda i: i in foreign)
    now = _keep(after.get("instances"), lambda i: i in foreign)
    if was is None or now is None:
        return []
    return [f"{CONTENDED}: {d}" for d in _instance_diffs(was, now)]


def to_unload(before: Mapping, ps_rows: Iterable | None,
              owned: Iterable[str] | None = None) -> list[str]:
    """FR-C12 step 1: identifiers of the local instances now loaded that the snapshot did not
    have, or had with other load fields (X, a JIT or LM Link load here, EC-C3). With `owned`
    (the shared role, FR-K10) only IgorLM's own instances are named: a foreign newcomer is
    left loaded (Task 4.3)."""
    was = {r["identifier"]: r for r in before.get("instances") or ()}
    mine = None if owned is None else set(owned)
    return [r["identifier"] for r in instances(ps_rows) or ()
            if was.get(r["identifier"]) != r and (mine is None or r["identifier"] in mine)]


# ---- the room X has beside what stays loaded (FR-K18, Task 4.2) ---------------------------------
class Leaving(NamedTuple):
    """An instance the session unloads before X loads (the chat instance): its identifier,
    its `lms ps` path (relative to the models folder) and its file size in MiB (None: not
    known)."""
    identifier: str
    path: str | None
    file_mib: int | None


class Room(NamedTuple):
    """vram_room()'s answer, in MiB.

    Attributes:
        total: The GPU's memory.
        staying: What LM Studio keeps loaded through the session (foreign instances, and
            IgorLM's own that are not unloaded); when `other` is None, everything in use
            that stays (LM Studio and other programs together).
        other: GPU memory used by programs that are not LM Studio, or None (not separated).
        names: The identifiers of the local instances that stay loaded.
        estimated: Why these numbers are an estimate ("" when measured).
        allowance: The desktop allowance kept free (feature_vram_tiers OD-3).
    """
    total: int
    staying: int
    other: int | None
    names: tuple[str, ...]
    estimated: str = ""
    allowance: int = ALLOWANCE_MIB

    @property
    def free(self) -> int:
        """The room X has: total - what stays - other programs - the allowance."""
        return self.total - self.staying - (self.other or 0) - self.allowance


model_arg = bench_probe.model_arg     # the engine's --model path (server._engine_models reads it)
same_file = bench_probe.same_file     # an engine's --model path names an `lms ps` row's path


def _lmstudio_procs(apps: bench_probe.ComputeApps) -> list[bench_probe.GpuProcess]:
    return [p for p in apps.processes
            if bench_probe.process_role(p.name) in (bench_probe.ENGINE, bench_probe.LMSTUDIO)]


def _attribution(apps: bench_probe.ComputeApps | None, models: Mapping[int, str],
                 leaving: list[Leaving]) -> tuple[set[int] | None, str]:
    """(pids of the engines the leaving instances run in, "") or (None, why they cannot be
    measured)."""
    if apps is None:
        return None, "nvidia-smi's process list could not be read"
    procs = _lmstudio_procs(apps)
    if any(p.mib is None for p in procs):
        return None, "the GPU reports no per-process memory ([N/A])"
    engines = [p for p in procs if bench_probe.process_role(p.name) == bench_probe.ENGINE]
    pids: set[int] = set()
    for gone in leaving:
        hits = {p.pid for p in engines if same_file(models.get(p.pid) or "", gone.path)}
        if not hits:
            return None, f"{gone.identifier}'s engine process could not be matched to it"
        pids |= hits
    return pids, ""


def vram_room(total: int | None, used: int | None, apps: bench_probe.ComputeApps | None,
              models: Mapping[int, str], leaving: list[Leaving],
              names: Iterable[str]) -> Room | None:
    """FR-K18: the GPU room X has beside what stays loaded through the session. Pure.

    Measured: LM Studio's processes in nvidia-smi's compute-apps (its engines and its node
    utility, which hosts an embedding model) minus the engines the leaving instances run in
    (matched by their --model path, `models` = {pid: path}) is what stays; memory.used minus
    all LM Studio processes is other programs (a game's graphics context included).
    Estimated (the attribution fails): everything in use stays, less the leaving instances'
    file sizes (a conservative bound for a fully offloaded model: its engine holds at least
    its weights) and the reason says so. None when the total or the used memory is not
    known (then only catalog.vram_verdict's total check applies).

    Args:
        total: The GPU's memory (MiB).
        used: nvidia-smi's memory.used (MiB).
        apps: nvidia-smi's compute-apps, or None (not read).
        models: The --model path of each engine pid (server._engine_models).
        leaving: The instances the session unloads before X loads.
        names: The identifiers of the local instances that stay loaded.
    """
    if not isinstance(total, int) or not isinstance(used, int):
        return None
    pids, why = _attribution(apps, models, leaving)
    if pids is None:
        return _estimated_room(total, used, leaving, tuple(names), why)
    procs = _lmstudio_procs(apps)
    lms_mib = sum(p.mib for p in procs)
    gone_mib = sum(p.mib for p in procs if p.pid in pids)
    return Room(total, lms_mib - gone_mib, max(0, used - lms_mib), tuple(names))


def _estimated_room(total: int, used: int, leaving: list[Leaving], names: tuple[str, ...],
                    why: str) -> Room:
    """vram_room() without attribution: everything in use stays, less the leaving instances'
    file sizes; `why` the numbers are an estimate, said in the refusal."""
    freed = sum(g.file_mib or 0 for g in leaving)
    if leaving:
        why += (f"; only the file size of {', '.join(g.identifier for g in leaving)} is counted "
                f"as freed")
    return Room(total, max(0, used - freed), None, names, estimated=why)


class Need(NamedTuple):
    """The GPU memory X is sized by in the room check (user decision 2026-11-26): its measured
    footprint peak in a bench run on this host, else its declared requires.min_vram_mib.

    Attributes:
        mib: The MiB X needs, or None (it needs no GPU memory, or declares none).
        run_id: The bench run the footprint was measured in; None: the declared minimum.
    """
    mib: int | None
    run_id: str | None = None

    @property
    def source(self) -> str:
        """Where the number comes from, as the refusal and the begin notice say it."""
        if self.run_id:
            return f"its measured footprint in bench run {self.run_id}"
        return "its declared minimum"


APPROVED_PROFILE = model_profiles.APPROVED       # the status bench_probe.profile_snapshot keeps


def _whole_run_sampler(run: Any, entry_id: str) -> Mapping | None:
    """The sampler block of a stored run of `entry_id` loaded at its approved settings
    (profile status "approved": no user override, the settings a session loads; a "custom"
    run measured other settings, a "no approved profile" one cannot say) whose footprint was
    measured over the whole run (feature_vram_tiers FR-1: a resumed segment's is not), else
    None. Validity is the caller's last check (it reads the whole run)."""
    if not isinstance(run, Mapping) or not isinstance(run.get("run_id"), str):
        return None
    model, sampler, profile = run.get("model"), run.get("sampler"), run.get("profile")
    if not isinstance(model, Mapping) or model.get("entry_id") != entry_id:
        return None
    if not isinstance(profile, Mapping) or profile.get("status") != APPROVED_PROFILE:
        return None
    footprint = sampler.get("footprint") if isinstance(sampler, Mapping) else None
    if not isinstance(footprint, Mapping) or footprint.get("resumed") is not False:
        return None
    return sampler


def _measured_peak(run: Any, entry_id: str) -> tuple[int, str] | None:
    """(footprint peak MiB, run id) of a stored, VALID (bench_validity) whole run of
    `entry_id` at its approved settings (_whole_run_sampler), else None."""
    sampler = _whole_run_sampler(run, entry_id)
    peak = sampler["footprint"].get("footprint_peak_mib") if sampler is not None else None
    if isinstance(peak, bool) or not isinstance(peak, int) or peak <= 0:
        return None
    if not bench_validity.validity_of(run)["valid"]:
        return None          # a dead run's peak never sizes X (bug_bench_host_ram..., FR-4)
    return peak, run["run_id"]


def _measured_host(run: Any, entry_id: str) -> tuple[Mapping, str] | None:
    """(the `sampler.host` block, run id) of a stored, VALID whole run of `entry_id` at its
    approved settings that measured the engine's RSS (bug_bench_host_ram_and_dead_session
    FR-9, FR-10), else None."""
    sampler = _whole_run_sampler(run, entry_id)
    host = sampler.get("host") if sampler is not None else None
    if not isinstance(host, Mapping) or not bench_host.engine_measured(host):
        return None
    if not bench_validity.validity_of(run)["valid"]:
        return None
    return host, run["run_id"]


def _newest(entry: Mapping, runs: Iterable[Any],
            pick: Callable[[Any, str], tuple[Any, str] | None]) -> tuple[Any, str] | None:
    """measured_need()'s selection over `runs` (newest first, read lazily): the first run
    `pick` accepts whose model sha256 is a file the entry pins (iteration stops there), else
    the first accepted run whose file was not hashed; a run whose sha256 names another file
    (or is damaged) is never used."""
    shas = {pin.get("sha256") for pin in entry.get("files") or ()
            if isinstance(pin, Mapping) and pin.get("sha256")}
    fallback = None
    for run in runs:
        got = pick(run, entry["id"])
        if got is None:
            continue
        sha = run["model"].get("sha256")
        if sha is not None and not isinstance(sha, str):
            continue                                 # a damaged record: no file identity
        if sha and sha in shas:
            return got
        if fallback is None and not (sha and shas):
            fallback = got
    return fallback


def entry_files(entry: Mapping) -> set[str]:
    """The basenames of the files `entry` pins (a run record's model `file`)."""
    return {pin["path"].rsplit("/", 1)[-1] for pin in entry.get("files") or ()
            if isinstance(pin, Mapping) and isinstance(pin.get("path"), str)}


def measured_need(entry: Mapping, runs: Iterable[Any]) -> Need:
    """What X is sized by in the room check (user decision 2026-11-26). Pure.

    `runs` are this host's stored bench runs, NEWEST FIRST (bench_run.RunStore.runs_of_model),
    read lazily. The newest run of the entry at its approved settings with a measured,
    unresumed footprint peak wins, preferring one whose model sha256 is a file the entry pins
    (iteration stops there); a run whose file was not hashed (sha256 null) is the fallback; one
    whose sha256 names another file measured another model and is never used. Without such a
    run: the declared requires.min_vram_mib. A run is not tied to the GPU it ran on: the store
    is this host's, and a run from before a GPU change still counts.
    """
    measured = _newest(entry, runs, _measured_peak)
    return Need(*measured) if measured else Need((entry.get("requires") or {}).get("min_vram_mib"))


def host_need(entry: Mapping, runs: Iterable[Any], vision: bool = True) -> bench_host.HostNeed:
    """What a bench run of `entry` adds to host RAM (bug_bench_host_ram_and_dead_session
    FR-10). Pure. The newest valid, unresumed run of the entry at its approved settings that
    measured its engine's RSS (measured_need()'s selection) gives its engine RSS peak + its CPU
    vision engine (`vision`: the run will run describe_image) + the harness allowance; without
    one, bench_host.estimate_need()."""
    measured = _newest(entry, runs, _measured_host)
    need = bench_host.measured_need(*measured, vision=vision) if measured else None
    return need or bench_host.estimate_need(entry, vision)


def room_problem(room: Room, need: Need, entry_id: str) -> str:
    """FR-K18's refusal naming the numbers and where X's comes from (Need.source), or "" when
    X fits (or needs no GPU memory)."""
    if not need.mib or room.free >= need.mib:
        return ""
    names = f" ({', '.join(room.names)})" if room.names else ""
    if room.other is None:
        parts = [f"{room.staying} MiB that stays in use{names}"]
    else:
        parts = [f"{room.staying} MiB of LM Studio instances that stay loaded{names}",
                 f"{room.other} MiB used by other programs"]
    parts = [f"{room.total} MiB total", *parts, f"{room.allowance} MiB desktop allowance"]
    est = f" (estimated: {room.estimated})" if room.estimated else ""
    return (f"{entry_id} needs {need.mib} MiB of GPU memory ({need.source}), but only "
            f"{max(0, room.free)} MiB is free beside what stays loaded: "
            f"{' - '.join(parts)}{est}")


def room_note(room: Room, need: Need, entry_id: str) -> str:
    """The begin notice's room sentence when X fits (which number was used and from where),
    "" when it needs no GPU memory or does not fit (room_problem() refuses then)."""
    if not need.mib or room.free < need.mib:
        return ""
    return (f"{entry_id} needs {need.mib} MiB of GPU memory ({need.source}) and {room.free} MiB "
            f"is free beside what stays loaded.")


def begin_notice(note: str, others: str | None) -> str | None:
    """Begin's notice: the room note, then FR-K20's other-callers text; None when neither."""
    return " ".join(part for part in (note, others) if part) or None


def begin_text(verdict: Verdict, others: Mapping | None, ends: float, entry: str) -> str | None:
    """The notice a SWAP begin answers and journals: `verdict`'s room note, then the
    other-callers text when the others port answered (lmstudio_jobs.others_text, the session
    ending by `ends`); None when there is neither."""
    return begin_notice(verdict.note, lj.others_text(others, ends, entry) if others else None)


# ---- the refusals (FR-C14) ----------------------------------------------------------------------
class Facts(NamedTuple):
    """What refusal() decides over (server._bench_facts gathers them).

    Attributes:
        entry: The catalog entry X (a visible one), or None.
        identifier: X's catalog identifier on this host.
        ps_rows: RAW `lms ps --json` rows, None when that read failed.
        chat: The autoload chat identifier ("" when there is none).
        chat_load: (context, parallel) the healer loads the chat model with.
        vision_ids: Identifiers of IgorLM's own vision instances here.
        hold: The live maintenance hold, or None.
        files_why: Why X's files are not verified ("" when they are).
        vram: catalog.vram_verdict(X, this machine's GPU): (verdict, reason).
        entry_id: The entry id asked for (named in the refusal when it is not in the catalog).
        shared: This host's LM Studio role is shared (FR-K17): foreign instances stay.
        room: vram_room() beside what stays loaded (the shared role), or None (not read).
        conflicting: The first active [lmstudio] conflicting_units unit ref, or None (FR-K19).
        need: What X is sized by in the room check (measured_need), or None: its declared
            requires.min_vram_mib.
        meminfo: /proc/meminfo's text (bug_bench_host_ram_and_dead_session FR-8), or None:
            not read, so no host row.
        psi: /proc/pressure/memory's text, or None (no PSI: its row is skipped, EC-5).
        freed_mib: The MiB the swap's unload frees (RssAnon + RssShmem of the chat instance's
            engine: its file pages are page cache, already counted as available).
        loaded_mib: What X's own engine already holds (RssAnon + RssShmem) when X is loaded
            here: credited on the NO_SWAP path (user decision M1, EC-8).
        host_need: What the run adds to host RAM (host_need()), or None: the estimate.
        host_check: False when the user turned the host check off (OD-6).
        protected: The protected identifiers here (lmstudio_owner.protected_ids: the listed
            ones and the chat identifier where another system owns LM Studio; FR-K32).
        window: The maintenance window open or coming (from, until), or None (FR-K31).
        now: When the facts were read (epoch seconds).
        max_s: The session's maximum length (begin's MAX_S[size]; the job's prepare asks again
            with the session's own, after the wait for idle). 0: the window must be open now.
    """
    entry: Mapping | None
    identifier: str
    ps_rows: list | None
    chat: str
    chat_load: tuple[int | None, int | None]
    vision_ids: tuple[str, ...]
    hold: Mapping | None
    files_why: str
    vram: tuple[str, str]
    entry_id: str = ""
    shared: bool = False
    room: Room | None = None
    conflicting: str | None = None
    need: Need | None = None
    meminfo: str | None = None
    psi: str | None = None
    freed_mib: int = 0
    loaded_mib: int = 0
    host_need: bench_host.HostNeed | None = None
    host_check: bool = True
    protected: frozenset[str] = frozenset()
    window: tuple[float, float] | None = None
    now: float = 0.0
    max_s: float = 0.0


class Verdict(NamedTuple):
    """refusal()'s answer: kind SWAP, NO_SWAP or REFUSE, the reason (one sentence) and, for a
    SWAP that passed the shared role's room check, the note naming the number it used (begin
    puts it in its notice; "" otherwise)."""
    kind: str
    reason: str
    note: str = ""


def unpinned(entry: Mapping) -> list[str]:
    """The load fields a candidate leaves unpinned (null), in the entry's order (EC-C15)."""
    return [k for k, v in (entry.get("load") or {}).items() if v is None]


def _entry_problem(f: Facts) -> str:
    if f.entry is None or f.entry.get("role") != "chat":
        return (f"{f.entry_id or 'this entry'} is not a chat entry of this machine's catalog "
                f"(a candidate needs catalog candidates on)")
    missing = unpinned(f.entry)
    if missing:
        return (f"{f.entry['id']} has unpinned load fields ({', '.join(missing)}): only an "
                f"entry with every load pin set can be benchmarked")
    return ""


def _files_problem(f: Facts) -> str:
    return f"{f.files_why}; {VERIFY_HINT}" if f.files_why else ""


def _vram_problem(f: Facts) -> str:
    return f.vram[1] if f.vram[0] == catalog.TOO_LITTLE_VRAM else ""


def _hold_problem(f: Facts) -> str:
    if f.hold is None:
        return ""
    if f.hold.get("kind") == lj.USER_HOLD:       # feature_shared_lmstudio_keeper FR-K15
        return f"{lj.hold_text(f.hold)}; end it with `igorlmctl lmstudio release` first"
    return (f"LM Studio is held for maintenance ({f.hold.get('reason') or '?'}); wait for that "
            f"job to finish")


def _ps_problem(f: Facts) -> str:
    return PS_UNKNOWN if f.ps_rows is None else ""


def _conflict_problem(f: Facts) -> str:
    """FR-K19: another keeper (a watchdog or a pin timer) would put its own chat model back."""
    if not f.conflicting:
        return ""
    return (f"{lmstudio_owner.owner_text(f.conflicting)} is active and would re-pin or reload "
            f"the chat model during the session; stop it first")


def pin_mismatch(ps_rows: Iterable | None, identifier: str, entry: Mapping) -> str:
    """"" when `identifier` is loaded on this machine at `entry`'s context and parallel pins
    (what `lms ps` reports), else what differs (FR-C10's check after the load; EC-C7)."""
    pins = entry["load"]
    v = lms_variants.chat_instance_verdict(ps_rows, identifier, pins["context_length"],
                                           pins["parallel"])
    if v.state == lms_variants.CHAT_UNKNOWN:
        return PS_UNKNOWN
    if v.state == lms_variants.CHAT_ABSENT:
        return v.detail
    if v.state == lms_variants.CHAT_DRIFT:
        return (f"{identifier} is loaded at context {v.row.get('contextLength')}, parallel "
                f"{v.row.get('parallel')}, not at {entry['id']}'s pins (context "
                f"{pins['context_length']}, parallel {pins['parallel']})")
    return ""


def _foreign_problem(f: Facts, rows: list[dict]) -> str:
    """EC-C16, the own role only: on a shared host foreign instances stay (FR-K17)."""
    if f.shared:
        return ""
    ours = {f.chat, *f.vision_ids} - {""}
    foreign = [r["identifier"] for r in rows if r["identifier"] not in ours]
    if not foreign:
        return ""
    verb, it = ("is", "it") if len(foreign) == 1 else ("are", "them")
    return (f"{', '.join(foreign)} {verb} loaded in LM Studio but not by IgorLM, so the "
            f"session could not restore {it}; unload {it} first (EC-C16)")


def _at_risk(f: Facts, rows: list[dict]) -> tuple[str, str]:
    """(identifier, why the session would unload it) for a protected identifier the session
    would unload: X itself (restore unloads it) or the chat model loaded here (begin unloads
    it); ("", "") when none. A shared host's chat is protected even when the facts carry no set
    (bug_free_until_needed_unloads_shared_chat OD-2: lmstudio_owner.protected_ids' foreign
    half)."""
    protected = f.protected | ({f.chat} if f.shared and f.chat else set())
    whose = " (another system owns LM Studio here and other callers use it)" if f.shared else ""
    if f.identifier in protected:
        mine = whose if f.identifier == f.chat else ""
        return f.identifier, (f"{f.identifier} is protected{mine}, and the session would unload "
                              "it afterwards")
    if f.chat in protected and any(r["identifier"] == f.chat for r in rows):
        return f.chat, (f"the chat model {f.chat} is loaded and protected{whose}, so the "
                        "session would unload it")
    return "", ""


def _protected_problem(f: Facts, rows: list[dict]) -> str:
    """FR-K32 (2509c9e's shared-host chat row, made window-aware: one row): a session that
    would unload a protected identifier needs a maintenance window open now and lasting to
    the session's end (now + max_s), and RESTORE_MARGIN_S past it when that identifier is X
    (the restore unloads X after the end). X already loaded at its pins is NO_SWAP, decided
    before this row. Closing the window early is allowed (EC-K17) when X is not protected:
    the restore unloads only X and reloads the chat model; a protected X would then be kept
    loaded and named in the restore's result, never unloaded outside the window."""
    ident, why = _at_risk(f, rows)
    restore = bool(ident) and ident == f.identifier      # the restore unloads X after the end
    end = f.now + f.max_s + (RESTORE_MARGIN_S if restore else 0.0)
    if not ident or lmstudio_owner.window_covers(f.window, f.now, end):
        return ""
    if f.window is None:
        gap = "no maintenance window is open"
    elif not lmstudio_owner.window_open(f.window, f.now):
        gap = f"the maintenance window opens only at {lj.clock_text(f.window[0], f.now)}"
    else:
        what = "the session and its restore" if restore else "the session"
        gap = (f"the maintenance window ends at {lj.clock_text(f.window[1], f.now)}, before "
               f"{what} could end (about {lj.clock_text(end, f.now)})")
    return (f"{why}; {gap}: open one that covers the session with `{lmstudio_owner.WINDOW_COMMAND} "
            f"--for <duration> --reason <text>`, or IgorLM keeps {ident} loaded")


def _chat_problem(f: Facts, rows: list[dict]) -> str:
    ctx, par = f.chat_load
    v = lms_variants.chat_instance_verdict(rows, f.chat, ctx, par)
    if v.state != lms_variants.CHAT_DRIFT:
        return ""
    return (f"the chat instance {f.chat} is loaded at context {v.row.get('contextLength')}, "
            f"parallel {v.row.get('parallel')}, not as IgorLM's healer loads it (context "
            f"{ctx}, parallel {par}), so the session could not restore it exactly")


def _need(f: Facts) -> Need:
    """What X is sized by: Facts.need, else the entry's declared requires.min_vram_mib."""
    return f.need or Need(f.entry["requires"].get("min_vram_mib"))


def _room_problem(f: Facts, _rows: list[dict]) -> str:
    """FR-K18, the shared role only: X must fit beside what stays loaded."""
    if not f.shared or f.room is None:
        return ""
    return room_problem(f.room, _need(f), f.entry["id"])


def _host(f: Facts, loaded: bool = False
          ) -> tuple[bench_host.HostRoom, bench_host.HostNeed] | None:
    """The host row's inputs (bug_bench_host_ram_and_dead_session FR-8): the room after the
    swap's unload, or (`loaded`: X already loaded, M1) counting what X's engine holds, and the
    run's need (Facts.host_need, else the estimate); None when the check is off or meminfo was
    not read."""
    if not f.host_check or f.meminfo is None:
        return None
    room = (bench_host.host_room(f.meminfo, f.psi, f.loaded_mib, bench_host.CREDIT_LOADED)
            if loaded else bench_host.host_room(f.meminfo, f.psi, f.freed_mib))
    return None if room is None else (room, f.host_need or bench_host.estimate_need(f.entry))


def _host_problem(f: Facts, _rows: list[dict], loaded: bool = False) -> str:
    """FR-8, both roles: the run must fit in host RAM beside what stays. Decided over the
    facts' /proc texts only (NFR-5: no `lms` call)."""
    host = _host(f, loaded)
    return bench_host.host_problem(*host, f.entry["id"]) if host else ""


def _host_note(f: Facts) -> str:
    """Begin's host sentence for a SWAP: the numbers used, or that the check is off (OD-6)."""
    if not f.host_check:
        return bench_host.check_off_note()
    host = _host(f)
    return bench_host.host_note(*host, f.entry["id"]) if host else ""


_BEFORE_ROWS: tuple[Callable[[Facts], str], ...] = (
    _entry_problem, _conflict_problem, _files_problem, _vram_problem, _hold_problem, _ps_problem)
_OVER_ROWS: tuple[Callable[[Facts, list[dict]], str], ...] = (
    _protected_problem, _foreign_problem, _chat_problem, _room_problem, _host_problem)


def refusal(f: Facts) -> Verdict:
    """FR-C14, decided before anything is unloaded: the first problem's reason (REFUSE); X
    already loaded here at its pins (NO_SWAP: the run goes ahead as today, once the host row
    passes counting what X's engine already holds, EC-8 as restated by M1); else SWAP, with
    the room note when the shared role's room check ran and the host note when the host row
    ran (or was turned off)."""
    for check in _BEFORE_ROWS:
        why = check(f)
        if why:
            return Verdict(REFUSE, why)
    rows = instances(f.ps_rows) or []
    if not pin_mismatch(f.ps_rows, f.identifier, f.entry):
        why = _host_problem(f, rows, loaded=True)
        if why:
            return Verdict(REFUSE, why)
        return Verdict(NO_SWAP, f"{f.identifier} is already loaded at {f.entry['id']}'s pins: "
                                f"no session is needed")
    for over in _OVER_ROWS:
        why = over(f, rows)
        if why:
            return Verdict(REFUSE, why)
    note = room_note(f.room, _need(f), f.entry["id"]) if f.shared and f.room else ""
    return Verdict(SWAP, "", " ".join(n for n in (note, _host_note(f)) if n))


# ---- the files a swap may write (FR-C12 step 2) --------------------------------------------------
def save_files(paths: Iterable[str], folder: str) -> list[dict]:
    """Copy each existing file in `paths` into `folder` (mode 0700); an absent one is noted
    as absent. Returns [{"path", "copy" (None: it was absent)}], in order, once per path.

    Raises:
        OSError: a copy could not be made (the session is then refused).
    """
    os.makedirs(folder, mode=0o700, exist_ok=True)
    saved = []
    for i, path in enumerate(dict.fromkeys(paths)):
        if os.path.isfile(path):
            copy = os.path.join(folder, f"{i}.saved")
            shutil.copy2(path, copy)
            saved.append({"path": path, "copy": copy})
        else:
            saved.append({"path": path, "copy": None})
    return saved


def _replace_from(copy: str, path: str) -> None:
    """Put `copy`'s bytes and mode at `path` through a temp sibling and one rename
    (hostfiles.replace: it outlasts a reader that has `path` open for a moment, which on
    Windows would otherwise fail the rename)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = os.path.join(os.path.dirname(path), f".{os.path.basename(path)}.igorlm-restore")
    try:
        shutil.copy2(copy, tmp)
        hostfiles.replace(tmp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)


def put_back(saved: Iterable[Mapping]) -> list[str]:
    """Each saved file's bytes put back, and each file that was absent removed. Returns the
    problems ("<path>: <why>"), [] when every file is as it was. Repeatable while the copies
    exist; put_back_once() is what a restore calls."""
    problems = []
    for item in saved:
        path = item["path"]
        try:
            if item.get("copy") is None:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(path)
            else:
                _replace_from(item["copy"], path)
        except OSError as e:
            problems.append(f"{path}: {e.strerror or e}")
    return problems


def put_back_once(session: Mapping) -> list[str]:
    """put_back(session["saved"]) unless the session's folder carries PUT_BACK_MARK (a
    restore that succeeded already: a resume or the failure path then puts nothing back
    twice). Returns put_back()'s problems."""
    folder = session.get("folder")
    if folder and os.path.exists(os.path.join(folder, PUT_BACK_MARK)):
        return []
    return put_back(session.get("saved") or ())


def mark_put_back(session: Mapping) -> None:
    """Leave PUT_BACK_MARK in the session's folder once its whole restore succeeded; the
    next prepare's remove_finished() then removes the folder."""
    folder = session.get("folder")
    if folder:
        with contextlib.suppress(OSError):
            with open(os.path.join(folder, PUT_BACK_MARK), "w", encoding="utf-8") as f:
                f.write("put back\n")


def remove_finished(root: str) -> None:
    """Remove the folders under `root` (<state>/bench-session) whose files were put back:
    their copies are no longer needed. A folder without the mark is kept (its session's
    files may still need restoring)."""
    with contextlib.suppress(OSError):
        for name in os.listdir(root):
            if os.path.exists(os.path.join(root, name, PUT_BACK_MARK)):
                shutil.rmtree(os.path.join(root, name), ignore_errors=True)


# ---- the gate (FR-C15) ---------------------------------------------------------------------------
def active(state_dir: str, now: float) -> dict | None:
    """The live bench session's hold {until, reason, job, kind, entry, ends_by}, or None (no
    hold, an expired one, or a management job's). The one predicate of FR-C15."""
    hold = lj.active_hold(state_dir, now)
    return hold if hold is not None and hold.get("kind") == HOLD_KIND else None


def gate_text(hold: Mapping) -> str:
    """FR-C15's message (server.py adds "IGORLM ERROR: " and "do the work yourself")."""
    return lj.benchmarking_text(hold.get("entry") or "?", lj.session_ends(hold))


# ---- the job and the route -----------------------------------------------------------------------
def session_spec(entry_id: str, identifier: str, size: str, *, lease_s: float = LEASE_S,
                 max_s: float | None = None, others: Mapping | None = None,
                 host_check: bool = True) -> lj.Spec:
    """The bench job's Spec: a disruptive job that unloads and reloads (the flags describe
    it), carrying the session {entry, identifier, size, lease_s, max_s}. `max_s` defaults to
    the size's maximum (OD-C9) and never exceeds it. `others` (the shared role, FR-K20):
    {"chat", "jit"} for the other-callers notice, kept in the session (and its hold).
    `host_check` False (OD-6) is kept as "host_check": false, so the recheck at idle
    (server._bench_prepare) skips the host row too.

    Raises:
        ValueError: `size` is not quick or full.
    """
    if size not in MAX_S:
        raise ValueError(f"size must be one of {', '.join(MAX_S)}, not {size!r}")
    longest = MAX_S[size] if max_s is None else min(float(max_s), MAX_S[size])
    session = {"entry": entry_id, "identifier": identifier, "size": size,
               "lease_s": float(lease_s), "max_s": longest}
    if others:
        session["others"] = dict(others)
    if not host_check:
        session["host_check"] = False
    return lj.Spec(ACTION, f"benchmarking {entry_id}", disruptive=True, unload=True,
                   reload=True, session=session)


def describe(job: Mapping, lease_until: float | None) -> dict:
    """A bench job's record as the route's status: what the CLI polls and prints."""
    session = job.get("session") or {}
    return {"session_id": job.get("id"), "state": job.get("state"),
            "entry": session.get("entry"), "identifier": session.get("identifier"),
            "size": session.get("size"),
            "ready": job.get("state") == lj.RUNNING and "loaded" in (job.get("steps") or ()),
            "lease_until": lease_until, "ends_by": session.get("ends_by"),
            "began_at": session.get("began_at"), "ended_at": session.get("ended_at"),
            "ended_by": session.get("ended_by"), "error": job.get("error"),
            # Why it ended, from the moment it ended: the job's own `error` is written a
            # step later (after the restore), and a poll in between showed only the
            # restore's summary ("unloaded nothing; 2 file(s) put back") for a refused load.
            "end_detail": session.get("end_detail"),
            "detail": job.get("detail"), "busy": job.get("busy"),
            "restore": session.get("restore")}


class Service:
    """The session route's handlers over the daemon's one LM Studio job Runner (so a session
    and a management job never overlap), the precheck port (server._bench_precheck: called
    with the entry id, and host_check=False when begin turned the host check off) and, on a
    shared host, the others port (server._bench_others: FR-K20's notice, journalled by `log`
    and answered to begin before anything is unloaded)."""

    def __init__(self, runner: lj.Runner, precheck: Callable[..., tuple[Verdict, str]],
                 others: Callable[[], Mapping | None] | None = None,
                 log: Callable[[str], None] | None = None):
        self._runner = runner
        self._precheck = precheck
        self._others = others or (lambda: None)
        self._log = log or (lambda _line: None)

    def act(self, body: Mapping[str, Any]) -> tuple[int, dict]:
        """POST: {"action": "begin", "entry", "size": quick|full[, "host_check": false]} |
        {"action": "renew" or "end", "session": id}. Returns (HTTP status, payload)."""
        handler = {"begin": self._begin, "renew": self._renew,
                   "end": self._end}.get(body.get("action"))
        if handler is None:
            return 400, {"error": f"unknown action {body.get('action')!r}: one of begin, "
                                  f"renew, end"}
        return handler(body)

    def status(self) -> dict:
        """GET: {"session": describe() or None, "job": a management job's {action, label,
        state} or None}."""
        job = self._runner.job()
        if job is None:
            return {"session": None, "job": None}
        if job.get("session") is None:
            return {"session": None, "job": {k: job.get(k) for k in ("action", "label", "state")}}
        return {"session": describe(job, self._runner.lease_until()), "job": None}

    def _begin(self, body: Mapping[str, Any]) -> tuple[int, dict]:
        entry, size = body.get("entry"), body.get("size")
        if not isinstance(entry, str) or not entry:
            return 400, {"error": "begin needs the catalog entry id (\"entry\")"}
        if size not in MAX_S:
            return 400, {"error": f"size must be one of {', '.join(MAX_S)}"}
        host_check = body.get("host_check") is not False      # OD-6: off only when asked
        # FR-K32: the size is known here, so begin asks for a window covering the session
        verdict, identifier = (self._precheck(entry, max_s=MAX_S[size]) if host_check
                               else self._precheck(entry, host_check=False, max_s=MAX_S[size]))
        if verdict.kind == REFUSE:
            return 409, {"error": verdict.reason, "refused": True}
        if verdict.kind == NO_SWAP:
            return 200, {"swapped": False, "session_id": None, "identifier": identifier,
                         "detail": verdict.reason}
        others = self._others()
        try:
            job = self._runner.start(session_spec(entry, identifier, size, others=others,
                                                  host_check=host_check), lj.WHEN_IDLE)
        except lj.Refused as e:
            return 409, {"error": str(e), "refused": True}
        answer = {"swapped": True, "session_id": job["id"], "state": job["state"],
                  "identifier": identifier, "lease_s": LEASE_S, "renew_s": RENEW_S,
                  "max_s": MAX_S[size], "idle_wait_s": IDLE_WAIT_S}
        notice = begin_text(verdict, others, time.time() + MAX_S[size], entry)
        if notice:
            answer["notice"] = notice
            self._log(f"igorlm: bench session {job['id']}: {notice}")
        return 202, answer

    def _verb(self, body: Mapping[str, Any], verb: Callable[[str], dict]) -> tuple[int, dict]:
        session_id = body.get("session")
        if not isinstance(session_id, str) or not session_id:
            return 400, {"error": "the session id (\"session\") is required"}
        try:
            verb(session_id)
        except lj.NotAllowed as e:
            return 409, {"error": str(e)}
        return 200, self.status()

    def _renew(self, body: Mapping[str, Any]) -> tuple[int, dict]:
        return self._verb(body, self._runner.renew)

    def _end(self, body: Mapping[str, Any]) -> tuple[int, dict]:
        return self._verb(body, self._runner.end_session)
