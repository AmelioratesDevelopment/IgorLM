"""Unload this machine's models and quit LM Studio, to release its resources (feature_dashboard
Phase 7: FR-31, FR-32, EC-40..EC-42).

  Power.unload()   FR-31: `lms ps --json`, then one bounded `lms unload <identifier>` per row of
                   THIS machine (a null deviceIdentifier, lms_variants.is_local); an LM Link
                   peer's row (the home server's instance) is never unloaded. IgorLM's own CPU
                   vision engine is stopped too, when one runs (server's _stop_own path)
  Power.quit()     FR-32: a headless llmster gets `lms daemon down`; the desktop app's main
                   processes get SIGTERM (only this user's, and only those whose /proc/<pid>/exe
                   is the app's executable), then up to QUIT_WAIT_S for them to end and the API
                   to stop answering, and SIGKILL only if they did not (EC-42): only to the
                   pids it sent SIGTERM to and their descendants, never to a new app the
                   healer may have started meanwhile. Refused (409) where IgorLM does not
                   manage this LM Studio (the view-only host). QUIT_WAIT_S is 3 s
                   (bug_stop_everything_relaunch_race Phase E, Q-5): on the laptop no polite
                   quit (SIGTERM for 60 s, SIGINT, `lms daemon down`, `lms server stop`) ever
                   ended LM Studio 0.4.x's desktop app, while its engines were gone within
                   0.9 s of the signal, so a longer wait only delays the SIGKILL. The killed
                   transient unit ends `failed`; the healer's reset-failed before its next
                   systemd-run (server._launch_app) keeps that from blocking the next start.
                   So that SIGKILL is the normal end and its answer says "LM Studio closed";
                   only a pid still there after it is a failure ("still-running", "left")
                   FR-34: before the SIGTERM, the app's models are unloaded through LM Studio
                   (FR-31's local-only unload, without stopping IgorLM's own engine), so it
                   ends its engines and frees the GPU itself. LM Studio 0.4 runs each model in
                   an engine process (<home>/extensions/backends/<runtime>/llama-server, a
                   child of `lm-studio --run-as-service`) whose exe is not the app's, so the
                   SIGKILL set also takes the app's descendants whose exe lies under that
                   backends/ directory, and an engine that outlives an app which did end on
                   SIGTERM is SIGKILLed after the same wait. Only by descent: IgorLM's own
                   vision engine runs the same backends binary as the daemon's child and is
                   never signalled. The answer reports the GPU memory used before and after
                   when nvidia-smi is present (one bounded, read-only query each)
  Power.status()   Home's power.lmstudio block: whether the buttons are available, and why not

"Free until needed": nothing here starts anything, and nothing stops the healer (lmstudio.py,
server._ensure_lmstudio) from starting LM Studio and loading the model again on the next call
that needs one. This is the one module that signals LM Studio (NFR-30; T-79 pins it). `lms`
goes through the daemon's gated, bounded server._lms (the Ports), so the wake gate applies here
as everywhere. The one command it runs itself is FR-34's read-only `nvidia-smi --query-gpu`
(IGORLM_NVIDIA_SMI, else PATH, as lmstudio_locate finds it), bounded by lmstudio.run_cmd.
Stdlib only.

Its /proc reader is its own, not lmstudio.scan_pids: the SIGKILL fallback needs each process's
parent (an Electron helper of a signalled app) and owner, which the healer's main-pid scan does
not keep, and lmstudio.py stays unchanged. The rule is the same: this user's process, its
/proc/<pid>/exe the app's realpath, Electron's `--type=` helpers apart.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import NamedTuple

from igorlm import lmstudio
from igorlm import lmstudio_locate
from igorlm import lms_variants
from igorlm.hostos import procs as hostprocs

GATE_RC = 69                      # server.LMS_GATE_RC: lms not run, LM Studio is not running
QUIT_WAIT_S = 3.0                 # SIGTERM, then this long before SIGKILL (EC-42). Q-5: no
                                  # polite quit ends LM Studio 0.4.x and its engines go in
                                  # <1 s, so: unload, then force-quit after ~3 s
POLL_S = 0.2
PS_TIMEOUT_S = 30.0
UNLOAD_TIMEOUT_S = 60.0           # each unload, as server._evict_vision bounds it (EC-40)
DAEMON_DOWN_TIMEOUT_S = 60.0
HELPER_MARK = lmstudio.HELPER_MARK   # Electron's helper processes (renderer, gpu, zygote ...)
KILL_SETTLE_S = 2.0               # after SIGKILL, this long for the killed to go (frees VRAM)
BACKENDS = ("extensions", "backends")   # <LM Studio home>/extensions/backends: its engines
VRAM_QUERY = ("--query-gpu=memory.used", "--format=csv,noheader")
VRAM_TIMEOUT_S = 5.0
DELETED = hostprocs.DELETED       # how Linux marks the exe of a binary replaced on disk
KIND_APP, KIND_LLMSTER = "desktop-app", "llmster"
PLAN_VIEW_ONLY, PLAN_APP, PLAN_DAEMON, PLAN_NOT_RUNNING = "view-only", "app", "daemon", "none"
QUIT, KILLED, NOT_RUNNING_STATE, DAEMON_DOWN = "quit", "killed", "not-running", "daemon-down"
STILL_RUNNING = "still-running"   # LM Studio pids still there after the SIGKILL (Home warns)
VIEW_ONLY = ("IgorLM does not manage this LM Studio (no engine here uses it), so it is "
             "view only: quit it yourself")
NOT_INSTALLED = "LM Studio is not installed here"
NOT_RUNNING = "LM Studio is not running"
BUSY = "an LM Studio action is already running: try again when it has finished"
Reply = tuple[int, dict]


class Proc(NamedTuple):
    """One process as /proc shows it.

    Attributes:
        pid: The process id.
        uid: Its owner (the /proc/<pid> directory's uid).
        exe: Where /proc/<pid>/exe points ("" when it could not be read).
        helper: Its command line carries Electron's `--type=` (a helper, not the app itself).
        ppid: Its parent's pid (0 when unknown).
    """
    pid: int
    uid: int
    exe: str
    helper: bool
    ppid: int = 0


class Targets(NamedTuple):
    """What Unload unloads: this machine's identifiers (listing order, once each), the ones
    that were generating (EC-40: named in the answer), how many LM Link rows were left,
    (the shared role, FR-K10) the local instances IgorLM does not own, left loaded, and
    (bug_free_until_needed_unloads_shared_chat) the owned ones IgorLM may not unload here,
    kept loaded, with one reason each (`kept_why`, the unload_refusal port's sentence)."""
    identifiers: list[str]
    generating: list[str]
    skipped_remote: int
    skipped_foreign: tuple[str, ...] = ()
    kept: tuple[str, ...] = ()
    kept_why: tuple[str, ...] = ()


class Unloaded(NamedTuple):
    """What FR-31's local-only unload did: why it could not run (`error`, None when it ran),
    whether LM Studio was down (the wake gate: nothing loaded), the selection, and the
    identifiers unloaded and failed ("<id> (rc=N)")."""
    error: str | None
    down: bool
    targets: Targets
    done: list[str]
    failed: list[str]


class Ports(NamedTuple):
    """The daemon's ports (server._power_ports(), the one wiring site).

    Attributes:
        lms: (*args, timeout=) -> (rc, output): the gated, bounded server._lms.
        gate_rc: the rc lms answers with when the wake gate kept it from running.
        found: () -> (LM Studio's home, its installs): server._lmstudio_found.
        applies: () -> whether IgorLM manages this host's LM Studio (an engine uses it).
        api_up: () -> whether LM Studio's API answers (a short, bounded probe).
        stop_own_vision: () -> one clause about IgorLM's own CPU vision engine ("stopped
            ..." or why it was left running), or None when none ran.
        lifecycle_refusal: (action) -> why IgorLM may not quit LM Studio here (another
            system owns it, feature_shared_lmstudio_keeper FR-K4), or None.
        owned: (raw `lms ps` rows) -> the identifiers IgorLM owns when another system owns
            LM Studio (only those are unloaded, FR-K10), or None: every local row (own role).
        on_freed: () -> None, after a Free until needed that read the model list: the
            keeper's freed marker (feature_shared_lmstudio_keeper FR-K15).
        unload_refusal: (identifier) -> why IgorLM may not unload it here now (a protected
            identifier while no maintenance window is open: lmstudio_owner.unload_refusal),
            or None.
            A refused identifier is kept loaded and named (bug_free_until_needed_unloads_
            shared_chat).
        journal_kept: (identifier, why) -> None, once per kept identifier: the journal's
            kept line (lmstudio_owner.kept_line; feature_shared_lmstudio_keeper Task 6.3).
    """
    lms: Callable[..., tuple[int, str]]
    gate_rc: int
    found: Callable[[], tuple[str, list[dict]]]
    applies: Callable[[], bool]
    api_up: Callable[[], bool]
    stop_own_vision: Callable[[], str | None]
    lifecycle_refusal: Callable[[str], str | None] = lambda _action: None
    owned: Callable[[list], frozenset[str] | None] = lambda _rows: None
    on_freed: Callable[[], None] = lambda: None
    unload_refusal: Callable[[str], str | None] = lambda _ident: None
    journal_kept: Callable[[str, str], None] = lambda _ident, _why: None


# ---- pure ---------------------------------------------------------------------------------------
def parse_rows(text: str) -> list | None:
    """The rows of `lms ps --json` output (from its first '[' to its last ']'; lms may print a
    line before), or None when it holds no JSON list. Pure."""
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        return None
    try:
        rows = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return rows if isinstance(rows, list) else None


def _row_identifier(row: Mapping) -> str | None:
    """A row's identifier (its modelKey when it has none), None when it names neither."""
    ident = row.get("identifier") or row.get("modelKey")
    return ident if isinstance(ident, str) and ident else None


def local_targets(rows: Iterable | None, owned: frozenset[str] | None = None) -> Targets:
    """FR-31's selection: this machine's rows (lms_variants.is_local), each by its identifier
    (its modelKey when it has none), once; LM Link rows are only counted. With `owned` (the
    shared role, FR-K10) a local identifier outside it is left loaded and listed. Pure."""
    ids: list[str] = []
    generating: list[str] = []
    foreign: list[str] = []
    seen: set[str] = set()
    remote = 0
    for row in rows or ():
        if not isinstance(row, Mapping):
            continue
        if not lms_variants.is_local(row):
            remote += 1
            continue
        ident = _row_identifier(row)
        if ident is None or ident in seen:
            continue
        seen.add(ident)
        if owned is not None and ident not in owned:
            foreign.append(ident)
            continue
        ids.append(ident)
        if row.get("status") == "generating":
            generating.append(ident)
    return Targets(ids, generating, remote, tuple(foreign))


def keep_loaded(targets: Targets, refuse: Callable[[str], str | None]) -> Targets:
    """`targets` with each identifier `refuse` answers a reason for moved out of the unload
    (and out of the generating list) into `kept`, its reason into `kept_why`. Unchanged when
    nothing is refused (the own role). Pure but for `refuse`."""
    refused = [(i, why) for i in targets.identifiers if (why := refuse(i))]
    if not refused:
        return targets
    kept = {i for i, _why in refused}
    return targets._replace(identifiers=[i for i in targets.identifiers if i not in kept],
                            generating=[i for i in targets.generating if i not in kept],
                            kept=targets.kept + tuple(i for i, _why in refused),
                            kept_why=targets.kept_why + tuple(why for _i, why in refused))


def app_processes(procs: Iterable[Proc], exe: str, uid: int, helpers: bool = False) -> list[int]:
    """FR-32's selection: the pids of `uid`'s processes whose executable is `exe` (compared by
    realpath), the app's main processes only unless `helpers`. Pure but for realpath."""
    if not exe:
        return []
    want = os.path.normcase(os.path.realpath(exe))
    name = os.path.basename(want)

    def runs_it(running: str) -> bool:
        # As the system compares program files (hostprocs.same_exe). Windows names a running
        # program by the spelling it was started by, in any letter case and with a short
        # name where one was used (RUNNER~1 for runneradmin: on a hosted runner the app then
        # read as "not running"), so a program of the same file name is resolved first.
        spelled = os.path.normcase(running)
        return spelled == want or (os.path.basename(spelled) == name
                                   and hostprocs.same_exe(running, exe))

    return [p.pid for p in procs
            if p.uid == uid and runs_it(p.exe) and (helpers or not p.helper)]


def descendants(procs: Iterable[Proc], roots: Iterable[int]) -> set[int]:
    """`roots` and every process descended from one of them by ppid links, at any depth.

    Each pass adds the children of the pids already in the set and stops when a pass adds
    none, so a ppid cycle (a /proc snapshot read while pids are reused) cannot loop: a pid
    joins at most once. Pid 0 (an unknown parent) is never a root. Pure.
    """
    procs = list(procs)
    tree = {pid for pid in roots if pid > 0}
    while True:
        new = {p.pid for p in procs if p.ppid in tree and p.pid not in tree}
        if not new:
            return tree
        tree |= new


def backends_dir(home: str) -> str:
    """LM Studio's engine directory under its home (<home>/extensions/backends), "" when the
    home is unknown. Pure."""
    return os.path.join(home, *BACKENDS) if home else ""


def is_backend_exe(exe: str, backends: str) -> bool:
    """`exe` (the program a process runs; Linux's " (deleted)" mark allowed) lies inside
    `backends`. Both sides are compared by realpath, as the system compares file names: a
    path reached through a link, a junction or a Windows short name is the same place, and a
    sibling directory that only starts with the same name is not inside. Pure but for
    realpath."""
    if not exe or not backends:
        return False
    exe = exe[:-len(DELETED)] if exe.endswith(DELETED) else exe
    root = os.path.join(os.path.realpath(backends), "")
    return os.path.normcase(os.path.realpath(exe)).startswith(os.path.normcase(root))


def engine_processes(procs: Iterable[Proc], roots: Iterable[int], backends: str,
                     uid: int) -> list[int]:
    """FR-34: `uid`'s processes descended from `roots` whose exe lies under `backends` (LM
    Studio's engines). Only by descent: a llama-server that does not descend from a root, such
    as IgorLM's own vision engine (the same binary, the daemon's child), is never one. Pure
    but for realpath."""
    if not backends:
        return []
    procs = list(procs)
    tree = descendants(procs, roots)
    return [p.pid for p in procs
            if p.pid in tree and p.uid == uid and is_backend_exe(p.exe, backends)]


def kill_targets(procs: Iterable[Proc], alive: list[int], exe: str, uid: int,
                 backends: str = "") -> list[int]:
    """EC-42's SIGKILL set: of the processes still running `exe` as `uid`, the SIGTERM'd ones
    still alive (`alive`) and all their descendants (Electron's helpers, and the renderers and
    GPU process those helpers start), and (FR-34) their descendants whose exe lies under
    `backends`, LM Studio's engines. A new app the healer started meanwhile descends from
    none of them, so it is never killed. Known limit, kept on purpose: a helper whose parent
    already ended was reparented away, is no descendant any more, and is left alone. In /proc
    order. Pure but for realpath."""
    procs = list(procs)
    tree = descendants(procs, alive)
    inside = [p for p in procs if p.pid in tree]
    chosen = (set(app_processes(inside, exe, uid, helpers=True))
              | set(engine_processes(inside, alive, backends, uid)))
    return [p.pid for p in inside if p.pid in chosen]


def _pids(pids: list[int]) -> str:
    return ", ".join(map(str, pids))


def kill_answer(sent: list[int], killed: list[int], wait_s: float,
                app_ended: bool = False, left: Sequence[int] = ()) -> dict:
    """Quit's answer after its SIGKILL step: "killed" naming only the pids that really got
    SIGKILL (`killed`), worded as the normal close it is since Phase E (LM Studio 0.4.x never
    ends on SIGTERM), or, when none did because every target ended just before it, "quit":
    the app ended on its own after the `wait_s` SIGTERM wait (`sent`). With `app_ended` (the
    app did end on SIGTERM, only its engines were left, FR-34) the state is "quit" and the
    engines' SIGKILL is named. With `left` (pids of LM Studio's still running after the SIGKILL
    and KILL_SETTLE_S, or that the SIGKILL could not reach) the state is "still-running" and
    "left" names them: the one outcome of the SIGKILL step that went wrong. Pure."""
    if left:
        pids = list(left)
        return {"state": STILL_RUNNING, "left": pids,
                "text": f"LM Studio may still be running: after SIGTERM to pid {_pids(sent)} "
                        f"and the force-quit {wait_s:g} s later, these pids did not end: "
                        f"{_pids(pids)}"}
    if not killed:
        return {"state": QUIT, "text": f"LM Studio quit: SIGTERM to pid {_pids(sent)}; it ended "
                                       f"on its own after the {wait_s:g} s wait, so no SIGKILL "
                                       "was needed"}
    if app_ended:
        return {"state": QUIT, "text": f"LM Studio quit: SIGTERM to pid {_pids(sent)}; its "
                                       f"engine process was still running {wait_s:g} s later, "
                                       f"so it was killed: SIGKILL to pid {_pids(killed)}"}
    return {"state": KILLED, "text": f"LM Studio closed: force-quit {wait_s:g} s after SIGTERM "
                                     f"to pid {_pids(sent)} (SIGKILL to pid {_pids(killed)})"}


def parse_vram_used(text: str) -> int | None:
    """The GPU memory in use, in MiB, from `nvidia-smi --query-gpu=memory.used
    --format=csv,noheader` output ("15026 MiB" per GPU, summed), or None when no line parses
    (no driver, no device, [N/A]). Pure."""
    used = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1] == "MiB" and fields[0].isdigit():
            used.append(int(fields[0]))
    return sum(used) if used else None


def vram_text(before: int | None, after: int | None) -> str | None:
    """FR-34's GPU sentence, or None when neither reading was taken. Pure."""
    if before is None and after is None:
        return None
    before_s, after_s = ("unknown" if v is None else f"{v} MiB" for v in (before, after))
    return f"GPU memory used: {before_s} before, {after_s} after."


def quit_answer(ended: dict, unloaded: Unloaded, before: int | None,
                after: int | None) -> dict:
    """FR-34's Quit answer for the desktop app: `ended`'s state, its text after a sentence
    on the unload that ran first and before the GPU sentence, the identifiers unloaded, and
    {"before", "after"} MiB when nvidia-smi was read. An unload that failed adds "failed" (as
    Unload's own answer names them) and one that could not run adds "unload_error". Pure."""
    if unloaded.error:
        lead = (f"Unloading first failed ({unloaded.error}), so LM Studio was quit with its "
                "models loaded.")
    elif unloaded.done or unloaded.failed:
        parts = [f"Unloaded {', '.join(unloaded.done)} first" if unloaded.done
                 else "No model was unloaded first"]
        if unloaded.failed:
            parts.append(f"lms unload failed for {', '.join(unloaded.failed)}")
        lead = "; ".join(parts) + "."
    else:
        lead = ""
    gpu = vram_text(before, after)
    doc = dict(ended, unloaded=list(unloaded.done))
    if unloaded.failed:                  # the facts Home warns on (follow-up M2)
        doc["failed"] = list(unloaded.failed)
    if unloaded.error:
        doc["unload_error"] = unloaded.error
    doc["text"] = " ".join(t for t in (lead, ended["text"] + ".", gpu) if t)
    if gpu:
        doc["vram_mib"] = {"before": before, "after": after}
    return doc


def quit_plan(applies: bool, app_pids: list[int], llmster_alive: bool) -> str:
    """What Quit does: refuse on a view-only host, end a live app (first), take a live llmster
    down, else nothing (EC-41). Pure."""
    if not applies:
        return PLAN_VIEW_ONLY
    if app_pids:
        return PLAN_APP
    return PLAN_DAEMON if llmster_alive else PLAN_NOT_RUNNING


def status_block(applies: bool, kind: str | None, running: bool) -> dict:
    """Home's power.lmstudio block: {"available", "reason", "kind", "running"}. Pure."""
    reason = (VIEW_ONLY if not applies else NOT_INSTALLED if kind is None
              else NOT_RUNNING if not running else None)
    return {"available": reason is None, "reason": reason, "kind": kind, "running": running}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def unload_text(done: list[str], failed: list[str], targets: Targets, own: str | None) -> str:
    """Unload's answer in one line: what was unloaded, what was generating (EC-40), what
    failed, the LM Link instances left alone, and IgorLM's own engine (`own`, a clause).
    Pure."""
    parts = [f"Unloaded {', '.join(done)} from this machine's LM Studio" if done
             else "No model of this machine's LM Studio was unloaded"]
    cut = [i for i in targets.generating if i in done]
    if cut:
        parts.append(f"{', '.join(cut)} was generating: lms ended that answer")
    if failed:
        parts.append(f"lms unload failed for {', '.join(failed)}")
    if targets.skipped_remote:
        parts.append(f"left {_plural(targets.skipped_remote, 'LM Link instance')} on another "
                     "machine alone")
    if targets.skipped_foreign:
        parts.append(f"left {', '.join(targets.skipped_foreign)} loaded (not IgorLM's: another "
                     "system owns LM Studio here)")
    parts.extend(targets.kept_why)
    if own:
        parts.append(own)
    return "; ".join(parts) + ". The next call that needs a model loads it again."


# ---- processes (igorlm.hostos.procs: /proc on Linux, the Windows API there) ----------------------
def _started(pid: int) -> int | None:
    """`pid`'s start time, None when it is gone or unreadable: a pid with another start time is
    another process."""
    return hostprocs.started(pid)


def _proc(pid: int, ppid: int = 0) -> Proc | None:
    uid, exe, argv = hostprocs.owner(pid), hostprocs.exe(pid), hostprocs.cmdline(pid)
    if uid is None or exe is None or argv is None:
        return None          # gone, a zombie, or another user's: never ours to signal
    return Proc(pid, uid, exe, any(HELPER_MARK in arg for arg in argv), ppid)


def read_procs() -> list[Proc]:
    """Every process this user may read (another user's exe is unreadable: skipped)."""
    parents = hostprocs.parents()
    procs = (_proc(pid, parents.get(pid, 0)) for pid in hostprocs.pids())
    return [p for p in procs if p is not None]


def _still_app(pid: int, exe: str, uid: int) -> bool:
    """`pid` is still `uid`'s process running `exe` (checked again just before a signal, so a
    pid reused by another program is never signalled)."""
    return lmstudio.pid_is(pid, exe) and hostprocs.owner(pid) == uid


def _still_engine(pid: int, started: int | None, backends: str, uid: int) -> bool:
    """`pid` is still the engine first seen (same start time, `started`): `uid`'s process whose
    exe lies under `backends`. A reused pid has another start time and is never signalled."""
    exe = hostprocs.exe(pid)
    if exe is None or hostprocs.owner(pid) != uid:
        return False
    return (started is not None and _started(pid) == started
            and is_backend_exe(exe, backends))

def _signal(pids: list[int], still: Callable[[int], bool], force: bool) -> list[int]:
    """Ask each of `pids` for which `still(pid)` holds just before to stop (SIGTERM on
    Linux), or with `force` stop it now (SIGKILL); the pids signalled."""
    sent = []
    for pid in pids:
        if not still(pid):
            continue
        try:
            if force:
                hostprocs.kill(pid)
            else:
                hostprocs.terminate(pid)
        except OSError:      # it ended in between, or is not ours after all
            continue
        sent.append(pid)
    return sent


# ---- the actions -------------------------------------------------------------------------------
class Power:
    """Unload and Quit over the daemon's ports; one action at a time.

    Args:
        ports: the daemon's Ports.
        quit_wait_s: how long Quit waits after SIGTERM before SIGKILL.
        uid: whose processes Quit may signal (default: this process's user).
    """

    def __init__(self, ports: Ports, *, quit_wait_s: float = QUIT_WAIT_S,
                 uid: int | None = None) -> None:
        self.ports = ports
        self.quit_wait_s = quit_wait_s
        self.uid = hostprocs.me() if uid is None else uid
        self._lock = threading.Lock()     # one unload or quit at a time; a second is refused

    # ---- what runs -------------------------------------------------------------------------
    def _installs(self) -> tuple[str, list[dict]]:
        home, insts = self.ports.found()
        return home, list(insts or ())

    @staticmethod
    def _of(insts: list[dict], kind: str) -> list[dict]:
        return [i for i in insts if i.get("kind") == kind]

    def _app(self, insts: list[dict]) -> tuple[str, list[int]]:
        """(the desktop app's executable or "", its live main pids)."""
        apps = self._of(insts, KIND_APP)
        exe = apps[0]["path"] if apps else ""
        return exe, app_processes(read_procs(), exe, self.uid) if exe else []

    def _llmster_alive(self, home: str, insts: list[dict]) -> bool:
        daemons = self._of(insts, KIND_LLMSTER)
        return bool(daemons) and bool(lmstudio.process_pid(home, daemons))

    def status(self) -> dict:
        """Home's power.lmstudio block (no lms: the install files, /proc, then the API)."""
        home, insts = self._installs()
        _exe, pids = self._app(insts)
        llmster = self._llmster_alive(home, insts)
        kind = (KIND_APP if pids else KIND_LLMSTER if llmster
                else insts[0]["kind"] if insts else None)
        running = bool(pids) or llmster or self.ports.api_up()
        return status_block(self.ports.applies(), kind, running)

    # ---- Unload (FR-31) --------------------------------------------------------------------
    def _one_at_a_time(self, action: Callable[[], Reply]) -> Reply:
        """Run `action` unless another unload or quit runs: then 503 BUSY at once, so a second
        click never queues a second round of lms calls or signals."""
        if not self._lock.acquire(blocking=False):
            return 503, {"error": BUSY}
        try:
            return action()
        finally:
            self._lock.release()

    def unload(self) -> Reply:
        """200 {"unloaded", "failed", "skipped_remote", "text"}, plus "kept" (the identifiers
        the unload_refusal port kept loaded) only when there are any; 503 {"error"} when the
        model list could not be read (lms missing or failing), or another action runs (BUSY)."""
        return self._one_at_a_time(self._unload)

    def _unload(self) -> Reply:
        u = self._unload_local()
        if u.error:
            return 503, {"error": u.error}
        if not u.down:                 # the keeper stands down until the model is needed
            self.ports.on_freed()
        own = self.ports.stop_own_vision()
        text = (f"{NOT_RUNNING}: no model was loaded" + (f"; {own}." if own else ".") if u.down
                else unload_text(u.done, u.failed, u.targets, own))
        body = {"unloaded": u.done, "failed": u.failed,
                "skipped_remote": u.targets.skipped_remote, "text": text}
        if u.targets.kept:                # the own role's body stays exactly as it was
            body["kept"] = list(u.targets.kept)
        return 200, body

    def _unload_local(self) -> Unloaded:
        """FR-31's local-only unload: `lms ps --json`, then one bounded `lms unload` per row of
        this machine (never an LM Link peer's). IgorLM's own engine is not touched here."""
        rc, out = self.ports.lms("ps", "--json", timeout=PS_TIMEOUT_S)
        down = rc == self.ports.gate_rc               # LM Studio is down: nothing is loaded
        if not down and rc != 0:
            return Unloaded(f"`lms ps` failed (rc={rc}): {out.strip()[-200:]}", False,
                            Targets([], [], 0), [], [])
        rows = [] if down else parse_rows(out)
        if rows is None:
            return Unloaded("`lms ps --json` answered no model list", False,
                            Targets([], [], 0), [], [])
        targets = keep_loaded(local_targets(rows, self.ports.owned(rows)),
                              self.ports.unload_refusal)
        done, failed, late = self._unload_each(targets.identifiers)
        if late:                     # refused since the selection: kept too, never a failure
            gone = {i for i, _why in late}
            targets = targets._replace(
                identifiers=[i for i in targets.identifiers if i not in gone],
                generating=[i for i in targets.generating if i not in gone],
                kept=targets.kept + tuple(i for i, _why in late),
                kept_why=targets.kept_why + tuple(why for _i, why in late))
        for ident, why in zip(targets.kept, targets.kept_why):
            self.ports.journal_kept(ident, why)
        return Unloaded(None, down, targets, done, failed)

    def _unload_each(self, identifiers: list[str]
                     ) -> tuple[list[str], list[str], list[tuple[str, str]]]:
        """The per-identifier loop: (done, failed "<id> (rc=N)", kept (id, why)). It asks the
        unload_refusal port again before each `lms unload` (the runner's own guard, FR-K29 /
        T-K43): an identifier refused since the selection (a maintenance window that closed
        while earlier unloads ran) runs no lms and is kept. keep_loaded() already moved the
        refused ones out, so normally none is."""
        done, failed, kept = [], [], []
        for ident in identifiers:
            why = self.ports.unload_refusal(ident)
            if why:
                kept.append((ident, why))
                continue
            rc, _out = self.ports.lms("unload", ident, timeout=UNLOAD_TIMEOUT_S)
            if rc == 0:
                done.append(ident)
            else:
                failed.append(f"{ident} (rc={rc})")
        return done, failed, kept

    # ---- Quit (FR-32) ----------------------------------------------------------------------
    def quit(self) -> Reply:
        """200 {"state": quit | killed | still-running | not-running | daemon-down, "text"};
        409 {"error"} on a view-only host; 503 {"error"} when `lms daemon down` failed, or
        another action runs. On the desktop app (FR-34) Quit runs lms first (the local-only
        unload), and its 200 also carries "unloaded" (the identifiers), "failed" and
        "unload_error" when the unload went wrong, "left" (the pids) when still-running, and,
        when nvidia-smi was read, "vram_mib" {"before", "after"}."""
        return self._one_at_a_time(self._quit)

    def _quit(self) -> Reply:
        refused = self.ports.lifecycle_refusal("Quit LM Studio")
        if refused:                                  # FR-K4: another system owns LM Studio
            return 409, {"error": refused}
        home, insts = self._installs()
        exe, pids = self._app(insts)
        plan = quit_plan(self.ports.applies(), pids,
                         not pids and self._llmster_alive(home, insts))
        if plan == PLAN_VIEW_ONLY:
            return 409, {"error": VIEW_ONLY}
        if plan == PLAN_APP:
            return 200, self._quit_app(home, exe, pids)
        if plan == PLAN_DAEMON:
            return self._daemon_down()
        return 200, {"state": NOT_RUNNING_STATE, "text": NOT_RUNNING}

    def _daemon_down(self) -> Reply:
        rc, out = self.ports.lms("daemon", "down", timeout=DAEMON_DOWN_TIMEOUT_S)
        if rc == self.ports.gate_rc:
            return 200, {"state": NOT_RUNNING_STATE, "text": NOT_RUNNING}
        if rc != 0:
            return 503, {"error": f"`lms daemon down` failed (rc={rc}): {out.strip()[-200:]}"}
        said = out.strip()[-200:]
        text = "LM Studio's headless daemon was taken down (`lms daemon down`)"
        return 200, {"state": DAEMON_DOWN, "text": text + (f": {said}" if said else "")}

    def _quit_app(self, home: str, exe: str, pids: list[int]) -> dict:
        """FR-34: the GPU reading, the local-only unload (LM Studio ends its engines itself),
        then the app's end (_end_app), then the GPU reading again; quit_answer's answer.
        Known limits, kept on purpose: an engine the app starts in the milliseconds between
        _end_app's /proc scan and its SIGTERM, by an app that then ends on SIGTERM, is not
        seen; and the "after" reading can be higher than the memory finally freed when the
        driver releases it a moment after the killed processes are gone."""
        before = self._vram_used()
        unloaded = self._unload_local()
        ended = self._end_app(exe, pids, backends_dir(home))
        after = self._vram_used() if before is not None else None
        return quit_answer(ended, unloaded, before, after)

    def _vram_used(self) -> int | None:
        """The GPU memory in use (MiB) from one bounded nvidia-smi query; None without one."""
        smi = lmstudio_locate._find_nvidia_smi(os.environ)   # H5's lookup, not a copy of it
        if smi is None:
            return None
        rc, out = lmstudio.run_cmd([smi, *VRAM_QUERY], VRAM_TIMEOUT_S)
        return parse_vram_used(out) if rc == 0 else None

    def _end_app(self, exe: str, pids: list[int], backends: str) -> dict:
        """SIGTERM the app's main processes, wait (for them, their engines and the API), then
        SIGKILL only those of them still running and their descendants, and any engine of
        theirs still running (EC-42, FR-34; kill_targets, kill_answer)."""
        engines = {pid: _started(pid)                 # FR-34: its engines, seen before SIGTERM
                   for pid in engine_processes(read_procs(), pids, backends, self.uid)}

        def is_app(pid: int) -> bool:
            return _still_app(pid, exe, self.uid)

        def is_ours(pid: int) -> bool:
            return is_app(pid) or (pid in engines
                                   and _still_engine(pid, engines[pid], backends, self.uid))

        sent = _signal(pids, is_app, force=False)
        if not sent:
            return {"state": NOT_RUNNING_STATE, "text": "LM Studio had already exited"}
        began = time.monotonic()
        # an engine's exe is never the app's, so `sent` and `engines` never share a pid
        if self._wait_gone(sent + list(engines), is_ours, self.quit_wait_s, api=True):
            return {"state": QUIT, "text": f"LM Studio quit: SIGTERM to pid {_pids(sent)}, ended "
                                           f"in {time.monotonic() - began:.1f} s"}
        alive = [pid for pid in sent if is_app(pid)]
        targets = self._leftovers(alive, exe, backends, engines, is_ours)
        return self._kill_leftovers(sent, alive, targets, is_ours)

    def _leftovers(self, alive: list[int], exe: str, backends: str,
                   engines: dict[int, int | None], is_ours: Callable[[int], bool]) -> list[int]:
        """The SIGKILL set after the wait, from a fresh /proc scan: kill_targets over the app
        pids still `alive`, then each engine seen before the SIGTERM that `is_ours` still
        holds for. An engine first seen now (a descendant of a live app pid) joins `engines`
        with its start time, so `is_ours` accepts it at the signal."""
        procs = read_procs()
        for pid in engine_processes(procs, alive, backends, self.uid):
            engines.setdefault(pid, _started(pid))
        targets = kill_targets(procs, alive, exe, self.uid, backends)
        return targets + [pid for pid in engines if pid not in targets and is_ours(pid)]

    def _kill_leftovers(self, sent: list[int], alive: list[int], targets: list[int],
                        is_ours: Callable[[int], bool]) -> dict:
        """After the SIGTERM wait: SIGKILL `targets` (the app pids still `alive`, their
        descendants and engines, and any engine of theirs still running), wait up to
        KILL_SETTLE_S for them to go so their GPU memory is freed before it is read again, and
        answer (kill_answer), naming as `left` any target still ours after that wait (the
        SIGKILL did not end it, or could not be sent). No target left: the app and its engines
        ended, and another LM Studio process serves the API."""
        if not targets:
            return {"state": QUIT, "text": f"LM Studio's app ended (SIGTERM to pid "
                                           f"{_pids(sent)}), but its API still answers after "
                                           f"{self.quit_wait_s:g} s: another LM Studio process "
                                           "serves it"}
        killed = _signal(targets, is_ours, force=True)
        settled = self._wait_gone(targets, is_ours, KILL_SETTLE_S, api=False)
        left = [] if settled else [pid for pid in targets if is_ours(pid)]
        return kill_answer(sent, killed, self.quit_wait_s, app_ended=not alive, left=left)

    def _wait_gone(self, pids: list[int], still: Callable[[int], bool], wait_s: float,
                   api: bool) -> bool:
        """True once `still` holds for none of `pids` and, with `api`, LM Studio's API no
        longer answers, within `wait_s`."""
        deadline = time.monotonic() + wait_s
        while True:
            alive = any(still(pid) for pid in pids)
            if not alive and not (api and self.ports.api_up()):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(POLL_S)
