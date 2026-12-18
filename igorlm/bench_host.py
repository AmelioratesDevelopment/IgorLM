"""The bench's host-memory rules (bug_bench_host_ram_and_dead_session Phase 2: FR-7, FR-8,
FR-9's report line, FR-10's estimate; user decisions OD-2, OD-6, OD-7, 2026-11-27).

WHY THIS EXISTS. A bench campaign on a 62 GB laptop added about 15 GB of host RAM that nothing
sized (LM Studio's host prompt cache, a second CPU vision engine, the stage) onto a host with
about 16 GB available and its swap full, and the kernel's OOM killer ended the session's
engine mid-run. Begin checked only GPU memory; nothing watched host memory during the run.

  host_room() / host_problem()   FR-8, begin's row (both LM Studio roles): the run must fit
                                 beside what stays, keeping a reserve; a full swap needs twice
                                 the need; a host already under memory pressure refuses
  host_rows()                    that rule as data (which rows fail, with their numbers), its
                                 one site: host_problems() words it for the bench, vision_ram
                                 for IgorLM's own CPU vision engine (bug_vision_cpu_host_ram)
  host_note()                    begin's notice when it fits: the numbers it used
  estimate_need() / measured_need()  FR-10: what the run adds to host RAM, measured in a valid
                                 run of the entry (engine RSS peak, its CPU vision engine) or
                                 estimated from the entry (until such a run exists)
  guard_problem() / MemoryGuard  FR-7, the mid-run guard on the sampler's 1 Hz ticks: MemAvailable
                                 under its floor, or PSI `full avg10` over its threshold WHILE
                                 memory is short (short_memory()), for GUARD_SAMPLES ticks in a
                                 row stops the run; PSI over the threshold with memory not short
                                 is only a warning, recorded in the run
                                 (bug_bench_guard_stall_without_shortage, user decision
                                 2026-11-29: a stall reading is contention, not shortage)
  swap_nearly_gone()             the one "swap nearly gone" test begin's swap row and the guard
                                 share
  report_lines() / unofficial()  FR-9's report line and OD-6's override as a fact and an
                                 unofficial reason

The thresholds are OD-2's (constants below). Every function here is pure over /proc texts and
run documents (NFR-3), stdlib only, and never asks LM Studio anything (NFR-5).
"""
from __future__ import annotations

import re
import threading
from collections.abc import Mapping
from typing import Any, NamedTuple

KIB_PER_MIB = 1024
BYTES_PER_MIB = 1024 * 1024
# OD-2, begin (FR-8)
RESERVE_FLOOR_MIB = 2048                 # the reserve kept free: max(2 GiB, 5 % of MemTotal)
RESERVE_SHARE = 0.05
SWAP_FLOOR_MIB = 512                     # SwapFree under this counts as a full swap ...
SWAP_NEED_FACTOR = 2                     # ... which then needs twice the need available (the
                                         # guard: twice the reserve, OD-1 (a) of
                                         # bug_bench_guard_stall_without_shortage)
PSI_SOME_AVG60_MAX = 10.0                # PSI `some avg60` over this refuses
# OD-2, the guard (FR-7; its PSI clause per bug_bench_guard_stall_without_shortage FR-1)
GUARD_FLOOR_MIB = 1024                   # MemAvailable under max(1 GiB, 3 % of MemTotal) ...
GUARD_SHARE = 0.03
PSI_FULL_AVG10_MAX = 5.0                 # ... or PSI `full avg10` over this while memory is
                                         # short (alone: a warning, never a stop) ...
GUARD_SAMPLES = 3                        # ... for this many 1 Hz samples in a row
# FR-10's estimate (Task 2.2, Register 2.2): used until a valid run measured the entry
PROMPT_CACHE_MIB = 8192                  # LM Studio's host prompt cache cap (until spike V-2)
VISION_MIB = 8192                        # an IgorLM CPU vision engine (the stage's own, and
                                         # the daemon's: vision_ram.NEED_MIB_DEFAULT is this
                                         # constant). VSWAP-0's measured peak, 8124 MiB, rounded
                                         # up (bug_vision_cpu_host_ram OD-1, OD-6 (a))
HARNESS_MIB = 1536                       # the bench harness, its worker and its balancer
GPU_MAX_HOST_SHARE = 0.10                # `gpu: max` still keeps about this much of the file
CREDIT_UNLOAD = "unload"                 # HostRoom.credit: a swap unloads the chat model
CREDIT_LOADED = "loaded"                 # X already loaded (EC-8, M1)
CREDIT_WORDS = {CREDIT_UNLOAD: "freed by the unload",          # how the texts name `freed`
                CREDIT_LOADED: "already held by the loaded model"}
PRESSURE = "host memory pressure"        # the guard's reason starts with this
CHECK_OFF = "host memory check off"      # OD-6's unofficial reason
OVERRIDE = "--host-memory-check off"


# ---- parsers ------------------------------------------------------------------------------
def meminfo_kib(text: str | None, key: str) -> int | None:
    """`key`'s kB value in a /proc/meminfo text, or None."""
    m = re.search(rf"^{key}:\s+(\d+)\s*kB", text or "", re.M)
    return int(m.group(1)) if m else None


def meminfo_mib(text: str | None, key: str) -> int | None:
    """`key`'s value in MiB in a /proc/meminfo text, or None."""
    kib = meminfo_kib(text, key)
    return None if kib is None else kib // KIB_PER_MIB


def used_mib(text: str | None) -> int | None:
    """MemTotal - MemAvailable in MiB, or None when either is missing."""
    total, avail = meminfo_kib(text, "MemTotal"), meminfo_kib(text, "MemAvailable")
    return None if total is None or avail is None else (total - avail) // KIB_PER_MIB


def psi_value(text: str | None, kind: str, window: str) -> float | None:
    """A /proc/pressure/memory value: `kind` "some" or "full", `window` "avg10", "avg60" or
    "avg300"; None when the text lacks it (no PSI in this kernel, EC-5)."""
    m = re.search(rf"^{kind}\b.*?\b{window}=(\d+(?:\.\d+)?)", text or "", re.M)
    return float(m.group(1)) if m else None


def status_mib(text: str | None, key: str = "VmRSS") -> int | None:
    """A /proc/<pid>/status value (VmRSS, VmHWM, RssAnon) in MiB, or None (a kernel thread has
    none). Same `Key:  N kB` lines as /proc/meminfo."""
    return meminfo_mib(text, key)


def reserve_mib(total: int | None) -> int:
    """OD-2's begin reserve: max(2 GiB, 5 % of MemTotal)."""
    return max(RESERVE_FLOOR_MIB, int((total or 0) * RESERVE_SHARE))


def guard_floor_mib(total: int | None) -> int:
    """OD-2's guard floor: max(1 GiB, 3 % of MemTotal)."""
    return max(GUARD_FLOOR_MIB, int((total or 0) * GUARD_SHARE))


def swap_nearly_gone(swap_total: int | None, swap_free: int | None) -> bool:
    """Swap is configured and less than SWAP_FLOOR_MIB of it is free (FR-3 of
    bug_bench_guard_stall_without_shortage: begin's swap row and the guard share this test). A
    swapless host, or one whose swap was not read, never meets it."""
    return bool(swap_total) and swap_free is not None and swap_free < SWAP_FLOOR_MIB


def _share_words(floor: str, share: float, total: int | None) -> str:
    """"max(2 GiB, 5 % of 62430 MiB)", or just "2 GiB" without MemTotal."""
    return f"max({floor}, {share * 100:g} % of {total} MiB)" if total else floor


# ---- begin's row (FR-8) -------------------------------------------------------------------
class HostRoom(NamedTuple):
    """The host's memory at begin, in MiB (host_room()).

    Attributes:
        total: MemTotal, or None.
        available: MemAvailable.
        swap_total: SwapTotal, or None (not read).
        swap_free: SwapFree, or None (not read).
        psi_some_avg60: PSI `some avg60`, or None (not readable, EC-5).
        freed: The memory credited back: what the session's unload frees (the engines of the
            instances it unloads), or, when X is already loaded, what X's engine already holds
            (user decision M1, EC-8: only the difference must fit).
        credit: Where `freed` comes from, a code (CREDIT_UNLOAD or CREDIT_LOADED); the
            refusal and the note name it with CREDIT_WORDS.
    """
    total: int | None
    available: int
    swap_total: int | None
    swap_free: int | None
    psi_some_avg60: float | None
    freed: int
    credit: str = CREDIT_UNLOAD

    @property
    def after(self) -> int:
        """MemAvailable with `freed` credited back (after the unload, or counting what the
        loaded X already holds)."""
        return self.available + self.freed

    @property
    def reserve(self) -> int:
        """The reserve begin keeps free (OD-2)."""
        return reserve_mib(self.total)


def host_room(meminfo: str | None, psi: str | None, freed_mib: int | None,
              credit: str = CREDIT_UNLOAD) -> HostRoom | None:
    """The host's memory from a /proc/meminfo and a /proc/pressure/memory text and the memory
    credited back (`credit` names it); None without MemAvailable (then begin has no host
    row)."""
    available = meminfo_mib(meminfo, "MemAvailable")
    if available is None:
        return None
    return HostRoom(meminfo_mib(meminfo, "MemTotal"), available,
                    meminfo_mib(meminfo, "SwapTotal"), meminfo_mib(meminfo, "SwapFree"),
                    psi_value(psi, "some", "avg60"), max(0, freed_mib or 0), credit)


class HostNeed(NamedTuple):
    """What a bench run adds to host RAM, in MiB, and where the number comes from.

    Attributes:
        mib: The MiB the run needs.
        run_id: The valid bench run it was measured in; None: estimated.
        parts: The terms it adds up, as the refusal and the begin note name them.
    """
    mib: int
    run_id: str | None = None
    parts: tuple[str, ...] = ()

    @property
    def source(self) -> str:
        """"measured in bench run <id>: a + b" or "estimated: a + b"."""
        terms = " + ".join(self.parts) or f"{self.mib} MiB"
        if self.run_id:
            return f"measured in bench run {self.run_id}: {terms}"
        return f"estimated: {terms}"


def _file_mib(entry: Mapping) -> int:
    """The MiB of the files `entry` pins (their catalog sizes)."""
    sizes = [pin.get("size") for pin in entry.get("files") or () if isinstance(pin, Mapping)]
    return sum(s for s in sizes if isinstance(s, int) and not isinstance(s, bool)) \
        // BYTES_PER_MIB


def _cpu_weights_mib(entry: Mapping) -> int:
    """The part of the weights that stays in host RAM: `gpu: max` about GPU_MAX_HOST_SHARE of
    the file, a ratio r the file x (1 - r), `off` (or no pin) the whole file."""
    size, gpu = _file_mib(entry), (entry.get("load") or {}).get("gpu")
    if gpu == "max":
        return int(size * GPU_MAX_HOST_SHARE)
    if isinstance(gpu, (int, float)) and not isinstance(gpu, bool) and 0 <= gpu <= 1:
        return int(size * (1 - gpu))
    return size


def estimate_need(entry: Mapping, vision: bool = True) -> HostNeed:
    """FR-10's estimate for an entry no valid run has measured on this host (Task 2.2): the
    prompt cache cap + the CPU-resident weights + the stage's CPU vision engine (when the run
    will run describe_image) + the harness allowance. The stage is on disk (OD-5), so it adds
    no term."""
    terms = [(PROMPT_CACHE_MIB, "prompt cache"), (_cpu_weights_mib(entry), "CPU-resident weights")]
    if vision:
        terms.append((VISION_MIB, "CPU vision engine"))
    terms.append((HARNESS_MIB, "harness allowance"))
    return HostNeed(sum(m for m, _ in terms), None, tuple(f"{m} MiB {w}" for m, w in terms))


def _mib_value(value: Any) -> int | None:
    """A positive MiB count of a stored record, or None (absent or damaged)."""
    ok = isinstance(value, int) and not isinstance(value, bool) and value > 0
    return value if ok else None


def engine_measured(host: Mapping) -> bool:
    """A run's host block measured its engine's RSS peak (FR-10 can size from it)."""
    return _mib_value(host.get("engine_rss_peak_mib")) is not None


def measured_need(host: Any, run_id: str, vision: bool = True) -> HostNeed | None:
    """FR-10 from a valid run's `sampler.host` block: its engine RSS peak + its CPU vision
    engine (the estimate's term when that run did not run describe_image, EC-13; nothing when
    this run will not) + the harness allowance; None when the block measured no engine."""
    if not isinstance(host, Mapping):
        return None
    engine = _mib_value(host.get("engine_rss_peak_mib"))
    if engine is None:
        return None
    parts, total = [f"{engine} MiB engine RSS peak"], engine
    if vision:
        seen = _mib_value(host.get("vision_rss_peak_mib"))
        parts.append(f"{seen} MiB CPU vision engine" if seen
                     else f"{VISION_MIB} MiB CPU vision engine (estimated)")
        total += seen or VISION_MIB
    parts.append(f"{HARNESS_MIB} MiB harness allowance")
    return HostNeed(total + HARNESS_MIB, run_id, tuple(parts))


ROW_RESERVE = "reserve"                  # HostRows.rows: what is left is under the reserve
ROW_SWAP = "swap"                        # swap nearly gone and under SWAP_NEED_FACTOR x need
ROW_PSI = "psi"                          # PSI `some avg60` over PSI_SOME_AVG60_MAX


class HostRows(NamedTuple):
    """FR-8's rule as data: which of begin's rows fail for `need` MiB beside `room`
    (host_rows()). The rule has this one site; each consumer words the rows itself
    (host_problems() for the bench, vision_ram for IgorLM's own CPU vision engine, which
    reads no PSI and so never meets ROW_PSI).

    Attributes:
        room: The host's memory the rows were judged on.
        need: The MiB that must fit.
        rows: The failing rows (ROW_RESERVE, ROW_SWAP, ROW_PSI), in that order; empty: fits.
    """
    room: HostRoom
    need: int
    rows: tuple[str, ...]

    @property
    def left(self) -> int:
        """What MemAvailable keeps once `need` is placed (with the room's credit)."""
        return self.room.after - self.need

    @property
    def swap_need(self) -> int:
        """The room a nearly gone swap asks for: SWAP_NEED_FACTOR times the need."""
        return SWAP_NEED_FACTOR * self.need


def host_rows(room: HostRoom, need_mib: int) -> HostRows:
    """FR-8's rows (OD-2) for `need_mib` beside `room`: the reserve row, the swap row (swap
    nearly gone and less than twice the need available) and the PSI row (when PSI was read)."""
    rows = []
    if room.after - need_mib < room.reserve:
        rows.append(ROW_RESERVE)
    if (swap_nearly_gone(room.swap_total, room.swap_free)
            and room.after < SWAP_NEED_FACTOR * need_mib):
        rows.append(ROW_SWAP)
    psi = room.psi_some_avg60
    if psi is not None and psi > PSI_SOME_AVG60_MAX:
        rows.append(ROW_PSI)
    return HostRows(room, need_mib, tuple(rows))


def reserve_words(total: int | None) -> str:
    """How the reserve is derived, for a text: "max(2 GiB, 5 % of 62430 MiB)", or "2 GiB"
    without MemTotal."""
    return _share_words("2 GiB", RESERVE_SHARE, total)


def _bench_clause(rule: HostRows, row: str) -> str:
    """One failing row of `rule` in the bench's wording (begin's refusal)."""
    room = rule.room
    if row == ROW_RESERVE:
        return (f"{room.available} MiB available + {room.freed} MiB "
                f"{CREDIT_WORDS[room.credit]} - "
                f"{rule.need} MiB leaves {rule.left} MiB, under the {room.reserve} MiB reserve "
                f"({reserve_words(room.total)})")
    if row == ROW_SWAP:
        return (f"only {room.swap_free} MiB of {room.swap_total} MiB swap is free and "
                f"{room.after} MiB is under twice the need ({rule.swap_need} MiB)")
    return (f"memory pressure is already high (PSI some avg60 {room.psi_some_avg60:.2f}, over "
            f"{PSI_SOME_AVG60_MAX:g})")


def host_problems(room: HostRoom, need: HostNeed) -> list[str]:
    """Each of FR-8's rows that fails, as a clause naming its numbers (OD-2)."""
    rule = host_rows(room, need.mib)
    return [_bench_clause(rule, row) for row in rule.rows]


def host_problem(room: HostRoom, need: HostNeed, entry_id: str) -> str:
    """FR-8's refusal naming the numbers and where the need comes from, or "" when it fits."""
    problems = host_problems(room, need)
    if not problems:
        return ""
    return (f"{entry_id} needs about {need.mib} MiB of host RAM ({need.source}), but this "
            f"machine cannot hold it beside what stays: {'; '.join(problems)}. Close programs "
            f"or free swap first, or run with {OVERRIDE} (the run is then unofficial)")


def host_note(room: HostRoom, need: HostNeed, entry_id: str) -> str:
    """Begin's note when the run fits: the numbers the row used, and EC-5's note when PSI is
    not readable."""
    counted = ("after the unload" if room.credit == CREDIT_UNLOAD
               else f"counting the {room.freed} MiB {CREDIT_WORDS[room.credit]}")
    note = (f"{entry_id} needs about {need.mib} MiB of host RAM ({need.source}); "
            f"{room.after} MiB is available {counted}, {room.reserve} MiB is kept in reserve.")
    if room.psi_some_avg60 is None:
        note += " Memory pressure not readable: the PSI check was skipped."
    return note


def check_off_note() -> str:
    """Begin's note when OD-6's override skipped the row."""
    return f"The host memory check is off ({OVERRIDE}): the run is unofficial."


# ---- the mid-run guard (FR-7; bug_bench_guard_stall_without_shortage) ---------------------
def psi_full_over(psi: str | None) -> float | None:
    """PSI `full avg10` when it is over PSI_FULL_AVG10_MAX, else None (also when unread)."""
    full = psi_value(psi, "full", "avg10")
    return full if full is not None and full > PSI_FULL_AVG10_MAX else None


def short_memory(meminfo: str | None) -> str:
    """The clause saying memory is short, or "" (bug_bench_guard_stall_without_shortage FR-1,
    OD-1 (a)): MemAvailable under begin's reserve, or swap nearly gone while MemAvailable is
    under SWAP_NEED_FACTOR times the reserve. MemAvailable unread is not short (NFR-4: only a
    known shortage counts)."""
    total, available = meminfo_mib(meminfo, "MemTotal"), meminfo_mib(meminfo, "MemAvailable")
    if available is None:
        return ""
    reserve = reserve_mib(total)
    if available < reserve:
        return (f"MemAvailable {available} MiB is under the {reserve} MiB reserve "
                f"({reserve_words(total)})")
    swap_total, swap_free = meminfo_mib(meminfo, "SwapTotal"), meminfo_mib(meminfo, "SwapFree")
    tight = SWAP_NEED_FACTOR * reserve
    if swap_nearly_gone(swap_total, swap_free) and available < tight:
        return (f"only {swap_free} MiB of {swap_total} MiB swap is free and MemAvailable "
                f"{available} MiB is under {tight} MiB (twice the reserve)")
    return ""


def guard_problem(meminfo: str | None, psi: str | None) -> str:
    """One sample's breach, or "": MemAvailable under the guard's floor (alone), or PSI `full
    avg10` over its threshold while memory is short (short_memory()). PSI alone is no breach
    (bug_bench_guard_stall_without_shortage FR-1), and nothing read is no breach: the guard can
    only stop a run on what it saw."""
    total, available = meminfo_mib(meminfo, "MemTotal"), meminfo_mib(meminfo, "MemAvailable")
    floor = guard_floor_mib(total)
    if available is not None and available < floor:
        return (f"MemAvailable {available} MiB is under the {floor} MiB floor "
                f"({_share_words('1 GiB', GUARD_SHARE, total)})")
    full = psi_full_over(psi)
    if full is not None and (short := short_memory(meminfo)):
        return f"PSI full avg10 {full:.2f} is over {PSI_FULL_AVG10_MAX:g} while {short}"
    return ""


def _swap_words(meminfo: str | None) -> str:
    """"swap free 3702 of 8192 MiB", "no swap" or "swap not read"."""
    swap_total, swap_free = meminfo_mib(meminfo, "SwapTotal"), meminfo_mib(meminfo, "SwapFree")
    if swap_total is None or swap_free is None:
        return "swap not read"
    return f"swap free {swap_free} of {swap_total} MiB" if swap_total else "no swap"


def stall_warning(meminfo: str | None, full: float, samples: int) -> str:
    """The warning for a PSI streak with memory not short (bug_bench_guard_stall_without_shortage
    FR-4), naming the sample's numbers; it never claims "not short" for an unread MemAvailable."""
    head = (f"PSI full avg10 {full:.2f} was over {PSI_FULL_AVG10_MAX:g} for {samples} samples "
            f"in a row while ")
    available = meminfo_mib(meminfo, "MemAvailable")
    if available is None:
        return head + "MemAvailable was not read: the run went on"
    reserve = reserve_mib(meminfo_mib(meminfo, "MemTotal"))
    return (head + f"memory was not short (MemAvailable {available} MiB, reserve {reserve} MiB; "
            f"{_swap_words(meminfo)}): the run went on")


class MemoryGuard:
    """FR-7's trip wire: GUARD_SAMPLES breaching samples in a row trip it, and a trip is kept
    (the run stops once). observe() runs on the sampler's thread, tripped on the runner's.

    It also keeps bug_bench_guard_stall_without_shortage's warning (FR-4): the first time
    GUARD_SAMPLES samples in a row have PSI `full avg10` over its threshold without a trip, on a
    sample that is no breach, the warning names that sample; `psi_over` counts every sample
    over the threshold."""

    def __init__(self, samples: int = GUARD_SAMPLES) -> None:
        self._samples = samples
        self._streak = 0
        self._tripped = ""
        self._psi_streak = 0
        self._psi_over = 0
        self._warning = ""
        self._lock = threading.Lock()

    def observe(self, meminfo: str | None, psi: str | None) -> str:
        """Count one sample; the trip's reason once tripped, else ""."""
        why, full = guard_problem(meminfo, psi), psi_full_over(psi)
        with self._lock:
            if not self._tripped:
                self._streak = self._streak + 1 if why else 0
                if self._streak >= self._samples:
                    self._tripped = f"{PRESSURE}: {why} for {self._samples} samples in a row"
            self._note_psi(meminfo, full, why)
            return self._tripped

    def _note_psi(self, meminfo: str | None, full: float | None, why: str) -> None:
        """The PSI streak, count and first warning (the caller holds the lock)."""
        if full is None:
            self._psi_streak = 0
            return
        self._psi_streak += 1
        self._psi_over += 1
        if (self._psi_streak >= self._samples and not why and not self._tripped
                and not self._warning):
            self._warning = stall_warning(meminfo, full, self._samples)

    @property
    def tripped(self) -> str:
        """The trip's reason, or "" while the guard has not tripped."""
        with self._lock:
            return self._tripped

    @property
    def warning(self) -> str:
        """The first stall-without-shortage warning, or "" (none so far)."""
        with self._lock:
            return self._warning

    @property
    def psi_over(self) -> int:
        """How many samples had PSI `full avg10` over the threshold."""
        with self._lock:
            return self._psi_over

    def snapshot(self) -> tuple[str, int]:
        """(warning, psi_over) read together, so a run records a consistent pair."""
        with self._lock:
            return self._warning, self._psi_over


# ---- the report (FR-9, OD-6) --------------------------------------------------------------
def _mib_text(value: Any, sign: str = "") -> str:
    return "—" if not isinstance(value, int) or isinstance(value, bool) else f"{sign}{value:,} MiB"


def report_lines(run: Mapping) -> list[str]:
    """The report's host-memory line (a run that recorded one), the guard's stall warning
    when the run recorded one (bug_bench_guard_stall_without_shortage FR-5; an older run has no
    such field and prints no line) and OD-6's fact line."""
    host = (run.get("sampler") or {}).get("host") if isinstance(run.get("sampler"), Mapping) \
        else None
    lines = []
    if isinstance(host, Mapping):
        psi = host.get("psi_full_avg10_max")
        psi_ok = isinstance(psi, (int, float)) and not isinstance(psi, bool)
        lines.append(
            f"Host memory: engine RSS peak {_mib_text(host.get('engine_rss_peak_mib'))} (at "
            f"start {_mib_text(host.get('engine_rss_at_start_mib'))}) · CPU vision engine "
            f"{_mib_text(host.get('vision_rss_peak_mib'))} · system RAM "
            f"{_mib_text(host.get('system_ram_peak_delta_mib'), '+')} at peak · swap free min "
            f"{_mib_text(host.get('swap_free_min_mib'))} · PSI full avg10 max "
            f"{f'{psi:.2f}' if psi_ok else '—'}")
        warning = host.get("pressure_warning")
        if isinstance(warning, str) and warning:
            lines.append(f"Host memory warning: {warning}")
    if check_was_off(run):
        lines.append(f"Host memory check: off ({OVERRIDE}): begin did not check host RAM")
    return lines


def check_was_off(run: Mapping) -> bool:
    """The run was recorded with --host-memory-check off (OD-6)."""
    return run.get("host_memory_check") == "off"


def unofficial(run: Mapping) -> list[str]:
    """OD-6: a run whose begin skipped the host check is never an official record."""
    return [CHECK_OFF] if check_was_off(run) else []
