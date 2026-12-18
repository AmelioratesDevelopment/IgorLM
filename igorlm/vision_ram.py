"""vision_ram — may this host start IgorLM's own CPU vision engine now? (bug_vision_cpu_host_ram
Phase 1: FR-1..FR-3, FR-5..FR-10; user decisions 2026-12-09).

WHY THIS EXISTS. When nothing else serves vision, IgorLM starts its own llama-server on the
CPU (server._ensure_own_vision), and nothing checked host RAM first. On the laptop, VSWAP-0
(2026-12-09, three runs) measured that engine's peak resident memory at 8067, 8075 and
8124 MiB. On a shared host, swap was found nearly full while that engine was resident beside
other large processes; that it caused the shortage is NOT confirmed. So before every start
(never for an engine already running: the user's rule is never to stop or refuse a running
engine for memory) the daemon asks this module, and a start that does not fit is refused
loudly instead of pushing the host into swap.

The rule is the bench's begin rule (bench_host.host_rows: the reserve row and the swap row),
judged here with no PSI row (a stall reading is contention, not shortage; user decision
2026-11-29) and nothing credited back. Only a known shortage counts: a meminfo text without
MemAvailable is UNREAD, and the start is allowed (fail-open, OD-4).

    need_setting(raw) -> NeedSetting       the IGORLM_VISION_RAM_MB override, read per check
    verdict(meminfo_text, need) -> Verdict FITS / SHORT / UNREAD / OFF with the numbers
    refusal_text() / detail_text() / doctor_line() / state_block()   one formatter per surface
    record() / standing()                  the daemon's record of the last refusal, and when
                                           it still stands

verdict() is the one call swap mode's CPU fallback makes, unchanged (FR-9). This module is
placement's sibling, not part of it: vision_placement decides WHERE vision runs, this decides
WHETHER the CPU engine may start. Stdlib and bench_host only; it reads no file (the daemon
reads the meminfo text and passes it in).
"""
from __future__ import annotations

import re
from typing import NamedTuple

from igorlm import bench_host

ENV = "IGORLM_VISION_RAM_MB"
# OD-1 (user decision 2026-12-09): VSWAP-0's peak VmHWM, 8124 MiB at its highest, rounded up to
# the next 512 MiB. Conservative: VmHWM also counts the up to 2382 MiB of mmap'd weights that
# MemAvailable already holds as page cache, which acts as margin. The bench's CPU-vision
# estimate is the same constant (OD-6 (a), FR-12, Task 1.3).
NEED_MIB_DEFAULT = bench_host.VISION_MIB
KIND = "HostMemoryLow"                   # describe_image's failure kind for a refusal
FITS, SHORT, UNREAD, OFF = "fits", "short", "unread", "off"
DOCTOR_LABEL = "host RAM   : "           # doctor's label, the width of `placement  : `
DETAIL_PREFIX = "CPU vision engine not started: "
UNREAD_DETAIL = "host RAM not readable: check skipped"
_WHOLE_MIB = re.compile(r"[0-9]+")


class NeedSetting(NamedTuple):
    """The need in force (need_setting()).

    Attributes:
        need: The MiB a start needs; None: the check is off.
        override: True when IGORLM_VISION_RAM_MB set it (a value or `off`).
        note: "" or the sentence naming an invalid value (the default is then in force).
    """
    need: int | None
    override: bool
    note: str


def need_setting(raw: str | None) -> NeedSetting:
    """IGORLM_VISION_RAM_MB's value as a need (FR-5): unset or blank: the default; a positive
    whole number of MiB: that need; `off` in any case: the check off; anything else: the
    default, with a note naming the bad value (doctor shows it)."""
    value = (raw or "").strip()
    if not value:
        return NeedSetting(NEED_MIB_DEFAULT, False, "")
    if value.lower() == OFF:
        return NeedSetting(None, True, "")
    if _WHOLE_MIB.fullmatch(value) and int(value) > 0:
        return NeedSetting(int(value), True, "")
    return NeedSetting(NEED_MIB_DEFAULT, False,
                       f"{ENV}={raw!r} is not a positive whole number of MiB or `off`: the "
                       f"default {NEED_MIB_DEFAULT} MiB is used")


class Verdict(NamedTuple):
    """Whether the CPU vision engine may start now, and the numbers (MiB) it was judged on.

    Attributes:
        ok: The start may go ahead (FITS, UNREAD or OFF).
        code: FITS, SHORT, UNREAD (no MemAvailable read: fail-open) or OFF (check off).
        need: The need judged; None when the check is off.
        available: MemAvailable, or None (UNREAD, OFF).
        total: MemTotal, or None.
        reserve: The reserve kept free (bench_host.reserve_mib), or None (UNREAD, OFF).
        swap_total: SwapTotal, or None.
        swap_free: SwapFree, or None.
        rows: The failing rows (bench_host.ROW_RESERVE, ROW_SWAP); empty unless SHORT.
        left: What MemAvailable keeps after the need (bench_host.HostRows.left), or None.
        swap_need: What a nearly gone swap asks for (HostRows.swap_need), or None.
    """
    ok: bool
    code: str
    need: int | None
    available: int | None = None
    total: int | None = None
    reserve: int | None = None
    swap_total: int | None = None
    swap_free: int | None = None
    rows: tuple[str, ...] = ()
    left: int | None = None
    swap_need: int | None = None


def verdict(meminfo_text: str | None, need: int | None) -> Verdict:
    """FR-1, FR-2, FR-6: the start decision over a meminfo text (the kernel's `Key:  N kB`
    lines) and the need in MiB (None: the check is off). Refused when what MemAvailable keeps
    after the need is under the reserve, or when swap is nearly gone and MemAvailable is under
    twice the need."""
    if need is None:
        return Verdict(True, OFF, None)
    room = bench_host.host_room(meminfo_text, None, 0)
    if room is None:
        return Verdict(True, UNREAD, need)
    rule = bench_host.host_rows(room, need)
    return Verdict(not rule.rows, SHORT if rule.rows else FITS, need, room.available,
                   room.total, room.reserve, room.swap_total, room.swap_free, rule.rows,
                   rule.left, rule.swap_need)


def clauses(v: Verdict) -> list[str]:
    """Each failing row of a SHORT verdict as a clause naming its numbers."""
    out = []
    if bench_host.ROW_RESERVE in v.rows:
        out.append(f"{v.available} MiB available - {v.need} MiB needed leaves "
                   f"{v.left} MiB, under the {v.reserve} MiB reserve "
                   f"({bench_host.reserve_words(v.total)})")
    if bench_host.ROW_SWAP in v.rows:
        out.append(f"only {v.swap_free} MiB of {v.swap_total} MiB swap is free and "
                   f"{v.available} MiB available is under twice the need "
                   f"({v.swap_need} MiB)")
    return out


def detail_text(v: Verdict) -> str:
    """The resolver detail (FR-10, FR-6; journal, doctor's NOT LOADED line, repair output):
    "CPU vision engine not started: <clauses>" for a refusal, UNREAD_DETAIL when meminfo was
    not readable, "" otherwise. One line."""
    if v.code == SHORT:
        return DETAIL_PREFIX + "; ".join(clauses(v))
    return UNREAD_DETAIL if v.code == UNREAD else ""


def refusal_text(v: Verdict) -> str:
    """describe_image's fail-loud text for a refusal (FR-3): the numbers, the swap when it is
    configured, the risk and what to do. It never says "retry shortly" (nothing changes by
    waiting) and never names the override (an agent reading it is not invited to switch the
    guard off)."""
    extras = []                          # the numbers the failing clauses do not already name
    if bench_host.ROW_RESERVE not in v.rows:
        extras.append(f"{v.reserve} MiB is kept in reserve")
    if v.swap_total and bench_host.ROW_SWAP not in v.rows:
        extras.append(f"{v.swap_free} of {v.swap_total} MiB swap free")
    tail = f" ({'; '.join(extras)})" if extras else ""
    risk = "push this machine into swap" if v.swap_total else "run this machine out of memory"
    return (f"IGORLM ERROR: host memory low — IgorLM did not start its CPU vision engine, "
            f"which needs about {v.need} MiB of host RAM: {'; '.join(clauses(v))}{tail}. "
            f"Starting it could {risk}: close large programs and try again, or do the work "
            "yourself instead.")


def _doctor_body(v: Verdict, running: bool) -> str:
    """The verdict part of doctor's line; while the engine runs it speaks of a new start."""
    if v.code == OFF:
        return f"check off ({ENV}=off): the CPU vision engine starts without it"
    if v.code == UNREAD:
        return "not readable: check skipped"
    start = "a new start " if running else ""
    if v.code == SHORT:
        return f"{start}would be refused: " + "; ".join(clauses(v))
    fits = "would be allowed" if running else "can start the CPU vision engine"
    return (f"{start}{fits}: needs {v.need} MiB + {v.reserve} MiB reserve, "
            f"{v.available} MiB available")


def doctor_line(v: Verdict, running: bool = False, setting: NeedSetting | None = None) -> str:
    """doctor's host RAM line (FR-7, without its indent): the verdict a start would get now,
    "running: never stopped for memory" first while the engine is up, the override in force and
    any invalid value. Display only: doctor never starts or stops anything because of it."""
    line = DOCTOR_LABEL + ("CPU vision engine running: never stopped for memory; "
                           if running else "") + _doctor_body(v, running)
    if setting is not None and setting.override and setting.need is not None:
        line += f" ({ENV}={setting.need})"
    if setting is not None and setting.note:
        line += f"; {setting.note}"
    return line


def state_block(v: Verdict, at: float) -> dict | None:
    """A refusal as the dashboard shows it (FR-8); None for anything else (nothing to show)."""
    if v.code != SHORT:
        return None
    return {"refused": True, "code": v.code, "available_mib": v.available,
            "need_mib": v.need, "reserve_mib": v.reserve, "swap_total_mib": v.swap_total,
            "swap_free_mib": v.swap_free, "text": detail_text(v), "at": at}


def record(v: Verdict, at: float) -> dict | None:
    """The daemon's record of a start attempt: the refusal and when, or None when the start
    was allowed (which clears an earlier refusal: a refusal is never cached, FR-4)."""
    return {"verdict": v, "at": at} if v.code == SHORT else None


def standing(rec: dict | None, state: dict) -> dict | None:
    """`rec` while its refusal stands, else None: the vision resolution `state` ({"state",
    "detail"}) is still the failure that refusal produced (its detail ends with the refusal's;
    the bench worker prefixes its own words). A later resolution that served vision, or failed
    for another reason, ends it. describe_image's text, the dashboard and the stand-in note
    all read the record through this one rule."""
    if rec is None or state.get("state") != "failed":
        return None
    return rec if str(state.get("detail") or "").endswith(detail_text(rec["verdict"])) else None
