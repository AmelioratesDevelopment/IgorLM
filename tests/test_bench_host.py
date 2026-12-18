#!/usr/bin/env python3
"""Tests for igorlm/bench_host.py, the bench's host-memory rules
(bug_bench_host_ram_and_dead_session Phase 2: FR-7, FR-8, FR-9's report line, FR-10's
estimate; RT-08, RT-10, RT-11's arithmetic, RT-12's PSI row, RT-14's estimate; EC-5, EC-6,
EC-13; NFR-3, NFR-5).

  parsers    /proc/meminfo, /proc/pressure/memory and /proc/<pid>/status texts as data
  RT-08      the guard over meminfo/PSI texts: 3 samples with MemAvailable 900 MiB on a 62,430 MiB
             host stop; 2 low then 1 high do not; PSI `full avg10=12.18` x3 with 30,000 MiB
             available no longer stops: it is a warning (amended by
             bug_bench_guard_stall_without_shortage)
  RT-10      the begin row with this incident's numbers (MemAvailable 16,500 MiB, SwapFree 0,
             need 14,700, freed 0) refuses naming all three
  RT-11      the own role's freed chat engine (6,000 MiB) makes room on a swapless host; nothing
             freed refuses; a full swap still refuses (OD-2's swap row counts the room after the
             unload)
  M1         an entry already loaded is credited its resident memory (EC-8 restated)
  RT-12      PSI `some avg60=25.00` refuses; NFR-5: the module imports no LM Studio code
  RT-14      the estimate when no valid run measured X (cap 8,192 + 10 % of the file + 8,192 +
             1,536) and the measured need from a run's host block
  EC-5/EC-6  PSI not readable: the PSI row is skipped and the note says so; no swap: the swap
             row is skipped

bug_bench_guard_stall_without_shortage (user decisions 2026-11-29, OD-1 (a), OD-2 (a)): the
guard stops on PSI `full avg10` over 5 only while memory is short (MemAvailable under the
reserve, or swap nearly gone with MemAvailable under twice the reserve); PSI alone is a warning.
  RT-G1/G2   the two laptop runs' numbers (21,308 MiB available, swap free 3,702; 25,000 MiB
             available, swap free 0): no stop, a warning
  RT-G3/G4/G5  short by the reserve, by a gone swap, and on a swapless host: the stop texts
  RT-G6      swap_nearly_gone(), the one "swap nearly gone" test begin and the guard share
  RT-G7/G8   one streak for both breach kinds; the warning is the first streak's, and a later
             shortage still stops the run
  RT-G9      unread data never stops a run and never fabricates a warning (NFR-4)
  RT-G11     the report's warning line; a warning keeps the run valid and official (OD-2 (a))

MOCKING: none. Every input is a text or a dict.

Run: python3 tests/test_bench_host.py (from the repo root)
"""
import ast
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench_fixture as fx  # noqa: E402
try:
    from igorlm import bench_host as bh  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"bench_host not importable: {_exc}")
    bh = None
from igorlm import bench_validity as bv  # noqa: E402

ENTRY_ID = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
FILE_BYTES = 13211155424                       # the 172K entry's one file (12,599 MiB)


def meminfo(total, avail, swap_total=None, swap_free=None):
    """A /proc/meminfo text in MiB (the kernel writes kB)."""
    lines = [f"MemTotal:       {total * 1024} kB", "MemFree:          100000 kB",
             f"MemAvailable:   {avail * 1024} kB"]
    if swap_total is not None:
        lines += [f"SwapTotal:      {swap_total * 1024} kB",
                  f"SwapFree:       {swap_free * 1024} kB"]
    return "\n".join(lines) + "\n"


def psi(some60=0.0, full10=0.0):
    """A /proc/pressure/memory text."""
    return (f"some avg10=0.00 avg60={some60:.2f} avg300=0.00 total=1\n"
            f"full avg10={full10:.2f} avg60=0.00 avg300=0.00 total=1\n")


INCIDENT = meminfo(62430, 16500, swap_total=8192, swap_free=0)
SWAPLESS = meminfo(62430, 16500, swap_total=0, swap_free=0)


def entry(gpu="max", size=FILE_BYTES):
    return {"id": ENTRY_ID, "files": [{"path": "u/Q.gguf", "size": size, "sha256": "ab" * 32}],
            "load": {"context_length": 172032, "parallel": 1, "gpu": gpu}}


def t_the_parsers_read_proc_texts():
    text = meminfo(62430, 16500, swap_total=8192, swap_free=300)
    assert bh.meminfo_mib(text, "MemTotal") == 62430
    assert bh.meminfo_mib(text, "MemAvailable") == 16500
    assert bh.meminfo_mib(text, "SwapFree") == 300
    assert bh.meminfo_mib("garbage", "MemTotal") is None and bh.meminfo_mib(None, "X") is None
    assert bh.used_mib(text) == 62430 - 16500 and bh.used_mib("") is None
    p = psi(some60=25.0, full10=12.18)
    assert bh.psi_value(p, "some", "avg60") == 25.0
    assert bh.psi_value(p, "full", "avg10") == 12.18
    assert bh.psi_value(None, "full", "avg10") is None
    assert bh.psi_value("some avg10=x\n", "some", "avg10") is None, "malformed: not read"
    status = "Name:\tllama-server\nVmHWM:\t 10866688 kB\nVmRSS:\t 10000000 kB\n"
    assert bh.status_mib(status, "VmRSS") == 9765 and bh.status_mib(status, "VmHWM") == 10612
    assert bh.status_mib("Name:\tkthreadd\n", "VmRSS") is None, "a kernel thread has no VmRSS"


def rt08_the_guard_stops_after_three_bad_samples_in_a_row():
    low, high = meminfo(62430, 900), meminfo(62430, 30000)
    g = bh.MemoryGuard()
    assert g.observe(low, psi()) == "" and g.observe(low, psi()) == ""
    why = g.observe(low, psi())
    assert why == ("host memory pressure: MemAvailable 900 MiB is under the 1872 MiB floor "
                   "(max(1 GiB, 3 % of 62430 MiB)) for 3 samples in a row"), why
    assert g.tripped == why and g.observe(high, psi()) == why, "a trip is kept"
    g = bh.MemoryGuard()
    for text in (low, low, high):
        assert g.observe(text, psi()) == "", "2 low then 1 high: no stop"
    assert g.observe(low, psi()) == "" and g.tripped == "", "the streak starts again"
    g = bh.MemoryGuard()                   # amended (bug_bench_guard_stall_without_shortage)
    for _ in range(3):
        assert g.observe(high, psi(full10=12.18)) == "", "PSI alone, 30,000 MiB available"
    assert g.tripped == "" and g.warning.startswith(
        "PSI full avg10 12.18 was over 5 for 3 samples in a row while memory was not short"), \
        g.warning
    assert bh.guard_problem(high, psi(full10=5.0)) == "", "at the threshold: not over it"
    assert bh.guard_problem(high, None) == "", "PSI not readable (EC-5): MemAvailable decides"
    assert bh.guard_problem(None, None) == "", "nothing read: nothing to stop on"
    assert bh.guard_floor_mib(None) == 1024 and bh.guard_floor_mib(20000) == 1024


# ---- bug_bench_guard_stall_without_shortage: PSI stops only while memory is short ------------
RUN2 = meminfo(62430, 21308, swap_total=8192, swap_free=3702)     # laptop run 8924bc
SHORT = meminfo(62430, 3000, swap_total=8192, swap_free=4000)     # under the 3121 MiB reserve
FLOOR = meminfo(62430, 900)                                       # under the 1872 MiB floor
NOT_SHORT_PREFIX = "PSI full avg10 {p} was over 5 for 3 samples in a row while memory was not short"


def _observe(guard, text, pressure, times):
    """observe() `times` times; every return value."""
    return [guard.observe(text, pressure) for _ in range(times)]


def rt_g1_the_run2_stall_without_shortage_is_a_warning():
    """RT-G1: laptop run 8924bc's numbers (21,308 MiB available, 3,702 of 8,192 MiB swap free,
    PSI full avg10 7.06) never stop the run; the warning names them."""
    g = bh.MemoryGuard()
    assert _observe(g, RUN2, psi(full10=7.06), 5) == [""] * 5
    assert g.tripped == ""
    assert g.warning == (
        "PSI full avg10 7.06 was over 5 for 3 samples in a row while memory was not short "
        "(MemAvailable 21308 MiB, reserve 3121 MiB; swap free 3702 of 8192 MiB): the run went "
        "on"), g.warning
    assert g.psi_over == 5


def rt_g2_a_full_swap_with_plenty_of_ram_is_a_warning():
    """RT-G2 (OD-1 (a), EC-2): laptop run b336a1, swap free 0 but about 25,000 MiB available
    (over twice the reserve, 6,242 MiB): no stop, a warning."""
    g = bh.MemoryGuard()
    assert _observe(g, meminfo(62430, 25000, 8192, 0), psi(full10=9.17), 5) == [""] * 5
    assert g.tripped == ""
    assert g.warning.startswith(NOT_SHORT_PREFIX.format(p="9.17")), g.warning
    assert "swap free 0 of 8192 MiB" in g.warning, g.warning


def rt_g3_psi_while_under_the_reserve_stops():
    """RT-G3: PSI over 5 with MemAvailable under the reserve stops, naming the reserve; at the
    reserve exactly it is not short."""
    g = bh.MemoryGuard()
    got = _observe(g, SHORT, psi(full10=7.0), 3)
    assert got[:2] == ["", ""] and got[2] == (
        "host memory pressure: PSI full avg10 7.00 is over 5 while MemAvailable 3000 MiB is "
        "under the 3121 MiB reserve (max(2 GiB, 5 % of 62430 MiB)) for 3 samples in a row"), got
    g = bh.MemoryGuard()
    assert _observe(g, meminfo(62430, 3121, 8192, 4000), psi(full10=7.0), 3) == [""] * 3
    assert g.tripped == ""


def rt_g4_psi_with_swap_gone_and_ram_tight_stops():
    """RT-G4 (the 2026-11-27 shape): PSI over 5, swap nearly gone and MemAvailable under twice
    the reserve stops, naming the swap; at twice the reserve exactly it does not."""
    g = bh.MemoryGuard()
    got = _observe(g, meminfo(62430, 6000, 8192, 0), psi(full10=12.18), 3)
    assert got[2] == (
        "host memory pressure: PSI full avg10 12.18 is over 5 while only 0 MiB of 8192 MiB "
        "swap is free and MemAvailable 6000 MiB is under 6242 MiB (twice the reserve) for 3 "
        "samples in a row"), got
    g = bh.MemoryGuard()
    assert _observe(g, meminfo(62430, 6242, 8192, 0), psi(full10=12.18), 3) == [""] * 3


def rt_g5_a_swapless_host_is_short_only_under_the_reserve():
    """RT-G5 (EC-1): no swap is never "swap nearly gone": 5,000 MiB available does not stop,
    3,000 MiB (under the reserve) does."""
    g = bh.MemoryGuard()
    assert _observe(g, meminfo(62430, 5000, 0, 0), psi(full10=7.0), 3) == [""] * 3
    g = bh.MemoryGuard()
    got = _observe(g, meminfo(62430, 3000, 0, 0), psi(full10=7.0), 3)
    assert "while MemAvailable 3000 MiB is under the 3121 MiB reserve" in got[2], got


def rt_g6_one_swap_nearly_gone_test():
    """RT-G6 (FR-3, EC-3): swap_nearly_gone() is True only with swap configured and under
    SWAP_FLOOR_MIB free; begin's swap row still refuses the incident host the same way."""
    assert bh.swap_nearly_gone(0, 0) is False
    assert bh.swap_nearly_gone(None, None) is False
    assert bh.swap_nearly_gone(8192, 511) is True
    assert bh.swap_nearly_gone(8192, 512) is False
    assert bh.swap_nearly_gone(256, 256) is True, "a tiny swap is always nearly gone (EC-3)"
    assert bh.swap_nearly_gone(8192, None) is False, "SwapFree not read"
    why = bh.host_problem(bh.host_room(INCIDENT, None, 0), bh.HostNeed(14700), ENTRY_ID)
    assert ("only 0 MiB of 8192 MiB swap is free and 16500 MiB is under twice the need "
            "(29400 MiB)") in why, why


def rt_g7_both_breach_kinds_count_in_one_streak():
    """RT-G7 (FR-2): a floor sample, a PSI-while-short sample and a floor sample stop the run;
    a PSI sample with plenty available breaks a streak of PSI-while-short samples."""
    g = bh.MemoryGuard()
    assert g.observe(FLOOR, psi()) == "" and g.observe(SHORT, psi(full10=7.0)) == ""
    why = g.observe(FLOOR, psi())
    assert why.startswith("host memory pressure: MemAvailable 900 MiB is under the 1872 MiB "
                          "floor"), why
    g = bh.MemoryGuard()
    assert _observe(g, SHORT, psi(full10=7.0), 2) == ["", ""]
    assert g.observe(meminfo(62430, 30000), psi(full10=7.0)) == "", "not short: no breach"
    assert _observe(g, SHORT, psi(full10=7.0), 2) == ["", ""], "the streak started again"
    assert g.observe(SHORT, psi(full10=7.0)).startswith("host memory pressure: PSI full avg10")


def rt_g8_the_first_warning_is_kept_and_a_later_shortage_still_stops():
    """RT-G8 (FR-4, EC-5): the warning is the first streak's; psi_over counts every sample over
    5; a shortage after the warning still stops the run and the warning stays."""
    g = bh.MemoryGuard()
    _observe(g, RUN2, psi(full10=7.0), 3)
    first = g.warning
    assert first.startswith(NOT_SHORT_PREFIX.format(p="7.00")), first
    _observe(g, RUN2, psi(), 2)
    assert _observe(g, RUN2, psi(full10=9.0), 3) == [""] * 3
    assert g.warning == first and g.psi_over == 6, (g.warning, g.psi_over)
    assert g.snapshot() == (first, 6), "the pair a run records, read together"
    got = _observe(g, SHORT, psi(full10=7.0), 3)
    assert got[2].startswith("host memory pressure: PSI full avg10 7.00 is over 5 while "
                             "MemAvailable 3000 MiB"), got
    assert g.tripped == got[2] and g.warning == first


def rt_g9_unread_data_never_stops_a_run_or_makes_a_warning():
    """RT-G9 (NFR-4): MemAvailable unread is not short, so PSI 50 alone does not stop; PSI
    unread is no PSI clause and no warning."""
    g = bh.MemoryGuard()
    assert _observe(g, None, psi(full10=50.0), 3) == [""] * 3
    assert g.tripped == "" and "memory was not short" not in g.warning, g.warning
    g = bh.MemoryGuard()
    assert _observe(g, meminfo(62430, 3000), None, 3) == [""] * 3
    assert g.tripped == "" and g.warning == "" and g.psi_over == 0


def rt_g11_the_report_names_the_warning_and_the_run_stays_valid():
    """RT-G11 (FR-5, FR-6, OD-2 (a)): the report's 2nd line is the warning; a run with a
    warning is valid and official; a run without the field (or with null) prints no line."""
    text = ("PSI full avg10 7.06 was over 5 for 3 samples in a row while memory was not short "
            "(MemAvailable 21308 MiB, reserve 3121 MiB; swap free 3702 of 8192 MiB): the run "
            "went on")
    host = {"engine_rss_peak_mib": 9770, "engine_rss_at_start_mib": 1539,
            "vision_rss_peak_mib": None, "system_ram_peak_delta_mib": 5345,
            "swap_free_min_mib": 3702, "psi_full_avg10_max": 7.06,
            "pressure_warning": text, "psi_over_samples": 12}
    run = {"tasks": [], "sampler": {"host": host}}
    lines = bh.report_lines(run)
    assert len(lines) == 2 and lines[0].startswith("Host memory: ") and \
        lines[1] == "Host memory warning: " + text, lines
    assert bv.validity_of(run) == {"valid": True, "reasons": []}
    assert bh.unofficial(run) == []
    quiet = {"tasks": [], "sampler": {"host": dict(host, pressure_warning=None)}}
    assert len(bh.report_lines(quiet)) == 1, bh.report_lines(quiet)


def rt10_the_begin_row_refuses_this_incidents_host():
    room = bh.host_room(INCIDENT, None, 0)
    need = bh.HostNeed(14700, "20261127T120000Z-aaaaa1", ("14700 MiB measured",))
    why = bh.host_problem(room, need, ENTRY_ID)
    assert why == (
        f"{ENTRY_ID} needs about 14700 MiB of host RAM (measured in bench run "
        f"20261127T120000Z-aaaaa1: 14700 MiB measured), but this machine cannot hold it beside "
        f"what stays: 16500 MiB available + 0 MiB freed by the unload - 14700 MiB leaves "
        f"1800 MiB, under the 3121 MiB reserve (max(2 GiB, 5 % of 62430 MiB)); only 0 MiB of "
        f"8192 MiB swap is free and 16500 MiB is under twice the need (29400 MiB). Close "
        f"programs or free swap first, or run with --host-memory-check off (the run is then "
        f"unofficial)"), why
    assert bh.reserve_mib(62430) == 3121 and bh.reserve_mib(16000) == 2048
    assert bh.reserve_mib(None) == 2048


def rt11_the_freed_chat_engine_makes_room_on_a_swapless_host():
    need = bh.estimate_need(entry())
    assert need.mib == 19179, need
    fits = bh.host_room(SWAPLESS, psi(), 6000)
    assert bh.host_problem(fits, bh.HostNeed(14700), ENTRY_ID) == "", "22500 - 14700 >= 3121"
    note = bh.host_note(fits, bh.HostNeed(14700), ENTRY_ID)
    assert "22500 MiB is available after the unload" in note, note
    nothing = bh.host_room(SWAPLESS, psi(), 0)
    why = bh.host_problem(nothing, bh.HostNeed(14700), ENTRY_ID)
    assert "leaves 1800 MiB, under the 3121 MiB reserve" in why and "swap is free" not in why, why
    full_swap = bh.host_room(INCIDENT, psi(), 6000)
    why = bh.host_problem(full_swap, bh.HostNeed(14700), ENTRY_ID)
    assert "reserve" not in why and "22500 MiB is under twice the need (29400 MiB)" in why, why


def m1_an_entry_already_loaded_is_credited_its_resident_memory():
    """M1 (user decision 2026-11-27, EC-8 restated): an entry already loaded holds its current
    resident memory (RssAnon + RssShmem) inside "used" already, so that memory counts as
    freed and only the difference must fit; the clause says it is held, not freed."""
    room = bh.host_room(SWAPLESS, psi(), 6000, credit=bh.CREDIT_LOADED)
    assert room.after == 22500 and bh.host_problem(room, bh.HostNeed(14700), ENTRY_ID) == ""
    why = bh.host_problem(room, bh.HostNeed(26000), ENTRY_ID)
    assert ("16500 MiB available + 6000 MiB already held by the loaded model - 26000 MiB leaves "
            "-3500 MiB, under the 3121 MiB reserve") in why, why
    assert "already held by the loaded model" in bh.host_note(room, bh.HostNeed(14700),
                                                              ENTRY_ID)
    swap = bh.host_room(SWAPLESS, psi(), 6000)
    assert swap.credit == bh.CREDIT_UNLOAD and "freed by the unload" in bh.host_problem(
        swap, bh.HostNeed(26000), ENTRY_ID), "the swap's own wording is unchanged"


def rt_h1_the_credit_is_a_code_and_its_words_come_from_one_table():
    """RT-H1 (bug_cli_help_keeper_tick_lows L3, FR-13): HostRoom.credit is a code, never the
    display words; the refusal and the note render the words from CREDIT_WORDS, byte-identical
    to the texts from before the change."""
    assert " " not in bh.CREDIT_LOADED and " " not in bh.CREDIT_UNLOAD, "codes, not phrases"
    assert bh.CREDIT_WORDS == {bh.CREDIT_UNLOAD: "freed by the unload",
                               bh.CREDIT_LOADED: "already held by the loaded model"}
    loaded = bh.host_room(SWAPLESS, psi(), 6000, credit=bh.CREDIT_LOADED)
    unload = bh.host_room(SWAPLESS, psi(), 6000)
    assert unload.credit == bh.CREDIT_UNLOAD
    assert bh.host_problem(loaded, bh.HostNeed(26000), ENTRY_ID) == (
        f"{ENTRY_ID} needs about 26000 MiB of host RAM (estimated: 26000 MiB), but this "
        "machine cannot hold it beside what stays: 16500 MiB available + 6000 MiB already "
        "held by the loaded model - 26000 MiB leaves -3500 MiB, under the 3121 MiB reserve "
        "(max(2 GiB, 5 % of 62430 MiB)). Close programs or free swap first, or run with "
        "--host-memory-check off (the run is then unofficial)")
    assert "16500 MiB available + 6000 MiB freed by the unload - 26000 MiB" in \
        bh.host_problem(unload, bh.HostNeed(26000), ENTRY_ID)
    assert bh.host_note(loaded, bh.HostNeed(14700), ENTRY_ID) == (
        f"{ENTRY_ID} needs about 14700 MiB of host RAM (estimated: 14700 MiB); 22500 MiB is "
        "available counting the 6000 MiB already held by the loaded model, 3121 MiB is kept "
        "in reserve.")
    assert bh.host_note(unload, bh.HostNeed(14700), ENTRY_ID) == (
        f"{ENTRY_ID} needs about 14700 MiB of host RAM (estimated: 14700 MiB); 22500 MiB is "
        "available after the unload, 3121 MiB is kept in reserve.")


def rt12_high_psi_refuses_and_the_module_reads_no_lm_studio():
    room = bh.host_room(meminfo(62430, 50000), psi(some60=25.0), 0)
    why = bh.host_problem(room, bh.HostNeed(14700), ENTRY_ID)
    assert "memory pressure is already high (PSI some avg60 25.00, over 10)" in why, why
    calm = bh.host_room(meminfo(62430, 50000), psi(some60=10.0), 0)
    assert bh.host_problem(calm, bh.HostNeed(14700), ENTRY_ID) == "", "at 10: not over it"
    with open(os.path.join(ROOT, "igorlm", "bench_host.py")) as f:
        tree = ast.parse(f.read())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
                for a in n.names}
    imported |= {(n.module or "").split(".")[0] for n in ast.walk(tree)
                 if isinstance(n, ast.ImportFrom)}
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}, imported


def ec5_ec6_psi_unread_and_no_swap_skip_their_rows():
    room = bh.host_room(SWAPLESS, None, 0)
    assert room.psi_some_avg60 is None and room.swap_total == 0
    why = bh.host_problem(room, bh.HostNeed(1000), ENTRY_ID)
    assert why == "", "no swap row on a swapless host, no PSI row without PSI"
    note = bh.host_note(room, bh.HostNeed(1000), ENTRY_ID)
    assert note.endswith("Memory pressure not readable: the PSI check was skipped."), note
    assert "PSI" not in bh.host_note(bh.host_room(SWAPLESS, psi(), 0), bh.HostNeed(1000),
                                     ENTRY_ID)
    assert bh.host_room(None, psi(), 0) is None, "no meminfo: no host row"
    assert bh.host_room("MemTotal: 1 kB\n", psi(), 0) is None, "no MemAvailable: no host row"


def rt14_the_estimate_and_the_measured_need():
    need = bh.estimate_need(entry())
    assert need == bh.HostNeed(19179, None, ("8192 MiB prompt cache",
                                             "1259 MiB CPU-resident weights",
                                             "8192 MiB CPU vision engine",
                                             "1536 MiB harness allowance")), need
    assert need.source == ("estimated: 8192 MiB prompt cache + 1259 MiB CPU-resident weights "
                           "+ 8192 MiB CPU vision engine + 1536 MiB harness allowance")
    assert bh.estimate_need(entry(), vision=False).mib == 19179 - 8192
    assert bh.estimate_need(entry(gpu="off")).mib == 8192 + 12599 + 8192 + 1536
    assert bh.estimate_need(entry(gpu=0.5)).mib == 8192 + 6299 + 8192 + 1536
    rid = "20261127T100000Z-aaaaa1"
    got = bh.measured_need({"engine_rss_peak_mib": 10612, "vision_rss_peak_mib": 4100}, rid)
    assert got == bh.HostNeed(10612 + 4100 + 1536, rid, ("10612 MiB engine RSS peak",
                                                         "4100 MiB CPU vision engine",
                                                         "1536 MiB harness allowance")), got
    got = bh.measured_need({"engine_rss_peak_mib": 10612, "vision_rss_peak_mib": None}, rid)
    assert got.mib == 10612 + 8192 + 1536 and "8192 MiB CPU vision engine (estimated)" in \
        got.parts, f"EC-13: no vision measured, the estimate's term: {got}"
    got = bh.measured_need({"engine_rss_peak_mib": 10612, "vision_rss_peak_mib": 4100}, rid,
                           vision=False)
    assert got.mib == 10612 + 1536, got
    assert bh.measured_need({"engine_rss_peak_mib": None}, rid) is None
    assert bh.measured_need({"engine_rss_peak_mib": True}, rid) is None, "a damaged record"
    assert bh.measured_need("x", rid) is None


def t_the_report_lines():
    run = {"sampler": {"host": {"engine_rss_peak_mib": 10612, "engine_rss_at_start_mib": 6100,
                                "vision_rss_peak_mib": None, "system_ram_peak_delta_mib": 12000,
                                "swap_free_min_mib": 0, "psi_full_avg10_max": 12.18}}}
    assert bh.report_lines(run) == [
        "Host memory: engine RSS peak 10,612 MiB (at start 6,100 MiB) · CPU vision engine — · "
        "system RAM +12,000 MiB at peak · swap free min 0 MiB · PSI full avg10 max 12.18"]
    off = dict(run, host_memory_check="off")
    assert bh.report_lines(off)[-1] == ("Host memory check: off (--host-memory-check off): "
                                        "begin did not check host RAM"), bh.report_lines(off)
    assert bh.report_lines({}) == [], "a run from before Phase 2: no line"
    damaged = {"sampler": {"host": dict(run["sampler"]["host"], psi_full_avg10_max="x")}}
    assert bh.report_lines(damaged)[0].endswith("PSI full avg10 max —"), "a damaged value"
    assert bh.unofficial(off) == ["host memory check off"] and bh.unofficial(run) == []


if __name__ == "__main__":
    fx.run([t_the_parsers_read_proc_texts,
            rt08_the_guard_stops_after_three_bad_samples_in_a_row,
            rt_g1_the_run2_stall_without_shortage_is_a_warning,
            rt_g2_a_full_swap_with_plenty_of_ram_is_a_warning,
            rt_g3_psi_while_under_the_reserve_stops,
            rt_g4_psi_with_swap_gone_and_ram_tight_stops,
            rt_g5_a_swapless_host_is_short_only_under_the_reserve,
            rt_g6_one_swap_nearly_gone_test,
            rt_g7_both_breach_kinds_count_in_one_streak,
            rt_g8_the_first_warning_is_kept_and_a_later_shortage_still_stops,
            rt_g9_unread_data_never_stops_a_run_or_makes_a_warning,
            rt_g11_the_report_names_the_warning_and_the_run_stays_valid,
            rt10_the_begin_row_refuses_this_incidents_host,
            rt11_the_freed_chat_engine_makes_room_on_a_swapless_host,
            m1_an_entry_already_loaded_is_credited_its_resident_memory,
            rt_h1_the_credit_is_a_code_and_its_words_come_from_one_table,
            rt12_high_psi_refuses_and_the_module_reads_no_lm_studio,
            ec5_ec6_psi_unread_and_no_swap_skip_their_rows,
            rt14_the_estimate_and_the_measured_need,
            t_the_report_lines])
