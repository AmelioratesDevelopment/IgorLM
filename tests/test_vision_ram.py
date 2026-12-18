#!/usr/bin/env python3
"""Tests for igorlm/vision_ram.py, the host-RAM admission of IgorLM's own CPU vision engine,
and for the structured begin rule it shares with the bench (plan bug_vision_cpu_host_ram,
Phase 1: FR-1, FR-2, FR-3, FR-5..FR-10, FR-12; NFR-2, NFR-5).

  T-01..T-04  need_setting(): the IGORLM_VISION_RAM_MB override (unset, a MiB value, `off`,
              a bad value that keeps the default and is named)
  T-05..T-10  verdict() over meminfo texts: VSWAP-0's laptop fits; the reserve row, its
              boundary, the swap row (only with swap nearly gone), a swapless host
  T-11..T-14  the texts: describe_image's refusal, the resolver detail, doctor's line, the
              dashboard block
  T-15        the module is pure: stdlib and bench_host only, no file access
  T-16        the bench's structured rule (bench_host.host_rows) names exactly the rows
              host_problems words, on test_bench_host.py's RT-10 / RT-11 / RT-12 numbers
  T-17        the bench's CPU-vision estimate is the vision need (one constant, Task 1.3)
  RT-01/02    the incident-shaped host is refused by the reserve row; VSWAP-0's host is not
  EC-01..04, EC-06, EC-07  unreadable meminfo, no MemAvailable, no MemTotal, the check off,
              a 16 GB host's boundary, an override above MemTotal
  standing()  a refusal stands only while the resolution it refused is the latest (Task 2.2's
              record, read by describe_image, doctor and the dashboard)

T-16 and T-17 live here, not in tests/test_bench_host.py: that file is the oracle for the bench
split (NFR-5), unedited except Task 1.3's expected figures (OD-6 (a)), so the new cases do not go
into it.

MOCKING: none. Every input is a text or a number.

Run: python3 tests/test_vision_ram.py (from the repo root)
"""
import ast
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench_fixture as fx  # noqa: E402
from igorlm import bench_host as bh  # noqa: E402
from igorlm import vision_ram as vr  # noqa: E402

ENV = "IGORLM_VISION_RAM_MB"


def meminfo(total=None, avail=None, swap_total=None, swap_free=None):
    """A /proc/meminfo text in MiB (the kernel writes kB); a None value leaves its line out."""
    lines = ["MemFree:          100000 kB"]
    if total is not None:
        lines.insert(0, f"MemTotal:       {total * 1024} kB")
    if avail is not None:
        lines.append(f"MemAvailable:   {avail * 1024} kB")
    if swap_total is not None:
        lines += [f"SwapTotal:      {swap_total * 1024} kB",
                  f"SwapFree:       {swap_free * 1024} kB"]
    return "\n".join(lines) + "\n"


LAPTOP = meminfo(62430, 41484, 32767, 32767)          # VSWAP-0's host before the CPU phase


# ---- T-01..T-04: the override -------------------------------------------------------------
def t01_unset_or_empty_is_the_default():
    for raw in (None, "", "  "):
        s = vr.need_setting(raw)
        assert s.need == vr.NEED_MIB_DEFAULT == 8192 and s.note == "" and not s.override, s


def t02_a_whole_number_of_mib_replaces_the_need():
    s = vr.need_setting("12000")
    assert s.need == 12000 and s.note == "" and s.override, s


def t03_off_in_any_case_turns_the_check_off():
    for raw in ("off", "OFF", " off ", "Off"):
        s = vr.need_setting(raw)
        assert s.need is None and s.override and s.note == "", (raw, s)


def t04_a_bad_value_keeps_the_default_and_is_named():
    for raw in ("abc", "0", "-5", "1.5", "+5", "8 GB"):
        s = vr.need_setting(raw)
        assert s.need == vr.NEED_MIB_DEFAULT and not s.override, (raw, s)
        assert ENV in s.note and repr(raw) in s.note, (raw, s.note)
        assert str(vr.NEED_MIB_DEFAULT) in s.note, s.note


# ---- T-05..T-10: the verdict --------------------------------------------------------------
def t05_rt02_the_vswap0_laptop_fits():
    v = vr.verdict(LAPTOP, vr.need_setting(None).need)
    assert v.ok and v.code == vr.FITS and v.rows == (), v
    assert (v.available, v.total, v.reserve, v.need) == (41484, 62430, 3121, 8192), v
    assert (v.swap_total, v.swap_free) == (32767, 32767), v
    assert vr.detail_text(v) == "", "a fit has no resolver detail"


def t06_short_memory_is_refused_by_the_reserve_row():
    v = vr.verdict(meminfo(62430, 10000), 8192)
    assert not v.ok and v.code == vr.SHORT and v.rows == (bh.ROW_RESERVE,), v
    clauses = vr.clauses(v)
    assert len(clauses) == 1, clauses
    assert all(n in clauses[0] for n in ("10000", "8192", "3121")), clauses


def t07_the_reserve_boundary():
    edge = 8192 + 3121
    assert vr.verdict(meminfo(62430, edge), 8192).ok, "exactly the reserve left: fits"
    v = vr.verdict(meminfo(62430, edge - 1), 8192)
    assert not v.ok and v.rows == (bh.ROW_RESERVE,), v


def t08_a_nearly_gone_swap_needs_twice_the_need():
    v = vr.verdict(meminfo(62430, 14000, 32767, 300), 8192)
    assert not v.ok and v.code == vr.SHORT and v.rows == (bh.ROW_SWAP,), v
    (clause,) = vr.clauses(v)
    assert "300" in clause and "32767" in clause and "16384" in clause, clause


def t09_swap_above_the_floor_is_no_row():
    v = vr.verdict(meminfo(62430, 14000, 32767, 600), 8192)
    assert v.ok and v.code == vr.FITS, v


def t10_a_swapless_host_skips_the_swap_row():
    v = vr.verdict(meminfo(62430, 12000, 0, 0), 8192)
    assert v.ok and v.rows == (), v


# ---- T-11..T-14: the texts ----------------------------------------------------------------
def t11_the_describe_image_text():
    for v in (vr.verdict(meminfo(62430, 10000, 32767, 32000), 8192),
              vr.verdict(meminfo(62430, 14000, 32767, 300), 8192)):
        text = vr.refusal_text(v)
        assert text.startswith("IGORLM ERROR:"), text
        for n in (v.available, v.need, v.reserve, v.swap_free, v.swap_total):
            assert str(n) in text, (n, text)
        assert "push this machine into swap" in text and "close large programs" in text, text
        assert text.endswith("do the work yourself instead."), text
        assert "retry shortly" not in text and ENV not in text, text
        assert "\n" not in text, text
    assert vr.KIND == "HostMemoryLow"


def t11_a_swapless_host_is_warned_of_running_out_of_memory():
    """A host with no swap is not told about swap (FR-3's risk, worded for it)."""
    text = vr.refusal_text(vr.verdict(meminfo(62430, 9000, 0, 0), 8192))
    assert "swap" not in text and "run this machine out of memory" in text, text


def t12_the_resolver_detail_is_one_line():
    v = vr.verdict(meminfo(62430, 14000, 32767, 300), 8192)
    detail = vr.detail_text(vr.verdict(meminfo(62430, 5000, 32767, 300), 8192))
    assert detail.startswith("CPU vision engine not started: "), detail
    assert "\n" not in detail and "; " in detail, "both rows, one line"
    assert vr.detail_text(v) == "CPU vision engine not started: " + vr.clauses(v)[0]


def t13_the_doctor_line_says_each_case():
    label = vr.DOCTOR_LABEL
    fits = vr.doctor_line(vr.verdict(LAPTOP, 8192))
    assert fits.startswith(label) and "can start" in fits, fits
    assert all(n in fits for n in ("8192", "3121", "41484")), fits
    short = vr.doctor_line(vr.verdict(meminfo(62430, 10000), 8192))
    assert short.startswith(label) and "would be refused: " in short and "10000" in short, short
    unread = vr.doctor_line(vr.verdict(None, 8192))
    assert unread == label + "not readable: check skipped", unread
    off = vr.doctor_line(vr.verdict(LAPTOP, None), setting=vr.need_setting("off"))
    assert off.startswith(label) and "check off" in off and ENV in off, off
    running = vr.doctor_line(vr.verdict(meminfo(62430, 10000), 8192), running=True)
    assert running.startswith(label + "CPU vision engine running: never stopped for memory; "
                              "a new start would be refused: 10000 MiB available"), running
    assert vr.doctor_line(vr.verdict(LAPTOP, 8192), running=True) == (
        label + "CPU vision engine running: never stopped for memory; a new start would be "
        "allowed: needs 8192 MiB + 3121 MiB reserve, 41484 MiB available")
    assert vr.doctor_line(vr.verdict(None, 8192), running=True) == (
        label + "CPU vision engine running: never stopped for memory; not readable: check "
        "skipped")
    assert vr.doctor_line(vr.verdict(LAPTOP, None), running=True) == (
        label + "CPU vision engine running: never stopped for memory; check off "
        f"({ENV}=off): the CPU vision engine starts without it")
    override = vr.doctor_line(vr.verdict(LAPTOP, 12000), setting=vr.need_setting("12000"))
    assert f"{ENV}=12000" in override, override
    bad = vr.need_setting("abc")
    noted = vr.doctor_line(vr.verdict(LAPTOP, bad.need), setting=bad)
    assert noted.endswith(bad.note) and ENV in noted and "'abc'" in noted, noted
    assert "\n" not in noted


def t14_the_dashboard_block():
    v = vr.verdict(meminfo(62430, 10000, 32767, 32000), 8192)
    block = vr.state_block(v, 1234.5)
    assert block["refused"] is True and block["at"] == 1234.5, block
    assert (block["available_mib"], block["need_mib"], block["reserve_mib"]) == \
        (10000, 8192, 3121), block
    assert block["text"] == vr.detail_text(v), block
    assert vr.state_block(vr.verdict(LAPTOP, 8192), 1.0) is None, "a fit shows nothing"
    assert vr.state_block(vr.verdict(None, 8192), 1.0) is None, "unread shows nothing"


# ---- T-15: pure ---------------------------------------------------------------------------
def t15_the_module_is_pure():
    path = os.path.join(ROOT, "igorlm", "vision_ram.py")
    with open(path, encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source)
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {f"{n.module}.{a.name}" if n.module == "igorlm" else n.module
                 for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    project = {m for m in imported if m.split(".")[0] == "igorlm"}
    assert project == {"igorlm.bench_host"}, project
    others = {m.split(".")[0] for m in imported - project}
    assert others <= set(sys.stdlib_module_names) | {"__future__"}, others
    assert "open(" not in source and "/proc/" not in source, "no file access, no /proc path"


# ---- T-16 / T-17: the bench's rule and constant -------------------------------------------
INCIDENT = bh.host_room(meminfo(62430, 16500, 8192, 0), None, 0)      # test_bench_host RT-10
SWAPLESS = meminfo(62430, 16500, 0, 0)


def t16_the_structured_rule_matches_the_bench_clauses():
    need = bh.HostNeed(14700)
    cases = [(INCIDENT, (bh.ROW_RESERVE, bh.ROW_SWAP)),
             (bh.host_room(SWAPLESS, None, 6000), ()),
             (bh.host_room(SWAPLESS, None, 0), (bh.ROW_RESERVE,)),
             (bh.host_room(meminfo(62430, 16500, 8192, 0), None, 6000), (bh.ROW_SWAP,)),
             (bh.host_room(meminfo(62430, 50000), "some avg10=0.00 avg60=25.00 avg300=0.00 "
                           "total=1\n", 0), (bh.ROW_PSI,))]
    words = {bh.ROW_RESERVE: "reserve", bh.ROW_SWAP: "swap is free",
             bh.ROW_PSI: "memory pressure is already high"}
    for room, rows in cases:
        rule = bh.host_rows(room, need.mib)
        assert rule.rows == rows, (room, rule)
        clauses = bh.host_problems(room, need)
        assert len(clauses) == len(rows), (rows, clauses)
        for row, clause in zip(rows, clauses):
            assert words[row] in clause, (row, clause)
    rule = bh.host_rows(INCIDENT, 14700)
    assert rule.left == 1800 and rule.room is INCIDENT and rule.need == 14700, rule


def t17_the_bench_vision_estimate_is_the_vision_need():
    assert bh.VISION_MIB == vr.NEED_MIB_DEFAULT == 8192
    entry = {"id": "e", "files": [{"path": "u/Q.gguf", "size": 1024 ** 3, "sha256": "ab" * 32}],
             "load": {"gpu": "max"}}
    assert f"{vr.NEED_MIB_DEFAULT} MiB CPU vision engine" in bh.estimate_need(entry).parts
    got = bh.measured_need({"engine_rss_peak_mib": 10612}, "run-1")
    assert f"{vr.NEED_MIB_DEFAULT} MiB CPU vision engine (estimated)" in got.parts, got


# ---- RT-01: the incident's shape ----------------------------------------------------------
def rt01_the_incident_shaped_host_is_refused_by_the_reserve_row():
    v = vr.verdict(meminfo(64000, 5000, 32767, 720), vr.need_setting(None).need)
    assert not v.ok and v.rows == (bh.ROW_RESERVE,), "720 MiB free is above the swap floor"
    assert "720 of 32767 MiB swap free" in vr.refusal_text(v), vr.refusal_text(v)


# ---- edge cases ---------------------------------------------------------------------------
def ec01_ec02_unreadable_meminfo_fails_open():
    for text in (None, "MemTotal:  63928320 kB\nMemFree:  1000 kB\n", ""):
        v = vr.verdict(text, 8192)
        assert v.ok and v.code == vr.UNREAD and v.available is None, (text, v)
        assert vr.detail_text(v) == "host RAM not readable: check skipped", vr.detail_text(v)


def ec03_no_memtotal_keeps_the_2_gib_reserve():
    v = vr.verdict(meminfo(avail=9000), 8192)
    assert v.reserve == 2048 and v.total is None and not v.ok, v
    assert "2 GiB" in vr.detail_text(v), vr.detail_text(v)


def ec04_the_check_off_fits_any_host():
    v = vr.verdict(meminfo(1000, 900), vr.need_setting("off").need)
    assert v.ok and v.code == vr.OFF and v.rows == (), v
    assert vr.detail_text(v) == "" and vr.state_block(v, 1.0) is None


def ec06_a_16_gb_host_keeps_2_gib():
    host = 16000
    refused = vr.verdict(meminfo(host, 8192 + 2047), 8192)
    assert refused.reserve == 2048 and not refused.ok, refused
    assert vr.verdict(meminfo(host, 8192 + 2048), 8192).ok


def ec07_an_override_above_memtotal_is_refused_loudly():
    v = vr.verdict(LAPTOP, 1_000_000)
    assert not v.ok and "1000000" in vr.refusal_text(v), v


# ---- standing(): the record's one reading rule --------------------------------------------
def standing_a_refusal_stands_only_while_its_resolution_is_the_latest():
    v = vr.verdict(meminfo(62430, 10000), 8192)
    rec = vr.record(v, 7.0)
    assert rec == {"verdict": v, "at": 7.0}, rec
    assert vr.record(vr.verdict(LAPTOP, 8192), 7.0) is None, "a fit records nothing"
    failed = {"state": "failed", "detail": vr.detail_text(v)}
    assert vr.standing(rec, failed) is rec
    worker = dict(failed, detail="bench worker: no self-healing: " + vr.detail_text(v))
    assert vr.standing(rec, worker) is rec, "a caller's prefix keeps the refusal standing"
    assert vr.standing(rec, dict(failed, state="ready")) is None, "an engine serves now"
    assert vr.standing(rec, dict(failed, detail="no local model weights on disk")) is None, \
        "a later resolution failed for another reason"
    assert vr.standing(None, failed) is None


if __name__ == "__main__":
    fx.run([t01_unset_or_empty_is_the_default,
            t02_a_whole_number_of_mib_replaces_the_need,
            t03_off_in_any_case_turns_the_check_off,
            t04_a_bad_value_keeps_the_default_and_is_named,
            t05_rt02_the_vswap0_laptop_fits,
            t06_short_memory_is_refused_by_the_reserve_row,
            t07_the_reserve_boundary,
            t08_a_nearly_gone_swap_needs_twice_the_need,
            t09_swap_above_the_floor_is_no_row,
            t10_a_swapless_host_skips_the_swap_row,
            t11_the_describe_image_text,
            t11_a_swapless_host_is_warned_of_running_out_of_memory,
            t12_the_resolver_detail_is_one_line,
            t13_the_doctor_line_says_each_case,
            t14_the_dashboard_block,
            t15_the_module_is_pure,
            t16_the_structured_rule_matches_the_bench_clauses,
            t17_the_bench_vision_estimate_is_the_vision_need,
            rt01_the_incident_shaped_host_is_refused_by_the_reserve_row,
            ec01_ec02_unreadable_meminfo_fails_open,
            ec03_no_memtotal_keeps_the_2_gib_reserve,
            ec04_the_check_off_fits_any_host,
            ec06_a_16_gb_host_keeps_2_gib,
            ec07_an_override_above_memtotal_is_refused_loudly,
            standing_a_refusal_stands_only_while_its_resolution_is_the_latest])
