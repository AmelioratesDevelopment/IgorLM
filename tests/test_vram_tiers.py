#!/usr/bin/env python3
"""Tests for igorlm/vram_tiers.py (feature_vram_tiers Phase 1, Task 1.2 and 1.3).

  * T-3, FR-2: the tier constants are the plan's table (floors 3,891 / 7,782 / 11,673 /
    15,564 MiB from model_profiles.TIER_FRACTION, budgets 2,867 / 6,758 / 10,649 / 14,540 MiB
    at the OD-3 allowance of 1,024 MiB); verdict() at tier 12: 10,649 is within with headroom 0
    (EC-10, equal is within), 10,650 is over, None is unmeasured; the cap block carries exactly
    the plan's keys; a tier other than 4/8/12/16 is refused naming them (EC-8's words);
  * the verdict line the CLI prints: unmeasured says the run cannot approve a tier (EC-1);
  * coverage() follows context_fit.window_chars over the bench size classes (§ Q2 table);
  * caveat() is the one measured-on wording (FR-7), none for a real card of the tier;
  * T-23, NFR-1: vram_tiers, context_fit, catalog and model_profiles import on system python3
    with site-packages off (no third-party module).

Nothing is mocked: pure functions on literal inputs.

Run: python3 tests/test_vram_tiers.py
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from igorlm import context_fit  # noqa: E402
from igorlm import model_profiles  # noqa: E402
from igorlm import vram_tiers as vt  # noqa: E402
from igorlm.hostos import shell as hostshell  # noqa: E402

CAP_KEYS = {"tier_gb", "floor_mib", "allowance_mib", "budget_mib", "footprint_peak_mib",
            "headroom_mib", "verdict", "method"}


def t3_the_tier_table_is_the_plans():
    assert vt.TIERS == (4, 8, 12, 16)
    assert vt.ALLOWANCE_MIB == 1_024
    assert [vt.floor_mib(t) for t in vt.TIERS] == [3_891, 7_782, 11_673, 15_564]
    assert [vt.budget_mib(t) for t in vt.TIERS] == [2_867, 6_758, 10_649, 14_540]
    for t in vt.TIERS:
        floor = vt.floor_mib(t)
        # the classifier's own floor: one MiB above it is this class, the floor itself is not
        # (TIER_FRACTION x tier GiB is fractional), so every card of the class has the floor
        assert model_profiles.gpu_class({"kind": "cuda", "vram_mib": floor + 1}) == \
            f"cuda-{t}gb", t


def t3_verdict_at_tier_12():
    within = vt.verdict(10_649, 12)
    assert set(within) == CAP_KEYS, set(within) ^ CAP_KEYS
    assert within == {"tier_gb": 12, "floor_mib": 11_673, "allowance_mib": 1_024,
                      "budget_mib": 10_649, "footprint_peak_mib": 10_649, "headroom_mib": 0,
                      "verdict": "within", "method": "measured"}, within
    over = vt.verdict(10_650, 12)
    assert (over["verdict"], over["headroom_mib"]) == ("over", -1), over
    none = vt.verdict(None, 12)
    assert (none["verdict"], none["footprint_peak_mib"], none["headroom_mib"]) == (
        "unmeasured", None, None), none
    assert vt.verdict(2_000, 4)["headroom_mib"] == 867
    assert vt.verdict(14_806, 16)["verdict"] == "over", "the 172K entry on the 16 GB tier (S1)"


def t3_a_tier_outside_the_plan_is_refused_naming_the_tiers():
    for bad in (6, 10, 0, None, "12", True, 12.0):
        try:
            vt.verdict(1_000, bad)
        except vt.TierError as e:
            assert "4, 8, 12, 16" in str(e), e
        else:
            raise AssertionError(f"tier {bad!r} was accepted")
    assert vt.check_tier(8) == 8


def ec1_the_verdict_line_says_what_the_run_can_prove():
    assert vt.verdict_line(vt.verdict(None, 12)) == (
        "Tier 12 GB: memory not measured: this run cannot approve a tier")
    within = vt.verdict_line(vt.verdict(10_200, 12))
    assert within.startswith("Tier 12 GB: within") and "10,200" in within \
        and "10,649" in within and "449" in within, within
    over = vt.verdict_line(vt.verdict(10_700, 12))
    assert over.startswith("Tier 12 GB: OVER") and "51 MiB" in over \
        and "cannot approve" in over, over
    broken = dict(vt.verdict(10_200, 12), footprint_peak_mib=None)     # a hand-edited file
    assert vt.verdict_line(broken).endswith("memory not measured: this run cannot approve a "
                                            "tier"), vt.verdict_line(broken)
    for odd in (float("nan"), float("inf"), -1, True, "10200"):
        assert vt.verdict(odd, 12)["verdict"] == "unmeasured", odd


def tv_coverage_follows_the_window_rule():
    small = vt.coverage(32_768)
    assert small["window_chars"] == context_fit.window_chars(32_768) == 62_000
    assert small["window_kb"] == 61
    assert {c: small["classes"][c]["coverage"] for c in ("S", "M", "L")} == {
        "S": "full", "M": "partial", "L": "partial"}, small
    mid = vt.coverage(65_536)
    assert mid["window_kb"] == 159
    assert {c: mid["classes"][c]["coverage"] for c in ("S", "M", "L")} == {
        "S": "full", "M": "full", "L": "partial"}, mid
    big = vt.coverage(172_032)
    assert big["window_kb"] == 502
    assert all(big["classes"][c]["coverage"] == "full" for c in ("S", "M", "L")), big
    assert vt.coverage(131_072)["classes"]["L"]["coverage"] == "partial", "nearly all"


def tv_caveat_is_the_one_measured_on_wording():
    text = vt.caveat(12, "cuda-16gb")
    assert text == ("Measured on a 16 GB card held to a 12 GB budget. Quality and memory carry "
                    "to any 12 GB card; speed is a best case — a real 12 GB card is usually "
                    "slower."), text
    assert vt.caveat(12, "cuda-12gb") is None, "a real card of the tier needs no caveat"
    unknown = vt.caveat(8, None)
    assert unknown.startswith("Measured on a larger card held to an 8 GB budget.") \
        and "any 8 GB card; speed is a best case — a real 8 GB card" in unknown, unknown
    assert vt.tier_label(12) == "12 GB tier"


def tv_card_gb_reads_a_class_name_and_nothing_else():
    assert vt.card_gb("cuda-16gb") == 16 and vt.card_gb("metal-24gb") == 24
    for bad in (None, "", "x", "cuda-16", "x-y-24gb", 16, ["cuda-16gb"]):
        assert vt.card_gb(bad) is None, bad
    assert vt.caveat(12, 16) == vt.caveat(12, None), "a damaged class reads as a larger card"


def rt_t3_approval_is_typed_and_tier_approval_imports_are_sorted():
    """RT-T3 (bug_cli_help_keeper_tick_lows FR-20): vram_tiers.approval's runs and installed
    are typed Sequence[Mapping] like tier_approval's delegate, never Any; tier_approval's
    first-party imports are in alphabetical order (the repo has no import-order lint)."""
    import ast
    import inspect
    params = inspect.signature(vt.approval).parameters
    want = {"runs": "Sequence[Mapping]", "tier_gb": "int", "reference": "Mapping | None",
            "installed": "Sequence[Mapping]"}
    assert {k: params[k].annotation for k in want} == want, {k: params[k].annotation
                                                             for k in params}
    assert inspect.signature(vt.approval).return_annotation == "dict"
    with open(os.path.join(ROOT, "igorlm", "tier_approval.py")) as f:
        tree = ast.parse(f.read())
    ours = [a.name for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "igorlm"
            for a in n.names]
    assert ours and ours == sorted(ours), ours


def t23_the_stdlib_modules_import_without_site_packages():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "from igorlm import vram_tiers, context_fit, catalog, model_profiles; "
            "assert vram_tiers.budget_mib(12) == 10649; "
            "assert vram_tiers.coverage(32768)['window_chars'] == 62000")
    r = subprocess.run([hostshell.PYTHON, "-I", "-S", "-c", code, ROOT], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stderr


TESTS = [t3_the_tier_table_is_the_plans, t3_verdict_at_tier_12,
         t3_a_tier_outside_the_plan_is_refused_naming_the_tiers,
         ec1_the_verdict_line_says_what_the_run_can_prove,
         tv_coverage_follows_the_window_rule, tv_caveat_is_the_one_measured_on_wording,
         tv_card_gb_reads_a_class_name_and_nothing_else,
         t23_the_stdlib_modules_import_without_site_packages,
         rt_t3_approval_is_typed_and_tier_approval_imports_are_sorted]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                                   # report and go on
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
