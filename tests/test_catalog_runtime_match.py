#!/usr/bin/env python3
"""Tests for catalog.runtime_match(), the three-tier runtime comparison (plan
feature_lmstudio_management, Phase 1 Task 1.4: T-11, EC-3, RT-4; decision D-M5).

runtime_match(entry, records, selected) is the ONE comparison of LM Studio's selected runtime
with an approved configuration: below runtime.min_version is "too-old" (runtime_verdict's own
rule, called, not copied), at or above it but not exactly (name AND version) the runtime of one
of the given pass records is "not-approved", equal to one is "approved", and a selection that
is not known is "unknown". setup_check S12 and feature_model_profiles' resolve() call it.

In its own file rather than test_catalog.py, which other branches edit at the same time.

HERMETIC: the real catalog (igorlm/approved_models.json) and plain dicts. No test double.
Stdlib only.

Run: python3 tests/test_catalog_runtime_match.py (from the repo root)
"""
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
for _k in ("IGORLM_CATALOG_FILE", "IGORLM_CATALOG_CANDIDATES"):
    os.environ.pop(_k, None)
from igorlm import catalog  # noqa: E402

CHAT_ID = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
CUDA12 = "llama.cpp-linux-x86_64-nvidia-cuda12-avx2"
CUDA13 = "llama.cpp-linux-x86_64-nvidia-cuda13-avx2"


def chat():
    entries, problems = catalog.load()
    assert problems == [], problems
    return copy.deepcopy(next(e for e in entries if e["id"] == CHAT_ID))


def rec(runtime, result="pass", os_name="linux", acc="cuda"):
    return {"runtime": runtime, "result": result, "os": os_name, "accelerator": acc}


def sel(name, version):
    return {"name": name, "version": version}


def t11_the_tiers():
    """T-11 (FR-7): below min, at or above min but untested, equal to a tested record, unknown
    selection, min_version null."""
    entry = chat()
    need = entry["runtime"]["min_version"]
    records = [rec(f"{CUDA12} 2.73.0"), rec(f"{CUDA12} 2.79.0")]
    m = catalog.runtime_match
    old = m(entry, records, sel(CUDA12, "2.25.2"))
    assert old.tier == catalog.TIER_TOO_OLD, old
    # Since the profiles merge gate's M2 the too-old advice names the tested runtimes.
    assert old.reason == catalog.runtime_verdict(entry, sel(CUDA12, "2.25.2"), old.tested)[1]
    assert f"{CUDA12} 2.73.0" in old.reason and f"{CUDA12} 2.79.0" in old.reason, old.reason
    custom = m(entry, records, sel(CUDA12, "2.75.0"))
    assert custom.tier == catalog.TIER_NOT_APPROVED, custom
    assert custom.reason.startswith("Custom configuration: not approved"), custom.reason
    assert f"{CUDA12} 2.75.0" in custom.reason and f"{CUDA12} 2.73.0" in custom.reason
    assert custom.tested == (f"{CUDA12} 2.73.0", f"{CUDA12} 2.79.0"), custom.tested
    ok = m(entry, records, sel(CUDA12, "2.79.0"))
    assert ok.tier == catalog.TIER_APPROVED and f"{CUDA12} 2.79.0" in ok.reason, ok
    for unknown in (None, {}, sel(CUDA12, None), sel(CUDA12, "x.y")):
        got = m(entry, records, unknown)
        assert got.tier == catalog.TIER_UNKNOWN, (unknown, got)
    other_engine = m(entry, records, sel("mlx-llm", "9.9.9"))
    assert other_engine.tier == catalog.TIER_UNKNOWN, other_engine
    assert other_engine.reason == catalog.runtime_verdict(entry, sel("mlx-llm", "9.9.9"))[1]
    entry["runtime"]["min_version"] = None               # D-M5: no minimum, the records decide
    assert m(entry, records, sel(CUDA12, "2.0.0")).tier == catalog.TIER_NOT_APPROVED
    assert m(entry, records, sel(CUDA12, "2.73.0")).tier == catalog.TIER_APPROVED
    assert m(entry, records, None).tier == catalog.TIER_UNKNOWN
    assert need is not None


def t11b_only_pass_records_with_a_readable_runtime_count():
    """A fail record never approves; a runtime string of another shape is ignored; no record at
    all is not-approved with a reason that says so."""
    entry = chat()
    m = catalog.runtime_match
    s = sel(CUDA12, "2.73.0")
    assert m(entry, [rec(f"{CUDA12} 2.73.0", result="fail")], s).tier == \
        catalog.TIER_NOT_APPROVED
    for odd in (f"{CUDA12}@2.73.0", "", None, 7, f"{CUDA12} 2.73.0 extra", "2.73.0"):
        assert m(entry, [rec(odd)], s).tier == catalog.TIER_NOT_APPROVED, odd
    none = m(entry, [], s)
    assert none.tier == catalog.TIER_NOT_APPROVED and "no pass record" in none.reason, none
    assert catalog.parse_tested_runtime(f"{CUDA12} 2.73.0") == (CUDA12, "2.73.0")
    assert catalog.parse_tested_runtime(f"  {CUDA12}   2.73.0 ") == (CUDA12, "2.73.0")


def ec3_the_full_name_decides_never_the_version_alone():
    """EC-3 / D-M5 (a): cuda13 2.73.0 is not the tested cuda12 2.73.0."""
    entry = chat()
    records = [rec(f"{CUDA12} 2.73.0")]
    assert catalog.runtime_match(entry, records, sel(CUDA13, "2.73.0")).tier == \
        catalog.TIER_NOT_APPROVED
    assert catalog.runtime_match(entry, records, sel(CUDA12, "2.73.0")).tier == \
        catalog.TIER_APPROVED


def t11c_pass_records_until_profiles_land_are_the_entrys_own_for_this_os_and_gpu():
    """Until feature_model_profiles supplies the active profile's records, S12 passes the
    entry's own tested[] filtered by this OS and accelerator kind (the kind only when known)."""
    entry = chat()
    entry["tested"] = [dict(entry["tested"][0]),
                       dict(entry["tested"][0], os="windows", runtime=f"{CUDA12} 9.0.0"),
                       dict(entry["tested"][0], accelerator="metal", runtime=f"{CUDA12} 8.0.0")]
    linux_cuda = {"os": "linux", "accelerator": {"kind": "cuda"}}
    got = [r["runtime"] for r in catalog.pass_records(entry, linux_cuda)]
    assert got == [entry["tested"][0]["runtime"]], got
    unknown_gpu = {"os": "linux", "accelerator": {"kind": "unknown"}}
    assert len(catalog.pass_records(entry, unknown_gpu)) == 2
    assert catalog.pass_records(entry, None) == []


def rt4_runtime_verdict_keeps_its_signature_and_answers():
    """RT-4: fit() and slice 3b still use runtime_verdict unchanged."""
    entry = chat()
    assert catalog.runtime_verdict(entry, sel(CUDA12, "2.75.0")) is None
    assert catalog.runtime_verdict(entry, sel(CUDA12, "2.25.2"))[0] == catalog.RUNTIME_TOO_OLD
    assert catalog.runtime_verdict(entry, None)[0] == catalog.UNKNOWN


TESTS = [t11_the_tiers, t11b_only_pass_records_with_a_readable_runtime_count,
         ec3_the_full_name_decides_never_the_version_alone,
         t11c_pass_records_until_profiles_land_are_the_entrys_own_for_this_os_and_gpu,
         rt4_runtime_verdict_keeps_its_signature_and_answers]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
