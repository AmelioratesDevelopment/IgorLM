#!/usr/bin/env python3
"""Tests for igorlm/lms_variants.py, the one owner of "is this LM Studio row model X"
(plan bug_vision_two_variants, FR-1, FR-2, FR-10, NFR-1).

Why this exists (2026-11-18, the laptop test): with the Q4_K_M and Q8_0 files of
qwen3-vl-4b-instruct on disk, LM Studio lists them as `qwen3-vl-4b-instruct@q4_k_m` and
`qwen3-vl-4b-instruct@q8_0`, and no LOCAL row carries the bare key any more (V-1). Every
bare-key `==` in IgorLM then saw "NO local copy" and ran a pointless `lms get`.

HERMETIC: pure functions over a synthetic fixture of that listing (tests/fixtures/
lms_ls_vision_two_variants.json, its "_source" describes it). No test double, no
`lms`, no port, no HOME. Stdlib only: this suite runs on system python3 (NFR-1).

Run: python3 tests/test_lms_variants.py (from the repo root)
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
from igorlm import lms_variants as lv  # noqa: E402

KEY = "qwen3-vl-4b-instruct"
Q4_FILE = "lmstudio-community/Qwen3-VL-4B-Instruct-GGUF/Qwen3-VL-4B-Instruct-Q4_K_M.gguf"
Q8_FILE = "lmstudio-community/Qwen3-VL-4B-Instruct-GGUF/Qwen3-VL-4B-Instruct-Q8_0.gguf"


def _two_variant_rows():
    with open(os.path.join(FIXTURES, "lms_ls_vision_two_variants.json")) as f:
        return json.load(f)["rows"]


def rt06_prefix_similar_keys_never_match_and_a_pinned_want_is_exact():
    """RT-06 (FR-1 negative, EC-08, EC-09): the family is split on '@', never startswith."""
    for other in ("qwen3-vl-4b-instruct-abliterated", "qwen3-vl-4b-instruct-abliterated@q4_k_m",
                  "qwen3-vl-8b-instruct", "lmstudio-community/qwen3-vl-4b-instructx",
                  "qwen3-vl-4b-instructx@q4_k_m", "", None):
        assert not lv.same_model(other, KEY), other
    for same in (KEY, f"{KEY}@q4_k_m", f"{KEY}@q8_0", f"{KEY}@Q4_K_M"):
        assert lv.same_model(same, KEY), same
    want = f"{KEY}@q8_0"                                    # IGORLM_VISION_MODEL-style
    assert lv.same_model(f"{KEY}@q8_0", want) and lv.same_model(f"{KEY}@Q8_0", want)
    assert not lv.same_model(f"{KEY}@q4_k_m", want) and not lv.same_model(KEY, want)
    local = lv.local_variants(_two_variant_rows(), want)
    assert [r["modelKey"] for r in local] == [f"{KEY}@q8_0"], local


def rt07_pick_variant_prefers_the_pinned_quant_case_insensitively():
    """RT-07 (FR-2, FR-10, EC-02, EC-14, EC-15)."""
    rows = _two_variant_rows()
    q4 = lv.pick_variant(rows, KEY, "q4_k_m")
    assert q4["modelKey"] == f"{KEY}@q4_k_m" and q4["path"] == Q4_FILE, q4
    assert lv.pick_variant(rows, KEY, "Q4_K_M") is q4
    q8 = lv.pick_variant(rows, KEY, "q8_0")
    assert q8["modelKey"] == f"{KEY}@q8_0" and q8["path"] == Q8_FILE, q8
    assert lv.split_key("qwen/qwen3.8-27b@q4_k_m") == ("qwen/qwen3.8-27b", "q4_k_m")
    assert lv.split_key(KEY) == (KEY, None)
    assert lv.split_key(f"{KEY}@Q8_0") == (KEY, "q8_0")
    assert lv.split_key("https://huggingface.co/a/B-GGUF@q4_k_m")[1] == "q4_k_m"
    # A bare-key row carries its quant in quantization.name (one variant, EC-01).
    bare = dict(rows[0], modelKey=KEY)
    assert lv.row_quant(bare) == "q4_k_m"
    assert lv.pick_variant([bare], KEY, "q4_k_m") is bare


def t_d1_without_the_pinned_quant_another_local_variant_is_picked():
    """EC-07 / D-1: the pinned Q4_K_M absent, the local Q8_0 is used (no download); the
    LM Link row is never a candidate, whatever its quant."""
    rows = [r for r in _two_variant_rows() if r["modelKey"] != f"{KEY}@q4_k_m"]
    got = lv.pick_variant(rows, KEY, "q4_k_m")
    assert got is not None and got["modelKey"] == f"{KEY}@q8_0", got
    assert lv.pick_variant([rows[-1]], KEY, "q4_k_m") is None      # the peer row alone
    assert lv.pick_variant([], KEY, "q4_k_m") is None
    assert lv.pick_variant(None, KEY, "q4_k_m") is None


def t_v1_only_the_local_rows_are_local_variants():
    """V-1's third row (the LM Link peer's bare-key copy) is never local (FR-5)."""
    rows = _two_variant_rows()
    assert [r["modelKey"] for r in lv.local_variants(rows, KEY)] == [f"{KEY}@q4_k_m",
                                                                     f"{KEY}@q8_0"]
    assert len(lv.variants(rows, KEY)) == 3
    assert not lv.is_local(rows[2]) and lv.is_local(rows[0])
    assert lv.local_variants([{"modelKey": KEY, "deviceIdentifier": None}, "junk", None],
                             KEY) == [{"modelKey": KEY, "deviceIdentifier": None}]


def t_weights_relpath_strips_only_a_device_hash_prefix():
    """RT-08's rule: a row's path minus an LM Link `devicehash:` prefix."""
    rows = _two_variant_rows()
    assert lv.weights_relpath(rows[0]) == Q4_FILE
    assert lv.weights_relpath(rows[2]) == Q4_FILE                   # peer prefix stripped
    assert lv.weights_relpath({"path": "C:/models/x.gguf"}) == "C:/models/x.gguf"
    assert lv.weights_relpath({"path": ""}) is None
    assert lv.weights_relpath({}) is None


def t_is_pinned_variant_is_the_key_or_the_key_at_the_pinned_quant():
    """FR-8's rule for catalog entries: the bare key (one variant: the file check decides) or
    key@<pinned quant>; another quant is not the entry's variant."""
    assert lv.is_pinned_variant(KEY, KEY, "Q4_K_M")
    assert lv.is_pinned_variant(f"{KEY}@q4_k_m", KEY, "Q4_K_M")
    assert not lv.is_pinned_variant(f"{KEY}@q8_0", KEY, "Q4_K_M")
    assert not lv.is_pinned_variant("qwen3-vl-4b-instruct-abliterated@q4_k_m", KEY, "Q4_K_M")
    assert lv.is_pinned_variant(f"{KEY}@q8_0", KEY, None)          # no pinned quant: family


def t_malformed_rows_never_raise_and_with_quant_sets_the_suffix():
    """A row whose quantization is not an object reads as "no quant" (the probe must never
    raise on one odd row); with_quant sets or keeps the `@quant` suffix (EC-09's URL)."""
    assert lv.row_quant({"modelKey": KEY, "quantization": "Q4_K_M"}) is None
    assert lv.row_quant({"modelKey": KEY, "quantization": None}) is None
    assert lv.pick_variant([{"modelKey": KEY, "quantization": "x"}], KEY, "q4_k_m") == \
        {"modelKey": KEY, "quantization": "x"}
    url = "https://huggingface.co/lmstudio-community/Qwen3-VL-4B-Instruct-GGUF"
    assert lv.with_quant(url + "@q4_k_m", "Q8_0") == url + "@q8_0"
    assert lv.with_quant(url + "@q4_k_m", None) == url + "@q4_k_m"
    assert lv.with_quant(url, "q8_0") == url + "@q8_0"


TESTS = [rt06_prefix_similar_keys_never_match_and_a_pinned_want_is_exact,
         rt07_pick_variant_prefers_the_pinned_quant_case_insensitively,
         t_d1_without_the_pinned_quant_another_local_variant_is_picked,
         t_v1_only_the_local_rows_are_local_variants,
         t_weights_relpath_strips_only_a_device_hash_prefix,
         t_is_pinned_variant_is_the_key_or_the_key_at_the_pinned_quant,
         t_malformed_rows_never_raise_and_with_quant_sets_the_suffix]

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
