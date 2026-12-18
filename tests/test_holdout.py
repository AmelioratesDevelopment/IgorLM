#!/usr/bin/env python3
"""Tests for igorlm/holdout.py — the generic holdout window both A/Bs use.

feature_offset_gaps_phase5 (T-08): the evidence pack's holdout (a per-call coin flip) and the
capacity footer's (the arm of a 30-minute time bucket) are two instances of one Experiment:
a stamp file that starts the window at the first eligible call and ends it by itself, an env
prefix for the fraction, the days and an explicit end, and an arm. Pinned here: a zero
fraction never holds out, a bucketed arm is the same for every call in one bucket and varies
across buckets near the fraction, the window is stamped once and read without ever starting
it, the footer's stamp and env names are not the evidence pack's, and that a window that
cannot be kept holds nothing out. The evidence pack's own behaviour through its wrappers is
pinned where it always was, tests/test_evidence.py (RT-01).

Real temp files; nothing is mocked. Stdlib only.

Run: python3 tests/test_holdout.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import capacity  # noqa: E402
from igorlm import evidence  # noqa: E402
from igorlm import holdout  # noqa: E402

T0 = 1_800_000_000.0
DAY = 86400.0
BUCKET = 1800


def _exp(**kw):
    args = dict(file="x-holdout.json", env_prefix="IGORLM_X", fraction=0.3, days=14)
    args.update(kw)
    return holdout.Experiment(**args)


def t_08a_zero_fraction_never_holds_out_and_never_stamps():
    with tempfile.TemporaryDirectory() as d:
        e = _exp(fraction=0.0)
        arms = {e.arm(d, now=T0 + k * BUCKET, env={}, bucket_s=BUCKET) for k in range(500)}
        assert arms == {"on"}, arms
        assert {e.arm(d, now=T0, env={}) for _ in range(200)} == {"on"}
        assert not os.path.exists(os.path.join(d, "x-holdout.json")), "no window is stamped"
        assert e.fraction({}) == 0.0


def t_08b_a_bucketed_arm_is_stable_within_a_bucket_and_near_the_fraction_across_them():
    with tempfile.TemporaryDirectory() as d:
        e = _exp(fraction=0.3, days=3650)
        assert e.arm(d, now=T0, env={}, bucket_s=BUCKET) in ("on", "holdout")   # stamps at T0
        arms = []
        for k in range(2_000):
            start = T0 + k * BUCKET
            first = e.arm(d, now=start, env={}, bucket_s=BUCKET)
            for offset in (1, 600, BUCKET - 1):
                assert e.arm(d, now=start + offset, env={}, bucket_s=BUCKET) == first, (k, offset)
            arms.append(first)
        share = arms.count("holdout") / len(arms)
        assert 0.26 <= share <= 0.34 and set(arms) == {"on", "holdout"}, share
        again = [e.arm(d, now=T0 + k * BUCKET, env={}, bucket_s=BUCKET) for k in range(2_000)]
        assert again == arms, "the arm of a bucket is deterministic"


def t_08c_an_unbucketed_arm_is_a_coin_flip_near_the_fraction():
    with tempfile.TemporaryDirectory() as d:
        e = _exp(fraction=0.5)
        arms = [e.arm(d, now=T0, env={}) for _ in range(2_000)]
        assert 0.44 <= arms.count("holdout") / len(arms) <= 0.56 and set(arms) == {"on", "holdout"}


def t_08d_the_window_is_stamped_once_ends_by_itself_and_reading_never_starts_it():
    with tempfile.TemporaryDirectory() as d:
        e = _exp(fraction=1.0, days=14)
        assert e.read_window(d) is None and not os.listdir(d), "reading never starts a window"
        assert e.arm(d, now=T0, env={}) == "holdout"
        assert e.read_window(d) == (T0, T0 + 14 * DAY)
        assert e.arm(d, now=T0 + 14 * DAY - 1, env={}) == "holdout"
        assert e.arm(d, now=T0 + 14 * DAY, env={}) == "on", "the window closes by itself"
        assert e.window(d, now=T0 + 99, env={}) == (T0, T0 + 14 * DAY), "stamped once"
        with open(os.path.join(d, "x-holdout.json")) as f:
            stamp = json.load(f)
        assert stamp["start"] == T0 and stamp["fraction"] == 1.0, stamp


def t_08e_env_prefix_sets_fraction_days_and_an_explicit_end():
    with tempfile.TemporaryDirectory() as d:
        env = {"IGORLM_X_HOLDOUT": "1", "IGORLM_X_HOLDOUT_DAYS": "2"}
        e = _exp(fraction=0.0, days=14)
        assert e.arm(d, now=T0, env=env) == "holdout"
        assert e.read_window(d) == (T0, T0 + 2 * DAY), "the env's days, not the default's"
    with tempfile.TemporaryDirectory() as d:
        e = _exp(fraction=1.0)
        e.arm(d, now=T0, env={})
        early = {"IGORLM_X_HOLDOUT_END": "2000-01-01"}
        assert e.arm(d, now=T0 + 10, env=early) == "on", "an explicit end in the past closes it"
        bad = {"IGORLM_X_HOLDOUT_END": "not-a-date"}
        assert e.arm(d, now=T0 + 10, env=bad) == "on", "a malformed end closes it now"


def t_08f_a_window_that_cannot_be_kept_holds_nothing_out():
    with tempfile.TemporaryDirectory() as d:
        e = _exp(fraction=1.0)
        with open(os.path.join(d, "x-holdout.json"), "w") as f:
            f.write("{not json")
        assert e.arm(d, now=T0, env={}) == "on" and e.window(d, now=T0, env={}) is None
    with tempfile.TemporaryDirectory() as d:
        assert _exp(fraction=1.0).arm(os.path.join(d, "absent", "dir"), now=T0, env={}) == "on"
    with tempfile.TemporaryDirectory() as d:
        assert _exp(fraction=1.0).arm(d, now=T0, env={"IGORLM_X_HOLDOUT": "x"}) == "on"


def t_08g_the_footer_experiment_is_its_own_stamp_and_env_not_the_evidence_packs():
    foot, evi = capacity.EXPERIMENT, evidence.EXPERIMENT
    assert foot.file == "footer-holdout.json" and evi.file == "evidence-holdout.json"
    assert foot.env_prefix == "IGORLM_FOOTER" and evi.env_prefix == "IGORLM_EVIDENCE"
    assert (foot.default_fraction, foot.days) == (0.30, 14)
    assert foot.fraction_env == "IGORLM_FOOTER_HOLDOUT"
    assert foot.days_env == "IGORLM_FOOTER_HOLDOUT_DAYS"
    assert foot.end_env == "IGORLM_FOOTER_HOLDOUT_END"
    assert capacity.BUCKET_S == 1800
    with tempfile.TemporaryDirectory() as d:
        evidence.pick_arm(True, d, now=T0, env={"IGORLM_EVIDENCE_HOLDOUT": "1"})
        assert foot.read_window(d) is None, "the evidence window is not the footer's"
        foot.arm(d, now=T0 + 5, env={}, bucket_s=BUCKET)
        assert foot.read_window(d) == (T0 + 5, T0 + 5 + 14 * DAY)
        assert evidence.read_window(d) == (T0, T0 + 14 * DAY)


TESTS = [t_08a_zero_fraction_never_holds_out_and_never_stamps,
         t_08b_a_bucketed_arm_is_stable_within_a_bucket_and_near_the_fraction_across_them,
         t_08c_an_unbucketed_arm_is_a_coin_flip_near_the_fraction,
         t_08d_the_window_is_stamped_once_ends_by_itself_and_reading_never_starts_it,
         t_08e_env_prefix_sets_fraction_days_and_an_explicit_end,
         t_08f_a_window_that_cannot_be_kept_holds_nothing_out,
         t_08g_the_footer_experiment_is_its_own_stamp_and_env_not_the_evidence_packs]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
