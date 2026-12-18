#!/usr/bin/env python3
"""Tests for igorlm/bench_score.py: every aggregate of a bench run from the run document
alone (feature_igorlm_bench Task 2.6, FR-10, § Metrics; T-11, T-12, T-13).

  * T-11: per-tool pass rates and Wilson 95% intervals equal hand-computed values; p50/p90
    over ok calls only (as ledger_stats.per_tool); a tool that did not run is absent;
  * T-12: the offset score with fixed weights and mix equals the hand-computed value; an
    invented-fact task subtracts 0.5 x w; the headline is floored at 0; doubling the locate
    tasks does not move the overall when rates are equal (mix normalisation); a mix share for
    a tool that did not run is renormalised away (EC-1);
  * a judge verdict combines with the deterministic pass (bench_judge.combine): a judged
    failure fails the task, a refusal or a missing verdict in a judged run leaves the task
    out (counted as judge_excluded), and the judge never rescues a deterministic failure;
  * T-13: the bootstrap interval is identical across two calls (fixed seed); the size-class
    breakdown sums to the totals.

Pure functions over a hand-built run document; nothing is mocked.

Run: python3 tests/test_bench_score.py
"""
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from igorlm import bench_score as bs  # noqa: E402


def _t(tid, tool, size, passed, ms, claim, completion=0, ok=True, error=False, timeout=False,
       invented=False, source_bytes=4096):
    return {"id": tid, "tool": tool, "size_class": size, "pass": passed, "ok": ok,
            "error": error, "timeout": timeout, "invented": invented, "ms": ms,
            "source_bytes": source_bytes, "returned_chars": 100, "claim": claim,
            "prompt_tokens": 1000, "completion_tokens": completion, "checks": {},
            "answer": "", "answer_sha256": "0" * 64, "verdict": None, "contended": False}


def run_doc(weights=None, mix=None):
    """The hand-built run of the module docstring's hand computations."""
    tasks = [
        _t("L1", "locate", "S", True, 1000, 500, 50),
        _t("L2", "locate", "S", True, 2000, 400, 100),
        _t("L3", "locate", "M", True, 3000, 300, 30),
        _t("L4", "locate", "M", False, 500, 200, 10),
        _t("D1", "digest", "M", True, 10000, 1000, 400),
        _t("D2", "digest", "L", False, 8000, 900, 160, invented=True),
        _t("R1", "run_and_digest", "S", False, 100, 0, ok=False, error=True),
        _t("R2", "run_and_digest", "S", False, None, 0, ok=False, timeout=True),
    ]
    return {"schema": 1, "run_id": "20261122T100000Z-abc123", "mode": "quick",
            "target": "live",
            "corpus": {"version": "0.1", "split": "public", "sha256": "1" * 64,
                       "weights": weights, "reference_mix": mix},
            "sampler": {"baseline": {"vram_mib": 1000, "ram_mib": 4000},
                        "peak": {"vram_mib": 9000, "ram_mib": 6500}, "samples_n": 1800},
            "contention": {"sampled": True, "contended_calls": 0},
            "not_run": {"clew_digest": "clew is not installed"},
            "started_at": "2026-11-22T10:00:00Z", "finished_at": "2026-11-22T10:30:00Z",
            "tasks": tasks}


WEIGHTS = {"L1": 2, "L2": 1, "L3": 1, "L4": 4, "D1": 3, "D2": 1, "R1": 1, "R2": 1}
MIX = {"locate": 0.5, "digest": 0.3, "run_and_digest": 0.2}


# ---- T-11 -----------------------------------------------------------------------------------

def t11_per_tool_rates_and_wilson_intervals():
    s = bs.score(run_doc())
    loc, dig, rad = s["tools"]["locate"], s["tools"]["digest"], s["tools"]["run_and_digest"]
    assert (loc["n"], loc["pass"], loc["rate"]) == (4, 3, 0.75), loc
    assert loc["ci"] == [0.3006, 0.9544], loc["ci"]
    assert (dig["n"], dig["pass"], dig["ci"]) == (2, 1, [0.0945, 0.9055]), dig
    assert (rad["n"], rad["pass"], rad["rate"]) == (2, 0, 0.0) and rad["ci"][0] == 0.0, rad
    assert (rad["errors"], rad["timeouts"], dig["invented"]) == (1, 1, 1)
    assert (s["n"], s["passed"], s["pass_rate"]) == (8, 4, 0.5), "D-B1 (c): the plain average"


def t11_latency_is_over_ok_calls_only():
    s = bs.score(run_doc())
    loc = s["tools"]["locate"]
    assert (loc["p50_ms"], loc["p90_ms"]) == (1000, 3000), loc
    assert (s["tools"]["digest"]["p50_ms"], s["tools"]["digest"]["p90_ms"]) == (8000, 10000)
    rad = s["tools"]["run_and_digest"]
    assert rad["p50_ms"] is None and rad["p90_ms"] is None, "a fast failure never looks quick"
    assert (s["p50_ms"], s["p90_ms"]) == (2000, 10000), (s["p50_ms"], s["p90_ms"])


def t11_a_tool_that_did_not_run_is_absent_never_zero():
    s = bs.score(run_doc())
    assert "clew_digest" not in s["tools"], s["tools"].keys()
    assert s["not_run"] == {"clew_digest": "clew is not installed"}


def t11_rates_throughput_memory_and_realised_tokens():
    s = bs.score(run_doc())
    assert (s["invented_rate"], s["fail_rate"], s["timeout_rate"]) == (0.125, 0.125, 0.125), s
    assert s["tasks_per_hour"] == 16.0, s["tasks_per_hour"]
    assert s["tok_s_out_p50"] == 20.0, s["tok_s_out_p50"]
    assert s["src_kb_s_p50"] == 1.333, s["src_kb_s_p50"]
    assert (s["vram_peak_mib"], s["ram_peak_mib"]) == (8000, 2500), "peak above the baseline"
    assert s["realised_offset_tokens"] == 2200, s["realised_offset_tokens"]
    assert s["indicative"] is True, "a quick run is indicative only"
    doc = run_doc()
    doc["sampler"] = {"baseline": {"vram_mib": None, "ram_mib": 4000},
                      "peak": {"vram_mib": None, "ram_mib": 4100}, "samples_n": 3}
    s = bs.score(doc)
    assert s["vram_peak_mib"] is None and s["ram_peak_mib"] == 100, "no nvidia-smi: null, not 0"


def t11_realised_usd_is_priced_through_cost_py():
    pricing = {"rates": {"claude-opus-5-5": {"input": 4.0, "output": 20.0}}}
    s = bs.score(run_doc(), pricing=pricing)
    assert s["realised_offset_usd"] == round(2200 * 4.0 / 1e6, 6), s["realised_offset_usd"]
    assert "realised_offset_usd" not in bs.score(run_doc()), "no pricing, no USD figure"


def t11_corpus_errors_are_counted_apart_from_model_failures():
    doc = run_doc()
    bad = _t("X1", "draft", "S", False, None, 0, ok=False)
    bad["corpus_error"] = "out_path escapes the stage"
    doc["tasks"].append(bad)
    s = bs.score(doc)
    assert s["corpus_errors"] == 1 and s["n"] == 8 and "draft" not in s["tools"], s


def t11_the_judge_verdict_combines_with_the_deterministic_pass():
    doc = run_doc()
    by = {t["id"]: t for t in doc["tasks"]}
    by["D1"]["verdict"] = {"status": "fail", "pass": False}
    by["D2"]["verdict"] = {"status": "pass", "pass": True}      # D2 failed its checks
    s = bs.score(doc)
    assert (s["tools"]["digest"]["pass"], s["passed"]) == (0, 3), "the judge fails D1"
    assert s["realised_offset_tokens"] == 1200, "a judged failure offsets nothing"
    assert s["judge_excluded"] == 0, s
    doc = run_doc()
    by = {t["id"]: t for t in doc["tasks"]}
    by["D1"]["verdict"] = {"status": "judge_refused", "pass": None}
    s = bs.score(doc)
    assert s["n"] == 7 and s["tools"]["digest"]["n"] == 1 and s["judge_excluded"] == 1, s
    by["D1"]["verdict"] = {"status": "unjudged", "pass": None}
    assert bs.score(doc)["judge_excluded"] == 1, "a judged run's missing verdict is left out"
    by["D1"]["verdict"] = {"status": "pass", "pass": True}
    s = bs.score(doc)
    assert (s["tools"]["digest"]["pass"], s["judge_excluded"]) == (1, 0), s
    doc = run_doc()                                 # a judged run resumed after judging
    doc["judge"] = {"version": "uncal-opus-5-5-r1", "model": "claude-opus-5-5"}
    by = {t["id"]: t for t in doc["tasks"]}
    by["D1"]["judged"] = True                        # verdict None: run after the judging
    s = bs.score(doc)
    assert (s["tools"]["digest"]["n"], s["judge_excluded"]) == (1, 1), "never an unchecked pass"
    doc["judge"] = None
    assert bs.score(doc)["tools"]["digest"]["pass"] == 1, "an unjudged run keeps its pass"


# ---- T-12 -----------------------------------------------------------------------------------

def t12_offset_with_fixed_weights_and_mix():
    s = bs.score(run_doc(WEIGHTS, MIX))
    assert s["tools"]["locate"]["offset_rate"] == 0.5, s["tools"]["locate"]
    assert s["tools"]["digest"]["offset_rate"] == 0.625, "D2 invented: 3 - 0.5 x 1 over 4"
    assert s["offset"] == 43.75, s["offset"]
    assert s["offset_basis"] == {"weights": "reference", "mix": "reference"}, s["offset_basis"]
    s = bs.score(run_doc())
    assert s["offset"] == 33.33 and s["offset_basis"] == {"weights": "unweighted",
                                                          "mix": "equal"}, s


def t12_the_headline_is_floored_at_zero():
    doc = run_doc()
    for t in doc["tasks"]:
        t["pass"], t["invented"] = False, True
    s = bs.score(doc)
    assert s["offset"] == 0.0 and s["tools"]["locate"]["offset_rate"] == -0.5, s


def t12_more_tasks_of_one_tool_do_not_move_the_overall():
    base = bs.score(run_doc(WEIGHTS, MIX))["offset"]
    doc = run_doc(dict(WEIGHTS), MIX)
    extra = []
    for t in doc["tasks"]:
        if t["tool"] == "locate":
            twin = copy.deepcopy(t)
            twin["id"] = t["id"] + "b"
            doc["corpus"]["weights"][twin["id"]] = WEIGHTS[t["id"]]
            extra.append(twin)
    doc["tasks"] += extra
    assert bs.score(doc)["offset"] == base, "the mix, not the task count, weights a tool"


def t12_a_mix_share_for_a_tool_that_did_not_run_is_renormalised():
    mix = {"locate": 0.25, "digest": 0.15, "run_and_digest": 0.1, "clew_digest": 0.5}
    assert bs.score(run_doc(WEIGHTS, mix))["offset"] == 43.75


def t12_partial_weights_fall_back_to_unweighted_for_every_task():
    weights = dict(WEIGHTS)
    del weights["L1"]
    s = bs.score(run_doc(weights, MIX))
    assert s["offset_basis"]["weights"] == "unweighted", "never a mix of the two bases"


def t12_a_weight_of_zero_or_less_counts_as_the_minimum():
    weights = dict(WEIGHTS, L4=-15, D2=0)
    s = bs.score(run_doc(weights, MIX))
    assert s["offset_basis"]["weights"] == "reference" and s["offset"] is not None, s
    assert s["tools"]["locate"]["offset_rate"] == round(4 / 5, 4), s["tools"]["locate"]


# ---- T-13 -----------------------------------------------------------------------------------

def t13_the_bootstrap_interval_is_reproducible():
    a, b = bs.score(run_doc(WEIGHTS, MIX)), bs.score(run_doc(WEIGHTS, MIX))
    assert a["offset_ci"] == b["offset_ci"], (a["offset_ci"], b["offset_ci"])
    lo, hi = a["offset_ci"]
    assert 0.0 <= lo <= a["offset"] <= hi <= 100.0, a["offset_ci"]
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), "byte-identical"


def t13_size_classes_sum_to_the_totals():
    s = bs.score(run_doc(WEIGHTS, MIX))
    sizes = s["size_classes"]
    assert set(sizes) == {"S", "M", "L"}, sizes.keys()
    assert sum(c["n"] for c in sizes.values()) == s["n"]
    assert sum(c["pass"] for c in sizes.values()) == s["passed"]
    assert sum(c["realised_offset_tokens"] for c in sizes.values()) == 2200
    assert (sizes["S"]["n"], sizes["S"]["pass"], sizes["L"]["pass"]) == (4, 2, 0), sizes


def t13_an_empty_run_scores_without_dividing_by_zero():
    doc = run_doc()
    doc["tasks"] = []
    s = bs.score(doc)
    assert s["n"] == 0 and s["offset"] is None and s["tools"] == {}, s


if __name__ == "__main__":
    fx.run([t11_per_tool_rates_and_wilson_intervals, t11_latency_is_over_ok_calls_only,
            t11_a_tool_that_did_not_run_is_absent_never_zero,
            t11_rates_throughput_memory_and_realised_tokens,
            t11_realised_usd_is_priced_through_cost_py,
            t11_corpus_errors_are_counted_apart_from_model_failures,
            t11_the_judge_verdict_combines_with_the_deterministic_pass,
            t12_offset_with_fixed_weights_and_mix, t12_the_headline_is_floored_at_zero,
            t12_more_tasks_of_one_tool_do_not_move_the_overall,
            t12_a_mix_share_for_a_tool_that_did_not_run_is_renormalised,
            t12_partial_weights_fall_back_to_unweighted_for_every_task,
            t12_a_weight_of_zero_or_less_counts_as_the_minimum,
            t13_the_bootstrap_interval_is_reproducible, t13_size_classes_sum_to_the_totals,
            t13_an_empty_run_scores_without_dividing_by_zero])
