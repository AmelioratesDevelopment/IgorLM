"""Every aggregate of an IgorLM bench run, from the run document alone (feature_igorlm_bench
Task 2.6, FR-10, § Metrics).

WHY THIS EXISTS. The CLI report, record validation (Phase 4) and the dashboard all show the same
numbers, so one function computes them: score(run). It reads only the stored per-task results
(and the corpus weights and reference mix the run copied from its manifest), so a stored run
re-scores byte-identically, offline, for ever (NFR-4).

  * Per-tool pass rate with a Wilson 95% interval. A tool that did not run is absent, never 0.
  * The offset score (the headline, D-B1): per tool, the weighted share of tasks passed, where
    a task that invented a fact subtracts INVENTED_PENALTY x its weight (D-B2); overall,
    100 x the reference mix over the tools that ran (renormalised, EC-1), floored at 0.
    Before corpus 1.0 freezes weights and a mix (Task 2.7) every task weighs 1 and the tools
    count equally; `offset_basis` says which basis was used, and a corpus whose weights miss
    any task falls back to unweighted for every task, never a mix of the two. A weight below
    MIN_WEIGHT (a reference claim of 0 or less) counts as MIN_WEIGHT.
  * The interval: a bootstrap over tasks, stratified by tool, with a fixed seed.
  * Latency over ok calls only (a fast failure must not look quick), as ledger_stats.per_tool;
    the percentile is ledger_stats.percentile, the house's one nearest-rank rule.
  * Throughput (output tokens per second of the whole call: the ledger keeps no generation
    time), failure, timeout and invented-fact rates, peak VRAM and RAM above the baseline,
    the realised offset tokens (the claim of passing tasks) and, given a pricing table, their
    USD estimate at the frontier input rate through cost.py.
  * The same figures per input size class (S/M/L).

Tasks recorded as corpus errors (EC-23) are a corpus problem, not a model failure: they are
counted in `corpus_errors` and left out of every rate.

A task's pass is bench_judge.combine(deterministic pass, verdict), the judge's one rule: a
judged failure fails the task, the judge never rescues a deterministic failure, and a
refusal or the UNJUDGED marker (combine() gives None) leaves the task out of every rate,
counted in `judge_excluded`. In a judged run, a judged task (`judged`, recorded by the
runner from the corpus rubric) that passed its checks but carries no verdict at all is left
out the same way: a pass the judge never checked never counts. Stdlib only (NFR-5); pure.

The public helpers (ok_call, task_weights, tool_mix, by_tool, overall_offset, offset_terms,
terms_offset, mixed_offset, judged_tasks, tasks_per_hour) are also bench_compare's (Phase
C1): its paired bootstrap recomputes the offset through them, so a comparison never has a
second formula.
"""
from __future__ import annotations

import datetime
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from igorlm import bench_judge
from igorlm import ledger_stats

SCHEMA = 1
SIZE_CLASSES = ("S", "M", "L")
Z95 = 1.959963984540054
MIN_WEIGHT = 1.0                     # a claim can be <= 0 (answer longer than its source)
INVENTED_PENALTY = 0.5               # D-B2: a confidently wrong answer costs more than an error
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 20261122
RATE_DIGITS = 4
SCORE_DIGITS = 2


def wilson(passed: int, n: int, z: float = Z95) -> list[float] | None:
    """The Wilson score interval [lo, hi] for `passed` of `n`, or None for n = 0."""
    if n <= 0:
        return None
    p = passed / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), RATE_DIGITS), round(min(1.0, centre + half),
                                                               RATE_DIGITS)]


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, RATE_DIGITS) if whole else None


def ok_call(t: Mapping) -> bool:
    """A call that answered in time with a measured duration (latency counts only these)."""
    return bool(t.get("ok")) and not t.get("timeout") and isinstance(t.get("ms"), (int, float))


def _per_second(ts: Iterable[Mapping], numerator) -> list[float]:
    return [numerator(t) / (t["ms"] / 1000) for t in ts if ok_call(t) and t["ms"] > 0]


def _p50(values: Sequence[float], digits: int) -> float | None:
    v = ledger_stats.percentile(values, 0.5)
    return None if v is None else round(v, digits)


# ---- the offset score -----------------------------------------------------------------------
def task_weights(run: Mapping, tasks: Sequence[Mapping]) -> tuple[dict[str, float], str]:
    """({task id: w_t}, basis): the manifest's weights when they cover every task, else 1."""
    stored = (run.get("corpus") or {}).get("weights")
    if isinstance(stored, Mapping) and tasks and all(
            isinstance(stored.get(t["id"]), (int, float)) for t in tasks):
        return {t["id"]: max(MIN_WEIGHT, float(stored[t["id"]])) for t in tasks}, "reference"
    return {t["id"]: 1.0 for t in tasks}, "unweighted"


def tool_mix(run: Mapping, tools: Iterable[str]) -> tuple[dict[str, float], str]:
    """({tool: share}, basis) over the tools that ran, renormalised (EC-1)."""
    tools = sorted(set(tools))
    stored = (run.get("corpus") or {}).get("reference_mix")
    if isinstance(stored, Mapping):
        shares = {t: float(stored[t]) for t in tools
                  if isinstance(stored.get(t), (int, float)) and stored[t] > 0}
        total = sum(shares.values())
        if total > 0 and len(shares) == len(tools):
            return {t: s / total for t, s in shares.items()}, "reference"
    return ({t: 1 / len(tools) for t in tools} if tools else {}), "equal"


def offset_terms(tasks: Sequence[Mapping], w: Mapping[str, float]) -> list[tuple[float, float]]:
    """(credit, weight) per task: w if it passed, −penalty·w if it invented a fact, else 0."""
    return [(w[t["id"]] if t.get("pass") else
             (-INVENTED_PENALTY * w[t["id"]] if t.get("invented") else 0.0), w[t["id"]])
            for t in tasks]


def terms_offset(terms: Sequence[tuple[float, float]]) -> float | None:
    """Σ credit / Σ weight of one tool's offset_terms (None without weight)."""
    den = sum(d for _, d in terms)
    return None if den <= 0 else sum(c for c, _ in terms) / den


def _tool_offset(tasks: Sequence[Mapping], w: Mapping[str, float]) -> float | None:
    """Σ (pass·w − penalty·w·invented) / Σ w for one tool's tasks."""
    return terms_offset(offset_terms(tasks, w))


def by_tool(tasks: Iterable[Mapping]) -> dict[str, list[Mapping]]:
    """{tool: its tasks, in their order}."""
    out: dict[str, list[Mapping]] = {}
    for t in tasks:
        out.setdefault(t["tool"], []).append(t)
    return out


def overall_offset(groups: Mapping[str, Sequence[Mapping]], w: Mapping[str, float],
                   mix: Mapping[str, float]) -> float | None:
    """100 x the mix-weighted per-tool offsets, floored at 0 (None when a tool has none)."""
    return mixed_offset({tool: _tool_offset(ts, w) for tool, ts in groups.items()}, mix)


def mixed_offset(rates: Mapping[str, float | None], mix: Mapping[str, float]) -> float | None:
    """100 x Σ mix·rate over the tools, floored at 0 (None when a tool has no rate)."""
    if not rates or any(r is None for r in rates.values()):
        return None
    return max(0.0, 100 * sum(mix[tool] * rates[tool] for tool in rates))


def _bootstrap(groups: Mapping[str, Sequence[Mapping]], w: Mapping[str, float],
               mix: Mapping[str, float]) -> list[float] | None:
    """The 95% bootstrap interval of the overall offset, stratified by tool, fixed seed."""
    if not groups:
        return None
    rng = random.Random(BOOTSTRAP_SEED)
    names = sorted(groups)
    draws = []
    for _ in range(BOOTSTRAP_N):
        sample = {tool: rng.choices(groups[tool], k=len(groups[tool])) for tool in names}
        value = overall_offset(sample, w, mix)
        if value is not None:
            draws.append(value)
    lo, hi = ledger_stats.percentile(draws, 0.025), ledger_stats.percentile(draws, 0.975)
    return None if lo is None else [round(lo, SCORE_DIGITS), round(hi, SCORE_DIGITS)]


# ---- per tool and per size class ------------------------------------------------------------
def _latency(tasks: Iterable[Mapping]) -> tuple[Any, Any]:
    ms = [t["ms"] for t in tasks if ok_call(t)]
    return ledger_stats.percentile(ms, 0.5), ledger_stats.percentile(ms, 0.9)


def _tool_block(tasks: Sequence[Mapping], w: Mapping[str, float]) -> dict:
    n, passed = len(tasks), sum(1 for t in tasks if t.get("pass"))
    p50, p90 = _latency(tasks)
    offset = _tool_offset(tasks, w)
    return {"n": n, "pass": passed, "rate": _rate(passed, n), "ci": wilson(passed, n),
            "offset_rate": None if offset is None else round(offset, RATE_DIGITS),
            "p50_ms": p50, "p90_ms": p90,
            "timeouts": sum(1 for t in tasks if t.get("timeout")),
            "errors": sum(1 for t in tasks if t.get("error")),
            "invented": sum(1 for t in tasks if t.get("invented"))}


def _realised(tasks: Iterable[Mapping]) -> int:
    return sum(t.get("claim") or 0 for t in tasks if t.get("pass"))


def _size_block(tasks: Sequence[Mapping], run: Mapping, w: Mapping[str, float]) -> dict:
    groups = by_tool(tasks)
    mix, _ = tool_mix(run, groups)
    offset = overall_offset(groups, w, mix)
    passed = sum(1 for t in tasks if t.get("pass"))
    return {"n": len(tasks), "pass": passed, "rate": _rate(passed, len(tasks)),
            "offset": None if offset is None else round(offset, SCORE_DIGITS),
            "realised_offset_tokens": _realised(tasks)}


# ---- run-level figures ----------------------------------------------------------------------
def _hours(run: Mapping, tasks: Sequence[Mapping]) -> float | None:
    """The run's wall-clock hours from its stamps, else the sum of its calls' ms."""
    try:
        start = datetime.datetime.fromisoformat(run["started_at"].replace("Z", "+00:00"))
        end = datetime.datetime.fromisoformat(run["finished_at"].replace("Z", "+00:00"))
        seconds = (end - start).total_seconds()
    except (KeyError, AttributeError, TypeError, ValueError):
        seconds = sum(t["ms"] for t in tasks if isinstance(t.get("ms"), (int, float))) / 1000
    return seconds / 3600 if seconds > 0 else None


def _above_baseline(sampler: Mapping | None, key: str) -> int | None:
    sampler = sampler or {}
    base = (sampler.get("baseline") or {}).get(key)
    peak = (sampler.get("peak") or {}).get(key)
    return None if base is None or peak is None else peak - base


def realised_usd(tokens: int, pricing: Mapping) -> float | None:
    """`tokens` at the frontier model's input rate (cost.py's table and rate lookup)."""
    from igorlm import cost                     # lazy: only a priced report needs it
    rate, _ = cost._rate(cost.FALLBACK_OFFSET_MODEL, pricing)
    return None if not rate else round(tokens * rate["input"] / 1e6, 6)


def _rates(tasks: Sequence[Mapping]) -> dict:
    n = len(tasks)
    return {"invented_rate": _rate(sum(1 for t in tasks if t.get("invented")), n),
            "fail_rate": _rate(sum(1 for t in tasks if t.get("error")), n),
            "timeout_rate": _rate(sum(1 for t in tasks if t.get("timeout")), n)}


def tasks_per_hour(run: Mapping, tasks: Sequence[Mapping]) -> float | None:
    """len(tasks) over the run's wall-clock hours (None without a duration)."""
    hours = _hours(run, tasks)
    return round(len(tasks) / hours, 1) if hours else None


def _throughput(run: Mapping, tasks: Sequence[Mapping]) -> dict:
    p50, p90 = _latency(tasks)
    return {"tasks_per_hour": tasks_per_hour(run, tasks),
            "tok_s_out_p50": _p50(_per_second(tasks, lambda t: t.get("completion_tokens") or 0),
                                  1),
            "src_kb_s_p50": _p50(_per_second(tasks, lambda t: (t.get("source_bytes") or 0)
                                             / 1024), 3),
            "p50_ms": p50, "p90_ms": p90}


def _missing_verdict(run: Mapping, t: Mapping) -> bool:
    """A judged run's judged task that passed its checks and has no verdict at all (for one,
    run after the judging): never a pass the judge did not check."""
    return bool(run.get("judge") and t.get("judged") and t.get("pass")
                and t.get("verdict") is None)


def judged_tasks(run: Mapping, tasks: Iterable[Mapping]) -> tuple[list[Mapping], int]:
    """(the tasks with pass = combine(pass, verdict), how many were left out)."""
    kept, excluded = [], 0
    for t in tasks:
        final = (None if _missing_verdict(run, t)
                 else bench_judge.combine(bool(t.get("pass")), t.get("verdict")))
        if final is None:
            excluded += 1
        else:
            kept.append(t if final == bool(t.get("pass")) else {**t, "pass": final})
    return kept, excluded


def score(run: Mapping, pricing: Mapping | None = None) -> dict:
    """Every FR-10 aggregate of `run` (module docstring). `pricing` (cost.load_pricing()'s
    shape) adds the realised offset in USD; without it the result is fully reproducible."""
    every = list(run.get("tasks") or [])
    tasks, judge_excluded = judged_tasks(run, (t for t in every if not t.get("corpus_error")))
    w, weights_basis = task_weights(run, tasks)
    groups = by_tool(tasks)
    mix, mix_basis = tool_mix(run, groups)
    offset = overall_offset(groups, w, mix)
    passed = sum(1 for t in tasks if t.get("pass"))
    out = {"schema": SCHEMA, "corpus": (run.get("corpus") or {}).get("version"),
           "mode": run.get("mode"), "indicative": run.get("mode") != "full",
           "n": len(tasks), "passed": passed, "pass_rate": _rate(passed, len(tasks)),
           "offset": None if offset is None else round(offset, SCORE_DIGITS),
           "offset_ci": _bootstrap(groups, w, mix),
           "offset_basis": {"weights": weights_basis, "mix": mix_basis},
           **_rates(tasks), **_throughput(run, tasks),
           "vram_peak_mib": _above_baseline(run.get("sampler"), "vram_mib"),
           "ram_peak_mib": _above_baseline(run.get("sampler"), "ram_mib"),
           "realised_offset_tokens": _realised(tasks),
           "tools": {tool: _tool_block(ts, w) for tool, ts in sorted(groups.items())},
           "size_classes": {c: _size_block([t for t in tasks if t.get("size_class") == c],
                                           run, w) for c in SIZE_CLASSES},
           "not_run": dict(run.get("not_run") or {}),
           "corpus_errors": sum(1 for t in every if t.get("corpus_error")),
           "judge_excluded": judge_excluded,
           "judge": (run.get("judge") or {}).get("version"),
           "contended_calls": sum(1 for t in tasks if t.get("contended"))}
    if pricing is not None:
        out["realised_offset_usd"] = realised_usd(out["realised_offset_tokens"], pricing)
    return out
