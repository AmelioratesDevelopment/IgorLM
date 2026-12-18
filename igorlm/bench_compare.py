"""Compare stored IgorLM bench runs, paired over the tasks they share (feature_igorlm_bench
Phase C1, FR-C1..FR-C7, NFR-C1).

WHY THIS EXISTS. Two models measured on the same machine answer the same corpus tasks, so the
useful question is paired: on the tasks both runs answered, which model passed more, by how
much, and is that bigger than the noise? Comparing two per-run Wilson intervals by eye hides
real differences at n of about 9 per tool; the discordant pairs carry the signal.

  * comparability() is the one site that decides whether runs measured the same thing. It is
    a table of rules (RULES): some refusals can never be lifted by --allow (corpus content,
    split, the same run twice, too few shared tasks; the judge rules yield only to
    --deterministic, which drops the verdicts), four can be lifted with --allow (hardware,
    commit, runtime, target) and then become caveats, and the rest are caveats only
    (contention, an unfinished or quick run, runs graded by different grader versions, runs
    whose clew tasks ran on different clew or doxygen versions, the unweighted basis, corpus
    0.1 "coarse", a repeatability pair).
  * Every run is cut down to the task ids that count in every run (no corpus error, not left
    out by the judge), all under one scoring basis (basis_for), and scored by
    bench_score.score(): there is no second formula. The paired bootstrap recomputes the
    offset through bench_score's own helpers.
  * Per tool: the rate delta with a paired bootstrap interval, the discordant counts and the
    exact two-sided McNemar p. Overall: the offset delta with a bootstrap stratified by tool,
    the pass-rate and invented-rate deltas, and the offset delta per size class. "better" and
    "worse" are said only when the 95% interval excludes 0 and, per tool, McNemar's p < 0.05
    too (a percentile bootstrap over about 9-20 paired tasks is anti-conservative).
  * Speed, over tasks ok in both runs only: p50 latency per tool and the median per-task
    latency ratio with a bootstrap interval; output tokens per call-second; tasks per hour;
    VRAM and RAM peaks. Across different hardware (allowed) speed is left out.

compare() returns one schema-1 document (the CLI's --json and the Phase C5 view); text()
renders it. Pure and stdlib only: no network, no writes, and fixed seeds, so the same inputs
give a byte-identical document.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

from igorlm import bench_score
from igorlm import bench_validity
from igorlm import ledger_stats

SCHEMA = 1
MIN_SHARED = 20
ALLOWABLE = ("hardware", "commit", "runtime", "target")
COARSE_VERSIONS = frozenset({"0.1"})
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 20261124
P_DIGITS = 4
ALPHA = 0.05                         # a per-tool verdict also needs McNemar p < ALPHA
RATIO_DIGITS = 3
BETTER, WORSE, UNCLEAR, NOT_MEASURED = ("better", "worse", "no clear difference",
                                        "not measured")
TOK_S_LABEL = "output tokens per call-second"
TPH_BASIS = "whole run, not paired"   # wall clock covers every task the run recorded
REFUSE, LIFTABLE, CAVEAT = "refuse", "allowable", "caveat"
FOOTNOTE = ("With {k} tools compared, about one tool in 20 can show \"better\" or \"worse\" by "
            "chance alone (95% intervals); the McNemar p is per tool and not corrected.")
LEGEND = "B only = this run passed and the baseline failed; A only = the reverse."


# ---- reading run facts ----------------------------------------------------------------------
def _get(doc: Any, *path: str) -> Any:
    for key in path:
        doc = doc.get(key) if isinstance(doc, Mapping) else None
    return doc


def _id(run: Mapping) -> str:
    return str(run.get("run_id"))


def _same_corpus(a: Mapping, b: Mapping) -> bool:
    """Two corpus blocks name the same content (FR-C8); a block without content_sha256 (a run
    older than C1) is matched on the manifest's sha256."""
    ca, cb = a.get("content_sha256"), b.get("content_sha256")
    if ca and cb:
        return ca == cb
    return a.get("sha256") == b.get("sha256")


def _corpus_label(run: Mapping) -> str:
    corpus = run.get("corpus") or {}
    ident = corpus.get("content_sha256") or corpus.get("sha256") or "?"
    return f"{_id(run)} (corpus {corpus.get('version')}, {ident[:12]})"


def _judge(run: Mapping) -> str | None:
    return _get(run, "judge", "version") if run.get("judge") else None


def _hardware(run: Mapping) -> dict:
    hw = run.get("hardware") or {}
    return {"gpus": [g.get("name") for g in hw.get("gpus") or () if isinstance(g, Mapping)],
            "class": hw.get("gpu_class"), "accelerator": hw.get("accelerator"),
            "driver": hw.get("driver")}


def _runtime(run: Mapping) -> tuple[Any, Any]:
    rt = _get(run, "lmstudio", "runtime") or {}
    return rt.get("name"), rt.get("version")


def _contended(run: Mapping) -> int:
    counted = sum(1 for t in run.get("tasks") or () if t.get("contended"))
    return max(counted, _get(run, "contention", "contended_calls") or 0)


# ---- shared tasks and the scoring basis (FR-C3, FR-C4) --------------------------------------
def _strip_judge(run: Mapping) -> dict:
    """A copy of `run` with no judge and no verdicts (--deterministic)."""
    return {**run, "judge": None,
            "tasks": [{**t, "verdict": None} for t in run.get("tasks") or ()]}


def _source(run: Mapping, deterministic: bool) -> Mapping:
    return _strip_judge(run) if deterministic else run


def _valid_ids(run: Mapping) -> dict[str, str]:
    """{task id: tool} of the tasks that count: no corpus error, not left out by the judge."""
    tasks = [t for t in run.get("tasks") or () if not t.get("corpus_error")]
    kept, _ = bench_score.judged_tasks(run, tasks)
    return {t["id"]: t["tool"] for t in kept}


def _absence(runs: Sequence[Mapping], valid: Sequence[Mapping[str, str]], tool: str) -> str:
    """Why `tool` is not compared, naming the first run it is missing from."""
    for run, ids in zip(runs, valid):
        reason = (run.get("not_run") or {}).get(tool)
        if reason:
            return f"not run in {_id(run)}: {reason}"
        if tool not in ids.values():
            return f"no task of it counts in {_id(run)}"
    return "no task of it is shared by every run"


def shared_tasks(runs: Sequence[Mapping], tools: Iterable[str] | None = None,
                 deterministic: bool = False) -> tuple[dict[str, str], dict[str, str]]:
    """({task id: tool} kept in every run, {tool: why it is not compared}) (FR-C3)."""
    valid = [_valid_ids(_source(r, deterministic)) for r in runs]
    if not valid:
        return {}, {}
    wanted = set(tools) if tools else None
    shared = {i: tool for i, tool in valid[0].items()
              if all(i in v for v in valid[1:]) and (wanted is None or tool in wanted)}
    seen = {tool for ids in valid for tool in ids.values()} | (wanted or set())
    present = set(shared.values())
    absent = sorted(t for t in seen if t not in present and (wanted is None or t in wanted))
    return shared, {tool: _absence(runs, valid, tool) for tool in absent}


def _usable(weights: Any, mix: Any, ids: Iterable[str]) -> bool:
    """Weights or a mix to score with; weights only when they cover every shared task (score()
    would otherwise fall back to unweighted without a caveat saying so)."""
    if not weights:
        return bool(mix)
    return isinstance(weights, Mapping) and all(
        isinstance(weights.get(i), (int, float)) for i in ids)


def basis_for(runs: Sequence[Mapping], installed: Iterable[Mapping] = (),
              ids: Collection[str] = ()) -> dict:
    """{weights, reference_mix, source}: one scoring basis for every run (FR-C4). An installed
    corpus with the runs' content identity first, then weights every run carries alike, else
    unweighted. Weights must cover every id in `ids` (the shared tasks) to be used."""
    corpus = (runs[0].get("corpus") or {}) if runs else {}
    for entry in installed:
        if _same_corpus(corpus, entry) and _usable(entry.get("weights"),
                                                   entry.get("reference_mix"), ids):
            return {"weights": entry.get("weights") or None,
                    "reference_mix": entry.get("reference_mix"),
                    "source": f"corpus {entry.get('version')} installed in this checkout"}
    own = [(_get(r, "corpus", "weights"), _get(r, "corpus", "reference_mix")) for r in runs]
    if own and _usable(*own[0], ids) and all(o == own[0] for o in own):
        return {"weights": own[0][0] or None, "reference_mix": own[0][1],
                "source": "the weights every run carries"}
    return {"weights": None, "reference_mix": None,
            "source": "unweighted: no weights shared by every run"}


def cut(run: Mapping, ids: Mapping[str, str] | set[str], basis: Mapping,
        deterministic: bool = False) -> dict:
    """A copy of `run` with only the task ids `ids`, scored under `basis`."""
    src = _source(run, deterministic)
    corpus = {**(src.get("corpus") or {}), "weights": basis.get("weights"),
              "reference_mix": basis.get("reference_mix")}
    return {**src, "corpus": corpus,
            "tasks": [t for t in src.get("tasks") or () if t.get("id") in ids]}


class Prepared(NamedTuple):
    """What every rule and every comparison reads: the shared ids, the tools left out and why,
    and the scoring basis."""
    shared: dict[str, str]
    not_compared: dict[str, str]
    basis: dict


class Options(NamedTuple):
    """How to compare (the CLI's flags): `deterministic` drops judge verdicts; `allow` names
    LIFTABLE rules to accept (other names are ignored); `tools` keeps only those tools (None:
    every tool); `installed` is bench_corpus.installed_identities() (the scoring basis)."""
    deterministic: bool = False
    allow: tuple[str, ...] = ()
    tools: tuple[str, ...] | None = None
    installed: tuple[Mapping, ...] = ()


def _prepare(runs: Sequence[Mapping], options: Options) -> Prepared:
    shared, absent = shared_tasks(runs, options.tools, options.deterministic)
    return Prepared(shared, absent, basis_for(runs, options.installed, shared))


# ---- comparability: a table of rules (FR-C2) ------------------------------------------------
class Context(NamedTuple):
    """What the rules read: the accepted judge versions, the options and the prepared sets."""
    accepted: frozenset[str]
    options: Options
    prepared: Prepared


def _pairs(runs: Sequence[Mapping], differ: Callable[[Mapping, Mapping], str | None]
           ) -> list[str]:
    """differ(baseline, run) for every run after the baseline, the messages it returned."""
    found = (differ(runs[0], r) for r in runs[1:])
    return [m for m in found if m]


def _each(runs: Sequence[Mapping], message: Callable[[Mapping], str | None]) -> list[str]:
    return [m for m in (message(r) for r in runs) if m]


def _too_few_runs(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    return [] if len(runs) >= 2 else ["compare needs at least two runs (the first is the "
                                      "baseline)"]


def _same_run(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    ids = [_id(r) for r in runs]
    twice = sorted({i for i in ids if ids.count(i) > 1})
    return [f"run {i} is named twice: compare it with another run" for i in twice]


def _invalid_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    """An invalid run (bench_validity: its stack, engine or session failed) measured a dead
    stack: it is never compared (bug_bench_host_ram_and_dead_session FR-4)."""
    found = ((r, bench_validity.validity_of(r)) for r in runs)
    return [f"{_id(r)} is an invalid run ({bench_validity.reasons_text(v)}): "
            f"{bench_validity.INVALID_TAIL}" for r, v in found if not v["valid"]]


def _corpus_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    return _pairs(runs, lambda a, b: None if _same_corpus(
        a.get("corpus") or {}, b.get("corpus") or {}) else (
        f"different corpus content: {_corpus_label(a)} and {_corpus_label(b)}"))


def _split_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    return _pairs(runs, lambda a, b: None if _get(a, "corpus", "split") == _get(
        b, "corpus", "split") else (f"different splits: {_id(a)} ran "
                                    f"{_get(a, 'corpus', 'split')}, {_id(b)} ran "
                                    f"{_get(b, 'corpus', 'split')}"))


def _judge_version_rule(runs: Sequence[Mapping], ctx: Context) -> list[str]:
    """Every pair of judged runs (not only against the baseline: "judged by a different
    judge" is not transitive). --deterministic drops the verdicts, so the judge no longer
    matters (as-built amendment of FR-C2)."""
    if ctx.options.deterministic:
        return []
    out = []
    for i, a in enumerate(runs):
        for b in runs[i + 1:]:
            ja, jb = _judge(a), _judge(b)
            if ja and jb and ja != jb:
                out.append(f"different judges: {_id(a)} was judged by {ja}, {_id(b)} by {jb}: "
                           "add --deterministic to compare the deterministic checks only")
    return out


def _judged_unjudged_rule(runs: Sequence[Mapping], ctx: Context) -> list[str]:
    if ctx.options.deterministic:
        return []
    return _pairs(runs, lambda a, b: None if bool(_judge(a)) == bool(_judge(b)) else (
        f"{_id(a) if _judge(a) else _id(b)} is judged and "
        f"{_id(b) if _judge(a) else _id(a)} is not: add --deterministic to compare the "
        "deterministic checks only"))


def _uncalibrated_rule(runs: Sequence[Mapping], ctx: Context) -> list[str]:
    if ctx.options.deterministic:
        return []
    return _each(runs, lambda r: None if not _judge(r) or _judge(r) in ctx.accepted else (
        f"{_id(r)} was judged by {_judge(r)}, which no calibration accepted "
        "(bench_judges/accepted.json): add --deterministic to compare the deterministic "
        "checks only"))


def _shared_rule(_runs: Sequence[Mapping], ctx: Context) -> list[str]:
    n = len(ctx.prepared.shared)
    hint = (" (fewer --tools need a larger corpus: corpus 0.1 has about 9 tasks per tool)"
            if ctx.options.tools else "")
    return [] if n >= MIN_SHARED else [
        f"only {n} tasks count in every run; a comparison needs at least {MIN_SHARED}{hint}"]


def _hardware_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    return _pairs(runs, lambda a, b: None if _hardware(a) == _hardware(b) else (
        f"hardware differs: {_id(a)} ran on {_hardware(a)}, {_id(b)} on {_hardware(b)}"))


def _tree_problem(run: Mapping) -> str | None:
    commit, dirty = _get(run, "igorlm", "commit"), _get(run, "igorlm", "dirty")
    if not commit:
        return f"{_id(run)} has no recorded IgorLM commit"
    return f"{_id(run)} ran from a dirty tree (uncommitted changes)" if dirty else None


def _commit_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    found = _each(runs, _tree_problem)
    found += _pairs(runs, lambda a, b: None if _get(a, "igorlm", "commit") == _get(
        b, "igorlm", "commit") else (
        f"IgorLM commit differs: {_id(a)} ran {str(_get(a, 'igorlm', 'commit'))[:12]}, "
        f"{_id(b)} ran {str(_get(b, 'igorlm', 'commit'))[:12]}"))
    return found


def _runtime_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    return _pairs(runs, lambda a, b: None if _runtime(a) == _runtime(b) else (
        f"LM Studio runtime differs: {_id(a)} ran {' '.join(map(str, _runtime(a)))}, "
        f"{_id(b)} ran {' '.join(map(str, _runtime(b)))}"))


def _target_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    return _pairs(runs, lambda a, b: None if a.get("target") == b.get("target") else (
        f"target differs: {_id(a)} ran {a.get('target')}, {_id(b)} ran {b.get('target')}"))


def _contended_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    return _each(runs, lambda r: None if not _contended(r) else (
        f"{_id(r)} had {_contended(r)} contended calls (other calls shared LM Studio): its "
        "latency reads slow"))


def _unfinished_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    return _each(runs, lambda r: None if r.get("finished_at") else (
        f"{_id(r)} did not finish ({len(r.get('tasks') or ())} tasks recorded): only the "
        "shared tasks are compared"))


def _quick_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    return _each(runs, lambda r: None if r.get("mode") == "full" else (
        f"{_id(r)} is a {r.get('mode')} run: indicative only"))


def _unweighted_rule(_runs: Sequence[Mapping], ctx: Context) -> list[str]:
    return [] if ctx.prepared.basis.get("weights") else [
        "unweighted basis: every task weighs 1 (no frozen corpus weights for these runs)"]


def _coarse_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    version = _get(runs[0], "corpus", "version") if runs else None
    return [] if version not in COARSE_VERSIONS else [
        f"coarse (corpus {version}): only large differences can show, and a per-tool delta "
        "rests on about 9 tasks"]


def _grader(run: Mapping) -> int:
    """The grader version a run was graded by: a record without one is grader 1."""
    return run.get("grader_version") or 1


def _grader_label(run: Mapping) -> str:
    if run.get("grader_version") is None:
        return f"{_id(run)} has no grader version (grader 1, before versions were recorded)"
    return f"{_id(run)} grader {_grader(run)}"


def _grader_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    """Stored checks and pass are the grader's of the day the run was graded
    (bug_bench_search_clew_checks OD-A2): a grader change moves passes no model changed."""
    if len({_grader(r) for r in runs}) <= 1:
        return []
    return [f"graded by different grader versions ({'; '.join(map(_grader_label, runs))}): "
            "a pass may differ only because the grader did; `igorlmctl bench regrade "
            "RUN_ID` re-grades a stored run with today's grader"]


def _clew_tools(run: Mapping) -> tuple[Any, Any] | None:
    """The (clew, doxygen) versions a run's clew tasks ran on; doxygen counts only with
    clew. None for a record from before they were recorded."""
    if "clew_version" not in run:
        return None
    clew = run.get("clew_version")
    return clew, run.get("doxygen_version") if clew else None


def _clew_label(run: Mapping) -> str:
    tools = _clew_tools(run)
    if tools is None:
        return f"{_id(run)} has no recorded clew version (run before versions were recorded)"
    if not tools[0]:
        return f"{_id(run)} ran without clew"
    return f"{_id(run)} ran clew-trace {tools[0]} with doxygen {tools[1] or 'unknown'}"


def _clew_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    """The clew tasks' answers depend on the installed clew and doxygen
    (bug_bench_unverified_citations D2): a clew fix moves passes no model changed. Said only
    when some run recorded a clew, and the runs differ."""
    tools = [_clew_tools(r) for r in runs]
    if not any(t and t[0] for t in tools) or len(set(tools)) <= 1:
        return []
    return [f"clew or doxygen differs ({'; '.join(map(_clew_label, runs))}): the clew "
            "tasks' results may differ only because the installed clew or doxygen did"]


def _repeatability_rule(runs: Sequence[Mapping], _ctx: Context) -> list[str]:
    out = []
    for i, a in enumerate(runs):
        for b in runs[i + 1:]:
            sha = _get(a, "model", "sha256")
            if sha and sha == _get(b, "model", "sha256"):
                out.append(f"repeatability pair: {_id(a)} and {_id(b)} ran the same model file "
                           f"(sha256 {sha[:12]}); their differences are noise")
    return out


class Rule(NamedTuple):
    """One comparability rule: its key, kind (REFUSE, LIFTABLE or CAVEAT) and test."""
    key: str
    kind: str
    test: Callable[[Sequence[Mapping], Context], list[str]]


RULES = (
    Rule("runs", REFUSE, _too_few_runs),
    Rule("same_run", REFUSE, _same_run),
    Rule("invalid", REFUSE, _invalid_rule),
    Rule("corpus", REFUSE, _corpus_rule),
    Rule("split", REFUSE, _split_rule),
    Rule("judge_version", REFUSE, _judge_version_rule),
    Rule("judged_unjudged", REFUSE, _judged_unjudged_rule),
    Rule("judge_uncalibrated", REFUSE, _uncalibrated_rule),
    Rule("shared_tasks", REFUSE, _shared_rule),
    Rule("hardware", LIFTABLE, _hardware_rule),
    Rule("commit", LIFTABLE, _commit_rule),
    Rule("runtime", LIFTABLE, _runtime_rule),
    Rule("target", LIFTABLE, _target_rule),
    Rule("contended", CAVEAT, _contended_rule),
    Rule("unfinished", CAVEAT, _unfinished_rule),
    Rule("quick", CAVEAT, _quick_rule),
    Rule("grader", CAVEAT, _grader_rule),
    Rule("clew", CAVEAT, _clew_rule),
    Rule("unweighted", CAVEAT, _unweighted_rule),
    Rule("coarse", CAVEAT, _coarse_rule),
    Rule("repeatability", CAVEAT, _repeatability_rule),
)


def _check(runs: Sequence[Mapping], ctx: Context) -> dict:
    allowed = set(ctx.options.allow) & set(ALLOWABLE)
    refusals: list[dict] = []
    caveats: list[dict] = []
    for rule in RULES:
        for message in rule.test(runs, ctx):
            if rule.kind == REFUSE:
                refusals.append({"key": rule.key, "message": message})
            elif rule.kind == CAVEAT:
                caveats.append({"key": rule.key, "message": message})
            elif rule.key in allowed:
                caveats.append({"key": rule.key,
                                "message": f"{message} (allowed with --allow {rule.key})"})
            else:
                refusals.append({"key": rule.key,
                                 "message": f"{message} (--allow {rule.key} accepts this)"})
    return {"refusals": refusals, "caveats": caveats}


def comparability(runs: Sequence[Mapping], accepted_judges: Iterable[str],
                  options: Options = Options()) -> dict:
    """{"refusals": [{key, message}], "caveats": [{key, message}]} for `runs` (FR-C2). A key
    in options.allow turns that LIFTABLE refusal into a caveat; any other name is ignored."""
    ctx = Context(frozenset(accepted_judges), options, _prepare(runs, options))
    return _check(runs, ctx)


# ---- paired statistics (FR-C5) --------------------------------------------------------------
def mcnemar_p(b: int, c: int) -> float:
    """The exact two-sided McNemar p for b and c discordant pairs (a binomial test at 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _interval(draws: Sequence[float], digits: int) -> list[float] | None:
    lo, hi = ledger_stats.percentile(draws, 0.025), ledger_stats.percentile(draws, 0.975)
    return None if lo is None else [round(lo, digits) + 0.0, round(hi, digits) + 0.0]


def _bootstrap(stat: Callable[[list[int]], float | None], n: int, digits: int
               ) -> list[float] | None:
    """The 95% percentile interval of stat() over resampled index lists (fixed seed)."""
    if n <= 0:
        return None
    rng = random.Random(BOOTSTRAP_SEED)
    population = range(n)
    draws = [v for v in (stat(rng.choices(population, k=n)) for _ in range(BOOTSTRAP_N))
             if v is not None]
    return _interval(draws, digits)


def verdict(ci: Sequence[float] | None, p: float | None = None) -> str:
    """"better" or "worse" only when the interval excludes 0 and, given the exact test's p,
    only when p < ALPHA too: a percentile bootstrap over about 9-20 paired tasks is
    anti-conservative (b=4, c=0 of 20 excludes 0 at McNemar p = 0.125)."""
    if ci is None:
        return NOT_MEASURED
    if p is not None and p >= ALPHA:
        return UNCLEAR
    if ci[0] > 0:
        return BETTER
    return WORSE if ci[1] < 0 else UNCLEAR


def _delta(a: float | None, b: float | None, digits: int) -> float | None:
    return None if a is None or b is None else round(b - a, digits) + 0.0


def _pair(a: Any, b: Any) -> dict:
    return {"baseline": a, "run": b}


class Side(NamedTuple):
    """One run of a comparison: its cut-down copy's score, its final tasks (the judge's pass
    combined) by id, and the cut-down copy itself."""
    score: dict
    tasks: dict[str, Mapping]
    cut: dict


def _side(cut_run: dict) -> Side:
    kept, _ = bench_score.judged_tasks(cut_run, cut_run["tasks"])
    return Side(bench_score.score(cut_run), {t["id"]: t for t in kept}, cut_run)


def _tool_quality(ids: Sequence[str], a: Side, b: Side, tool: str) -> dict:
    pa = [1 if a.tasks[i].get("pass") else 0 for i in ids]
    pb = [1 if b.tasks[i].get("pass") else 0 for i in ids]
    diffs = [y - x for x, y in zip(pa, pb)]
    n = len(ids)
    ci = _bootstrap(lambda s: sum(diffs[i] for i in s) / n, n, bench_score.RATE_DIGITS)
    b_only, a_only = diffs.count(1), diffs.count(-1)
    p = mcnemar_p(b_only, a_only)
    ta, tb = a.score["tools"][tool], b.score["tools"][tool]
    return {"n": n, "pass": _pair(ta["pass"], tb["pass"]), "rate": _pair(ta["rate"], tb["rate"]),
            "delta": round(sum(diffs) / n, bench_score.RATE_DIGITS) + 0.0, "ci": ci,
            "b_only": b_only, "a_only": a_only,
            "mcnemar_p": round(p, P_DIGITS), "verdict": verdict(ci, p)}


def _offset_ci(by_tool: Mapping[str, Sequence[str]], a: Side, b: Side) -> list[float] | None:
    """The paired bootstrap interval of the overall offset delta, stratified by tool."""
    names = sorted(by_tool)
    if not names:
        return None
    ta, tb = _terms(by_tool, names, a), _terms(by_tool, names, b)
    mix, _ = bench_score.tool_mix(a.cut, names)
    rng = random.Random(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_N):
        picks = {t: rng.choices(range(len(ta[t])), k=len(ta[t])) for t in names}
        oa = _resampled_offset(ta, picks, mix)
        ob = _resampled_offset(tb, picks, mix)
        if oa is not None and ob is not None:
            draws.append(ob - oa)
    return _interval(draws, bench_score.SCORE_DIGITS)


def _terms(by_tool: Mapping[str, Sequence[str]], names: Sequence[str], side: Side
           ) -> dict[str, list[tuple[float, float]]]:
    """{tool: bench_score.offset_terms of its shared tasks, in id order}, computed once so the
    bootstrap only resamples them (NFR-C1)."""
    tasks = {t: [side.tasks[i] for i in by_tool[t]] for t in names}
    w, _ = bench_score.task_weights(side.cut, [x for t in names for x in tasks[t]])
    return {t: bench_score.offset_terms(tasks[t], w) for t in names}


def _resampled_offset(terms: Mapping[str, Sequence[tuple[float, float]]],
                      picks: Mapping[str, Sequence[int]], mix: Mapping[str, float]
                      ) -> float | None:
    rates = {t: bench_score.terms_offset([terms[t][i] for i in picks[t]]) for t in picks}
    return bench_score.mixed_offset(rates, mix)


def _overall(by_tool: Mapping[str, Sequence[str]], a: Side, b: Side) -> dict:
    sa, sb = a.score, b.score
    ci = _offset_ci(by_tool, a, b)
    digits = bench_score.RATE_DIGITS
    sizes = {c: {**_pair(sa["size_classes"][c]["offset"], sb["size_classes"][c]["offset"]),
                 "delta": _delta(sa["size_classes"][c]["offset"],
                                 sb["size_classes"][c]["offset"], bench_score.SCORE_DIGITS)}
             for c in bench_score.SIZE_CLASSES}
    return {"offset": _pair(sa["offset"], sb["offset"]),
            "delta": _delta(sa["offset"], sb["offset"], bench_score.SCORE_DIGITS),
            "ci": ci, "verdict": verdict(ci),
            "pass_rate": {**_pair(sa["pass_rate"], sb["pass_rate"]),
                          "delta": _delta(sa["pass_rate"], sb["pass_rate"], digits)},
            "invented_rate": {**_pair(sa["invented_rate"], sb["invented_rate"]),
                              "delta": _delta(sa["invented_rate"], sb["invented_rate"], digits)},
            "size_classes": sizes}


# ---- speed (FR-C6) --------------------------------------------------------------------------
def _clean_call(t: Mapping) -> bool:
    return bench_score.ok_call(t) and not t.get("contended")


def _ok_pairs(ids: Iterable[str], a: Side, b: Side) -> list[tuple[float, float]]:
    """(baseline ms, run ms) of the tasks that were ok calls in both runs, neither contended
    (a contended call measures the other caller as well)."""
    out = []
    for i in ids:
        ta, tb = a.tasks[i], b.tasks[i]
        if _clean_call(ta) and _clean_call(tb) and ta["ms"] > 0:
            out.append((ta["ms"], tb["ms"]))
    return out


def _median_ratio(ratios: Sequence[float], picks: Iterable[int] | None = None) -> float | None:
    values = ratios if picks is None else [ratios[i] for i in picks]
    return ledger_stats.percentile(values, 0.5)


def _latency(pairs: Sequence[tuple[float, float]]) -> dict:
    ratios = [rb / ra for ra, rb in pairs]
    ratio = _median_ratio(ratios)
    return {"n_ok_both": len(pairs),
            "p50_ms": _pair(ledger_stats.percentile([p[0] for p in pairs], 0.5),
                            ledger_stats.percentile([p[1] for p in pairs], 0.5)),
            "ratio": None if ratio is None else round(ratio, RATIO_DIGITS),
            "ci": _bootstrap(lambda s: _median_ratio(ratios, s), len(ratios), RATIO_DIGITS)}


def _speed(by_tool: Mapping[str, Sequence[str]], a: Side, b: Side,
           whole: tuple[float | None, float | None]) -> dict:
    """The speed block; `whole` is the two runs' tasks per hour over all their tasks."""
    pairs = {tool: _ok_pairs(ids, a, b) for tool, ids in sorted(by_tool.items())}
    every = [p for tool in sorted(pairs) for p in pairs[tool]]
    return {"tools": {tool: _latency(p) for tool, p in pairs.items()},
            "overall": _latency(every),
            "tok_s_out_p50": {**_pair(a.score["tok_s_out_p50"], b.score["tok_s_out_p50"]),
                              "label": TOK_S_LABEL},
            "tasks_per_hour": {**_pair(*whole), "basis": TPH_BASIS},
            "vram_peak_mib": _pair(a.score["vram_peak_mib"], b.score["vram_peak_mib"]),
            "ram_peak_mib": _pair(a.score["ram_peak_mib"], b.score["ram_peak_mib"])}


# ---- the document (FR-C7) -------------------------------------------------------------------
def _run_summary(run: Mapping) -> dict:
    model = run.get("model") or {}
    return {"run_id": run.get("run_id"), "model": model.get("file"),
            "model_sha256": model.get("sha256"), "entry_id": model.get("entry_id"),
            "profile": _get(run, "profile", "id"), "mode": run.get("mode"),
            "target": run.get("target"), "corpus": _get(run, "corpus", "version"),
            "split": _get(run, "corpus", "split"), "judge": _judge(run),
            "finished": bool(run.get("finished_at")), "started_at": run.get("started_at")}


def _whole_rate(run: Mapping) -> float | None:
    """Tasks per hour over every task the run recorded but corpus errors (a cut-down copy
    would understate it)."""
    tasks = [t for t in run.get("tasks") or () if not t.get("corpus_error")]
    return bench_score.tasks_per_hour(run, tasks)


def _one(base: tuple[Mapping, Side, float | None], other: tuple[Mapping, Side, float | None],
         prepared: Prepared, allow: Collection[str]) -> dict:
    """One run against the baseline: quality per tool and overall, then speed."""
    (run_a, a, whole_a), (run_b, b, whole_b) = base, other
    by_tool: dict[str, list[str]] = {}
    for task_id, tool in sorted(prepared.shared.items()):
        by_tool.setdefault(tool, []).append(task_id)
    tools = {tool: _tool_quality(ids, a, b, tool) for tool, ids in sorted(by_tool.items())}
    tools.update({tool: {"verdict": NOT_MEASURED, "reason": reason}
                  for tool, reason in prepared.not_compared.items()})
    omitted = None
    if "hardware" in allow and _hardware(run_a) != _hardware(run_b):
        omitted = ("hardware differs (allowed with --allow hardware): speed is not comparable "
                   "across machines, so it is left out")
    return {"run": _id(run_b), "baseline": _id(run_a), "tools": tools,
            "overall": _overall(by_tool, a, b),
            "speed": None if omitted else _speed(by_tool, a, b, (whole_a, whole_b)),
            "speed_omitted": omitted}


def _basis_words(basis: Mapping, score: Mapping | None) -> dict:
    words = (score or {}).get("offset_basis") or {
        "weights": "reference" if basis.get("weights") else "unweighted",
        "mix": "reference" if basis.get("reference_mix") else "equal"}
    return {**words, "source": basis.get("source")}


def compare(runs: Sequence[Mapping], accepted_judges: Iterable[str],
            options: Options = Options()) -> dict:
    """The schema-1 comparison document of `runs` (the first is the baseline). A refused
    comparison carries its refusals and no results."""
    allow = sorted(set(options.allow) & set(ALLOWABLE))
    deterministic = options.deterministic
    prepared = _prepare(runs, options)
    found = _check(runs, Context(frozenset(accepted_judges), options, prepared))
    counts = Counter(prepared.shared.values())
    doc = {"schema": SCHEMA, "baseline": _id(runs[0]) if runs else None,
           "runs": [_run_summary(r) for r in runs], "deterministic": deterministic,
           "allowed": allow, **found, "basis": _basis_words(prepared.basis, None),
           "shared": {"n": len(prepared.shared), "tools": dict(sorted(counts.items()))},
           "not_compared": prepared.not_compared, "scores": {}, "comparisons": [],
           "footnote": None}
    if found["refusals"]:
        return doc
    sides = [_side(cut(r, prepared.shared, prepared.basis, deterministic)) for r in runs]
    wholes = [_whole_rate(r) for r in runs]
    doc["scores"] = {_id(r): s.score for r, s in zip(runs, sides)}
    doc["basis"] = _basis_words(prepared.basis, sides[0].score)
    base = (runs[0], sides[0], wholes[0])
    doc["comparisons"] = [_one(base, other, prepared, allow)
                          for other in zip(runs[1:], sides[1:], wholes[1:])]
    doc["footnote"] = FOOTNOTE.format(k=len(counts))
    return doc


# ---- text (the CLI table) -------------------------------------------------------------------
def _letter(i: int) -> str:
    return chr(ord("A") + i)


def _pp(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:+.1f} pp"


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def _num(x: Any, fmt: str = "{:.2f}") -> str:
    return "—" if x is None else fmt.format(x)


def _ci(ci: Sequence[float] | None, scale: float = 1.0, fmt: str = "{:+.1f}") -> str:
    return "—" if ci is None else f"[{fmt.format(ci[0] * scale)}, {fmt.format(ci[1] * scale)}]"


def _secs(ms: Any) -> str:
    return "—" if ms is None else f"{ms / 1000:.1f} s"


def _header(doc: Mapping) -> list[str]:
    lines = ["bench compare (unofficial)"]
    for i, r in enumerate(doc.get("runs") or ()):
        role = "baseline" if i == 0 else "run"
        lines.append(f"  {_letter(i)} {role:<8} {r['run_id']}  {r.get('model') or '—'}  "
                     f"{r.get('mode')} {r.get('target')}  corpus {r.get('corpus')} "
                     f"{r.get('split')}")
    return lines


def _notes(doc: Mapping) -> list[str]:
    basis = doc.get("basis") or {}
    lines = [f"Shared tasks: {doc['shared']['n']} · basis: weights {basis.get('weights')}, "
             f"mix {basis.get('mix')} ({basis.get('source')})"
             + (" · deterministic checks only" if doc.get("deterministic") else "")]
    lines += [f"Caveat: {c['message']}" for c in doc.get("caveats") or ()]
    absent = doc.get("not_compared") or {}
    lines += [f"not compared: {tool} ({absent[tool]})" for tool in sorted(absent)]
    return lines


QUALITY_HEAD = (f"{'Tool':<16}{'n':>4}{'A pass':>8}{'B pass':>8}{'Delta':>11}  "
                f"{'95% interval':<18}{'B only':>7}{'A only':>7}{'McNemar p':>11}  Verdict")


def _quality_row(tool: str, t: Mapping) -> str:
    if "n" not in t:
        return f"{tool:<16}{'—':>4}  {t['verdict']} ({t.get('reason')})"
    return (f"{tool:<16}{t['n']:>4}{t['pass']['baseline']:>8}{t['pass']['run']:>8}"
            f"{_pp(t['delta']):>11}  {_ci(t['ci'], 100):<18}{t['b_only']:>7}{t['a_only']:>7}"
            f"{t['mcnemar_p']:>11.4f}  {t['verdict']}")


def _overall_lines(o: Mapping) -> list[str]:
    sizes = " · ".join(f"{c} {_num(o['size_classes'][c]['delta'], '{:+.2f}')}"
                       for c in bench_score.SIZE_CLASSES)
    return [f"Overall offset: A {_num(o['offset']['baseline'])} · B {_num(o['offset']['run'])}"
            f" · delta {_num(o['delta'], '{:+.2f}')} {_ci(o['ci'], 1, '{:+.2f}')} · "
            f"{o['verdict']}",
            f"Pass rate: A {_pct(o['pass_rate']['baseline'])} · B {_pct(o['pass_rate']['run'])}"
            f" ({_pp(o['pass_rate']['delta'])}) · invented: "
            f"A {_pct(o['invented_rate']['baseline'])} · B {_pct(o['invented_rate']['run'])}"
            f" ({_pp(o['invented_rate']['delta'])})",
            f"Offset delta by size class: {sizes}"]


SPEED_HEAD = (f"{'Tool':<16}{'n':>4}{'A p50':>9}{'B p50':>9}{'B/A':>8}  95% interval")


def _speed_row(tool: str, s: Mapping) -> str:
    return (f"{tool:<16}{s['n_ok_both']:>4}{_secs(s['p50_ms']['baseline']):>9}"
            f"{_secs(s['p50_ms']['run']):>9}{_num(s['ratio'], '{:.2f}x'):>8}  "
            f"{_ci(s['ci'], 1, '{:.2f}')}")


def _speed_lines(comp: Mapping) -> list[str]:
    s = comp.get("speed")
    if s is None:
        return [f"Speed: left out: {comp.get('speed_omitted')}"]
    lines = ["Speed (latency over tasks ok in both runs; B/A below 1 means this run is faster):",
             SPEED_HEAD]
    lines += [_speed_row(tool, s["tools"][tool]) for tool in sorted(s["tools"])]
    lines.append(_speed_row("all tools", s["overall"]))
    tok, tph = s["tok_s_out_p50"], s["tasks_per_hour"]
    vram, ram = s["vram_peak_mib"], s["ram_peak_mib"]
    lines += [f"{tok['label']} (p50): A {_num(tok['baseline'], '{:.1f}')} · "
              f"B {_num(tok['run'], '{:.1f}')} · tasks/h: A {_num(tph['baseline'], '{:.1f}')}"
              f" · B {_num(tph['run'], '{:.1f}')} ({tph.get('basis', TPH_BASIS)})",
              f"Peak above the pre-run baseline: VRAM A {_num(vram['baseline'], '+{:,} MiB')} · "
              f"B {_num(vram['run'], '+{:,} MiB')} · RAM A {_num(ram['baseline'], '+{:,} MiB')}"
              f" · B {_num(ram['run'], '+{:,} MiB')}"]
    return lines


def _comparison_lines(i: int, comp: Mapping) -> list[str]:
    lines = ["", f"{_letter(i)} {comp['run']} against the baseline (columns: A = the baseline, "
             "B = this run)", QUALITY_HEAD]
    lines += [_quality_row(tool, comp["tools"][tool]) for tool in sorted(comp["tools"])]
    return lines + _overall_lines(comp["overall"]) + [""] + _speed_lines(comp)


def text(doc: Mapping) -> str:
    """The human-readable comparison of compare()'s document."""
    lines = _header(doc)
    if doc.get("refusals"):
        return "\n".join(lines + ["Refused:"] + [f"  {r['message']}" for r in doc["refusals"]])
    lines += _notes(doc)
    for i, comp in enumerate(doc.get("comparisons") or (), start=1):
        lines += _comparison_lines(i, comp)
    return "\n".join(lines + ["", LEGEND, doc.get("footnote") or ""])
