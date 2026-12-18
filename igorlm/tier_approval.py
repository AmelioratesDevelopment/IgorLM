"""Does a pair of bench runs meet a VRAM tier's approval bar, and the pass record they make
(feature_vram_tiers FR-9, FR-4, FR-14, R7; plan § Q4 "Approval criteria"; Task 3.3 tooling).

WHY THIS EXISTS. A tier entry (say the 12 GB one) is approved by the user after two full bench
runs, held to the tier's budget on a larger card, clear the plan's bar T1-T6. Checking that bar
by hand over two run files is slow and easy to get wrong, and a hand-typed `cap` in the
catalog could disagree with the run it claims (R7). So:

  * approval() reads the stored run records and says whether the bar is met, listing every
    unmet item with its criterion and run. It is pure: it never writes, and it never flips a
    status. Approval stays the user's decision, recorded by a reviewed PR.
  * pass_record() builds the catalog `tested` record from the two runs: the cap block COPIED
    from a run file plus the ids of both runs, the real machine's gpu and vram_mib (FR-4), and
    the evidence line. It refuses an unmet bar unless the user's explicit override, which it
    writes into the evidence (§ Q4 user decision (3)); an override never lifts a precondition
    (a pair that is not one measurement of one entry is not a bar item to override). It never
    edits the catalog: the maintainer pastes the record in a reviewed PR, where validate_doc()
    checks it again.

The bar (§ Q4), over two runs of one entry at one commit, mode full on every non-clew tool of
corpus 0.1, `--target staged` and `--tier T`, with begin's host memory check left on (the "pre"
items; a run recorded with `--host-memory-check off` is unmet, bug_bench_host_ram_and_dead_session
L8, so no override lifts it):

  * T1 memory: the footprint peak within the tier budget on both runs (vram_tiers.verdict).
  * T2 quality (D-B6): offset >= 60, invented-fact rate <= 5%, each core tool (locate, digest,
    search, run_and_digest) >= 60% pass, on EACH run, deterministic grading (OD-C7): judge
    verdicts are left out, as `bench compare --deterministic` does.
  * T3 stability: no timeout (the bench worker's own, and the server's 900 s deadline,
    locate's 60 s budget, describe_image's budget or a run_and_digest script's timeout, which
    reach the record as an IGORLM ERROR answer); no engine error other than a graded failure;
    no ContextOverflow on an S-class task (the engine's rejection, or commit_message's "over
    the local window"; on M/L tasks it is information: a small window is expected to cut a
    large input); every benchmark session's restore exact (`session.restore` = {ok, diffs},
    where diffs is bench_session.diff_live of the state before and after, for the run's
    session and any `earlier_sessions` of a resume); and the run is valid (bench_validity: its
    chat stack, engine and session did not fail; bug_bench_host_ram_and_dead_session FR-4).
  * T4 repeatability: bench_compare.compare() of the two runs flags no tool "better" or
    "worse" (the IT-C4 noise floor); its statistics are bench_compare's, never recomputed.
  * T5 fast mode: no fast-policy call reasoned. The signal is the ledger row's
    `reasoning_tokens` (LM Studio's usage.completion_tokens_details.reasoning_tokens, which
    server._served_facts records and effectiveness counts as a failed suppression), which the
    bench run record now keeps per task with the call's requested `policy`; plus the server's
    FR-9 answer note "engine X reasoned despite its assistant-prefill suppression". A run
    with no recorded count is judged by the notes alone, and says so as information.
  * T6 reference: a 16 GB reference run of the same campaign (same commit and corpus) is
    given, so the relative score (offset / reference offset) is computed and SHOWN. Its value
    never gates.

Clew stays optional (FR-14, D-B14): clew tasks are left out of every gated figure (T2's
offset, invented rate and rates, T3, T4, T5); their results, or "not run", are information
only, so clew can never flip the verdict. Pure and stdlib only (NFR-1).
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

from igorlm import answer_signals
from igorlm import bench_compare
from igorlm import bench_corpus
from igorlm import bench_host
from igorlm import bench_score
from igorlm import bench_validity
from igorlm import catalog
from igorlm import context_fit
from igorlm import vram_tiers

SCHEMA = 1
CORE_TOOLS = ("locate", "digest", "search", "run_and_digest")       # D-B6's core tools
CLEW_TOOLS = frozenset(t for t in bench_corpus.TOOLS if t.startswith("clew_"))
GATED_TOOLS = tuple(t for t in bench_corpus.TOOLS if t not in CLEW_TOOLS)
APPROVAL_MODE, APPROVAL_TARGET, APPROVAL_CORPUS = "full", "staged", "0.1"
MIN_OFFSET = 60.0
MAX_INVENTED = 0.05
MIN_TOOL_RATE = 0.60
SMART_POLICY = "smart"              # every other requested policy (or none: the default) is fast
RELATIVE_DIGITS = 3
IDS_SHOWN = 5                       # task ids named per item; the rest are counted
DASH = "—"
# The record's lmstudio text (bug_bench_lmstudio_version_null): a run's install kind, as
# catalog.lmstudio_facts() names a headless install, picks the label before its version.
LLMSTER_KIND = "llmster"
LLMSTER_LABEL, DESKTOP_LABEL = "llmster", "LM Studio"
NO_LMSTUDIO_HINT = ('the runs recorded no LM Studio version: give it with --lmstudio '
                    '"LM Studio X.Y.Z"')
PRE = "pre"
CRITERIA = (PRE, "T1", "T2", "T3", "T4", "T5", "T6")
# the criteria's words, for text that leaves the terminal (the catalog evidence)
LABELS = {PRE: "precondition", "T1": "memory", "T2": "quality", "T3": "stability",
          "T4": "repeatability", "T5": "fast mode", "T6": "reference"}
NAMES = {
    PRE: f"Same entry and commit, clean tree, mode {APPROVAL_MODE} on every non-clew tool, "
         f"corpus {APPROVAL_CORPUS}, --target {APPROVAL_TARGET}, the tier, finished, the host "
         f"memory check on",
    "T1": "Memory: footprint peak within the tier budget on both runs",
    "T2": f"Quality: offset >= {MIN_OFFSET:.0f}, invented <= {MAX_INVENTED:.0%}, each core tool "
          f">= {MIN_TOOL_RATE:.0%} pass, on each run (clew left out)",
    "T3": "Stability: no timeout, no engine error, no ContextOverflow on S-class tasks, every "
          "restore exact",
    "T4": "Repeatability: bench compare of the two runs flags no tool with a clear difference",
    "T5": "Fast mode: no fast call returned reasoning",
    "T6": "Reference: a 16 GB reference run of the same campaign (relative score shown, not "
          "gated)",
}
DECISION = ("Approval stays the user's decision: this verdict changes nothing. On the user's "
            "approval the maintainer records the pass record (igorlmctl bench pass-record) "
            "and the status flip in a reviewed PR.")
CLEW_NOTE = "information only: clew never gates the approval"
INVALID_KEY = "invalid"             # bench_compare's refusal of an invalid run (T3's own item)
TIMEOUT, OVERFLOW, ERROR = "timeout", "overflow", "error"
# the server's own wordings of a call that ran out of time: TOTAL_DEADLINE's ("local call
# exceeded the 900s deadline"), locate's budget ("locate exceeded its 60 s budget"),
# describe_image's ("ran out of its 120 s budget") and run_and_digest's script timeout
_TIMEOUT_RE = re.compile(r"exceeded (?:the [\d.]+s deadline|its [\d.]+ s budget)"
                         r"|ran out of its [\d.]+ s budget|script exceeded [\d.]+s timeout")
# commit_message's own window refusal ("diff is N chars, over the local window (...)")
_WINDOW_RE = re.compile(r"diff is [\d,]+ chars, over the local window")
# server._empty_retry's FR-9 note (tests pin the wording against server.py)
_REASONED_RE = re.compile(r"engine \S+ reasoned despite")


class ApprovalError(ValueError):
    """No pass record can be written: the bar is unmet without an override, or the runs
    cannot make a record the catalog validator accepts."""


class Measurer(NamedTuple):
    """Who measured where: the pass record's `tester` and `host` (a label, not a hostname)."""
    tester: str
    host: str


class RunView(NamedTuple):
    """One run as the criteria read it, computed once: its id, its gated tasks (no clew, no
    corpus error), those tasks by failure kind, its gated score and its cap re-judged."""
    run: Mapping
    rid: str
    gated: list[Mapping]
    kinds: dict[str, list[Mapping]]
    score: dict
    judged: dict


# ---- reading a run ----------------------------------------------------------------------------
def _get(doc: Any, *path: str) -> Any:
    for key in path:
        doc = doc.get(key) if isinstance(doc, Mapping) else None
    return doc


def _id(run: Mapping) -> str:
    return str(run.get("run_id"))


def _num(value: float | None, fmt: str = "{:.1f}") -> str:
    return DASH if value is None else fmt.format(value)


def _who(item: Mapping, sep: str = ": ") -> str:
    return f"{item['run']}{sep}" if item.get("run") else ""


def _tasks(run: Mapping, clew: bool) -> list[Mapping]:
    """The run's task records that are clew's (clew=True) or not, corpus errors left out."""
    return [t for t in run.get("tasks") or () if isinstance(t, Mapping)
            and (t.get("tool") in CLEW_TOOLS) == clew and not t.get("corpus_error")]


def _gated_score(run: Mapping, gated: Sequence[Mapping]) -> dict:
    """bench_score.score() of the run cut to its `gated` tasks, judge verdicts left out
    (deterministic grading, OD-C7), under the run's own corpus weights and mix."""
    ids = {t["id"]: t["tool"] for t in gated if "id" in t}
    corpus = run.get("corpus") or {}
    basis = {"weights": corpus.get("weights"), "reference_mix": corpus.get("reference_mix")}
    return bench_score.score(bench_compare.cut(run, ids, basis, deterministic=True))


def failure_kind(task: Mapping) -> str | None:
    """TIMEOUT, OVERFLOW (ContextOverflow), ERROR (any other engine error) or None (answered:
    passed, or a graded failure) for one stored task record."""
    if task.get("timeout"):
        return TIMEOUT
    answer = str(task.get("answer") or "").lstrip()
    if not answer.startswith(answer_signals.ERROR_MARK):
        return ERROR if task.get("error") else None
    if answer.startswith(context_fit.OVERFLOW_HEAD) or _WINDOW_RE.search(answer):
        return OVERFLOW
    return TIMEOUT if _TIMEOUT_RE.search(answer) else ERROR


def _by_kind(tasks: Iterable[Mapping]) -> dict[str, list[Mapping]]:
    out: dict[str, list[Mapping]] = {TIMEOUT: [], OVERFLOW: [], ERROR: []}
    for t in tasks:
        kind = failure_kind(t)
        if kind:
            out[kind].append(t)
    return out


def view(run: Mapping, tier: int) -> RunView:
    """The RunView of `run` judged against `tier`."""
    gated = _tasks(run, clew=False)
    cap = run.get("cap") if isinstance(run.get("cap"), Mapping) else {}
    return RunView(run, _id(run), gated, _by_kind(gated), _gated_score(run, gated),
                   vram_tiers.verdict(cap.get("footprint_peak_mib"), tier))


def _ids(tasks: Sequence[Mapping]) -> str:
    shown = ", ".join(str(t.get("id")) for t in tasks[:IDS_SHOWN])
    more = len(tasks) - IDS_SHOWN
    return shown + (f" and {more} more" if more > 0 else "")


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def _item(criterion: str, message: str, rid: str | None = None) -> dict:
    return {"criterion": criterion, "run": rid, "message": message}


# ---- pre: the pair is one measurement of one entry --------------------------------------------
def _scope_problems(run: Mapping, rid: str) -> list[str]:
    """Mode, target, corpus, finished, the host memory check left on (L8) and the tools the
    run was limited to."""
    out = []
    if run.get("mode") != APPROVAL_MODE:
        out.append(f"{rid} is a {run.get('mode')} run, not {APPROVAL_MODE}")
    if run.get("target") != APPROVAL_TARGET:
        out.append(f"{rid} ran --target {run.get('target')}, not {APPROVAL_TARGET}")
    if _get(run, "corpus", "version") != APPROVAL_CORPUS:
        out.append(f"{rid} ran corpus {_get(run, 'corpus', 'version')}, not corpus "
                   f"{APPROVAL_CORPUS}")
    if not run.get("finished_at"):
        out.append(f"{rid} is not finished (no finished_at)")
    if bench_host.check_was_off(run):              # L8 (user decision): no tier from it
        out.append(f"{rid}: the host memory check was off (--host-memory-check off), so its "
                   f"begin never checked host RAM: it cannot approve a tier")
    limited = run.get("tools")
    missing = [t for t in GATED_TOOLS if limited is not None and t not in limited]
    if missing:
        out.append(f"{rid} ran only --tools {', '.join(map(str, limited))}: "
                   f"{', '.join(missing)} not measured (only clew may be left out)")
    return out


def _identity_problems(run: Mapping, rid: str, tier: int) -> list[str]:
    """The cap's tier, the catalog entry and the clean commit."""
    cap, out = run.get("cap"), []
    if not isinstance(cap, Mapping):
        out.append(f"{rid} has no cap: not a --tier run")
    elif cap.get("tier_gb") != tier:
        out.append(f"{rid} was judged against tier {cap.get('tier_gb')}, not tier {tier}")
    if not _get(run, "model", "entry_id"):
        out.append(f"{rid} names no catalog entry (model.entry_id)")
    if not _get(run, "igorlm", "commit"):
        out.append(f"{rid} has no recorded IgorLM commit")
    elif _get(run, "igorlm", "dirty") is not False:
        out.append(f"{rid} ran from a dirty or unknown tree (uncommitted changes)")
    return out


def _pair_preconditions(runs: Sequence[Mapping]) -> list[str]:
    """The pair's own conditions: two different runs of one entry at one commit."""
    if len(runs) != 2:
        return [f"two runs are needed, got {len(runs)}"]
    a, b = runs
    if _id(a) == _id(b):
        return [f"run {_id(a)} is named twice: approval needs two runs"]
    out = []
    for what, path in (("entry", ("model", "entry_id")), ("commit", ("igorlm", "commit"))):
        if _get(a, *path) != _get(b, *path):
            out.append(f"not the same {what}: {_id(a)} ran {_get(a, *path)}, {_id(b)} ran "
                       f"{_get(b, *path)}")
    return out


def _preconditions(runs: Sequence[Mapping], tier: int) -> list[dict]:
    found = [_item(PRE, m) for m in _pair_preconditions(runs)]
    for run in runs:
        rid = _id(run)
        found += [_item(PRE, m, rid) for m in
                  _scope_problems(run, rid) + _identity_problems(run, rid, tier)]
    return found


# ---- T1 memory --------------------------------------------------------------------------------
def _memory(v: RunView) -> list[dict]:
    cap = v.run.get("cap")
    if not isinstance(cap, Mapping):
        return [_item("T1", "no cap block: the run was not judged against a tier", v.rid)]
    judged = v.judged
    peak, budget = judged["footprint_peak_mib"], judged["budget_mib"]
    if cap.get("verdict") == vram_tiers.INVALID:
        return [_item("T1", "the run is invalid: its cap has no tier verdict", v.rid)]
    if judged["verdict"] == vram_tiers.UNMEASURED:
        return [_item("T1", "memory not measured: this run cannot approve a tier", v.rid)]
    out = []
    if judged["verdict"] == vram_tiers.OVER:
        out.append(_item("T1", f"footprint {peak:,} MiB is over the {budget:,} MiB budget "
                               f"by {-judged['headroom_mib']:,} MiB", v.rid))
    if cap.get("verdict") != judged["verdict"]:
        out.append(_item("T1", f"the run's cap says {cap.get('verdict')!r}, but its footprint "
                               f"{peak:,} MiB against {budget:,} MiB is "
                               f"{judged['verdict']!r}", v.rid))
    return out


# ---- T2 quality -------------------------------------------------------------------------------
def _score_items(v: RunView) -> list[dict]:
    """The offset and the invented-fact rate."""
    offset, invented = v.score.get("offset"), v.score.get("invented_rate")
    out = []
    if offset is None or offset < MIN_OFFSET:
        out.append(_item("T2", f"offset {_num(offset)} is below {MIN_OFFSET:.0f}", v.rid))
    if invented is None or invented > MAX_INVENTED:
        shown = DASH if invented is None else f"{invented * 100:.1f}%"
        out.append(_item("T2", f"invented-fact rate {shown} is above {MAX_INVENTED:.0%}",
                         v.rid))
    return out


def _tool_items(v: RunView) -> list[dict]:
    """Each core tool's pass rate."""
    tools = v.score.get("tools") or {}
    out = []
    for tool in CORE_TOOLS:
        rate = (tools.get(tool) or {}).get("rate")
        if rate is None:
            why = (v.run.get("not_run") or {}).get(tool) or "no task of it counts"
            out.append(_item("T2", f"{tool} has no pass rate ({why})", v.rid))
        elif rate < MIN_TOOL_RATE:
            out.append(_item("T2", f"{tool} {rate * 100:.1f}% pass is below "
                                   f"{MIN_TOOL_RATE:.0%}", v.rid))
    return out


# ---- T3 stability -----------------------------------------------------------------------------
def _sessions(run: Mapping) -> list[Mapping]:
    """Every benchmark session the run went through: those before a resume, then its own."""
    found = [*(run.get("earlier_sessions") or ()), run.get("session")]
    return [s for s in found if isinstance(s, Mapping)]


def _restore_problems(run: Mapping) -> list[str]:
    sessions = _sessions(run)
    if not sessions:
        return ["no benchmark session recorded: the restore (diff_live == []) cannot be "
                "checked"]
    out = []
    for s in sessions:
        restore = s.get("restore")
        if not isinstance(restore, Mapping):
            out.append(f"restore of benchmark session {s.get('id')} not known")
        elif restore.get("ok") is not True or list(restore.get("diffs") or ()):
            diffs = "; ".join(map(str, restore.get("diffs") or ())) or "no detail"
            out.append(f"restore of benchmark session {s.get('id')} not exact: {diffs}")
    return out


def _stability(v: RunView) -> list[dict]:
    timeouts, errors = v.kinds[TIMEOUT], v.kinds[ERROR]
    small = [t for t in v.kinds[OVERFLOW] if t.get("size_class") == "S"]
    out = []
    if timeouts:
        out.append(_item("T3", f"{_count(len(timeouts), 'timeout')} ({_ids(timeouts)})", v.rid))
    if errors:
        out.append(_item("T3", f"{_count(len(errors), 'engine error')} ({_ids(errors)})", v.rid))
    if small:
        out.append(_item("T3", f"{len(small)} ContextOverflow on S-class tasks ({_ids(small)})",
                         v.rid))
    return (out + [_item("T3", m, v.rid) for m in _restore_problems(v.run)]
            + _invalid_item(v))


def _invalid_item(v: RunView) -> list[dict]:
    """An invalid run (bench_validity: its stack, engine or session failed) is unmet, with its
    reasons (bug_bench_host_ram_and_dead_session FR-4)."""
    validity = bench_validity.validity_of(v.run)
    if validity["valid"]:
        return []
    return [_item("T3", f"invalid run: {bench_validity.reasons_text(validity)}: it cannot "
                        "approve a tier", v.rid)]


# ---- T4 repeatability -------------------------------------------------------------------------
def _difference(comp: Mapping, tool: str, q: Mapping) -> dict:
    return _item("T4", f"{tool}: {comp['run']} is {q['verdict']} than {comp['baseline']} "
                       f"(pass {q['pass']['baseline']} vs {q['pass']['run']} of {q['n']}, "
                       f"McNemar p {q['mcnemar_p']})")


def _compare(views: Sequence[RunView], installed: Sequence[Mapping]) -> dict | None:
    """bench_compare.compare() of the pair over their non-clew tools, deterministic; None
    without a pair or a tool to compare."""
    tools = sorted({t["tool"] for v in views for t in v.gated if "tool" in t})
    if len(views) != 2 or not tools:
        return None
    options = bench_compare.Options(deterministic=True, tools=tuple(tools),
                                    installed=tuple(installed))
    return bench_compare.compare([v.run for v in views], (), options)


def _repeatability(views: Sequence[RunView], installed: Sequence[Mapping]) -> list[dict]:
    """Each refusal of the pair's bench compare, and each tool it calls "better" or "worse",
    is an unmet item."""
    doc = _compare(views, installed)
    if doc is None:
        return []
    clear = (bench_compare.BETTER, bench_compare.WORSE)
    return ([_item("T4", f"bench compare refuses the pair: {r['message']}")
             for r in doc["refusals"] if r["key"] != INVALID_KEY]     # T3 names it
            + [_difference(comp, tool, q) for comp in doc["comparisons"]
               for tool, q in sorted(comp["tools"].items()) if q.get("verdict") in clear])


# ---- T5 fast mode -----------------------------------------------------------------------------
def _reasoning_tokens(task: Mapping) -> int | None:
    value = task.get("reasoning_tokens")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _fast_calls(v: RunView) -> list[Mapping]:
    return [t for t in v.gated if t.get("policy") != SMART_POLICY]


def _reasoned_item(v: RunView, reasoned: Sequence[Mapping]) -> list[dict]:
    if not reasoned:
        return []
    detail = ", ".join(f"{t.get('id')} {_reasoning_tokens(t):,}" for t in reasoned[:IDS_SHOWN])
    return [_item("T5", f"{_count(len(reasoned), 'fast call')} returned reasoning (task, "
                        f"reasoning tokens: {detail})", v.rid)]


def _noted_item(v: RunView, noted: Sequence[Mapping]) -> list[dict]:
    if not noted:
        return []
    return [_item("T5", f"the engine reasoned despite its suppression on "
                        f"{_count(len(noted), 'fast call')} ({_ids(noted)})", v.rid)]


def _fast_mode(v: RunView) -> list[dict]:
    """T5's unmet items: fast calls that reported reasoning tokens, then fast calls whose
    answer carries the server's "reasoned despite" note (each task named once)."""
    fast = _fast_calls(v)
    reasoned = [t for t in fast if (_reasoning_tokens(t) or 0) > 0]
    named = {id(t) for t in reasoned}
    noted = [t for t in fast if id(t) not in named
             and _REASONED_RE.search(str(t.get("answer") or ""))]
    return _reasoned_item(v, reasoned) + _noted_item(v, noted)


def _fast_information(v: RunView) -> list[str]:
    fast = _fast_calls(v)
    if fast and all(_reasoning_tokens(t) is None for t in fast):
        return [f"{v.rid}: reasoning tokens not recorded (a run from before they were, or an "
                f"engine that reports none): T5 rests on the answers' notes only"]
    return []


# ---- T6 reference -----------------------------------------------------------------------------
def _reference_problems(views: Sequence[RunView], ref: Mapping | None) -> list[str]:
    if ref is None:
        return ["no 16 GB reference run given: the relative score cannot be shown"]
    rid, out = _id(ref), []
    if rid in {v.rid for v in views}:
        return [f"the reference {rid} is one of the pair"]
    if _get(ref, "igorlm", "commit") not in {_get(v.run, "igorlm", "commit") for v in views}:
        out.append(f"the reference {rid} ran IgorLM commit "
                   f"{str(_get(ref, 'igorlm', 'commit'))[:12]}, not the pair's: not the "
                   f"same campaign")
    if _get(ref, "corpus", "version") != APPROVAL_CORPUS or ref.get("mode") != APPROVAL_MODE:
        out.append(f"the reference {rid} is not a {APPROVAL_MODE} corpus {APPROVAL_CORPUS} run")
    if not ref.get("finished_at"):
        out.append(f"the reference {rid} is not finished")
    return out


def _relative(offset: float | None, ref_offset: float | None) -> float | None:
    if offset is None or not ref_offset:
        return None
    return round(offset / ref_offset, RELATIVE_DIGITS)


def _reference(views: Sequence[RunView], ref: Mapping | None) -> tuple[dict | None, list[dict]]:
    """(the reference block, T6's unmet items). The block is shown whenever a reference other
    than the pair is given, so a mismatch can still be read."""
    items = [_item("T6", m) for m in _reference_problems(views, ref)]
    if ref is None or _id(ref) in {v.rid for v in views}:
        return None, items
    ref_offset = _gated_score(ref, _tasks(ref, clew=False)).get("offset")
    return ({"run": _id(ref), "entry_id": _get(ref, "model", "entry_id"), "offset": ref_offset,
             "relative": {v.rid: _relative(v.score.get("offset"), ref_offset) for v in views}},
            items)


# ---- information ------------------------------------------------------------------------------
def _clew_line(run: Mapping, tool: str, tasks: Sequence[Mapping]) -> str:
    if not tasks:
        why = (run.get("not_run") or {}).get(tool) or "no task in this run"
        return f"{_id(run)}: {tool} not run ({why}); {CLEW_NOTE}"
    kinds = _by_kind(tasks)
    passed = sum(1 for t in tasks if t.get("pass"))
    return (f"{_id(run)}: {tool} {passed}/{len(tasks)} passed, "
            f"{_count(len(kinds[TIMEOUT]), 'timeout')}, "
            f"{_count(len(kinds[ERROR]) + len(kinds[OVERFLOW]), 'error')}; {CLEW_NOTE}")


def _clew_information(run: Mapping) -> list[str]:
    clew = _tasks(run, clew=True)
    return [_clew_line(run, tool, [t for t in clew if t.get("tool") == tool])
            for tool in sorted(CLEW_TOOLS)]


def _other_information(v: RunView) -> list[str]:
    big = [t for t in v.kinds[OVERFLOW] if t.get("size_class") != "S"]
    errors = [t for t in v.run.get("tasks") or () if isinstance(t, Mapping)
              and t.get("corpus_error")]
    out = []
    if big:
        out.append(f"{v.rid}: {len(big)} ContextOverflow on M/L-class tasks ({_ids(big)}): "
                   f"the window cuts a large input (not gated)")
    if errors:
        out.append(f"{v.rid}: {_count(len(errors), 'corpus error')} ({_ids(errors)}), left "
                   f"out of every rate")
    return out


def _per_run(v: RunView) -> dict:
    judged, score = v.judged, v.score
    return {"footprint_peak_mib": judged["footprint_peak_mib"],
            "budget_mib": judged["budget_mib"], "headroom_mib": judged["headroom_mib"],
            "verdict": judged["verdict"], "offset": score.get("offset"),
            "invented_rate": score.get("invented_rate"), "pass_rate": score.get("pass_rate"),
            "tools": {tool: t.get("rate") for tool, t in (score.get("tools") or {}).items()},
            "timeouts": len(v.kinds[TIMEOUT]), "engine_errors": len(v.kinds[ERROR]),
            "overflows": len(v.kinds[OVERFLOW])}


# ---- the verdict ------------------------------------------------------------------------------
def _run_findings(v: RunView) -> tuple[list[dict], list[str]]:
    """(unmet items, information) of the per-run criteria T1, T2, T3 and T5."""
    unmet = (_memory(v) + _score_items(v) + _tool_items(v) + _stability(v) + _fast_mode(v))
    info = _fast_information(v) + _clew_information(v.run) + _other_information(v)
    return unmet, info


def approval(runs: Sequence[Mapping], tier_gb: int, reference: Mapping | None = None,
             installed: Sequence[Mapping] = ()) -> dict:
    """The tier bar T1-T6 (module docstring) over two stored run records: {"schema", "tier_gb",
    "met", "runs", "entry_id", "commit", "criteria": {c: {"name", "met"}}, "unmet": [{
    "criterion", "run", "message"}], "per_run": {run id: figures}, "reference": {"run",
    "entry_id", "offset", "relative": {run id: ratio}} | None, "information": [str],
    "decision"}. `installed` is bench_corpus.installed_identities() (bench compare's scoring
    basis). Pure: reads its arguments only. Raises vram_tiers.TierError for a tier not in
    TIERS."""
    tier = vram_tiers.check_tier(tier_gb)
    views = [view(r, tier) for r in runs]
    unmet, info = _preconditions([v.run for v in views], tier), []
    for v in views:
        found, notes = _run_findings(v)
        unmet, info = unmet + found, info + notes
    ref_block, ref_items = _reference(views, reference)
    unmet += _repeatability(views, installed) + ref_items
    failed = {u["criterion"] for u in unmet}
    first = views[0].run if views else {}
    return {"schema": SCHEMA, "tier_gb": tier, "met": not unmet, "runs": [v.rid for v in views],
            "entry_id": _get(first, "model", "entry_id"),
            "commit": _get(first, "igorlm", "commit"),
            "criteria": {c: {"name": NAMES[c], "met": c not in failed} for c in CRITERIA},
            "unmet": unmet, "per_run": {v.rid: _per_run(v) for v in views},
            "reference": ref_block, "information": info, "decision": DECISION}


# ---- text -------------------------------------------------------------------------------------
def _pct(rate: float | None, digits: int = 0) -> str:
    return DASH if rate is None else f"{rate * 100:.{digits}f}%"


def _mib(value: int | None) -> str:
    return _num(value, "{:,}")


def _run_line(rid: str, p: Mapping) -> str:
    tools = " ".join(f"{t} {_pct(p['tools'].get(t))}" for t in CORE_TOOLS)
    return (f"  {rid}  footprint {_mib(p.get('footprint_peak_mib'))} of "
            f"{_mib(p.get('budget_mib'))} MiB · offset {_num(p.get('offset'))} · invented "
            f"{_pct(p.get('invented_rate'), 1)} · {tools}")


def _reference_line(ref: Mapping | None) -> str:
    if not ref:
        return "Reference: none (T6)"
    rel = ", ".join(f"{rid} {_num(v, '{}')}" for rid, v in ref["relative"].items())
    return (f"Reference: {ref['run']} ({ref.get('entry_id') or DASH}) offset "
            f"{_num(ref.get('offset'))} · relative score {rel} (shown, not gated)")


def _criterion_lines(doc: Mapping, c: str) -> list[str]:
    crit = doc["criteria"][c]
    return ([f"  {'met' if crit['met'] else 'NOT MET':<8}{c:<4} {crit['name']}"]
            + [f"            - {_who(u)}{u['message']}" for u in doc["unmet"]
               if u["criterion"] == c])


def text(doc: Mapping) -> str:
    """The verdict as the terminal shows it: the headline, each criterion with its unmet
    items, each run's figures, the reference, the information, and whose decision it is."""
    head = "MET" if doc["met"] else "NOT MET"
    lines = [f"Tier {doc['tier_gb']} GB approval: {head} — runs {', '.join(doc['runs'])} · "
             f"entry {doc.get('entry_id') or DASH} · commit {str(doc.get('commit'))[:12]}", ""]
    for c in CRITERIA:
        lines += _criterion_lines(doc, c)
    lines += ["", "Per run (clew left out):"]
    lines += [_run_line(rid, p) for rid, p in doc["per_run"].items()]
    lines += ["", _reference_line(doc.get("reference"))]
    if doc["information"]:
        lines += ["", "Information:"] + [f"  - {line}" for line in doc["information"]]
    return "\n".join(lines + ["", doc["decision"]])


# ---- the pass record (R7) ---------------------------------------------------------------------
def _unmet_words(verdict: Mapping) -> str:
    """The unmet items in words, for the catalog evidence (no plan criterion numbers)."""
    return "; ".join(f"{LABELS[u['criterion']]} {_who(u, ' ')}{u['message']}"
                     for u in verdict["unmet"])


def _check_override(verdict: Mapping, override: str | None) -> str | None:
    """The override reason to write, None without one. ApprovalError when the reason is empty,
    when the bar is met (nothing to override), when a precondition is unmet (an override
    never lifts one), or when the bar is unmet and there is no reason."""
    reason = None if override is None else override.strip()
    if override is not None and not reason:
        raise ApprovalError("an override needs a reason: the user's decision, in words")
    if verdict["met"] and reason:
        raise ApprovalError("the tier bar is met: there is nothing to override")
    pre = any(u["criterion"] == PRE for u in verdict["unmet"])
    if verdict["met"] or (reason and not pre):
        return reason
    raise ApprovalError(_unmet_refusal(verdict, pre))


def _unmet_refusal(verdict: Mapping, pre: bool) -> str:
    """Why no pass record: every unmet item, then what (if anything) can still write one."""
    items = "\n".join(f"  {u['criterion']} {_who(u)}{u['message']}" for u in verdict["unmet"])
    how = ("A precondition is unmet: the runs are not one approval measurement, and no override "
           "lifts that." if pre else "Only the user's explicit override writes one, with the "
           "reason in its evidence (--override \"REASON\").")
    return f"the tier {verdict['tier_gb']} GB bar is not met, so no pass record:\n{items}\n{how}"


def _check_pair(runs: Sequence[Mapping], tier: int, verdict: Mapping) -> None:
    if len(runs) != 2 or verdict.get("tier_gb") != tier or \
            verdict.get("runs") != [_id(r) for r in runs]:
        raise ApprovalError("the verdict is not this pair's at this tier: run approval() on "
                            "the same two runs first")


def _check_valid(runs: Sequence[Mapping]) -> None:
    """ApprovalError naming each invalid run (bench_validity): a dead run measured a dead
    stack, and its stored cap (an old run's may still say "within") is not trusted, so no
    override writes a pass record from it (bug_bench_host_ram_and_dead_session FR-4)."""
    found = [(r, bench_validity.validity_of(r)) for r in runs]
    bad = [f"  {_id(r)} is an invalid run: {bench_validity.reasons_text(v)}"
           for r, v in found if not v["valid"]]
    if bad:
        raise ApprovalError("no pass record from an invalid run:\n" + "\n".join(bad)
                            + "\nno override lifts that: re-run the pair")


def _worst_cap(runs: Sequence[Mapping]) -> Mapping:
    """The cap block of the run with the larger footprint (an unmeasured one counts as the
    worst): the record carries the conservative measurement."""
    for run in runs:
        if not isinstance(run.get("cap"), Mapping):
            raise ApprovalError(f"run {_id(run)} has no cap block: a pass record copies its cap "
                                f"from the run file, never retyped")

    def peak(run: Mapping) -> tuple[bool, int]:
        value = run["cap"].get("footprint_peak_mib")
        return (not isinstance(value, int), value if isinstance(value, int) else 0)
    return max(runs, key=peak)["cap"]


def _largest_gpu(run: Mapping) -> Mapping:
    gpus = [g for g in _get(run, "hardware", "gpus") or () if isinstance(g, Mapping)
            and isinstance(g.get("vram_mib"), int)]
    return max(gpus, key=lambda g: g["vram_mib"]) if gpus else {}


def _text_or_none(*parts: Any) -> str | None:
    return " ".join(str(p) for p in parts if p) or None


def _lmstudio_label(lm: Mapping) -> str | None:
    """The record's lmstudio text from a run's lmstudio block: "llmster <version>" for a
    headless install, else "LM Studio <version>" (also a run from before the kind was recorded),
    None when the run recorded no version."""
    if not lm.get("version"):
        return None
    label = LLMSTER_LABEL if lm.get("kind") == LLMSTER_KIND else DESKTOP_LABEL
    return f"{label} {lm['version']}"


def _machine(run: Mapping) -> dict:
    """The measuring machine's record fields, from the run's own facts (FR-4: the real card)."""
    gpu = _largest_gpu(run)
    lm = _get(run, "lmstudio") or {}
    runtime = lm.get("runtime") if isinstance(lm.get("runtime"), Mapping) else {}
    return {"os": _get(run, "hardware", "os"),
            "accelerator": _get(run, "hardware", "accelerator"),
            "gpu": gpu.get("name"), "vram_mib": gpu.get("vram_mib"),
            "lmstudio": _lmstudio_label(lm),
            "runtime": _text_or_none(runtime.get("name"), runtime.get("version")),
            "igorlm": str(_get(run, "igorlm", "commit") or "")[:12] or None}


def _relative_text(ref: Mapping | None, ids: Sequence[str]) -> str:
    if not ref:
        return ""
    rel = "/".join(_num(ref["relative"].get(r), "{:.2f}") for r in ids)
    return f"; relative to the 16 GB reference {ref['run']}: {rel}"


def _evidence(runs: Sequence[Mapping], cap: Mapping, verdict: Mapping,
              reason: str | None, supplied: str | None = None) -> str:
    ids = [_id(r) for r in runs]
    peak = cap.get("footprint_peak_mib")
    offsets = "/".join(_num(verdict["per_run"][rid].get("offset")) for rid in ids)
    text_ = (f"bench {', '.join(ids)}; footprint "
             f"{'not measured' if peak is None else f'{peak:,}'} of "
             f"{_mib(cap.get('budget_mib'))} MiB; offset {offsets}"
             + _relative_text(verdict.get("reference"), ids))
    if reason:
        text_ += f"; OVERRIDE by the user's decision: {reason} (unmet: {_unmet_words(verdict)})"
    if supplied:
        text_ += f"; lmstudio supplied by the maintainer: {supplied} (the runs did not record it)"
    return text_


def _record_lmstudio(runs: Sequence[Mapping],
                     lmstudio: str | None) -> tuple[str | None, str | None]:
    """(the record's lmstudio text, the maintainer's supplied text or None) (FR-4, FR-5).
    Without `lmstudio`: the first run that recorded a version gives the label, in run order
    (two recorded versions: the first run's, as for the runtime, EC-4), so a pair with one run
    recorded before the version was and one after gives the same text in either order; None
    when no run recorded one. With `lmstudio`: the text, stripped. ApprovalError when it is
    empty, or when any run recorded a version: a measured fact is never overwritten."""
    recorded = [label for r in runs if (label := _lmstudio_label(_get(r, "lmstudio") or {}))]
    if lmstudio is None:
        return (recorded[0] if recorded else None), None
    text_ = lmstudio.strip()
    if not text_:
        raise ApprovalError('--lmstudio needs the version text, for example "LM Studio 0.4.23"')
    if recorded:
        raise ApprovalError(f"the runs recorded {', '.join(dict.fromkeys(recorded))}: "
                            "--lmstudio never replaces a measured version")
    return text_, text_


def pass_record(runs: Sequence[Mapping], tier_gb: int, verdict: Mapping, measurer: Measurer,
                override: str | None = None, lmstudio: str | None = None) -> dict:
    """The catalog `tested` pass record of an approval pair (R7, FR-4): `verdict` is
    approval(runs, tier_gb, ...). The cap is copied from the run file with the larger
    footprint, plus `runs` (both run ids); gpu and vram_mib are the measuring machine's; the
    evidence is "bench <a>, <b>; footprint X of Y MiB; offset A/B" (plus the relative score
    and any override). `lmstudio` is the maintainer's LM Studio text for runs that recorded no
    version (bug_bench_lmstudio_version_null FR-5): written as given and said in the evidence.
    ApprovalError when the bar is unmet without an override reason, when a precondition is
    unmet, when `lmstudio` is empty or a run recorded a version, or when the record would fail
    catalog.tested_record_problems(). Pure: never edits the catalog."""
    tier = vram_tiers.check_tier(tier_gb)
    runs = list(runs)
    _check_pair(runs, tier, verdict)
    _check_valid(runs)
    reason = _check_override(verdict, override)
    lm_text, supplied = _record_lmstudio(runs, lmstudio)
    cap = dict(_worst_cap(runs))
    finished = max(str(r.get("finished_at") or "") for r in runs)
    record = {"date": finished[:10] or None, "tester": measurer.tester, "host": measurer.host,
              **_machine(runs[0]), "result": "pass",
              "evidence": _evidence(runs, cap, verdict, reason, supplied),
              "cap": {**cap, "runs": [_id(r) for r in runs]}}
    record["lmstudio"] = lm_text                # keeps _machine's place in the field order
    problems = catalog.tested_record_problems(record)
    if problems:
        hint = "" if record["lmstudio"] else f"\n{NO_LMSTUDIO_HINT}"
        raise ApprovalError("these runs cannot make a pass record the catalog accepts:\n  "
                            + "\n  ".join(problems) + hint)
    return record
