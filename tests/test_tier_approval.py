#!/usr/bin/env python3
"""Tests for the tier approval verdict and the pass-record writer (feature_vram_tiers Task 3.3
tooling; FR-9, FR-4, FR-5, FR-14, R7; T-15, T-16, EC-9, EC-10).

  * T-15: approval() over two stored fixture runs that meet T1-T6 is met with no unmet item;
    flipping each criterion in turn (cap over, offset 59, invented 6%, digest 59%, one
    timeout, a restore difference, a clear compare difference) is not met and names that
    item. Also: an S-class ContextOverflow (the engine's and commit_message's window
    refusal), the server's timeout wordings, an engine error, a bench compare refusal, a fast
    call that reasoned (named once), a missing, unfinished or quick reference, and each
    precondition (same entry, same commit, clean tree, mode full on every non-clew tool,
    corpus 0.1, target staged, tier, finished, two runs).
  * T-16, FR-14: clew tasks absent are evaluated without them; clew present and failing
    (timeouts, errors, invented facts, a clear difference between the runs) is still met,
    and only shown as information.
  * EC-9: one run meets and the other fails T2: not met, both runs listed, no best of two.
  * EC-10: a footprint exactly at the budget is within, so T1 is met.
  * T6: the relative score (offset / reference offset) is computed and shown, never gated.
  * The pass-record writer (R7, FR-4): the cap is the run file's, copied (plus `runs`), the
    machine's real gpu and vram_mib are kept, the evidence names the runs, the footprint and
    the offsets, and the existing catalog validator (FR-5) accepts the record on an approved
    12 GB entry. It refuses an unmet bar with the unmet items, unless an explicit override,
    which is written into the evidence in words; an override never lifts a precondition. It
    refuses a verdict of another pair and a record the validator would refuse. It never edits
    the catalog.
  * The CLI: `igorlmctl bench approval` and `bench pass-record` over runs stored in a
    throwaway HOME.
  * The run record carries each call's requested policy and reasoning tokens (T5's signal).
  * bug_bench_host_ram_and_dead_session L8 (user decision 2026-11-27): a run recorded with
    --host-memory-check off is an unmet precondition; pass-record refuses it, even with
    --override.
  * bug_bench_lmstudio_version_null: RT-P1/RT-P6 the record's lmstudio text is labelled by the
    run's install kind ("LM Studio <v>", "llmster <v>"; an old run without a kind is LM
    Studio); RT-P2 runs that recorded no version are refused naming --lmstudio; RT-P3 the
    maintainer's --lmstudio text is written verbatim and said in the evidence; RT-P4 it never
    replaces a recorded version; RT-P5 empty text is refused; RT-C1 the CLI option; RT-P7
    (gate finding M1) a pair where only one run recorded a version is labelled from that run
    in either order.

Run files are built through the real writer (bench_run.new_run, RunStore.save/load, as
tests/compare_fixture.py does) in a throwaway state directory. Nothing is mocked.

Run: python3 tests/test_tier_approval.py
"""
import copy
import datetime
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
import compare_fixture as cf  # noqa: E402
from igorlm import bench_run  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import context_fit  # noqa: E402
from igorlm import vram_tiers as vt  # noqa: E402
from igorlm.hostos import shell as hostshell  # noqa: E402

TIER = 12
ENTRY = "gemma-4-12b-it-q5km-64k"
TIER_12_ENTRY = "qwen3.5-9b-q8_0-64k"      # the 12 GB tier's approved entry (Task 3.3)
REF_ENTRY = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
COMMIT = "e" * 40
CORE = ("locate", "digest", "search", "run_and_digest")
GPU = "NVIDIA Test Laptop GPU"
VRAM = 16_303
CATALOG = os.path.join(fx.ROOT, "igorlm", "approved_models.json")
OVERFLOW = context_fit.overflow_error(70_000, 65_536)
DEADLINE = "IGORLM ERROR: local call exceeded the 900s deadline — do the work yourself instead."
LOCATE_BUDGET = ("IGORLM ERROR: locate exceeded its 60 s budget (queueing, prefill and decode) "
                 "— do the work yourself instead: Read the lines you need directly.")
HTTP_ERROR = "IGORLM ERROR: local stack HTTP 500: boom — do the work yourself instead."
WINDOW = ("IGORLM ERROR: diff is 200,000 chars, over the local window (58,000) — run `git diff "
          "--stat` and write the message yourself, or commit in smaller pieces.")
SCRIPT_TIMEOUT = "IGORLM ERROR: script exceeded 120s timeout; partial output (if any): raw.out"
IMAGE_BUDGET = ("IGORLM ERROR: describe_image ran out of its 120 s budget at stage decode "
                "after 121 s")
REASONED = ("The answer.\n⚠ engine local reasoned despite its assistant-prefill suppression "
            "(empty answer); retried with reasoning allowed")


# ---- fixture runs -----------------------------------------------------------------------------
def task(tid, tool, passed, **kw):
    """cf.task plus the two fields the run now records for T5 (policy, reasoning tokens)."""
    policy = kw.pop("policy", None)
    reasoning = kw.pop("reasoning_tokens", 0)
    answer = kw.pop("answer", "")
    timeout = kw.pop("timeout", False)
    rec = cf.task(tid, tool, passed, **kw)
    rec.update(policy=policy, reasoning_tokens=reasoning, answer=answer)
    if timeout:                                 # result_record: a timeout is not an error
        rec.update(timeout=True, ok=False, error=False, ms=None)
    elif answer.startswith("IGORLM ERROR"):     # result_record: an ERROR answer is an error
        rec.update(error=True, ok=False)
    return rec


def tool_tasks(tool, n, passed, prefix=None, **kw):
    """`n` tasks of `tool`, the first `passed` passing."""
    prefix = prefix or tool[:3]
    return [task(f"{prefix}-{i:03}", tool, i < passed, **kw) for i in range(n)]


def core(passed=16, n=20, **overrides):
    """20 tasks of each core tool, `passed` passing; overrides[tool] = a task list."""
    out = []
    for tool in CORE:
        out += overrides.get(tool) or tool_tasks(tool, n, passed)
    return out


def session(ok=True, diffs=()):
    return {"id": "sess-1", "requested": ENTRY, "swapped": True, "identifier": "chat-x",
            "began_at": "2026-11-27T10:00:00Z", "ended_at": "2026-11-27T12:00:00Z",
            "ended_by": "ended", "restore": {"ok": ok, "diffs": list(diffs)}}


def facts(entry=ENTRY, commit=COMMIT, dirty=False, sha=cf.MODEL_A):
    f = cf.facts(gpu=GPU, commit=commit, dirty=dirty, model=sha, model_file=f"{entry}.gguf")
    f["hardware"]["gpus"] = [{"name": GPU, "vram_mib": VRAM}]
    f["model"]["entry_id"] = entry
    f["profile"] = {"id": entry, "status": "candidate", "settings": None,
                    "settings_sha256": None}
    return f


def fixed_clock():
    """A clock from 2026-01-01T00:00:00Z adding 1 s per call: run ids 20260101T0000SSZ-xxxxxx
    (unique, ordered, and never holding T1-T6, whatever the time of day the suite runs)."""
    start = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    ticks = itertools.count()
    return lambda: start + datetime.timedelta(seconds=next(ticks))


class Runs:
    """Tier runs stored through the real writer in a throwaway HOME's state directory."""

    def __init__(self):
        self.home = tempfile.mkdtemp(prefix="tier-approval-home-")
        self.state = os.path.join(self.home, ".local", "state", "igorlm")
        self.store = bench_run.RunStore(self.state, clock=fixed_clock())

    def save(self, tasks, *, footprint=10_200, tier=TIER, mode="full", target="staged",
             version="0.1", run_facts=None, sess=None, finished=True, not_run=None,
             no_session=False, cap=True, extra=None):
        run = bench_run.new_run(self.store, mode=mode, target=target,
                                corpus=cf.corpus(version=version),
                                facts=run_facts or facts(), tier=tier if cap else None)
        run.update(tasks=copy.deepcopy(tasks), not_run=dict(not_run or {}),
                   sampler={"baseline": {"vram_mib": 1000, "ram_mib": 4000},
                            "peak": {"vram_mib": 12000, "ram_mib": 6000}, "samples_n": 10},
                   contention={"sampled": True, "contended_calls": 0},
                   started_at="2026-11-27T10:00:00Z",
                   finished_at="2026-11-27T11:30:00Z" if finished else None)
        if cap:
            run["cap"] = vt.verdict(footprint, tier)
        if not no_session:
            run["session"] = sess or session()
        run.update(extra or {})
        self.store.save(run)
        return self.store.load(run["run_id"])

    def pair(self, a_tasks=None, b_tasks=None, a_kw=None, b_kw=None):
        a = self.save(a_tasks if a_tasks is not None else core(), **(a_kw or {}))
        b = self.save(b_tasks if b_tasks is not None else core(),
                      **{"footprint": 10_180, **(b_kw or {})})
        return a, b

    def reference(self, passed=18, **kw):
        kw.setdefault("run_facts", facts(entry=REF_ENTRY, sha=cf.MODEL_B))
        return self.save(core(passed), footprint=14_400, tier=16, **kw)

    def cleanup(self):
        fx.rmtree(self.home)


RUNS = Runs()


def approval(runs, ref="make", tier=TIER):
    ref_run = RUNS.reference() if ref == "make" else ref
    return vt.approval(runs, tier, reference=ref_run)


def unmet(result, criterion=None):
    return [u for u in result["unmet"] if criterion is None or u["criterion"] == criterion]


def only(result, criterion):
    """The result is not met, and every unmet item is of `criterion`."""
    assert result["met"] is False, result
    got = {u["criterion"] for u in result["unmet"]}
    assert got == {criterion}, (criterion, result["unmet"])
    return unmet(result, criterion)


def messages(items):
    return " | ".join(u["message"] for u in items)


# ---- T-15: met, and each criterion flipped in turn ------------------------------------------
def t15_two_runs_meeting_t1_to_t6_are_met_with_no_item():
    a, b = RUNS.pair()
    result = approval([a, b])
    assert result["met"] is True, result["unmet"]
    assert result["unmet"] == []
    assert result["runs"] == [a["run_id"], b["run_id"]]
    assert result["tier_gb"] == TIER and result["entry_id"] == ENTRY
    for c in ("pre", "T1", "T2", "T3", "T4", "T5", "T6"):
        assert result["criteria"][c]["met"] is True, (c, result["criteria"][c])
    per = result["per_run"][a["run_id"]]
    assert per["offset"] == 80.0 and per["tools"]["digest"] == 0.8, per
    assert per["footprint_peak_mib"] == 10_200 and per["budget_mib"] == 10_649, per


def t15_cap_over_is_t1():
    a, b = RUNS.pair(a_kw={"footprint": 10_650}, b_kw={"footprint": 10_700})
    items = only(approval([a, b]), "T1")
    assert {u["run"] for u in items} == {a["run_id"], b["run_id"]}, items
    assert "10,650" in messages(items) and "10,649" in messages(items), messages(items)


def t15_an_unmeasured_footprint_is_t1():
    a, b = RUNS.pair(b_kw={"footprint": None})
    items = only(approval([a, b]), "T1")
    assert [u["run"] for u in items] == [b["run_id"]]
    assert "not measured" in messages(items), messages(items)


def t15_offset_exactly_60_is_met_and_59_is_t2():
    # each core tool passes 12/20 (60%): offset 60.0, the bar itself
    a, b = RUNS.pair(core(12), core(12))
    assert approval([a, b])["met"] is True
    # one failing locate task invented a fact in both runs: offset 59.38, rates still 60%
    inv = tool_tasks("locate", 20, 12)
    inv[19]["invented"] = True
    a, b = RUNS.pair(core(12, locate=inv), core(12, locate=copy.deepcopy(inv)))
    items = only(approval([a, b]), "T2")
    assert len(items) == 2 and "offset 59.4" in messages(items), messages(items)


def t15_invented_6_percent_is_t2_and_5_percent_is_met():
    def with_invented(k):
        tasks = core()
        failing = [t for t in tasks if not t["pass"]]
        for t in failing[:k]:
            t["invented"] = True
        return tasks
    a, b = RUNS.pair(with_invented(4), with_invented(4))            # 4/80 = 5.0%
    assert approval([a, b])["met"] is True, approval([a, b])["unmet"]
    a, b = RUNS.pair(with_invented(5), with_invented(5))            # 5/80 = 6.25%
    items = only(approval([a, b]), "T2")
    assert "invented" in messages(items) and "6.2" in messages(items), messages(items)


def t15_digest_59_percent_is_t2_naming_digest():
    digest = tool_tasks("digest", 100, 59)
    a, b = RUNS.pair(core(digest=digest), core(digest=copy.deepcopy(digest)))
    items = only(approval([a, b]), "T2")
    assert all("digest" in u["message"] and "59.0%" in u["message"] for u in items), items


def t15_a_core_tool_missing_is_t2():
    tasks = [t for t in core() if t["tool"] != "search"]
    a, b = RUNS.pair(tasks, copy.deepcopy(tasks))
    items = only(approval([a, b]), "T2")
    assert "search" in messages(items), messages(items)


def t15_one_timeout_is_t3():
    b_tasks = core()
    b_tasks[0] = task(b_tasks[0]["id"], "locate", False, timeout=True)
    a, b = RUNS.pair(b_tasks=b_tasks)
    items = only(approval([a, b]), "T3")
    assert [u["run"] for u in items] == [b["run_id"]] and "timeout" in messages(items), items
    assert b_tasks[0]["id"] in messages(items), messages(items)


def t15_the_servers_deadline_and_locate_budget_errors_are_timeouts():
    b_tasks = core()
    b_tasks[1] = task(b_tasks[1]["id"], "locate", False, answer=LOCATE_BUDGET)
    b_tasks[25] = task(b_tasks[25]["id"], "digest", False, answer=DEADLINE)
    a, b = RUNS.pair(b_tasks=b_tasks)
    items = only(approval([a, b]), "T3")
    text = messages(items)
    assert "2 timeouts" in text and "engine error" not in text, text


def t15_an_engine_error_is_t3():
    b_tasks = core()
    b_tasks[2] = task(b_tasks[2]["id"], "locate", False, answer=HTTP_ERROR)
    a, b = RUNS.pair(b_tasks=b_tasks)
    items = only(approval([a, b]), "T3")
    assert "engine error" in messages(items), messages(items)


def t15_a_context_overflow_on_an_s_task_is_t3_and_on_an_l_task_information():
    b_tasks = core()
    b_tasks[21] = task(b_tasks[21]["id"], "digest", False, answer=OVERFLOW, size="S")
    a, b = RUNS.pair(b_tasks=b_tasks)
    items = only(approval([a, b]), "T3")
    text = messages(items)
    assert "ContextOverflow" in text and "S-class" in text and "engine error" not in text, text
    b_tasks[21] = task(b_tasks[21]["id"], "digest", False, answer=OVERFLOW, size="L")
    a, b = RUNS.pair(b_tasks=b_tasks)
    result = approval([a, b])
    assert result["met"] is True, result["unmet"]
    assert any("ContextOverflow" in line for line in result["information"]), result


def t15_a_restore_difference_is_t3():
    a, b = RUNS.pair(b_kw={"sess": session(ok=False, diffs=["instance X is no longer loaded"])})
    items = only(approval([a, b]), "T3")
    assert "restore" in messages(items) and "instance X" in messages(items), items


def t15_an_earlier_sessions_restore_counts_too_and_no_session_is_t3():
    earlier = session(ok=False, diffs=["instance Y was not loaded before"])
    a, b = RUNS.pair(b_kw={"extra": {"earlier_sessions": [earlier]}})
    assert "instance Y" in messages(only(approval([a, b]), "T3"))
    a, b = RUNS.pair(b_kw={"no_session": True})
    assert "no benchmark session" in messages(only(approval([a, b]), "T3"))


def t15_a_clear_compare_difference_is_t4():
    a, b = RUNS.pair(core(digest=tool_tasks("digest", 20, 20)),
                     core(digest=tool_tasks("digest", 20, 12)))
    items = only(approval([a, b]), "T4")
    assert "digest" in messages(items) and "worse" in messages(items), messages(items)


def t15_a_fast_call_that_reasoned_is_t5_and_a_smart_one_is_not():
    b_tasks = core()
    b_tasks[3]["reasoning_tokens"] = 120
    a, b = RUNS.pair(b_tasks=b_tasks)
    items = only(approval([a, b]), "T5")
    assert b_tasks[3]["id"] in messages(items) and "120" in messages(items), items
    b_tasks[3].update(policy="smart")
    a, b = RUNS.pair(b_tasks=b_tasks)
    assert approval([a, b])["met"] is True
    b_tasks[3].update(policy=None, reasoning_tokens=0, answer=REASONED)
    a, b = RUNS.pair(b_tasks=b_tasks)
    assert "reasoned despite" in messages(only(approval([a, b]), "T5"))


def t15_unrecorded_reasoning_tokens_are_information_not_a_failure():
    tasks = core()
    for t in tasks:
        t.pop("policy")
        t.pop("reasoning_tokens")
    a, b = RUNS.pair(tasks, copy.deepcopy(tasks))
    result = approval([a, b])
    assert result["met"] is True, result["unmet"]
    assert any("reasoning tokens" in line for line in result["information"]), result


def t15_the_servers_reasoned_note_is_the_one_t5_reads():
    with open(os.path.join(fx.ROOT, "igorlm", "server.py"), encoding="utf-8") as f:
        src = f.read()
    assert "reasoned despite its assistant-prefill suppression" in src, \
        "T5 reads the server's FR-9 note: keep the wording in step"


def t6_no_reference_is_unmet_and_a_reference_gives_the_relative_score():
    a, b = RUNS.pair()
    items = only(approval([a, b], ref=None), "T6")
    assert "reference" in messages(items), items
    ref = RUNS.reference()
    result = approval([a, b], ref=ref)
    assert result["met"] is True
    rel = result["reference"]
    assert rel["run"] == ref["run_id"] and rel["offset"] == 90.0, rel
    assert rel["relative"] == {a["run_id"]: 0.889, b["run_id"]: 0.889}, rel


def t6_a_low_relative_score_is_shown_not_gated():
    a, b = RUNS.pair(core(12), core(12))
    result = approval([a, b], ref=RUNS.reference(passed=20))
    assert result["met"] is True and result["reference"]["relative"][a["run_id"]] == 0.6


def t6_a_reference_from_another_commit_or_one_of_the_pair_is_unmet():
    a, b = RUNS.pair()
    other = RUNS.reference(run_facts=facts(entry=REF_ENTRY, commit="f" * 40, sha=cf.MODEL_B))
    assert "commit" in messages(only(approval([a, b], ref=other), "T6"))
    assert "one of the pair" in messages(only(approval([a, b], ref=a), "T6"))


def t15_each_precondition_mismatch_is_named():
    cases = {
        "entry": {"run_facts": facts(entry="qwen3.5-9b-q8_0-64k", sha=cf.MODEL_B)},
        "commit": {"run_facts": facts(commit="f" * 40)},
        "dirty": {"run_facts": facts(dirty=True)},
        "full": {"mode": "quick"},
        "corpus 0.1": {"version": "0.2"},
        "staged": {"target": "live"},
        "tier 12": {"tier": 8, "footprint": 6_000},
        "finished": {"finished": False},
        "no cap": {"cap": False},
    }
    for word, kw in cases.items():
        a, b = RUNS.pair(b_kw=kw)
        result = approval([a, b])
        assert result["met"] is False, word
        pre = unmet(result, "pre")
        assert pre and word in messages(pre), (word, result["unmet"])


def t15_two_runs_are_needed():
    a, _ = RUNS.pair()
    result = approval([a])
    assert result["met"] is False and "two runs" in messages(unmet(result, "pre")), result
    result = approval([a, a])
    assert "twice" in messages(unmet(result, "pre")), result["unmet"]


def t15_a_tier_that_is_not_a_tier_is_refused():
    a, b = RUNS.pair()
    try:
        vt.approval([a, b], 10)
    except vt.TierError as e:
        assert "4, 8, 12, 16" in str(e)
    else:
        raise AssertionError("tier 10 was accepted")


def t15_approval_is_pure_and_never_flips_a_status():
    a, b = RUNS.pair()
    ref = RUNS.reference()
    before = (json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
    with open(CATALOG, "rb") as f:
        cat = f.read()
    first = vt.approval([a, b], TIER, reference=ref)
    assert vt.approval([a, b], TIER, reference=ref) == first, "same inputs, same verdict"
    assert (json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True)) == before
    with open(CATALOG, "rb") as f:
        assert f.read() == cat
    assert json.loads(json.dumps(first)) == first, "the verdict is plain JSON"


def t15_a_run_limited_to_some_tools_is_a_precondition_but_clew_may_be_left_out():
    a, b = RUNS.pair(b_kw={"extra": {"tools": list(CORE)}})
    pre = messages(unmet(approval([a, b]), "pre"))
    assert "--tools" in pre and "draft" in pre and "commit_message" in pre, pre
    from igorlm import tier_approval
    every_but_clew = list(tier_approval.GATED_TOOLS)
    a, b = RUNS.pair(a_kw={"extra": {"tools": every_but_clew}},
                     b_kw={"extra": {"tools": every_but_clew}})
    assert approval([a, b])["met"] is True


def t15_commit_messages_window_refusal_is_an_overflow():
    b_tasks = core() + tool_tasks("commit_message", 4, 4, prefix="cm")
    a_tasks = copy.deepcopy(b_tasks)
    b_tasks[-1] = task(b_tasks[-1]["id"], "commit_message", False, answer=WINDOW, size="L")
    a, b = RUNS.pair(a_tasks, b_tasks)
    result = approval([a, b])
    assert result["met"] is True, result["unmet"]
    assert any("ContextOverflow on M/L" in line for line in result["information"]), result
    b_tasks[-1]["size_class"] = "S"
    a, b = RUNS.pair(a_tasks, b_tasks)
    assert "ContextOverflow on S-class" in messages(only(approval([a, b]), "T3"))


def t15_script_and_describe_image_budgets_are_timeouts():
    b_tasks = core()
    b_tasks[4] = task(b_tasks[4]["id"], "locate", False, answer=SCRIPT_TIMEOUT)
    b_tasks[5] = task(b_tasks[5]["id"], "locate", False, answer=IMAGE_BUDGET)
    a, b = RUNS.pair(b_tasks=b_tasks)
    text = messages(only(approval([a, b]), "T3"))
    assert "2 timeouts" in text and "engine error" not in text, text


def t15_a_compare_refusal_is_t4():
    run_facts = facts()
    run_facts["lmstudio"]["runtime"]["version"] = "9.9.9"   # bench compare refuses: --allow
    a, b = RUNS.pair(b_kw={"run_facts": run_facts})
    assert "bench compare refuses the pair" in messages(only(approval([a, b]), "T4"))


def t15_a_task_both_counted_and_noted_is_named_once():
    b_tasks = core()
    b_tasks[3].update(reasoning_tokens=120, answer=REASONED)
    a, b = RUNS.pair(b_tasks=b_tasks)
    items = only(approval([a, b]), "T5")
    assert len(items) == 1 and "120" in items[0]["message"], items


def t15_the_servers_window_and_timeout_wordings_are_the_ones_t3_reads():
    with open(os.path.join(fx.ROOT, "igorlm", "server.py"), encoding="utf-8") as f:
        src = f.read()
    for words in ("chars, over the local window", "script exceeded {timeout_s}s timeout",
                  "ran out of its {budget:.0f} s budget", "exceeded its {budget:g} s budget",
                  "local call exceeded the {seconds:g}s deadline"):
        assert words in src, f"T3 reads the server's wording {words!r}: keep them in step"


def t6_an_unfinished_or_quick_reference_is_unmet():
    a, b = RUNS.pair()
    text = messages(only(approval([a, b], ref=RUNS.reference(finished=False)), "T6"))
    assert "not finished" in text, text
    text = messages(only(approval([a, b], ref=RUNS.reference(mode="quick")), "T6"))
    assert "not a full corpus 0.1 run" in text, text


# ---- T-16, FR-14: clew never gates ------------------------------------------------------------
def t16_clew_tasks_absent_are_evaluated_without_them():
    not_run = {"clew_digest": "clew is not installed", "clew_explore": "clew is not installed"}
    a, b = RUNS.pair(a_kw={"not_run": not_run}, b_kw={"not_run": not_run})
    result = approval([a, b])
    assert result["met"] is True, result["unmet"]
    assert any("clew" in line and "not run" in line for line in result["information"]), result


def t16_clew_present_and_failing_is_still_met_information_only():
    def clew(passed, prefix):
        tasks = tool_tasks("clew_digest", 20, passed, prefix=prefix)
        for t in tasks[passed:]:
            t["invented"] = True                    # would sink offset and invented if counted
        tasks[-1] = task(tasks[-1]["id"], "clew_digest", False, timeout=True)
        tasks[-2] = task(tasks[-2]["id"], "clew_digest", False, answer=HTTP_ERROR)
        tasks[-3] = task(tasks[-3]["id"], "clew_digest", False, answer=OVERFLOW, size="S")
        tasks[-4]["reasoning_tokens"] = 50
        return tasks
    a, b = RUNS.pair(core() + clew(20, "cd"), core() + clew(0, "cd"))
    result = approval([a, b])
    assert result["met"] is True, result["unmet"]
    info = " | ".join(result["information"])
    assert "clew_digest" in info and "information only" in info, info
    assert result["per_run"][b["run_id"]]["offset"] == 80.0, "clew left out of T2's offset"


# ---- EC-9, EC-10 ------------------------------------------------------------------------------
def ec9_one_run_failing_t2_is_not_met_and_both_runs_are_listed():
    a, b = RUNS.pair(core(), core(digest=tool_tasks("digest", 20, 11)))
    result = approval([a, b])
    items = only(result, "T2")
    assert {u["run"] for u in items} == {b["run_id"]}, items
    assert set(result["per_run"]) == {a["run_id"], b["run_id"]}, "both runs listed"
    assert result["criteria"]["T2"]["met"] is False, "no best of two"


def ec10_a_footprint_equal_to_the_budget_is_within():
    budget = vt.budget_mib(TIER)
    a, b = RUNS.pair(a_kw={"footprint": budget}, b_kw={"footprint": budget})
    result = approval([a, b])
    assert result["met"] is True, result["unmet"]
    assert result["per_run"][a["run_id"]]["headroom_mib"] == 0


# ---- text -------------------------------------------------------------------------------------
def tt_the_text_names_each_criterion_and_the_unmet_items():
    from igorlm import tier_approval
    a, b = RUNS.pair(b_kw={"footprint": 10_700})
    text = tier_approval.text(approval([a, b]))
    assert text.startswith(f"Tier {TIER} GB approval: NOT MET"), text
    for c in ("T1", "T2", "T3", "T4", "T5", "T6"):
        assert has_word(text, c), c
    assert b["run_id"] in text and "10,700" in text, text
    assert "user's decision" in text, text
    a, b = RUNS.pair()
    assert tier_approval.text(approval([a, b])).startswith(f"Tier {TIER} GB approval: MET")


# ---- the pass-record writer (R7) --------------------------------------------------------------
def pr(runs, ref="make", override=None, verdict=None, lmstudio=None):
    from igorlm import tier_approval
    ref_run = RUNS.reference() if ref == "make" else ref
    verdict = verdict or vt.approval(runs, TIER, reference=ref_run)
    who = tier_approval.Measurer("Test Maintainer", "test-laptop")
    supplied = {} if lmstudio is None else {"lmstudio": lmstudio}
    return tier_approval.pass_record(runs, TIER, verdict, who, override=override, **supplied)


def has_word(text, word):
    """`word` in `text`; a criterion code (T1-T6) only as a whole word, since run ids carry the
    UTC time (20261127T1530...Z) and would otherwise satisfy "T1" or "T2" for hours each day."""
    if re.fullmatch(r"T[1-6]", word):
        return re.search(rf"\b{word}\b", text) is not None
    return word in text


def refused(call, *words):
    """call() raises ApprovalError whose text holds every one of `words`."""
    from igorlm import tier_approval
    try:
        call()
    except tier_approval.ApprovalError as e:
        assert all(has_word(str(e), w) for w in words), (words, str(e))
        return str(e)
    raise AssertionError(f"no ApprovalError (expected one naming {words})")


def tp_the_cap_is_copied_from_the_run_with_its_run_ids():
    a, b = RUNS.pair()
    rec = pr([a, b])
    worst = a if a["cap"]["footprint_peak_mib"] >= b["cap"]["footprint_peak_mib"] else b
    assert rec["cap"] == {**worst["cap"], "runs": [a["run_id"], b["run_id"]]}, rec["cap"]
    assert rec["gpu"] == GPU and rec["vram_mib"] == VRAM, "the real machine (FR-4)"
    assert rec["accelerator"] == "cuda" and rec["os"] == "linux" and rec["result"] == "pass"
    assert rec["igorlm"] == COMMIT[:12] and rec["date"] == "2026-11-27", rec
    assert rec["tester"] == "Test Maintainer" and rec["host"] == "test-laptop"
    assert rec["lmstudio"] == "LM Studio 0.3.30", rec["lmstudio"]
    assert rec["runtime"] == "llama.cpp-linux-x86_64-nvidia-cuda12-avx2 1.50.0", rec["runtime"]
    assert rec["evidence"].startswith(
        f"bench {a['run_id']}, {b['run_id']}; footprint 10,200 of 10,649 MiB; offset "
        f"80.0/80.0"), rec["evidence"]
    assert list(rec) == list(catalog._TESTED), "the catalog's own field order"


def tp_the_catalog_validator_accepts_the_record_on_an_approved_tier_entry():
    a, b = RUNS.pair()
    rec = pr([a, b])
    assert catalog.tested_record_problems(rec) == [], catalog.tested_record_problems(rec)
    with open(CATALOG, encoding="utf-8") as f:
        doc = json.load(f)
    assert catalog.validate_doc(doc) == [], "the shipped catalog is valid to begin with"
    entry = next(e for e in doc["entries"] if e["id"] == ENTRY)
    entry["status"] = "approved"
    entry["tested"] = [rec]
    # The shipped catalog already approves 12B for the 12 GB tier (Task 3.3), so a second
    # approved 12 GB chat entry is refused (FR-5: one per class) ...
    assert any(ENTRY in p and TIER_12_ENTRY in p and "cuda-12gb" in p
               for p in catalog.validate_doc(doc)), catalog.validate_doc(doc)
    # ... and with 12B set back to a candidate, the writer's record approves this entry.
    next(e for e in doc["entries"] if e["id"] == TIER_12_ENTRY)["status"] = "candidate"
    assert catalog.validate_doc(doc) == [], catalog.validate_doc(doc)
    retyped = copy.deepcopy(rec)
    retyped["cap"]["headroom_mib"] += 1                     # R7: a hand-typed cap disagrees
    assert catalog.tested_record_problems(retyped), "the validator catches a retyped cap"


def tp_an_unmet_bar_is_refused_with_the_items_unless_overridden():
    a, b = RUNS.pair(core(), core(digest=tool_tasks("digest", 20, 11)))
    refused(lambda: pr([a, b]), "T2", "digest", "--override")
    rec = pr([a, b], override="digest at 55% accepted for the beta (user, 2026-11-27)")
    tail = rec["evidence"].split("OVERRIDE", 1)[1]
    assert "accepted for the beta" in tail and "quality" in tail and "digest" in tail, tail
    # \b: run ids carry the UTC time (20261127T2025...Z), which contains "T2" from 20:00 to 23:59.
    assert not re.search(r"\bT2\b", rec["evidence"]), "the catalog evidence carries words, not plan numbers"
    assert catalog.tested_record_problems(rec) == []


def tp_an_override_of_a_met_bar_and_an_empty_reason_are_refused():
    a, b = RUNS.pair()
    refused(lambda: pr([a, b], override="not needed"), "nothing to override")
    refused(lambda: pr([a, b], override="   "), "needs a reason")


def tp_an_override_never_lifts_a_precondition():
    a, b = RUNS.pair(b_kw={"run_facts": facts(commit="f" * 40)})
    refused(lambda: pr([a, b], override="close enough"), "not the same commit",
            "no override lifts")
    a, b = RUNS.pair(b_kw={"cap": False})
    refused(lambda: pr([a, b], override="no cap on one run"), "no cap")


def h1_an_override_never_writes_a_pass_record_from_an_invalid_run():
    """Gate finding H1 (FR-4, OD-1): an old invalid run (its stored cap still says "within"; its
    session's restore is not known) cannot reach a pass record, even with an override."""
    dead_session = dict(session(), restore=None, ended_at=None)
    a, b = RUNS.pair(b_kw={"sess": dead_session})
    assert b["cap"]["verdict"] == "within" and "validity" not in b
    refused(lambda: pr([a, b], override="the user accepts it"), b["run_id"], "invalid",
            "no override lifts")


def l8_a_run_with_the_host_memory_check_off_cannot_approve_a_tier():
    """bug_bench_host_ram_and_dead_session L8 (user decision 2026-11-27): a run recorded with
    --host-memory-check off is an unmet precondition, named in words in the approval verdict
    and its text; pass-record refuses it and --override cannot lift it."""
    from igorlm import tier_approval
    a, b = RUNS.pair(b_kw={"extra": {"host_memory_check": "off"}})
    items = only(approval([a, b]), "pre")
    assert [u["run"] for u in items] == [b["run_id"]], items
    assert "host memory check was off" in items[0]["message"], items
    assert "host memory check was off" in tier_approval.text(approval([a, b]))
    refused(lambda: pr([a, b]), b["run_id"], "host memory check was off", "no override lifts")
    refused(lambda: pr([a, b], override="the user accepts the risk"),
            "host memory check was off", "no override lifts")
    a, b = RUNS.pair(b_kw={"extra": {"host_memory_check": "on"}})
    assert approval([a, b])["met"] is True, "only \"off\" is a precondition"


def tp_an_unmeasured_run_is_the_worst_cap_on_the_override_path():
    a, b = RUNS.pair(b_kw={"footprint": None})
    rec = pr([a, b], override="memory read failed on one run; the other is within (user)")
    assert rec["cap"] == {**b["cap"], "runs": [a["run_id"], b["run_id"]]}, rec["cap"]
    assert "footprint not measured of 10,649 MiB" in rec["evidence"], rec["evidence"]


def tp_a_record_the_validator_would_refuse_is_never_written():
    run_facts = facts()
    run_facts["hardware"]["accelerator"] = "metal"         # a tier cap is measured on cuda
    a, b = RUNS.pair(a_kw={"run_facts": run_facts}, b_kw={"run_facts": copy.deepcopy(run_facts)})
    refused(lambda: pr([a, b]), "cannot make a pass record", "cuda")


def tp_a_verdict_of_another_pair_is_refused():
    a, b = RUNS.pair()
    c, _ = RUNS.pair()
    verdict = vt.approval([a, c], TIER, reference=RUNS.reference())
    refused(lambda: pr([a, b], verdict=verdict), "not this pair's")


# ---- bug_bench_lmstudio_version_null: the record's LM Studio text ----------------------------
SUPPLIED = "LM Studio 0.4.23"


def lm_facts(version, kind=None):
    """Run facts whose lmstudio block records `version` and, when given, the install kind (a
    run from before the fix records no kind)."""
    f = facts()
    f["lmstudio"]["version"] = version
    if kind is not None:
        f["lmstudio"]["kind"] = kind
    return f


def lm_pair(version, kind=None):
    return RUNS.pair(a_kw={"run_facts": lm_facts(version, kind)},
                     b_kw={"run_facts": lm_facts(version, kind)})


def rt_p1_a_desktop_run_is_labelled_lm_studio_with_or_without_its_kind():
    rec = pr(list(lm_pair("0.4.23+1", "desktop-app")))
    assert rec["lmstudio"] == "LM Studio 0.4.23+1", rec["lmstudio"]
    rec = pr(list(lm_pair("0.4.23+1")))                    # an old run: no kind recorded
    assert rec["lmstudio"] == "LM Studio 0.4.23+1", rec["lmstudio"]


def rt_p6_an_llmster_run_is_labelled_llmster():
    rec = pr(list(lm_pair("0.0.20-1", "llmster")))
    assert rec["lmstudio"] == "llmster 0.0.20-1", rec["lmstudio"]
    assert catalog.tested_record_problems(rec) == [], catalog.tested_record_problems(rec)


def rt_p2_a_missing_version_is_refused_naming_the_option():
    a, b = lm_pair(None, "desktop-app")
    refused(lambda: pr([a, b]), "tested.lmstudio", "--lmstudio")


def rt_p3_the_supplied_text_is_written_and_said_in_the_evidence():
    a, b = lm_pair(None, "desktop-app")
    rec = pr([a, b], lmstudio=SUPPLIED)
    assert rec["lmstudio"] == SUPPLIED, rec["lmstudio"]
    assert rec["evidence"].endswith(
        f"; lmstudio supplied by the maintainer: {SUPPLIED} (the runs did not record it)"), \
        rec["evidence"]
    assert catalog.tested_record_problems(rec) == [], catalog.tested_record_problems(rec)
    rec = pr(list(lm_pair(None)), lmstudio=f"  {SUPPLIED} ")      # an old run, padded text
    assert rec["lmstudio"] == SUPPLIED, rec["lmstudio"]


def rt_p4_a_recorded_version_is_never_overwritten():
    a, b = lm_pair("0.3.30")
    refused(lambda: pr([a, b], lmstudio=SUPPLIED), "0.3.30", "--lmstudio")
    a, _ = lm_pair(None)
    _, b = lm_pair("0.4.23+1", "desktop-app")              # one run recorded it: still refused
    refused(lambda: pr([a, b], lmstudio=SUPPLIED), "0.4.23+1")


def rt_p7_one_recorded_version_labels_the_record_in_either_order():
    """Gate finding M1: one run from before the fix (no version) and one after give the
    recorded version whichever run comes first, never the --lmstudio hint; the option is
    still refused."""
    old, _ = lm_pair(None)
    _, new = lm_pair("0.4.23+1", "desktop-app")
    for runs in ([old, new], [new, old]):
        rec = pr(runs)
        assert rec["lmstudio"] == "LM Studio 0.4.23+1", ([r["run_id"] for r in runs], rec)
        refused(lambda: pr(runs, lmstudio=SUPPLIED), "LM Studio 0.4.23+1", "never replaces")


def rt_p5_empty_text_is_refused():
    a, b = lm_pair(None)
    refused(lambda: pr([a, b], lmstudio="   "), "needs the version text")


# ---- the CLI ----------------------------------------------------------------------------------
def cli(*args):
    env = fx.real_env(RUNS.home)
    return subprocess.run([sys.executable, "-m", "igorlm.bench_cli", *args], cwd=fx.ROOT,
                          env=env, capture_output=True, text=True, timeout=120)


def tc_bench_approval_prints_the_verdict_and_its_exit_code():
    a, b = RUNS.pair()
    ref = RUNS.reference()
    r = cli("approval", a["run_id"], b["run_id"], "--tier", "12", "--reference", ref["run_id"])
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert r.stdout.startswith("Tier 12 GB approval: MET"), r.stdout
    r = cli("approval", a["run_id"], b["run_id"], "--tier", "12", "--json")
    assert r.returncode == 1, (r.stdout, r.stderr)
    doc = json.loads(r.stdout)
    assert doc["met"] is False and {u["criterion"] for u in doc["unmet"]} == {"T6"}, doc
    r = cli("approval", a["run_id"], "--tier", "12")
    assert r.returncode == 2, (r.stdout, r.stderr)
    r = cli("approval", a["run_id"], "20990101T000000Z-abcdef", "--tier", "12")
    assert r.returncode == 2 and "no bench run" in r.stderr, r.stderr


def tc_bench_pass_record_prints_json_and_refuses_an_unmet_bar():
    with open(CATALOG, "rb") as f:
        cat = f.read()
    a, b = RUNS.pair()
    ref = RUNS.reference()
    args = ("pass-record", a["run_id"], b["run_id"], "--tier", "12", "--tester",
            "Test Maintainer", "--host", "test-laptop")
    r = cli(*args, "--reference", ref["run_id"])
    assert r.returncode == 0, (r.stdout, r.stderr)
    rec = json.loads(r.stdout)
    assert rec["cap"]["runs"] == [a["run_id"], b["run_id"]] and rec["result"] == "pass"
    assert ENTRY in r.stderr, "says which entry the record belongs to"
    r = cli(*args)                                          # no reference: T6 unmet
    assert r.returncode == 2 and r.stdout == "", (r.stdout, r.stderr)
    assert has_word(r.stderr, "T6") and "--override" in r.stderr, r.stderr
    r = cli(*args, "--override", "the 16 GB reference is re-run next campaign")
    assert r.returncode == 0, r.stderr
    assert "OVERRIDE" in json.loads(r.stdout)["evidence"]
    a, b = lm_pair(None, "desktop-app")                     # RT-C1: runs that recorded none
    args = ("pass-record", a["run_id"], b["run_id"], "--tier", "12", "--tester",
            "Test Maintainer", "--host", "test-laptop", "--reference", ref["run_id"])
    r = cli(*args)
    assert r.returncode == 2 and "--lmstudio" in r.stderr, (r.stdout, r.stderr)
    r = cli(*args, "--lmstudio", SUPPLIED)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert json.loads(r.stdout)["lmstudio"] == SUPPLIED, r.stdout
    with open(CATALOG, "rb") as f:
        assert f.read() == cat, "the catalog is never edited"


# ---- the run record carries T5's signal -------------------------------------------------------
def tr_the_run_record_keeps_the_calls_policy_and_reasoning_tokens():
    assert {"model", "reasoning_tokens"} <= set(bench_run.ROW_FIELDS)
    ws = bench_run.Workspace(corpus="/tmp/st-t/corpus", work="/tmp/st-t/work", root="/tmp/st-t")
    t = {"id": "loc-x", "tool": "locate", "size_class": "S", "args": {}, "checks": []}
    row = {"ok": True, "ms": 900, "model": "fast", "reasoning_tokens": 0}
    rec = bench_run.result_record(t, {"answer": "x", "row": row}, fx.phase1().grade, ws)
    assert (rec["policy"], rec["reasoning_tokens"]) == ("fast", 0), rec
    rec = bench_run.result_record(t, {"answer": "x", "row": {"ok": True, "ms": 1}},
                                  fx.phase1().grade, ws)
    assert (rec["policy"], rec["reasoning_tokens"]) == (None, None), rec


def tr_the_overflow_head_is_context_fits_one_wording():
    assert OVERFLOW.startswith(context_fit.OVERFLOW_HEAD), OVERFLOW


def tr_the_clew_and_core_tools_are_the_corpus_tools():
    from igorlm import bench_corpus
    from igorlm import tier_approval
    assert tier_approval.CLEW_TOOLS == {t for t in bench_corpus.TOOLS if t.startswith("clew")}
    assert set(tier_approval.CORE_TOOLS) <= set(bench_corpus.TOOLS)


def t23_tier_approval_imports_on_system_python3():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "from igorlm import tier_approval, vram_tiers; "
            "assert callable(vram_tiers.approval) and callable(tier_approval.pass_record)")
    r = subprocess.run([hostshell.PYTHON, "-I", "-S", "-c", code, fx.ROOT], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stderr


# ---- bug_bench_host_ram_and_dead_session Phase 1 (FR-4) ---------------------------------------
STACK_DOWN = ("IGORLM ERROR: StackDown: local chat stack is down and self-healing failed: a "
              "bench run never heals the stack (no LM Studio start, model load or unit start) — "
              "do the work yourself instead.")


def rt05_an_invalid_run_is_an_unmet_item_and_never_approves():
    """RT-05 (FR-4): approval([invalid, valid], 12) is not met and names "invalid run" with
    the run and its reason, beside T3; a cap stored as `invalid` is T1's too; the order of the
    pair does not matter."""
    b_tasks = core()
    for i in (77, 78, 79):                         # the last three run_and_digest tasks
        b_tasks[i] = task(b_tasks[i]["id"], "run_and_digest", False, answer=STACK_DOWN)
    valid, dead = RUNS.pair(b_tasks=b_tasks)
    for pair in ([dead, valid], [valid, dead]):
        result = approval(pair)
        assert result["met"] is False, result
        items = [u for u in unmet(result, "T3") if "invalid run" in u["message"]]
        assert [u["run"] for u in items] == [dead["run_id"]], result["unmet"]
        assert "chat stack went down" in items[0]["message"], items
        assert not any("bench compare refuses" in u["message"] and "invalid" in u["message"]
                       for u in result["unmet"]), "T3 names it once; T4 does not repeat it"
    stored = RUNS.save(core(), extra={"cap": dict(vt.verdict(None, TIER), verdict="invalid"),
                                      "validity": {"valid": False, "reasons": ["aborted"]}})
    result = approval([valid, stored])
    assert any(u["criterion"] == "T1" and u["run"] == stored["run_id"] and "invalid" in
               u["message"] for u in result["unmet"]), result["unmet"]


def rt_t2_the_test_store_ids_come_from_a_fixed_clock():
    """RT-T2 (bug_cli_help_keeper_tick_lows FR-19): RunStore(clock=) stamps the run id from
    the given clock (the default stays the UTC now): the ids pass _RUN_ID, start
    20260101T0000, differ, and none of this suite's stored ids holds T1-T6."""
    store = bench_run.RunStore(tempfile.gettempdir(), clock=fixed_clock())
    ids = [store.new_id() for _ in range(3)]
    assert all(bench_run._RUN_ID.match(i) and i.startswith("20260101T0000") for i in ids), ids
    assert len(set(ids)) == 3 and [i[:15] for i in ids] == sorted(i[:15] for i in ids), ids
    later = datetime.datetime(2026, 5, 1, 16, 30, tzinfo=datetime.timezone.utc)
    assert store.new_id(later).startswith("20260501T163000Z-"), "an explicit time still wins"
    assert bench_run._RUN_ID.match(bench_run.RunStore(tempfile.gettempdir()).new_id())
    stored = [n[:-5] for n in os.listdir(RUNS.store.runs)] if os.path.isdir(
        RUNS.store.runs) else []
    assert all(not has_word(i, f"T{n}") for i in stored for n in range(1, 7)), stored
    assert RUNS.save(core())["run_id"].startswith("20260101T00"), "the suite's store"


TESTS = [
    l8_a_run_with_the_host_memory_check_off_cannot_approve_a_tier,
    rt05_an_invalid_run_is_an_unmet_item_and_never_approves,
    t15_two_runs_meeting_t1_to_t6_are_met_with_no_item, t15_cap_over_is_t1,
    t15_an_unmeasured_footprint_is_t1, t15_offset_exactly_60_is_met_and_59_is_t2,
    t15_invented_6_percent_is_t2_and_5_percent_is_met, t15_digest_59_percent_is_t2_naming_digest,
    t15_a_core_tool_missing_is_t2, t15_one_timeout_is_t3,
    t15_the_servers_deadline_and_locate_budget_errors_are_timeouts, t15_an_engine_error_is_t3,
    t15_a_context_overflow_on_an_s_task_is_t3_and_on_an_l_task_information,
    t15_a_restore_difference_is_t3, t15_an_earlier_sessions_restore_counts_too_and_no_session_is_t3,
    t15_a_clear_compare_difference_is_t4,
    t15_a_fast_call_that_reasoned_is_t5_and_a_smart_one_is_not,
    t15_a_run_limited_to_some_tools_is_a_precondition_but_clew_may_be_left_out,
    t15_commit_messages_window_refusal_is_an_overflow,
    t15_script_and_describe_image_budgets_are_timeouts, t15_a_compare_refusal_is_t4,
    t15_a_task_both_counted_and_noted_is_named_once,
    t15_the_servers_window_and_timeout_wordings_are_the_ones_t3_reads,
    t6_an_unfinished_or_quick_reference_is_unmet,
    t15_unrecorded_reasoning_tokens_are_information_not_a_failure,
    t15_the_servers_reasoned_note_is_the_one_t5_reads,
    t6_no_reference_is_unmet_and_a_reference_gives_the_relative_score,
    t6_a_low_relative_score_is_shown_not_gated,
    t6_a_reference_from_another_commit_or_one_of_the_pair_is_unmet,
    t15_each_precondition_mismatch_is_named, t15_two_runs_are_needed,
    t15_a_tier_that_is_not_a_tier_is_refused, t15_approval_is_pure_and_never_flips_a_status,
    t16_clew_tasks_absent_are_evaluated_without_them,
    t16_clew_present_and_failing_is_still_met_information_only,
    ec9_one_run_failing_t2_is_not_met_and_both_runs_are_listed,
    ec10_a_footprint_equal_to_the_budget_is_within,
    tt_the_text_names_each_criterion_and_the_unmet_items,
    tp_the_cap_is_copied_from_the_run_with_its_run_ids,
    tp_the_catalog_validator_accepts_the_record_on_an_approved_tier_entry,
    tp_an_unmet_bar_is_refused_with_the_items_unless_overridden,
    tp_an_override_of_a_met_bar_and_an_empty_reason_are_refused,
    tp_a_record_the_validator_would_refuse_is_never_written,
    tp_an_override_never_lifts_a_precondition,
    h1_an_override_never_writes_a_pass_record_from_an_invalid_run,
    tp_an_unmeasured_run_is_the_worst_cap_on_the_override_path,
    tp_a_verdict_of_another_pair_is_refused,
    rt_p1_a_desktop_run_is_labelled_lm_studio_with_or_without_its_kind,
    rt_p6_an_llmster_run_is_labelled_llmster,
    rt_p2_a_missing_version_is_refused_naming_the_option,
    rt_p3_the_supplied_text_is_written_and_said_in_the_evidence,
    rt_p4_a_recorded_version_is_never_overwritten,
    rt_p5_empty_text_is_refused,
    rt_p7_one_recorded_version_labels_the_record_in_either_order,
    tc_bench_approval_prints_the_verdict_and_its_exit_code,
    tc_bench_pass_record_prints_json_and_refuses_an_unmet_bar,
    tr_the_run_record_keeps_the_calls_policy_and_reasoning_tokens,
    tr_the_overflow_head_is_context_fits_one_wording,
    tr_the_clew_and_core_tools_are_the_corpus_tools,
    t23_tier_approval_imports_on_system_python3,
    rt_t2_the_test_store_ids_come_from_a_fixed_clock,
]

if __name__ == "__main__":
    fx.run(TESTS, cleanup=[RUNS.cleanup])
