#!/usr/bin/env python3
"""Tests for igorlm/bench_compare.py: paired comparison of stored bench runs
(feature_igorlm_bench Phase C1; FR-C2..FR-C7, NFR-C1; T-C1..T-C4, EC-C9..EC-C12).

  * T-C1: each way two runs measure different things gives exactly its named refusal
    (content identity, split, judge version, an uncalibrated judge, judged against unjudged,
    the same run twice, fewer than 20 shared tasks); hardware, commit, runtime and target
    refuse until --allow names them, then become caveats; a refusal that can never be lifted
    ignores --allow; contention, an unfinished run, a quick run, corpus 0.1 ("coarse") and a
    repeatability pair are caveats only;
  * T-C2: only the task ids present, valid and judged in every run are kept; each run's block
    is bench_score.score() of a hand-cut copy; an installed corpus with the runs' content
    identity gives its weights to every run; different weights in the runs and no installed
    match make every run unweighted; a tool absent from one run is named, not compared;
  * T-C3: McNemar's exact p for b=7, c=1 is 0.0703; identical runs give a delta of 0, the
    interval [0, 0] and "no clear difference"; a dominating run is "better"; two calls give
    byte-identical documents; 4 runs of 425 tasks compare in under 2 s;
  * T-C4: the latency ratio uses only tasks ok in both runs; throughput is labelled "output
    tokens per call-second"; with hardware allowed the speed block is left out, with its
    reason.

Run documents are built and stored through the real writer (tests/compare_fixture.py);
nothing is mocked. Run: python3 tests/test_bench_compare.py
"""
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
import compare_fixture as cf  # noqa: E402
from igorlm import bench_compare as bc  # noqa: E402
from igorlm import bench_corpus  # noqa: E402
from igorlm import bench_score  # noqa: E402

ACCEPTED = frozenset({"judge-v1"})
STORE = cf.Store()
MINI = os.path.join(fx.ROOT, "tests", "fixtures", "bench", "mini")
BASE_CAVEATS = {"coarse", "unweighted"}         # every standard 0.1 pair has these


def keys(found, kind):
    return {item["key"] for item in found[kind]}


def check(runs, **kw):
    return bc.comparability(runs, ACCEPTED, bc.Options(**kw))


def compare(runs, **kw):
    return bc.compare(runs, ACCEPTED, bc.Options(**kw))


# ---- T-C1 -----------------------------------------------------------------------------------

def tc1_a_clean_pair_has_no_refusal_and_only_the_base_caveats():
    found = check(cf.standard_pair(STORE))
    assert keys(found, "refusals") == set(), found
    assert keys(found, "caveats") == BASE_CAVEATS, found


def tc1_different_corpus_content_is_refused_naming_both_and_ignores_allow():
    a, b = cf.standard_pair(STORE, b_kw={"run_corpus": cf.corpus(content="d" * 64)})
    found = check([a, b], allow=bc.ALLOWABLE + ("corpus",), deterministic=True)
    assert keys(found, "refusals") == {"corpus"}, found
    message = found["refusals"][0]["message"]
    assert a["run_id"] in message and b["run_id"] in message, message


def tc1_an_older_run_without_a_content_identity_is_matched_on_its_manifest_sha():
    a, b = cf.standard_pair(STORE, a_kw={"run_corpus": cf.corpus(content=None)})
    assert keys(check([a, b]), "refusals") == set()
    a, b = cf.standard_pair(STORE, a_kw={"run_corpus": cf.corpus(content=None)},
                            b_kw={"run_corpus": cf.corpus(sha="2" * 64)})
    assert keys(check([a, b]), "refusals") == {"corpus"}


def tc1_a_different_split_is_refused():
    a, b = cf.standard_pair(STORE, b_kw={"run_corpus": cf.corpus(split="heldout")})
    assert keys(check([a, b], allow=bc.ALLOWABLE), "refusals") == {"split"}


def tc1_judge_rules():
    v1, v2 = {"version": "judge-v1", "model": "m"}, {"version": "judge-v2", "model": "m"}
    accepted = ACCEPTED | {"judge-v2"}
    a, b = cf.standard_pair(STORE, a_kw={"judge": v1}, b_kw={"judge": v2})
    found = bc.comparability([a, b], accepted, bc.Options(allow=bc.ALLOWABLE))
    assert keys(found, "refusals") == {"judge_version"}, "--allow never lifts it"
    found = bc.comparability([a, b], accepted, bc.Options(deterministic=True))
    assert keys(found, "refusals") == set(), "without verdicts the judge does not matter"
    c = STORE.save([dict(t) for t in a["tasks"]], judge=v1,
                   run_facts=cf.facts(model=cf.MODEL_B))
    found = bc.comparability([a, c, b], accepted)
    assert keys(found, "refusals") == {"judge_version"}, "every pair, not only the baseline"
    a, b = cf.standard_pair(STORE, a_kw={"judge": v2}, b_kw={"judge": v2})
    assert keys(check([a, b]), "refusals") == {"judge_uncalibrated"}
    assert keys(check([a, b], deterministic=True), "refusals") == set()
    a, b = cf.standard_pair(STORE, a_kw={"judge": v1})
    assert keys(check([a, b]), "refusals") == {"judged_unjudged"}
    assert keys(check([a, b], deterministic=True), "refusals") == set()


def tc1_the_same_run_twice_is_refused():
    a, _ = cf.standard_pair(STORE)
    assert keys(check([a, a]), "refusals") == {"same_run"}


def tc1_fewer_than_twenty_shared_tasks_is_refused():
    a = STORE.save(cf.passes("locate", [1] * 19))
    b = STORE.save(cf.passes("locate", [1] * 19), run_facts=cf.facts(model=cf.MODEL_B))
    found = check([a, b], allow=bc.ALLOWABLE)
    assert keys(found, "refusals") == {"shared_tasks"}, found
    assert "19" in found["refusals"][0]["message"]


def tc1_hardware_commit_runtime_and_target_refuse_until_allowed():
    cases = {"hardware": {"run_facts": cf.facts(gpu="GPU Y", model=cf.MODEL_B)},
             "commit": {"run_facts": cf.facts(commit="f" * 40, model=cf.MODEL_B)},
             "runtime": {"run_facts": cf.facts(runtime=("llama.cpp-vulkan", "1.50.0"),
                                               model=cf.MODEL_B)},
             "target": {"target": "live"}}
    for key, b_kw in cases.items():
        a, b = cf.standard_pair(STORE, b_kw=b_kw)
        assert keys(check([a, b]), "refusals") == {key}, (key, check([a, b]))
        found = check([a, b], allow=(key,))
        assert keys(found, "refusals") == set(), (key, found)
        assert keys(found, "caveats") == BASE_CAVEATS | {key}, (key, found)


def tc1_a_dirty_tree_counts_as_a_commit_difference():
    a, b = cf.standard_pair(STORE, b_kw={"run_facts": cf.facts(dirty=True, model=cf.MODEL_B)})
    assert keys(check([a, b]), "refusals") == {"commit"}


def tc1_contention_unfinished_quick_coarse_and_repeatability_are_caveats():
    cases = {"contended": {"contended": 2}, "unfinished": {"finished": False},
             "quick": {"mode": "quick"}}
    for key, b_kw in cases.items():
        a, b = cf.standard_pair(STORE, b_kw=b_kw)
        found = check([a, b])
        assert keys(found, "refusals") == set(), (key, found)
        assert keys(found, "caveats") == BASE_CAVEATS | {key}, (key, found)
    a, b = cf.standard_pair(STORE, b_kw={"run_facts": cf.facts()})
    assert keys(check([a, b]), "caveats") == BASE_CAVEATS | {"repeatability"}
    one = cf.corpus(version="1.0")
    a, b = cf.standard_pair(STORE, a_kw={"run_corpus": one}, b_kw={"run_corpus": one})
    assert keys(check([a, b]), "caveats") == {"unweighted"}, "only 0.1 is coarse"
    found = check(cf.standard_pair(STORE))
    coarse = [c["message"] for c in found["caveats"] if c["key"] == "coarse"][0]
    assert "coarse (corpus 0.1)" in coarse, coarse


def rt_a_runs_graded_by_different_grader_versions_are_a_caveat():
    """bug_bench_search_clew_checks OD-A2: a run graded before grader 2 kept search's false
    citation fails, so pairing it with a newer run shows a gain no model made."""
    a, b = cf.standard_pair(STORE)
    assert a["grader_version"] == b["grader_version"], "new runs are stamped alike"
    assert keys(check([a, b]), "caveats") == BASE_CAVEATS
    old = {k: v for k, v in a.items() if k != "grader_version"}     # a record before stamping
    for runs in ([old, b], [b, old], [dict(a, grader_version=1), b]):
        found = check(runs)
        assert keys(found, "refusals") == set(), found
        assert keys(found, "caveats") == BASE_CAVEATS | {"grader"}, found
        message = [c["message"] for c in found["caveats"] if c["key"] == "grader"][0]
        assert "grader" in message and "bench regrade" in message, message
    unstamped = [c["message"] for c in check([old, b])["caveats"] if c["key"] == "grader"][0]
    assert f"{old['run_id']} has no grader version" in unstamped, unstamped
    both_old = {k: v for k, v in b.items() if k != "grader_version"}
    assert keys(check([old, both_old]), "caveats") == BASE_CAVEATS, "same (old) grader"
    assert keys(check([old, dict(b, grader_version=1)]), "caveats") == BASE_CAVEATS, \
        "a record without a version is grader 1"
    assert "grader" in bc.text(compare([old, b])), "the table names the caveat"


def buc_d2_runs_on_different_clew_or_doxygen_versions_are_a_caveat():
    """bug_bench_unverified_citations D2: clew task results depend on the installed clew and
    doxygen, so a pair recorded on different versions is a caveat (never a refusal); a run
    from before the versions were recorded says so; no clew on either side is no caveat."""
    with_clew = cf.facts(model=cf.MODEL_B)
    a, b = cf.standard_pair(STORE, a_kw={"run_facts": dict(cf.facts(), clew_version="1.3.0",
                                                           doxygen_version="1.9.8")},
                            b_kw={"run_facts": dict(with_clew, clew_version="2.1.0",
                                                    doxygen_version="1.9.8")})
    found = check([a, b])
    assert keys(found, "refusals") == set(), found
    assert keys(found, "caveats") == BASE_CAVEATS | {"clew"}, found
    message = [c["message"] for c in found["caveats"] if c["key"] == "clew"][0]
    assert "clew-trace 1.3.0" in message and "clew-trace 2.1.0" in message, message
    assert "clew" in bc.text(compare([a, b])), "the table names the caveat"
    same = dict(b, clew_version="1.3.0")
    assert keys(check([a, same]), "caveats") == BASE_CAVEATS
    dox = dict(same, doxygen_version="1.12.0")
    assert keys(check([a, dox]), "caveats") == BASE_CAVEATS | {"clew"}, "doxygen counts"
    old = {k: v for k, v in a.items() if k not in ("clew_version", "doxygen_version")}
    unrecorded = [c["message"] for c in check([old, b])["caveats"] if c["key"] == "clew"][0]
    assert f"{old['run_id']} has no recorded clew version" in unrecorded, unrecorded
    none_a, none_b = cf.standard_pair(STORE)
    assert keys(check([none_a, none_b]), "caveats") == BASE_CAVEATS, "no clew, no caveat"
    no_clew = dict(none_b, doxygen_version="1.9.8")
    assert keys(check([none_a, no_clew]), "caveats") == BASE_CAVEATS, \
        "doxygen alone shapes no answer"


# ---- T-C2 -----------------------------------------------------------------------------------

def _judged_trio():
    judge = {"version": "judge-v1", "model": "m"}
    base = cf.passes("locate", [1] * 12) + cf.passes("digest", [1, 0] * 6, judged=True,
                                                     verdict={"status": "pass", "pass": True})
    a = [dict(t) for t in base] + [cf.task("X0", "locate", True)]
    b = [dict(t) for t in base if t["id"] != "L11"]
    c = [dict(t) for t in base]
    c[12] = cf.task("D0", "digest", False, corpus_error="setup failed")
    c[13] = dict(c[13], verdict=None, **{"pass": True})          # judged, passed, no verdict
    runs = [STORE.save(a, judge=judge), STORE.save(b, judge=judge),
            STORE.save(c, judge=judge, run_facts=cf.facts(model=cf.MODEL_B))]
    return runs, {t["id"] for t in base} - {"L11", "D0", "D1"}


def tc2_only_ids_valid_in_every_run_are_kept_and_scored_by_score():
    runs, keep = _judged_trio()
    doc = compare(runs)
    assert not doc["refusals"], doc["refusals"]
    assert doc["shared"]["n"] == len(keep) == 21, doc["shared"]
    for run in runs:
        hand = dict(run, tasks=[t for t in run["tasks"] if t["id"] in keep])
        assert doc["scores"][run["run_id"]] == bench_score.score(hand), run["run_id"]


def tc2_a_tool_absent_from_one_run_is_named_and_not_compared():
    a = STORE.save(cf.passes("locate", [1] * 20) + cf.passes("digest", [1] * 5))
    b = STORE.save(cf.passes("locate", [1] * 20), not_run={"digest": "the engine was down"},
                   run_facts=cf.facts(model=cf.MODEL_B))
    doc = compare([a, b])
    reason = doc["not_compared"]["digest"]
    assert "not run in" in reason and b["run_id"] in reason and "engine was down" in reason
    tool = doc["comparisons"][0]["tools"]["digest"]
    assert tool["verdict"] == "not measured", tool
    assert "digest" not in doc["scores"][a["run_id"]]["tools"]
    assert "not compared: digest" in bc.text(doc)


def tc2_installed_corpus_weights_apply_to_every_run():
    tmp = tempfile.mkdtemp(prefix="bench-compare-corpus-")
    saved = os.environ.get(bench_corpus.CORPUS_ENV)
    try:
        shutil.copytree(MINI, os.path.join(tmp, "base"))
        root = os.path.join(tmp, "base", "0.1")
        a_tasks = cf.passes("locate", [1, 0] * 6) + cf.passes("digest", [1] * 12)
        weights = {t["id"]: 1 + i % 3 for i, t in enumerate(a_tasks)}
        bench_corpus.write_manifest(root, weights=weights)
        os.environ[bench_corpus.CORPUS_ENV] = os.path.join(tmp, "base")
        corpus = bench_corpus.load("0.1")
        info = cf.corpus(sha=corpus.sha256, content=corpus.content_sha256)
        a = STORE.save(a_tasks, run_corpus=info)
        b = STORE.save([dict(t) for t in a_tasks], run_corpus=info,
                       run_facts=cf.facts(model=cf.MODEL_B))
        installed = bench_corpus.installed_identities()
        doc = compare([a, b], installed=tuple(installed))
        assert "0.1" in doc["basis"]["source"], doc["basis"]
        for run in (a, b):
            s = doc["scores"][run["run_id"]]
            assert s["offset_basis"]["weights"] == "reference", s["offset_basis"]
            hand = dict(run, corpus=dict(run["corpus"], weights=weights))
            assert s == bench_score.score(hand)
        assert "unweighted" not in keys(doc, "caveats")
    finally:
        if saved is None:
            os.environ.pop(bench_corpus.CORPUS_ENV, None)
        else:
            os.environ[bench_corpus.CORPUS_ENV] = saved
        shutil.rmtree(tmp, ignore_errors=True)


def tc2_the_runs_own_weights_only_when_they_agree():
    tasks = cf.passes("locate", [1, 0] * 6) + cf.passes("digest", [1] * 12)
    w2 = {t["id"]: 2 for t in tasks}
    w3 = {t["id"]: 3 for t in tasks}
    a = STORE.save(tasks, run_corpus=cf.corpus(weights=w2))
    b = STORE.save([dict(t) for t in tasks], run_corpus=cf.corpus(weights=w2),
                   run_facts=cf.facts(model=cf.MODEL_B))
    doc = compare([a, b])
    assert doc["scores"][a["run_id"]]["offset_basis"]["weights"] == "reference"
    c = STORE.save([dict(t) for t in tasks], run_corpus=cf.corpus(weights=w3),
                   run_facts=cf.facts(model=cf.MODEL_B))
    doc = compare([a, c])
    for run in (a, c):
        assert doc["scores"][run["run_id"]]["offset_basis"]["weights"] == "unweighted"
    assert "unweighted" in keys(doc, "caveats")


# ---- T-C3 -----------------------------------------------------------------------------------

def tc3_mcnemar_exact_p():
    assert round(bc.mcnemar_p(7, 1), 4) == 0.0703, bc.mcnemar_p(7, 1)
    assert bc.mcnemar_p(0, 0) == 1.0
    assert bc.mcnemar_p(1, 7) == bc.mcnemar_p(7, 1)
    assert bc.mcnemar_p(5, 5) == 1.0


def tc3_discordant_counts_and_p_in_the_comparison():
    a_vec = [1] + [0] * 7 + [1] * 12
    b_vec = [0] + [1] * 7 + [1] * 12
    a = STORE.save(cf.passes("locate", a_vec))
    b = STORE.save(cf.passes("locate", b_vec), run_facts=cf.facts(model=cf.MODEL_B))
    tool = compare([a, b])["comparisons"][0]["tools"]["locate"]
    assert (tool["b_only"], tool["a_only"], tool["mcnemar_p"]) == (7, 1, 0.0703), tool
    assert tool["delta"] == 0.3 and tool["n"] == 20, tool


def tc3_a_tool_verdict_needs_the_exact_test_too():
    """Gate H1: b=4, c=0 of 20 makes the percentile bootstrap exclude 0, but McNemar's exact
    p is 0.125, so the verdict is "no clear difference"."""
    a = STORE.save(cf.passes("locate", [0] * 4 + [1] * 16))
    b = STORE.save(cf.passes("locate", [1] * 20), run_facts=cf.facts(model=cf.MODEL_B))
    tool = compare([a, b])["comparisons"][0]["tools"]["locate"]
    assert (tool["b_only"], tool["a_only"], tool["mcnemar_p"]) == (4, 0, 0.125), tool
    assert tool["ci"][0] > 0, "the bootstrap alone would have said better"
    assert tool["verdict"] == "no clear difference", tool


def tc2_tools_keeps_only_the_named_tools():
    a = STORE.save(cf.passes("locate", [1] * 20) + cf.passes("digest", [1] * 5))
    b = STORE.save(cf.passes("locate", [1] * 20) + cf.passes("digest", [1] * 5),
                   run_facts=cf.facts(model=cf.MODEL_B))
    doc = compare([a, b], tools=("locate", "search"))
    assert doc["shared"] == {"n": 20, "tools": {"locate": 20}}, doc["shared"]
    assert set(doc["not_compared"]) == {"search"}, doc["not_compared"]
    found = check([a, b], tools=("digest",))
    assert keys(found, "refusals") == {"shared_tasks"}
    assert "larger corpus" in found["refusals"][0]["message"], found


def tc3_identical_runs_show_no_difference():
    doc = compare(list(cf.standard_pair(STORE)))
    comp = doc["comparisons"][0]
    for name, tool in comp["tools"].items():
        assert (tool["delta"], tool["ci"], tool["verdict"]) == (
            0.0, [0.0, 0.0], "no clear difference"), (name, tool)
    overall = comp["overall"]
    assert (overall["delta"], overall["ci"], overall["verdict"]) == (
        0.0, [0.0, 0.0], "no clear difference"), overall


def tc3_a_dominating_run_is_better():
    a = STORE.save(cf.passes("locate", [1, 0] * 10) + cf.passes("digest", [1, 0] * 10))
    b = STORE.save(cf.passes("locate", [1] * 20) + cf.passes("digest", [1] * 20),
                   run_facts=cf.facts(model=cf.MODEL_B))
    comp = compare([a, b])["comparisons"][0]
    assert comp["tools"]["locate"]["verdict"] == "better", comp["tools"]["locate"]
    assert comp["overall"]["verdict"] == "better", comp["overall"]
    assert comp["overall"]["ci"][0] > 0, comp["overall"]
    back = compare([b, a])["comparisons"][0]
    assert back["overall"]["verdict"] == "worse", back["overall"]
    assert "one tool in 20" in compare([a, b])["footnote"]


def tc3_two_calls_are_byte_identical():
    runs = list(cf.standard_pair(STORE, b_vector=[1, 0] * 6))
    one = json.dumps(compare(runs), sort_keys=True)
    two = json.dumps(compare(runs), sort_keys=True)
    assert one == two
    assert bc.text(compare(runs)) == bc.text(json.loads(one))


def tc3_four_runs_of_425_tasks_compare_in_under_two_seconds():
    tools = ("locate", "digest", "search", "run_and_digest", "describe_image", "draft",
             "commit_message", "clew_digest", "clew_explore")
    runs = []
    for r in range(4):
        tasks = []
        for i in range(425):
            tool = tools[i % len(tools)]
            tasks.append(cf.task(f"T{i}", tool, (i * (r + 3)) % 5 != 0, ms=900 + 13 * i + r,
                                 size="SML"[i % 3], invented=(i * r) % 17 == 0))
        runs.append(STORE.save(tasks, run_facts=cf.facts(model=str(r) * 64)))
    start = time.process_time()                  # CPU time: a busy machine must not fail it
    doc = compare(runs)
    elapsed = time.process_time() - start
    assert len(doc["comparisons"]) == 3 and not doc["refusals"]
    print(f"     (4 runs x 425 tasks compared in {elapsed:.2f} s)")
    # The budget is 2 s of CPU on a workstation (0.8 to 0.9 s measured on one, on Linux and on
    # Windows). A hosted CI machine's cores are about half as fast (2.0 to 2.1 s measured on
    # GitHub's Windows machines), so the workflow declares its factor; nothing else sets it.
    budget = 2.0 * float(os.environ.get("IGORLM_TEST_CPU_SCALE") or 1)
    assert elapsed < budget, f"{elapsed:.2f} s (budget {budget:g} s)"


# ---- T-C4 -----------------------------------------------------------------------------------

def tc4_latency_ratio_uses_only_tasks_ok_in_both():
    a_tasks = cf.passes("locate", [1] * 24, ms=1000)
    b_tasks = cf.passes("locate", [1] * 24, ms=2000)
    a_tasks[0] = cf.task("L0", "locate", False, ms=10, ok=False)
    b_tasks[0] = cf.task("L0", "locate", True, ms=100000)
    a = STORE.save(a_tasks)
    b = STORE.save(b_tasks, run_facts=cf.facts(model=cf.MODEL_B))
    speed = compare([a, b])["comparisons"][0]["speed"]
    tool = speed["tools"]["locate"]
    assert tool["n_ok_both"] == 23, tool
    assert (tool["p50_ms"]["baseline"], tool["p50_ms"]["run"]) == (1000, 2000), tool
    assert tool["ratio"] == 2.0 and tool["ci"] == [2.0, 2.0], tool
    assert speed["overall"]["ratio"] == 2.0, speed["overall"]


def tc4_throughput_is_labelled_per_call_second():
    doc = compare(list(cf.standard_pair(STORE)))
    speed = doc["comparisons"][0]["speed"]
    assert speed["tok_s_out_p50"]["label"] == "output tokens per call-second", speed
    assert speed["tasks_per_hour"]["baseline"] == 24.0, speed["tasks_per_hour"]
    assert speed["vram_peak_mib"] == {"baseline": 8000, "run": 8000}, speed
    assert "output tokens per call-second" in bc.text(doc)


def tc4_with_hardware_allowed_the_speed_block_is_left_out_with_its_reason():
    a, b = cf.standard_pair(STORE, b_kw={"run_facts": cf.facts(gpu="GPU Y",
                                                                model=cf.MODEL_B)})
    doc = compare([a, b], allow=("hardware",))
    comp = doc["comparisons"][0]
    assert comp["speed"] is None and "hardware" in comp["speed_omitted"], comp
    assert comp["overall"]["verdict"] == "no clear difference", "quality is still compared"
    assert "Speed: left out" in bc.text(doc)


def tc_a_refused_comparison_has_no_results():
    a, b = cf.standard_pair(STORE, b_kw={"run_corpus": cf.corpus(split="heldout")})
    doc = compare([a, b])
    assert doc["refusals"] and doc["comparisons"] == [] and doc["scores"] == {}, doc
    assert doc["schema"] == 1


# ---- bug_bench_host_ram_and_dead_session Phase 1 (FR-4) ---------------------------------------
def rt05_an_invalid_run_is_never_compared():
    """RT-05 (FR-4): a pair with an invalid run (its chat stack went down) is refused naming
    that run, whichever side it is on, and no option lifts it; an old invalid run (no validity
    block, a session whose restore is not known) is refused the same way."""
    a, b = cf.standard_pair(STORE)
    dead = dict(b, aborted={"reason": "the chat stack went down at task L3 (3 stack errors in "
                                      "a row)", "at_task": "L3", "not_run": []})
    for runs in ([a, dead], [dead, a]):
        doc = compare(runs, allow=bc.ALLOWABLE, deterministic=True)
        invalid = [r for r in doc["refusals"] if r["key"] == "invalid"]
        assert len(invalid) == 1 and b["run_id"] in invalid[0]["message"], doc["refusals"]
        assert "L3" in invalid[0]["message"] and doc["comparisons"] == [], doc
    old = dict(b, session={"id": "s1", "swapped": True, "restore": None})
    found = check([a, old])
    assert "invalid" in keys(found, "refusals"), found
    assert "invalid" not in keys(check([a, b]), "refusals"), "a valid pair is compared"


if __name__ == "__main__":
    fx.run([rt05_an_invalid_run_is_never_compared,
            tc1_a_clean_pair_has_no_refusal_and_only_the_base_caveats,
            tc1_different_corpus_content_is_refused_naming_both_and_ignores_allow,
            tc1_an_older_run_without_a_content_identity_is_matched_on_its_manifest_sha,
            tc1_a_different_split_is_refused, tc1_judge_rules,
            tc1_the_same_run_twice_is_refused, tc1_fewer_than_twenty_shared_tasks_is_refused,
            tc1_hardware_commit_runtime_and_target_refuse_until_allowed,
            tc1_a_dirty_tree_counts_as_a_commit_difference,
            tc1_contention_unfinished_quick_coarse_and_repeatability_are_caveats,
            rt_a_runs_graded_by_different_grader_versions_are_a_caveat,
            buc_d2_runs_on_different_clew_or_doxygen_versions_are_a_caveat,
            tc2_only_ids_valid_in_every_run_are_kept_and_scored_by_score,
            tc2_a_tool_absent_from_one_run_is_named_and_not_compared,
            tc2_installed_corpus_weights_apply_to_every_run,
            tc2_the_runs_own_weights_only_when_they_agree,
            tc3_mcnemar_exact_p, tc3_discordant_counts_and_p_in_the_comparison,
            tc3_a_tool_verdict_needs_the_exact_test_too, tc2_tools_keeps_only_the_named_tools,
            tc3_identical_runs_show_no_difference, tc3_a_dominating_run_is_better,
            tc3_two_calls_are_byte_identical,
            tc3_four_runs_of_425_tasks_compare_in_under_two_seconds,
            tc4_latency_ratio_uses_only_tasks_ok_in_both,
            tc4_throughput_is_labelled_per_call_second,
            tc4_with_hardware_allowed_the_speed_block_is_left_out_with_its_reason,
            tc_a_refused_comparison_has_no_results],
           cleanup=(STORE.cleanup,))
