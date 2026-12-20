#!/usr/bin/env python3
"""Tests for igorlm/bench_regrade.py and `igorlmctl bench regrade`: stored bench runs are
re-graded with today's grader from the answers they stored (bug_bench_search_clew_checks,
user decision OD-A2, 2026-11-25).

Runs graded before grader 2 kept a false `citations_verified` fail on every search answer that
cited a line (the grader read only the evidence fence; search verifies in its hits fence). The
regrade rewrites each task's checks, pass, invented and details deterministically from the
stored answer, keeps a byte-identical backup of the original record, and stamps the grader
version. It must run on a release install, so the CLI test goes through bin/igorlmctl.

  * RG-1: a grader-1 search fail becomes a pass; a digest whose grader-1 pass came from the
    ledger's ev_unverified (no fence in its answer) keeps its pass (the signal is recovered
    from grader 1's own result); a timeout stays a fail; a corpus error is left as it is; the
    backup is the original's bytes; the record is stamped and logs the regrade;
  * RG-2: a run already graded by this grader is left alone (no write, no backup);
  * RG-3: a record whose answer does not match its answer_sha256 is refused, nothing written;
  * RG-4: a run of another corpus content is refused, nothing written;
  * RG-5: --dry-run reports the same changes and writes nothing;
  * RG-6: the regrade is deterministic (two regrades of one record agree byte for byte);
  * RG-7: a judged run's judged task that newly passes says it waits for the judge;
  * RG-8: `igorlmctl bench regrade RUN_ID` and `--all` through the real entry point, with a
    fake HOME; an unknown id exits 2;
  * RG-9: a draft is re-graded from its stored output file; a same grade is no change, even
    for a record that stored no details;
  * RG-10: `--all` goes on past a damaged run file (exit 2, no traceback).

Real run files, the real shipped corpus 0.1, the real grader and real search_hits output;
nothing is mocked. Run: python3 tests/test_bench_regrade.py
"""
import contextlib
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from igorlm import bench_cli  # noqa: E402
from igorlm import bench_corpus  # noqa: E402
from igorlm import bench_grade  # noqa: E402
from igorlm import bench_run  # noqa: E402

CTL = os.path.join(fx.ROOT, "bin", "igorlmctl")
CORPUS = bench_corpus.load("0.1")
TASKS = {t.id: t for t in CORPUS.tasks}
WS = bench_run.Workspace("/tmp/igorlm-bench-ab12cd/corpus", "/tmp/igorlm-bench-ab12cd/work",
                         "/tmp/igorlm-bench-ab12cd")
NO_EVIDENCE = "no evidence block to verify the citations"      # grader 1's words
DIGEST_ANSWER = ("The retry limit is 8 and the shipping port is 9443 "
                 "(/tmp/igorlm-bench-ab12cd/corpus/sources/quarry/config.py:3-4).")


def _record(tid, answer, checks, passed, details=None, **extra):
    """A run-file task entry as grader 1 wrote it (result_record's shape)."""
    task = TASKS[tid]
    stored = bench_run.relativize(answer, WS)
    rec = {"id": tid, "tool": task.tool, "size_class": task.size_class,
           "judged": bool(task.rubric), "ok": True, "timeout": False, "error": False,
           "ms": 4000, "source_bytes": 900, "returned_chars": len(stored), "claim": 300,
           "prompt_tokens": 800, "completion_tokens": 60, "checks": checks, "pass": passed,
           "invented": False, "details": details or {}, "answer": stored,
           "answer_sha256": hashlib.sha256(stored.encode()).hexdigest(), "verdict": None,
           "contended": False}
    rec.update(extra)
    return rec


def _search_answer():
    """srch-01's answer as the server returned it in the stage (real grep + real render)."""
    answer, _, corpus = fx.search_answer(fx.SRCH_PROSE)
    return answer.replace(corpus, WS.corpus)


def _grader1_run(store):
    """A stored run as grader 1 left it: no grader_version, srch-01 failed on its citation."""
    run = bench_run.new_run(store, mode="quick", target="live",
                            corpus=bench_cli._corpus_info(CORPUS), facts={})
    run.pop("grader_version", None)
    srch = _record("srch-01", _search_answer(),
                   {"facts_present": "pass", "facts_absent": "pass",
                    "citations_verified": "fail"}, False, {"citations_verified": NO_EVIDENCE})
    dig = _record("dig-01", DIGEST_ANSWER,
                  {"facts_present": "pass", "facts_absent": "pass", "citations_verified": "pass"},
                  True)
    timed_out = bench_grade.grade(TASKS["srch-03"], "", {"timeout": True})  # no citation: as 1
    late = _record("srch-03", "", timed_out["checks"], False, timed_out["details"],
                   timeout=True, ok=False, ms=None)
    broken = {"id": "srch-09", "tool": "search", "size_class": "S", "judged": False,
              "corpus_error": "paths escapes {corpus}", "ok": False, "timeout": False,
              "error": False, "pass": False, "invented": False, "checks": {}, "answer": "",
              "answer_sha256": None, "verdict": None, "contended": False}
    run.update(tasks=[srch, dig, late, broken], finished_at="2026-11-25T14:20:00Z")
    store.save(run)
    return run["run_id"]


def _load_corpus(version, split):
    return bench_corpus.load(version, split)


def _bytes(path):
    with open(path, "rb") as f:
        return f.read()


@contextlib.contextmanager
def _store():
    with tempfile.TemporaryDirectory() as state:
        yield bench_run.RunStore(state)


def rg1_a_grader1_search_fail_becomes_a_pass_and_the_original_is_kept():
    from igorlm import bench_regrade as rg
    with _store() as store:
        run_id = _grader1_run(store)
        original = _bytes(store.path(run_id))
        result = rg.regrade_stored(store, run_id, _load_corpus)
        assert result.backup and _bytes(result.backup) == original, "a byte-identical backup"
        assert not result.backup.startswith(store.runs + os.sep), "never a second run file"
        run = store.load(run_id)
        by_id = {t["id"]: t for t in run["tasks"]}
        assert by_id["srch-01"]["pass"] is True, by_id["srch-01"]
        assert by_id["srch-01"]["checks"]["citations_verified"] == "pass"
        assert "citations_verified" not in by_id["srch-01"]["details"]
        assert by_id["dig-01"]["pass"] is True and \
            by_id["dig-01"]["checks"]["citations_verified"] == "pass", \
            f"grader 1's signal-read pass is kept: {by_id['dig-01']}"
        assert by_id["srch-03"]["pass"] is False, "a timeout is still a fail"
        assert by_id["srch-09"] == _bytes_task(original, "srch-09"), "a corpus error is kept"
        assert run["grader_version"] == bench_grade.GRADER_VERSION
        (log,) = run["regrades"]
        assert log["from"] is None and log["to"] == bench_grade.GRADER_VERSION, log
        assert log["changed"] == ["srch-01"], log
        assert [(c.id, c.was, c.now) for c in result.changes] == [("srch-01", False, True)]
        assert by_id["srch-01"]["answer"] == json.loads(original)["tasks"][0]["answer"]
        assert [e["run_id"] for e in store.index()] == [run_id], "the index still lists it"


def _bytes_task(raw, tid):
    return next(t for t in json.loads(raw)["tasks"] if t["id"] == tid)


def rg2_a_run_graded_by_this_grader_is_left_alone():
    from igorlm import bench_regrade as rg
    with _store() as store:
        run_id = _grader1_run(store)
        rg.regrade_stored(store, run_id, _load_corpus)
        after_first = _bytes(store.path(run_id))
        result = rg.regrade_stored(store, run_id, _load_corpus)
        assert result.skipped and "already graded by grader" in result.skipped, result
        assert result.backup is None and _bytes(store.path(run_id)) == after_first


def _refused(store, run_id, words):
    from igorlm import bench_regrade as rg
    before = _bytes(store.path(run_id))
    try:
        rg.regrade_stored(store, run_id, _load_corpus)
    except rg.RegradeError as e:
        assert words in str(e), str(e)
    else:
        raise AssertionError(f"accepted a run that should be refused ({words})")
    assert _bytes(store.path(run_id)) == before, "nothing written"
    assert not os.path.isdir(os.path.join(store.base, "backups")) or not os.listdir(
        os.path.join(store.base, "backups")), "no backup either"


def rg3_an_edited_answer_is_refused():
    with _store() as store:
        run_id = _grader1_run(store)
        run = store.load(run_id)
        run["tasks"][0]["answer"] += " (edited)"
        store.save(run)
        _refused(store, run_id, "answer_sha256")


def rg4_a_run_of_another_corpus_content_is_refused():
    with _store() as store:
        run_id = _grader1_run(store)
        run = store.load(run_id)
        run["corpus"]["content_sha256"] = "d" * 64
        store.save(run)
        _refused(store, run_id, "not the corpus")


def rg5_dry_run_reports_and_writes_nothing():
    from igorlm import bench_regrade as rg
    with _store() as store:
        run_id = _grader1_run(store)
        before = _bytes(store.path(run_id))
        result = rg.regrade_stored(store, run_id, _load_corpus, dry_run=True)
        assert [c.id for c in result.changes] == ["srch-01"] and result.backup is None, result
        assert _bytes(store.path(run_id)) == before
        assert not os.path.exists(os.path.join(store.base, "backups"))


def rg6_the_regrade_is_deterministic():
    from igorlm import bench_regrade as rg
    with _store() as store:
        run = store.load(_grader1_run(store))
    first = rg.regrade(copy.deepcopy(run), TASKS).run
    second = rg.regrade(copy.deepcopy(run), TASKS).run
    assert json.dumps(first["tasks"], sort_keys=True) == json.dumps(second["tasks"],
                                                                    sort_keys=True)
    again = rg.regrade(copy.deepcopy(first), TASKS)
    assert again.changes == [], "a regraded run regrades to itself"


def rg7_a_judged_task_that_newly_passes_waits_for_the_judge():
    from igorlm import bench_regrade as rg
    with _store() as store:
        run = store.load(_grader1_run(store))
    judged = dict(TASKS["srch-01"].to_dict(), rubric={"reference": "x", "version": "r1"})
    run["judge"] = {"version": "judge-v1", "model": "m"}
    run["tasks"][0]["judged"] = True
    outcome = rg.regrade(run, dict(TASKS, **{"srch-01": judged}))
    assert outcome.awaiting_judge == ["srch-01"], outcome.awaiting_judge
    plain = rg.regrade(store_free_copy(run, judge=None), TASKS)
    assert plain.awaiting_judge == [], "an unjudged run has nothing to wait for"


def store_free_copy(run, **changes):
    out = copy.deepcopy(run)
    out.update(changes)
    return out


def _ctl(home, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("XDG_STATE_HOME",)}
    env.update(fx.home_vars(home))
    return subprocess.run(fx.ctl("bench", *args), env=env, capture_output=True, text=True,
                          timeout=120)


def rg8_igorlmctl_bench_regrade_through_the_real_entry_point():
    home = fx.fake_home()
    try:
        store = bench_run.RunStore(os.path.join(home, ".local", "state", "igorlm"))
        first = _grader1_run(store)
        r = _ctl(home, "regrade", first)
        assert r.returncode == 0, (r.stdout, r.stderr)
        assert f"{first}: re-graded with grader {bench_grade.GRADER_VERSION}" in r.stdout, r.stdout
        assert "srch-01 search: fail -> pass (citations_verified)" in r.stdout, r.stdout
        assert "backup of the original:" in r.stdout, r.stdout
        second = _grader1_run(store)
        r = _ctl(home, "regrade", "--all")
        assert r.returncode == 0, (r.stdout, r.stderr)
        assert f"{second}: re-graded" in r.stdout, r.stdout
        assert f"{first}: already graded by grader" in r.stdout, r.stdout
        assert store.load(second)["grader_version"] == bench_grade.GRADER_VERSION
        r = _ctl(home, "regrade", "20990101T000000Z-abcdef")
        assert r.returncode == 2 and "no bench run" in r.stderr, (r.stdout, r.stderr)
        r = _ctl(home, "regrade")
        assert r.returncode == 2 and "RUN_ID" in r.stderr + r.stdout, (r.stdout, r.stderr)
    finally:
        fx.rmtree(home)


DRAFT_OUTPUT = '{"service": {"name": "quarry", "port": 9443}, "retry": {"limit": 8}}'


def rg9_a_draft_is_regraded_from_its_stored_output_and_no_op_rows_are_not_changes():
    """file_parses reads the draft's written file, which the record keeps as `output`; a
    record that predates `details` (none stored) is no change when its grade is the same."""
    from igorlm import bench_regrade as rg
    with _store() as store:
        run = store.load(_grader1_run(store))
    wrote = _record("drf-01", f"Wrote {WS.work}/drf-01/out/drf-01.json.",
                    {"file_parses": "pass"}, True, output=DRAFT_OUTPUT)
    del wrote["details"]
    nothing = _record("drf-01", "Could not write it.", {"file_parses": "fail"}, False,
                      {"file_parses": "no output file"}, output=None)
    run["tasks"] = [wrote, dict(nothing, id="drf-01")]
    outcome = rg.regrade(run, TASKS)
    assert [t["pass"] for t in outcome.run["tasks"]] == [True, False], outcome.run["tasks"]
    assert outcome.changes == [], f"the same grade is no change: {outcome.changes}"


def rg10_regrade_all_goes_on_past_a_damaged_run_and_exits_2():
    home = fx.fake_home()
    try:
        store = bench_run.RunStore(os.path.join(home, ".local", "state", "igorlm"))
        damaged = _grader1_run(store)
        with open(store.path(damaged), "w") as f:
            f.write("{not json")
        good = _grader1_run(store)
        r = _ctl(home, "regrade", "--all")
        assert r.returncode == 2, (r.stdout, r.stderr)
        assert f"{damaged}: its run file does not parse" in r.stderr, r.stderr
        assert "Traceback" not in r.stderr, r.stderr
        assert f"{good}: re-graded" in r.stdout, r.stdout
        assert store.load(good)["grader_version"] == bench_grade.GRADER_VERSION
        r = _ctl(home, "regrade", "--all", good)
        assert r.returncode == 2 and "not both" in r.stderr, r.stderr
    finally:
        fx.rmtree(home)


if __name__ == "__main__":
    fx.run([rg1_a_grader1_search_fail_becomes_a_pass_and_the_original_is_kept,
            rg2_a_run_graded_by_this_grader_is_left_alone,
            rg3_an_edited_answer_is_refused,
            rg4_a_run_of_another_corpus_content_is_refused,
            rg5_dry_run_reports_and_writes_nothing,
            rg6_the_regrade_is_deterministic,
            rg7_a_judged_task_that_newly_passes_waits_for_the_judge,
            rg8_igorlmctl_bench_regrade_through_the_real_entry_point,
            rg9_a_draft_is_regraded_from_its_stored_output_and_no_op_rows_are_not_changes,
            rg10_regrade_all_goes_on_past_a_damaged_run_and_exits_2])
