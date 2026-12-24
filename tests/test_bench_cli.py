#!/usr/bin/env python3
"""Tests for igorlm/bench_cli.py and the `igorlmctl bench` line (feature_igorlm_bench
Tasks 2.5 and 2.6, FR-6; T-10, EC-25).

  * T-10, the argument matrix: the defaults (run, quick, live, public), --full, --tools,
    --quick with --full refused, --resume of an unknown id refused before anything runs,
    --split heldout without its maintainer location refused (bench_corpus's own refusal);
  * --profile without --target staged refuses with a plain reason (FR-C9);
  * `bench judge ...` is bench_judge.judge_main(); `bench --judge` runs the judge's preflight
    before any task, and refuses without the SDK or credentials; a judged run's verdicts are
    written into the run file (TM-2, bench_judge's approved transport stand-in) and scored
    through combine();
  * a judge failure after the run leaves the run saved unjudged, with the `bench judge`
    hint; a judged run resumes only with --judge; --batch needs --judge;
  * a second SIGTERM or SIGHUP during teardown is ignored, so teardown finishes (N1);
  * `score RUN_ID` prints the aggregates of a stored run; `report RUN_ID` prints the headline,
    the per-tool table, latency, memory, failures, the run facts and "quick: indicative only";
    `list` lists the runs, newest first;
  * T-C5, `compare RUN_A RUN_B`: one run or an unknown id refuses with exit 2; a refused
    comparison exits 2 with its reason; the text table and `--json` (schema 1) print, and two
    calls print byte-identical output; an unknown `--allow` name refuses;
  * `igorlmctl bench list` reaches bench_cli (the dispatch line follows `catalog)`), and
    `igorlmctl bench corpus check` passes through bench_cli to bench_corpus.cli();
  * Phase C3, `--profile` through the daemon bench session (bench_session_client):
    T-C17: the live target, an unknown entry or profile id, a vision entry and an unpinned
    candidate (EC-C15) refuse before the daemon is asked; an approved profile id names its
    entry. T-C14: the run file's `session` block shape; the probe's model must be the
    requested entry (identity_problem), and a wrong one refuses before the first task with no
    run saved; a restore that is not exact is the report's first line. EC-C8: --resume of a
    profile run keeps its entry and refuses another. EC-C14: a daemon without the session
    route refuses with "update first". FR-C16: `bench session status|end`;
  * TM-C2 (APPROVED 2026-11-24): the session client against StandIn, an in-test loopback
    ThreadingHTTPServer answering the Settings token page, GET /settings/api/state and C2's
    session route (begin, renew, end, GET status). It pins the renew cadence, `end` once on a
    normal end, a RunError, KeyboardInterrupt and SIGTERM (a child process), EC-C13 (a renew
    refused with 409 tells on_lost once and stops renewing), no swap (200, or a job that ended
    "refused: ... no session is needed") with no renew and no end, a refused begin shown word
    for word, and a failed restore printed before the refusal of the run.
  * bug_bench_profile_probe_identity: RT-4 an unread probe refuses with "could not read",
    an identifier with no local row as "not loaded on this machine", a wrong file as before;
    RTM-2 (APPROVED 2026-11-24) `_in_session` over the TM-C2 stand-in, with collect's `ps`
    reader running RTM-1's in-test runner over the captured rows and `_staged_run` replaced
    by a recorder, reaches the first task with the entry identified.
  * feature_vram_tiers Phase 1: T-4 --tier without --profile refuses before the daemon is
    asked, --tier 6 refuses naming 4, 8, 12, 16; TM-2 (APPROVED by the user 2026-11-25, OD-12)
    `--profile X --tier 12` through the TM-C2 stand-in and the RTM-2 stage pattern, with an
    in-test nvidia-smi executable (the hardware readout) scripting the samples, and
    _stage_and_run replaced by a ticking stand-in (the RTM-2 stage pattern, narrower than
    RTM-2's whole-_staged_run recorder): the run's cap block, its footprint record and the
    printed verdict, within and over; RT-4 a run without --tier compares with a 0.9.6-shaped
    run exactly as before; EC-1 end to end and the resumed run (gate finding H1).

  * bug_bench_host_ram_and_dead_session Phase 2 (OD-6): --host-memory-check off needs
    --profile; through the TM-C2 stand-in and the ticking stage it reaches begin as
    host_check false, is recorded in the run file and makes the run unofficial; the report
    prints the host memory line (FR-9).

Every test runs with HOME pointed at a throwaway tree, never the user's state. The daemon port
(IGORLM_DAEMON_PORT), LM Studio and the balancer are closed ports unless a test points the
daemon port at its own StandIn; lms and nvidia-smi are missing binaries.

Run: python3 tests/test_bench_cli.py
"""
import contextlib
import copy
import http.server
import io
import _thread
import json
import os
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
import standin  # noqa: E402
import compare_fixture as cf  # noqa: E402
import test_bench_score as tscore  # noqa: E402
from igorlm import bench_cli  # noqa: E402
from igorlm import bench_run  # noqa: E402
from igorlm import bench_score  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import settings_client  # noqa: E402
try:
    from igorlm import bench_session_client as bsc  # noqa: E402
except ImportError as _exc:                    # the red phase: every C3 test fails on its own
    print(f"bench_session_client not importable: {_exc}")
    bsc = None

import ctl_fixture  # noqa: E402
# Nothing in this suite may reach a live service: the daemon port (the session route), LM Studio,
# the balancer, lms and nvidia-smi are a closed port or a missing binary unless a test points
# the daemon port at its own in-test stand-in (TM-C2).
os.environ.update({"IGORLM_DAEMON_PORT": str(fx.closed_port()),
                   "IGORLM_LMSTUDIO": fx.closed_url("/v1"),
                   "IGORLM_BALANCER": fx.closed_url("/v1"),
                   "IGORLM_LMS": "/nonexistent/igorlm-bench-cli-test/lms",
                   "IGORLM_NVIDIA_SMI": "/nonexistent/igorlm-bench-cli-test/nvidia-smi"})
for _k in ("IGORLM_CATALOG_FILE", "IGORLM_CHAT_MODEL"):
    os.environ.pop(_k, None)


@contextlib.contextmanager
def home():
    """HOME at a fake real-home tree for the block; yields (home, captured stdout, stderr)."""
    tree = fx.fake_home()
    saved = {name: os.environ.get(name) for name in fx.home_vars(tree)}
    out, err = io.StringIO(), io.StringIO()
    os.environ.update(fx.home_vars(tree))
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            yield tree, out, err
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        fx.rmtree(tree)


def _stored_run(tree, mode="quick"):
    store = bench_run.RunStore(os.path.join(tree, ".local", "state", "igorlm"))
    doc = tscore.run_doc()
    doc["mode"] = mode
    doc.update(igorlm={"commit": "f" * 40, "dirty": True},
               hardware={"os": "linux", "gpus": [{"name": "GPU X", "vram_mib": 16380}],
                         "gpu_class": None, "accelerator": "cuda", "ram_mib": 64000},
               model={"entry_id": None, "file": "m.gguf", "size": 1, "sha256": None},
               profile={"id": None, "status": "no approved profile"}, judge=None,
               lmstudio={"version": None, "runtime": None})
    store.save(doc)
    return doc


# ---- T-10 -----------------------------------------------------------------------------------

def t10_the_defaults_are_a_quick_live_public_run():
    a = bench_cli.parse_args([])
    assert (a.verb, a.mode, a.target, a.split, a.tools, a.judge, a.resume, a.yes,
            a.profile) == ("run", "quick", "live", "public", None, False, None, False, None), a
    a = bench_cli.parse_args(["--full", "--target", "staged", "--tools", "locate,digest",
                              "--yes"])
    assert (a.mode, a.target, a.tools, a.yes) == ("full", "staged", ["locate", "digest"], True)
    assert bench_cli.parse_args(["run", "--full"]).mode == "full"


def t10_quick_and_full_together_are_refused():
    with home() as (_, _out, err):
        try:
            bench_cli.parse_args(["--quick", "--full"])
        except SystemExit as e:
            assert e.code == 2
        else:
            raise AssertionError("--quick --full parsed")
        assert "not allowed with" in err.getvalue(), err.getvalue()


def t10_resume_of_an_unknown_run_refuses_before_anything_runs():
    with home() as (_, out, err):
        rc = bench_cli.main(["--resume", "20990101T000000Z-abcdef"])
    assert rc == 2 and "no bench run" in err.getvalue(), (rc, err.getvalue(), out.getvalue())


def t10_the_heldout_split_without_its_location_refuses():
    with home() as (_, _out, err):
        os.environ.pop("IGORLM_BENCH_HELDOUT", None)
        rc = bench_cli.main(["--split", "heldout"])
    assert rc == 2 and "IGORLM_BENCH_HELDOUT" in err.getvalue(), err.getvalue()


def t_profile_refuses_with_a_plain_reason():
    with home() as (_, _out, err):
        rc = bench_cli.main(["--profile", "some-entry/cuda-16gb"])
    assert rc == 2 and "profile" in err.getvalue().lower(), err.getvalue()


# ---- score, report, list --------------------------------------------------------------------

def t_score_prints_the_aggregates_of_a_stored_run():
    with home() as (tree, out, _err):
        doc = _stored_run(tree)
        assert bench_cli.main(["score", doc["run_id"]]) == 0
    text = out.getvalue()
    assert '"offset": 33.33' in text and '"pass_rate": 0.5' in text, text
    with home() as (_, _out, err):
        assert bench_cli.main(["score", "20990101T000000Z-abcdef"]) == 2
    assert "no bench run" in err.getvalue()


def t_report_has_every_section_and_says_quick_is_indicative():
    with home() as (tree, out, _err):
        doc = _stored_run(tree)
        assert bench_cli.main(["report", doc["run_id"]]) == 0
    text = out.getvalue()
    for want in ("Offset score", "33.3", "Pass rate", "locate", "3/4", "p50", "p90",
                 "VRAM", "RAM", "Timeouts", "Errors", "Invented", "quick: indicative only",
                 "not run: clew_digest (clew is not installed)", "GPU X", "dirty",
                 "unofficial"):
        assert want in text, f"{want!r} missing from the report:\n{text}"


def t_list_shows_runs_newest_first():
    with home() as (tree, out, _err):
        assert bench_cli.main(["list"]) == 0
        assert "no bench runs yet" in out.getvalue()
        first = _stored_run(tree)
        second = dict(_stored_run(tree), run_id="20991231T000000Z-ffffff")
        bench_run.RunStore(os.path.join(tree, ".local", "state", "igorlm")).save(second)
        out.truncate(0)
        out.seek(0)
        assert bench_cli.main(["list"]) == 0
    lines = [ln for ln in out.getvalue().splitlines() if "Z-" in ln]
    assert lines[0].startswith(second["run_id"]) and first["run_id"] in lines[1], lines


def t_igorlmctl_dispatches_bench_to_bench_cli():
    with open(ctl_fixture.SOURCE, encoding="utf-8") as f:
        text = f.read()
    line = '    "bench": lambda tree, words: module_run(tree, "bench_cli", *words),'
    assert line in text, "the dispatch entry"
    assert text.index('    "catalog": lambda') < text.index(line), "it follows catalog"
    assert "  igorlmctl bench " in ctl_fixture.help_text(), "listed in --help"
    tree = fx.fake_home()
    try:
        env = dict(os.environ, **fx.home_vars(tree))
        r = subprocess.run(fx.ctl("bench", "list"), env=env, capture_output=True, text=True,
                           timeout=60)
    finally:
        fx.rmtree(tree)
    assert r.returncode == 0 and "no bench runs yet" in r.stdout, (r.stdout, r.stderr)


def t_bench_corpus_passes_through_to_bench_corpus_cli():
    tree = fx.fake_home()
    try:
        env = dict(os.environ, **fx.home_vars(tree))
        r = subprocess.run(fx.ctl("bench", "corpus", "check"), env=env, capture_output=True,
                           text=True, timeout=120)
    finally:
        fx.rmtree(tree)
    assert r.returncode == 0 and "0 problems" in r.stdout, (r.stdout, r.stderr)


CREDENTIALS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")


def t_bench_judge_goes_to_bench_judge_main():
    with home() as (_, _out, err):
        rc = bench_cli.main(["judge", "20990101T000000Z-abcdef"])
    assert rc == 1 and "bench judge: no run file" in err.getvalue(), (rc, err.getvalue())


def t_run_judge_refuses_before_any_task_without_sdk_or_credentials():
    saved = {k: os.environ.pop(k, None) for k in CREDENTIALS + ("ANTHROPIC_CONFIG_DIR",)}
    try:
        with home() as (tree, out, err):
            rc = bench_cli.main(["--judge", "--tools", "locate"])
            runs = os.path.join(tree, ".local", "state", "igorlm", "bench")
            assert not os.path.exists(runs), "nothing ran before the judge's preflight"
    finally:
        os.environ.update({k: v for k, v in saved.items() if v is not None})
    assert rc == 2 and "cannot run" in err.getvalue(), (rc, err.getvalue(), out.getvalue())


def t_a_judged_run_records_its_verdicts_through_the_tm2_stand_in():
    """TM-2 (APPROVED 2026-11-22): bench_judge's own StandIn for the SDK transport."""
    import tempfile
    import test_bench_judge as tj
    from igorlm import bench_corpus, bench_judge
    corpus = bench_corpus.load("0.1", "public")
    judged = next(t for t in corpus if t.rubric and t.tool == "digest")
    with home() as (tree, out, _err), tempfile.TemporaryDirectory() as tmp:
        store = bench_run.RunStore(os.path.join(tree, ".local", "state", "igorlm"))
        doc = _stored_run(tree)
        doc["tasks"] = [{"id": judged.id, "tool": "digest", "size_class": judged.size_class,
                         "pass": True, "ok": True, "error": False, "timeout": False,
                         "invented": False, "ms": 1000, "claim": 500, "answer": "An answer.",
                         "verdict": None}]
        session = tj.session(tmp, tj.StandIn([tj.message({c: False for c in
                                                          bench_judge.CRITERIA})]), yes=True)
        new = bench_cli.judge_after_run(store, doc, corpus, session)
        saved = store.load(doc["run_id"])
    assert saved == new and saved["judge"]["version"] == session.cfg.version, saved["judge"]
    (task,) = saved["tasks"]
    assert task["verdict"]["status"] == "fail" and task["pass"] is True, task
    assert bench_score.score(saved)["passed"] == 0, "the judged failure scores as a fail"


def _judged_run(tree):
    from igorlm import bench_corpus
    corpus = bench_corpus.load("0.1", "public")
    judged = next(t for t in corpus if t.rubric and t.tool == "digest")
    doc = _stored_run(tree)
    doc["tasks"] = [{"id": judged.id, "tool": "digest", "size_class": judged.size_class,
                     "judged": True, "pass": True, "ok": True, "error": False,
                     "timeout": False, "invented": False, "ms": 1000, "claim": 500,
                     "answer": "An answer.", "verdict": None}]
    return corpus, doc


def t_a_judge_failure_after_the_run_leaves_it_saved_unjudged():
    from igorlm import bench_judge
    saved_env = {k: os.environ.pop(k, None) for k in CREDENTIALS}
    saved_sdk = sys.modules.get("anthropic", "absent")
    sys.modules["anthropic"] = None                  # the SDK cannot import: no network path
    try:
        with home() as (tree, out, err):
            store = bench_run.RunStore(os.path.join(tree, ".local", "state", "igorlm"))
            corpus, doc = _judged_run(tree)
            store.save(doc)
            args = bench_cli.parse_args(["--judge", "--yes"])
            got = bench_cli._judge(store, doc, corpus, bench_judge.judge_config(), args)
            stored = store.load(doc["run_id"])
    finally:
        os.environ.update({k: v for k, v in saved_env.items() if v is not None})
        if saved_sdk == "absent":
            sys.modules.pop("anthropic", None)
        else:
            sys.modules["anthropic"] = saved_sdk
    assert got is doc and stored["judge"] is None, stored.get("judge")
    assert f"judge {doc['run_id']}" in err.getvalue(), err.getvalue()


def t_resume_of_a_judged_run_needs_judge_and_batch_needs_judge():
    with home() as (tree, _out, err):
        store = bench_run.RunStore(os.path.join(tree, ".local", "state", "igorlm"))
        doc = _stored_run(tree)
        doc.update(judge={"version": "uncal-opus-5-5-r1", "model": "claude-opus-5-5"},
                   finished_at=None)
        store.save(doc)
        rc = bench_cli.main(["--resume", doc["run_id"]])
    assert rc == 2 and "resume it with --judge" in err.getvalue(), (rc, err.getvalue())
    with home() as (_, _out, err):
        rc = bench_cli.main(["--batch"])
    assert rc == 2 and "--batch is for the judge" in err.getvalue(), err.getvalue()


# The stop signals are the host layer's (SIGTERM and SIGHUP on Linux, SIGTERM and Ctrl-Break
# on Windows), sent to the child itself the way that runs its handler on this system.
N1_CHILD = """
import os, signal, sys, time
sys.path.insert(0, sys.argv[1])
from igorlm import bench_cli
from igorlm.hostos import procs
first, second = procs.stop_signals()[0], procs.stop_signals()[-1]
assert first != second, procs.stop_signals()
done = False
try:
    with bench_cli._interruptible():
        try:
            procs.signal_self(first)
            time.sleep(5)
        except KeyboardInterrupt:
            procs.signal_self(second)                 # a second signal during teardown
            time.sleep(0.3)
            done = True
            raise
except KeyboardInterrupt:
    pass
print("teardown finished" if done else "teardown cut short",
      signal.getsignal(first) == signal.SIG_DFL)
"""


def t_a_second_signal_during_teardown_is_ignored():
    r = subprocess.run([sys.executable, "-c", N1_CHILD, fx.ROOT], capture_output=True,
                       text=True, timeout=60)
    assert r.stdout.split() == ["teardown", "finished", "True"], (r.stdout, r.stderr[-800:])


# RT-H7's child: a real MemoryGuard over breaching meminfo texts and real SIGTERMs (the lease
# loss reaches the CLI only as SIGTERM, Register 2.7) inside the CLI's own _guarded().
EC7_CHILD = """
import json, os, signal, sys, time
sys.path.insert(0, sys.argv[1])
from igorlm import bench_cli, bench_host
from igorlm.hostos import procs
order = sys.argv[2]
LOW = "MemTotal: 63928320 kB\\nMemAvailable: 921600 kB\\n"      # 900 MiB: under the floor
doc, seen = {}, {"interrupts": 0, "teardowns": 0, "teardown_finished": False}
guard = bench_host.MemoryGuard()
job = bench_cli._Job(bench_cli.parse_args([]), None, None, [], None,
                     {"tasks": [{}, {}], "run_id": "20261127T000000Z-ec7ec7"})


def guard_trips():
    # Runner._watch: a tripped guard aborts the run once (Runner._abort writes `aborted`)
    for _ in range(bench_host.GUARD_SAMPLES):
        guard.observe(LOW, None)
    if guard.tripped and "aborted" not in doc:
        doc["aborted"] = {"reason": guard.tripped}


def body():
    try:
        if order == "guard-first":
            guard_trips()
        procs.signal_self(procs.stop_signals()[0])      # the lease loss
        time.sleep(5)
        guard_trips()                                   # never reached once interrupted
    except KeyboardInterrupt:
        seen["interrupts"] += 1
        raise
    finally:
        seen["teardowns"] += 1
        procs.signal_self(procs.stop_signals()[0])      # a second signal during the teardown
        time.sleep(0.3)
        seen["teardown_finished"] = True


rc = bench_cli._guarded(job, body)
print(json.dumps({"rc": rc, "aborted": doc.get("aborted"), **seen}))
"""


def rt_h7_ec7_a_guard_trip_and_a_lease_loss_record_the_first_cause_only():
    """RT-H7 (bug_cli_help_keeper_tick_lows FR-18, OD-1 (a), EC-7 restated): a memory-guard
    trip and a lease loss in one run stop it once. Guard first: its reason is the one recorded,
    the lease-loss SIGTERM raises one KeyboardInterrupt (EXIT_INTERRUPTED), the second signal
    is ignored and the teardown runs once to its end. Lease loss first: interrupted, and the
    guard never records a reason (the run stopped before it could trip)."""
    def child(order):
        r = subprocess.run([sys.executable, "-c", EC7_CHILD, fx.ROOT, order],
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr[-800:])
        assert ("interrupted: 2 tasks are saved; continue with igorlmctl bench --resume "
                "20261127T000000Z-ec7ec7") in r.stderr, r.stderr[-800:]
        return json.loads(r.stdout)
    once = {"rc": bench_cli.EXIT_INTERRUPTED, "interrupts": 1, "teardowns": 1,
            "teardown_finished": True}
    guard_first = child("guard-first")
    assert {k: guard_first[k] for k in once} == once, guard_first
    assert guard_first["aborted"]["reason"].startswith("host memory pressure: MemAvailable "
                                                       "900 MiB"), guard_first
    lease_first = child("lease-first")
    assert {k: lease_first[k] for k in once} == once, lease_first
    assert lease_first["aborted"] is None, f"no guard reason: {lease_first}"


# ---- T-C5: compare --------------------------------------------------------------------------

def _compare_pair(tree, **b_kw):
    store = cf.Store(os.path.join(tree, ".local", "state", "igorlm"))
    return cf.standard_pair(store, b_vector=[1] * 12, b_kw=b_kw or None)


def tc5_compare_needs_two_known_runs():
    with home() as (tree, _out, err):
        a, _ = _compare_pair(tree)
        assert bench_cli.main(["compare", a["run_id"]]) == 2
        assert "at least two" in err.getvalue(), err.getvalue()
    with home() as (tree, _out, err):
        a, _ = _compare_pair(tree)
        assert bench_cli.main(["compare", a["run_id"], "20990101T000000Z-abcdef"]) == 2
        assert "no bench run" in err.getvalue(), err.getvalue()


def tc5_compare_prints_a_table_and_byte_identical_json():
    with home() as (tree, out, _err):
        a, b = _compare_pair(tree)
        assert bench_cli.main(["compare", a["run_id"], b["run_id"]]) == 0
        table = out.getvalue()
        out.truncate(0)
        out.seek(0)
        assert bench_cli.main(["compare", a["run_id"], b["run_id"], "--json"]) == 0
        first = out.getvalue()
        out.truncate(0)
        out.seek(0)
        assert bench_cli.main(["compare", a["run_id"], b["run_id"], "--json"]) == 0
        second = out.getvalue()
    for word in ("baseline", "locate", "digest", "coarse (corpus 0.1)", "McNemar",
                 "no clear difference", "output tokens per call-second"):
        assert word in table, (word, table)
    doc = json.loads(first)
    assert doc["schema"] == 1 and doc["baseline"] == a["run_id"], doc.keys()
    assert first == second, "two calls must print byte-identical JSON"


def tc5_a_refused_comparison_exits_2_with_the_reason():
    with home() as (tree, _out, err):
        a, b = _compare_pair(tree, target="live")
        assert bench_cli.main(["compare", a["run_id"], b["run_id"]]) == 2
        assert "target" in err.getvalue() and "--allow target" in err.getvalue(), err.getvalue()
    with home() as (tree, out, _err):
        a, b = _compare_pair(tree, target="live")
        assert bench_cli.main(["compare", a["run_id"], b["run_id"], "--allow", "target"]) == 0
        assert "target" in out.getvalue()
    with home() as (tree, _out, err):
        a, b = _compare_pair(tree)
        assert bench_cli.main(["compare", a["run_id"], b["run_id"], "--allow", "corpus"]) == 2
        assert "--allow" in err.getvalue(), err.getvalue()
    with home() as (tree, _out, err):
        a, b = _compare_pair(tree)
        assert bench_cli.main(["compare", a["run_id"], b["run_id"], "--tools", "bogus"]) == 2
        assert "--tools: unknown bogus" in err.getvalue(), err.getvalue()


def rt_c1_compare_emits_through_the_shared_path_with_its_own_prefix():
    """RT-C1 (bug_cli_help_keeper_tick_lows FR-12): `bench compare` and `bench tiers` share one
    emit path (_emit); compare's stderr is exactly one `igorlmctl bench compare: <message>`
    line per refusal of its own --json document, in order, and the exit codes are unchanged
    (2 refused, 0 accepted). test_tier_report pins the tiers half."""
    import inspect
    assert callable(getattr(bench_cli, "_emit", None)), "no shared emit path"
    for cmd in (bench_cli.cmd_compare, bench_cli.cmd_tiers):
        assert "_emit(" in inspect.getsource(cmd), f"{cmd.__name__} does not use _emit"
    with home() as (tree, out, err):
        a, b = _compare_pair(tree, target="live")
        assert bench_cli.main(["compare", a["run_id"], b["run_id"], "--json"]) == 2
        doc = json.loads(out.getvalue())
        want = "".join(f"{bench_cli.PROG} compare: {r['message']}\n" for r in doc["refusals"])
        assert doc["refusals"] and err.getvalue() == want, (err.getvalue(), want)
    with home() as (tree, out, err):
        a, b = _compare_pair(tree)
        assert bench_cli.main(["compare", a["run_id"], b["run_id"]]) == 0
        assert err.getvalue() == "" and out.getvalue().endswith("\n"), err.getvalue()


def tc5_deterministic_compares_a_judged_run_with_an_unjudged_one():
    judge = {"version": "judge-unknown", "model": "m"}
    with home() as (tree, out, err):
        a, b = _compare_pair(tree, judge=judge)
        assert bench_cli.main(["compare", a["run_id"], b["run_id"]]) == 2
        assert "--deterministic" in err.getvalue(), err.getvalue()
        assert bench_cli.main(["compare", a["run_id"], b["run_id"], "--deterministic"]) == 0
        assert "deterministic checks only" in out.getvalue(), out.getvalue()


# ---- Phase C3: --profile through the daemon bench session -----------------------------------
ENTRY = "qwen3.6-35b-a3b-ud-iq3xxs-172k"          # the catalog's approved chat entry (all pins)
VISION_ENTRY = "qwen3-vl-4b-instruct-q4km-8k"
IDENT = "box-entry-x"
TOKEN = "tmc2-token-abcdefghijkl"
ROUTE = "/settings/api/bench/session"


def _record(state="running", ready=True, restore=None, error=None, ended_by=None):
    now = time.time()
    return {"session_id": "job1", "state": state, "entry": ENTRY, "identifier": IDENT,
            "size": "quick", "ready": ready, "lease_until": now + 600, "ends_by": now + 3600,
            "began_at": now, "ended_at": None if state == "running" else now,
            "ended_by": ended_by, "error": error, "detail": None, "busy": None,
            "restore": restore}


class StandIn:
    """TM-C2 (APPROVED 2026-11-24): an in-test HTTP stand-in for the daemon's session route
    (a loopback ThreadingHTTPServer). It serves the Settings page's token, GET
    /settings/api/state, and GET/POST /settings/api/bench/session per C2's route spec, and keeps
    every request it got. `route=False` answers the session route 404 (an older daemon).
    `end_failed` is RTM-01's extension (APPROVED 2026-11-27, bug_bench_host_ram_and_dead_session):
    the end answers `state: failed, error: <end_failed>, restore: null`, as a daemon whose
    restore could not read `lms ps` does."""

    def __init__(self, *, begin=None, renew_refused=None, restore=None, route=True,
                 after_begin=None, record=None, renew_s=0.2, end_refused=None, on_end=None,
                 lapse=True, end_failed=None):
        self.calls, self.lock = [], threading.Lock()
        self.route, self.renew_refused = route, renew_refused
        self.end_refused, self.on_end, self.lapse = end_refused, on_end, lapse
        self.end_failed = end_failed      # RTM-01: the end fails with this error, no restore
        self.restore = {"ok": True, "diffs": []} if restore is None else restore
        self.begin = begin or (202, {"swapped": True, "session_id": "job1", "state":
                                     "waiting-idle", "identifier": IDENT, "lease_s": 600,
                                     "renew_s": renew_s, "max_s": 3600, "idle_wait_s": 1800})
        self.after_begin = after_begin or _record()
        self.record = record
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()

    def actions(self):
        with self.lock:
            return [c["body"].get("action") for c in self.calls if c["method"] == "POST"]

    def posts(self, action):
        with self.lock:
            return [c for c in self.calls if c["method"] == "POST"
                    and c["body"].get("action") == action]

    def client(self):
        return settings_client.Client(self.port, timeout=5)

    def _act(self, body):
        action = body.get("action")
        if action == "begin":
            status, payload = self.begin
            if status == 202:
                self.record = dict(self.after_begin)
            return status, payload
        if action == "renew" and self.renew_refused:
            if self.lapse:
                self.record = _record("done", False, self.restore, ended_by="lease_lapsed")
            return 409, {"error": self.renew_refused}
        if action == "end" and self.end_refused:
            return 409, {"error": self.end_refused}
        if action == "end" and self.end_failed:
            self.record = _record("failed", False, None, error=self.end_failed, ended_by="end")
        elif action == "end":
            if self.record and self.record["state"] not in ("done", "failed", "interrupted"):
                self.record = _record("done", False, self.restore, ended_by="end")
        return 200, {"session": self.record, "job": None}

    def _handler(self):
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def _send(self, status, payload, ctype="application/json"):
                raw = payload.encode() if isinstance(payload, str) else json.dumps(
                    payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError):
                    pass                          # the client gave up on this request (H1)

            def do_GET(self):
                with outer.lock:
                    outer.calls.append({"method": "GET", "path": self.path, "body": {},
                                        "t": time.monotonic()})
                if self.path == "/settings":
                    self._send(200, f'<meta name="igorlm-token" content="{TOKEN}">',
                               "text/html")
                elif self.path == "/settings/api/state":
                    self._send(200, {"selection": None})
                elif self.path == ROUTE and outer.route:
                    with outer.lock:
                        self._send(200, {"session": outer.record, "job": None})
                else:
                    self._send(404, "Not Found", "text/plain")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with outer.lock:
                    outer.calls.append({"method": "POST", "path": self.path, "body": body,
                                        "t": time.monotonic()})
                if self.path != ROUTE or not outer.route:
                    self._send(404, "Not Found", "text/plain")
                    return
                if self.headers.get(settings_client.TOKEN_HEADER) != TOKEN:
                    self._send(403, {"error": "missing or wrong Settings token"})
                    return
                if body.get("action") == "end" and outer.on_end is not None:
                    hook, outer.on_end = outer.on_end, None
                    hook()                         # outside the lock: it may wait
                with outer.lock:
                    status, payload = outer._act(body)
                self._send(status, payload)
        return Handler


@contextlib.contextmanager
def stand_in(**kw):
    """A StandIn for the block, with the daemon port pointed at it (and back at a closed port
    afterwards: nothing reaches :1236)."""
    d = StandIn(**kw)
    saved = os.environ["IGORLM_DAEMON_PORT"]
    os.environ["IGORLM_DAEMON_PORT"] = str(d.port)
    try:
        yield d
    finally:
        os.environ["IGORLM_DAEMON_PORT"] = saved
        d.close()


def _session(d, lost=None, entry=ENTRY):
    return bsc.Session(d.client(), entry, "quick",
                       on_lost=(lost.append if lost is not None else lambda _e: None),
                       poll_s=0.02)


def tmc2_the_lease_is_renewed_on_its_cadence_and_ended_once():
    with stand_in(renew_s=0.2) as d:
        s = _session(d)
        with s:
            assert s.swapped and s.identifier == IDENT, (s.swapped, s.identifier)
            time.sleep(1.1)
        actions = d.actions()
        renews = d.posts("renew")
    assert actions[0] == "begin" and actions[-1] == "end" and actions.count("end") == 1, actions
    assert 4 <= len(renews) <= 6, f"{len(renews)} renews in 1.1 s at 0.2 s"
    gaps = [b["t"] - a["t"] for a, b in zip(renews, renews[1:])]
    assert all(0.1 < g < 0.45 for g in gaps), gaps
    assert all(r["body"]["session"] == "job1" for r in renews), renews
    assert s.restore == {"ok": True, "diffs": []}, s.restore


def tmk_begin_hands_the_other_callers_notice_over_before_the_wait():
    """FR-K20 (feature_shared_lmstudio_keeper Phase 4), TM-C2's stand-in: a begin answer with a
    notice is handed to on_notice once, before the client waits for X (the CLI prints it);
    one without a notice calls nothing."""
    notice = ("box-chat is unloaded until about 21:30. Other callers of it (containers, LM Link "
              "peers) get HTTP 400 'model not found' (JIT is off); IgorLM calls get 'IgorLM "
              "is benchmarking x on this machine until about 21:30'.")
    begin = (202, {"swapped": True, "session_id": "job1", "state": "waiting-idle",
                   "identifier": IDENT, "lease_s": 600, "renew_s": 0.2, "max_s": 3600,
                   "idle_wait_s": 1800, "notice": notice})
    for answer, want in ((begin, [notice]), (None, [])):
        seen = []
        with stand_in(begin=answer) as d:
            s = bsc.Session(d.client(), ENTRY, "quick", on_lost=lambda _e: None, poll_s=0.02,
                            on_notice=seen.append)
            s._start()
            assert seen == want, seen
            s.finish()


def tmk_the_restore_line_names_contention_without_failing():
    """FR-K17: contended notes ride on an ok restore, and on a failed one beside its diffs."""
    notes = ["contended: instance someone-else was not loaded before"]
    ok = bsc.restore_line({"ok": True, "diffs": [], "contended": notes})
    assert ok == ("restore: ok (the state before the session is back); contended: instance "
                  "someone-else was not loaded before (not IgorLM's instances: left as they "
                  "are)"), ok
    assert bsc.restore_line({"ok": True, "diffs": []}) == \
        "restore: ok (the state before the session is back)", "as before without notes"
    bad = bsc.restore_line({"ok": False, "diffs": ["vision placement cpu -> gpu"],
                            "contended": notes})
    assert bad.startswith("RESTORE NOT EXACT") and "someone-else" in bad, bad


def tc14_the_session_block_has_its_shape():
    with stand_in() as d:
        s = _session(d)
        with s:
            during = s.block()
        after = s.block()
    for block in (during, after):
        assert set(block) >= {"id", "requested", "swapped", "identifier", "began_at",
                              "ended_at", "restore"}, block
    assert (during["id"], during["requested"], during["swapped"], during["identifier"]) == (
        "job1", ENTRY, True, IDENT), during
    assert during["restore"] is None and after["restore"] == {"ok": True, "diffs": []}, after
    assert after["ended_at"] is not None and after["ended_by"] == "end", after


def tmc2_end_is_called_on_a_run_error_and_on_keyboard_interrupt():
    for exc in (bench_run.RunError("the worker died"), KeyboardInterrupt()):
        with stand_in() as d:
            try:
                with _session(d):
                    raise exc
            except type(exc):
                pass
            else:
                raise AssertionError(f"{exc!r} was swallowed")
            actions = d.actions()
        assert actions.count("end") == 1 and actions[-1] == "end", (exc, actions)


SIGTERM_CHILD = """
import os, signal, sys, time
sys.path.insert(0, sys.argv[1])
from igorlm import bench_cli, bench_session_client as bsc, settings_client
from igorlm.hostos import procs
s = bsc.Session(settings_client.Client(int(sys.argv[2]), timeout=5), sys.argv[3], "quick",
                on_lost=lambda _e: None, poll_s=0.02)
try:
    with bench_cli._interruptible():
        with s:
            procs.signal_self(procs.stop_signals()[0])
            time.sleep(10)
except KeyboardInterrupt:
    print("interrupted", s.restore)
"""


def tmc2_end_is_called_on_sigterm():
    with stand_in() as d:
        r = subprocess.run([sys.executable, "-c", SIGTERM_CHILD, fx.ROOT, str(d.port), ENTRY],
                           capture_output=True, text=True, timeout=60)
        actions = d.actions()
    assert r.stdout.startswith("interrupted"), (r.stdout, r.stderr[-1500:])
    assert actions[0] == "begin" and actions.count("end") == 1, actions


def tmc2_ec_c13_a_refused_renew_stops_the_run_as_lost():
    why = "the benchmark session is restoring: it ended and is being restored"
    lost = []
    with stand_in(renew_refused=why, renew_s=0.05) as d:
        s = _session(d, lost)
        with s:
            deadline = time.monotonic() + 3
            while not lost and time.monotonic() < deadline:
                time.sleep(0.02)
        actions = d.actions()
    assert lost and why in lost[0], lost
    assert actions.count("renew") == 1, "no renew after the refusal"
    assert s.lost and why in s.lost, s.lost
    assert s.restore == {"ok": True, "diffs": []}, "the restore is still read back"


def tmc2_no_swap_needs_no_lease():
    detail = f"{IDENT} is already loaded at {ENTRY}'s pins: no session is needed"
    with stand_in(begin=(200, {"swapped": False, "session_id": None, "identifier": IDENT,
                               "detail": detail})) as d:
        s = _session(d)
        with s:
            pass
        actions = d.actions()
    assert actions == ["begin"], actions
    assert (s.swapped, s.identifier) == (False, IDENT), (s.swapped, s.identifier)
    block = s.block()
    assert block["swapped"] is False and block["id"] is None and block["restore"] is None, block
    # X loaded between begin and prepare: the job ends "refused: ... no session is needed".
    late = _record("failed", False, error=f"refused: {detail}")
    with stand_in(after_begin=late) as d:
        s = _session(d)
        with s:
            pass
        actions = d.actions()
    assert actions == ["begin"], f"a finished job needs no renew or end: {actions}"
    assert s.swapped is False and s.identifier == IDENT, (s.swapped, s.identifier)


def tmc2_a_refused_begin_is_shown_word_for_word():
    why = "a job runs: an LM Studio job is already running; wait for it to finish"
    with stand_in(begin=(409, {"error": why, "refused": True})) as d:
        try:
            with _session(d):
                raise AssertionError("a refused session ran")
        except bsc.SessionError as e:
            assert why in str(e), e
        actions = d.actions()
    assert actions == ["begin"], actions


def tc_ec_c14_an_older_daemon_refuses_with_the_update_hint():
    with stand_in(route=False) as d:
        try:
            with _session(d):
                raise AssertionError("an older daemon ran a session")
        except bsc.SessionError as e:
            assert "has no benchmark session" in str(e) and "update first" in str(e), e


def tc17_profile_refusals_before_anything_is_asked():
    cases = [(["--profile", ENTRY], "--target staged"),
             (["--profile", "no-such-entry", "--target", "staged"], "no-such-entry"),
             (["--profile", "no-such-entry/cuda-16gb", "--target", "staged"],
              "no-such-entry/cuda-16gb"),
             (["--profile", VISION_ENTRY, "--target", "staged"], "not a chat entry")]
    for argv, word in cases:
        with stand_in() as d, home() as (_, _out, err):
            rc = bench_cli.main(argv)
            calls = list(d.calls)
        assert rc == 2 and word in err.getvalue(), (argv, rc, err.getvalue())
        assert calls == [], f"{argv}: the daemon was asked: {calls}"


def _catalog_with(tree, **changes):
    """A catalog file under `tree` (IGORLM_CATALOG_FILE): the shipped one plus a candidate
    copy of the approved chat entry with `changes` (id, load fields)."""
    with open(catalog.catalog_path()) as f:
        doc = json.load(f)
    cand = copy.deepcopy(next(e for e in doc["entries"] if e["id"] == ENTRY))
    load = changes.pop("load", {})
    cand.update(status="candidate", tested=[], **changes)
    cand["load"].update(load)
    doc["entries"].append(cand)
    path = os.path.join(tree, "catalog.json")
    with open(path, "w") as f:
        json.dump(doc, f)
    return path


def tc17_an_unpinned_candidate_is_refused_naming_its_fields():
    with stand_in() as d, home() as (tree, _out, err):
        os.environ["IGORLM_CATALOG_FILE"] = _catalog_with(tree, id="cand-unpinned",
                                                            load={"parallel": None})
        try:
            rc = bench_cli.main(["--profile", "cand-unpinned", "--target", "staged"])
        finally:
            os.environ.pop("IGORLM_CATALOG_FILE", None)
        calls = list(d.calls)
    assert rc == 2 and "unpinned" in err.getvalue() and "parallel" in err.getvalue(), \
        err.getvalue()
    assert calls == [], calls


def tc17_an_approved_profile_id_names_its_entry():
    from igorlm import model_profiles
    (profile,) = model_profiles.profiles(catalog.entry(ENTRY))
    assert bsc.resolve(profile["id"])["id"] == ENTRY
    assert bsc.resolve(ENTRY)["id"] == ENTRY


def tc14_identity_must_be_the_requested_entry():
    assert bsc.identity_problem({"entry_id": ENTRY, "file": "m.gguf"}, ENTRY) == ""
    other = bsc.identity_problem({"entry_id": "other-entry", "file": "o.gguf"}, ENTRY)
    assert "other-entry" in other and ENTRY in other, other
    none = bsc.identity_problem({"entry_id": None, "file": None}, ENTRY)
    assert ENTRY in none and none, none


def rt4_an_unread_probe_is_not_reported_as_nothing_loaded():
    """RT-4 (D2): three distinct refusals. An unknown probe says it could not read the model
    (never "no model LM Studio reports as loaded"); an identifier with no local row is named
    as not loaded on this machine; a wrong file keeps today's text; a match is ""."""
    from igorlm import bench_probe
    unknown = bsc.identity_problem(bench_probe.UNKNOWN_MODEL, ENTRY)
    assert "could not read" in unknown and ENTRY in unknown, unknown
    assert "no model LM Studio reports as loaded" not in unknown, unknown
    absent = bsc.identity_problem({"entry_id": None, "file": None, "size": None,
                                   "sha256": None, "identifier": IDENT}, ENTRY)
    assert IDENT in absent and "not loaded on this machine" in absent and ENTRY in absent, absent
    assert "could not read" not in absent, absent
    wrong = bsc.identity_problem({"entry_id": None, "file": "o.gguf", "identifier": IDENT}, ENTRY)
    assert "o.gguf (not a catalog model)" in wrong and "wrong model" in wrong, wrong
    assert bsc.identity_problem({"entry_id": ENTRY, "file": "m.gguf", "identifier": IDENT},
                                ENTRY) == ""
    no_path = dict(bench_probe.UNKNOWN_MODEL, unknown="`lms ps` gives no path for x")
    assert "gives no path" in bsc.identity_problem(no_path, ENTRY), "EC-4 names the field"


def rt4_the_report_keeps_unknown_absent_and_outside_the_catalog_apart():
    """EC-2 (gate finding M2): a plain run's unofficial reasons name an unknown model with its
    reason, an absent one as not loaded here, and only a real file as outside the catalog."""
    from igorlm import bench_probe
    def reasons(model):
        return [r for r in bench_cli.unofficial_reasons({"model": model}, {})
                if r.startswith("model")]
    assert reasons(bench_probe.UNKNOWN_MODEL) == [
        f"model unknown ({bench_probe.PS_UNREAD})"], reasons(bench_probe.UNKNOWN_MODEL)
    assert reasons({"entry_id": None, "file": None, "identifier": IDENT}) == [
        "model not loaded on this machine"]
    assert reasons({"entry_id": None, "file": "o.gguf"}) == ["model not in the catalog"]
    assert reasons({"entry_id": ENTRY, "file": "m.gguf"}) == []


SRV = "srv-qwen3.6-35b-a3b"        # the captured `lms ps` fixture's local instance (RTM-2)


def _ps_fixture_runner(calls):
    """RTM-1's approved in-test `lms` runner over the captured `ps` rows."""
    with open(os.path.join(fx.ROOT, "tests", "fixtures", "lmstudio_ps_ls_server.json")) as f:
        text = json.dumps(json.load(f)["ps"])

    def runner(*args, timeout):
        calls.append(args)
        return 0, text
    return runner


def _profile_job(tree):
    args = bench_cli.parse_args(["--profile", ENTRY, "--target", "staged", "--tools", "locate",
                                 "--yes"])
    store = bench_run.RunStore(os.path.join(tree, ".local", "state", "igorlm"))
    bench_corpus, bench_grade = bench_cli._phase1()
    corpus = bench_cli._load(bench_corpus, args.corpus, args.split)
    return bench_cli._Job(args, store, corpus,
                          bench_cli._select(bench_corpus, corpus, args.mode, args.tools),
                          bench_grade.grade)


def rtm2_a_profile_run_reaches_its_first_task_on_the_real_ps_rows():
    """RTM-2 (APPROVED 2026-11-24): TM-C2's daemon stand-in readies identifier SRV, collect's
    `ps` reader runs RTM-1's runner over the captured rows, and `_staged_run` is a recorder
    (TM-1 style: nothing is staged). No refusal; the run's model is the entry; the staged run
    is pointed at the session's identifier at the entry's pins."""
    from igorlm import bench_probe, bench_stage
    begin = (202, {"swapped": True, "session_id": "job1", "state": "waiting-idle",
                   "identifier": SRV, "lease_s": 600, "renew_s": 0.2, "max_s": 3600,
                   "idle_wait_s": 1800})
    staged, lms_calls = [], []
    runner = _ps_fixture_runner(lms_calls)
    saved = bench_cli._staged_run
    bench_cli._staged_run = lambda job, chat=None: staged.append(chat)
    try:
        with stand_in(begin=begin, after_begin=dict(_record(), identifier=SRV)) as d, \
                home() as (tree, _out, _err):
            job = _profile_job(tree)
            entry = bsc.resolve(ENTRY)
            bench_cli._in_session(job, _session(d), entry,
                                  ps_reader=lambda lm: bench_probe.read_ps(lm, True,
                                                                           runner=runner))
            actions = d.actions()
    finally:
        bench_cli._staged_run = saved
    assert job.doc["model"]["entry_id"] == ENTRY, job.doc["model"]
    assert job.doc["model"]["identifier"] == SRV, job.doc["model"]
    assert staged == [bench_stage.ChatModel(SRV, 172032, 1)], staged
    assert lms_calls == [("ps", "--json")], lms_calls
    assert actions[0] == "begin" and actions[-1] == "end", actions
    pin = entry["files"][0]["path"]
    assert job.model_path == pin, (
        f"M5 (FR-17): the footprint reader is narrowed to the session's model file: "
        f"{job.model_path!r}")


def rt_h5_the_sessions_model_file_is_the_entry_pin_the_probe_named():
    """RT-H5, the CLI half (M5, FR-17): the session's model file is the pin of the profile
    entry whose file name the probe recorded for that entry; anything less certain (no entry,
    another entry, an unknown file) is None, and the run keeps every engine ("all")."""
    entry = {"id": "e1", "files": [{"path": "pub/r/M-Q4.gguf"}, {"path": "pub/r/mmproj.gguf"}]}
    model = {"entry_id": "e1", "file": "M-Q4.gguf"}
    assert bench_cli.session_model_path(entry, model) == "pub/r/M-Q4.gguf"
    assert bench_cli.session_model_path(None, model) is None, "no --profile: every engine"
    assert bench_cli.session_model_path(entry, dict(model, entry_id="e2")) is None
    assert bench_cli.session_model_path(entry, dict(model, file="other.gguf")) is None
    assert bench_cli.session_model_path(entry, {"entry_id": "e1", "file": None}) is None
    assert bench_cli.session_model_path(entry, {}) is None


# ---- feature_vram_tiers Phase 1: --tier and the cap block -------------------------------------
LLAMA = ("/home/user/.lmstudio/extensions/backends/"
         "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.31.2/llama-server")
NODE_UTIL = "/home/user/.lmstudio/.internal/utils/node"
# The stand-in's source (tests/standin.py installs it so it starts on Linux and on Windows).
FAKE_SMI = """
import os, sys
d = os.path.dirname(os.path.abspath(__file__))


def text(name):
    with open(os.path.join(d, name)) as f:
        return f.read()


def sample(kind, n):
    return text(f"{kind}.{n}" if os.path.isfile(os.path.join(d, f"{kind}.{n}"))
                else f"{kind}.last")


args, n = " ".join(sys.argv[1:]), text("n").strip()
if "compute-apps" in args:
    with open(os.path.join(d, "n"), "w") as f:
        f.write(f"{int(n) + 1}\\n")
    sys.stdout.write(sample("apps", n))
elif "memory.used" in args:
    sys.stdout.write(sample("used", n))
else:
    print("Fake GPU, 16303, 580.00")
"""


@contextlib.contextmanager
def fake_nvidia_smi(samples):
    """TM-2's nvidia-smi (APPROVED by the user 2026-11-25, OD-12: only the hardware readout is
    faked): an in-test executable at IGORLM_NVIDIA_SMI answering the GPU query, the device
    memory.used query and the compute-apps query from `samples`, a list of (device used MiB,
    engine MiB, node utility MiB) per sampler tick; the last one repeats."""
    import tempfile
    d = tempfile.mkdtemp(prefix="bench-cli-smi-")
    for i, (used, engine, node) in enumerate(samples):
        for name in (str(i), *(("last",) if i == len(samples) - 1 else ())):
            with open(os.path.join(d, f"used.{name}"), "w") as f:
                f.write(f"{used} MiB\n")
            with open(os.path.join(d, f"apps.{name}"), "w") as f:
                f.write(f"4077377, {LLAMA}, {engine}\n4084811, {NODE_UTIL}, {node}\n")
    with open(os.path.join(d, "n"), "w") as f:
        f.write("0\n")
    smi = standin.program(d, "nvidia-smi", FAKE_SMI)
    saved = os.environ["IGORLM_NVIDIA_SMI"]
    os.environ["IGORLM_NVIDIA_SMI"] = smi
    try:
        yield smi
    finally:
        os.environ["IGORLM_NVIDIA_SMI"] = saved
        fx.rmtree(d)


def tv4_tier_arguments_are_checked_before_anything_runs():
    """T-4 (bench_cli half): --tier without --profile is refused with a plain reason before
    the daemon is asked; --tier 6 is refused naming 4, 8, 12, 16; --tier 12 parses."""
    with stand_in() as d, home() as (_, _out, err):
        rc = bench_cli.main(["--tier", "12", "--target", "staged", "--yes"])
        calls = list(d.calls)
    assert rc == 2 and "--tier" in err.getvalue() and "--profile" in err.getvalue(), \
        err.getvalue()
    assert calls == [], calls
    with home() as (_, _out, err):
        try:
            bench_cli.parse_args(["--profile", ENTRY, "--target", "staged", "--tier", "6"])
        except SystemExit as e:
            assert e.code == 2
        else:
            raise AssertionError("--tier 6 parsed")
        # argparse words its own refusal, and how it shows the choices differs between Python
        # releases (4, 8, 12, 16 in 3.11 and 3.14; '4', '8', '12', '16' in later 3.13s): the
        # refusal must name every tier, however it is punctuated.
        refusal = err.getvalue().strip().splitlines()[-1]
        named = [int(n) for n in re.findall(r"\d+", refusal.split("choose from", 1)[-1])]
        assert "choose from" in refusal and named == [4, 8, 12, 16], refusal
    args = bench_cli.parse_args(["--profile", ENTRY, "--target", "staged", "--tier", "12"])
    assert args.tier == 12
    assert bench_cli.parse_args([]).tier is None


def _tier_job(tree, tier, *extra):
    args = bench_cli.parse_args(["--profile", ENTRY, "--target", "staged", "--tools", "locate",
                                 "--tier", str(tier), "--yes", *extra])
    store = bench_run.RunStore(os.path.join(tree, ".local", "state", "igorlm"))
    bench_corpus, bench_grade = bench_cli._phase1()
    corpus = bench_cli._load(bench_corpus, args.corpus, args.split)
    return bench_cli._Job(args, store, corpus, [], bench_grade.grade)


def _ticking_stage(ticks):
    """TM-2's stage stand-in (the RTM-2 pattern, extended): nothing is staged and no worker
    starts; the sampler is ticked `ticks` times (one per scripted nvidia-smi sample) and the
    REAL bench_run.Runner finishes the run (no tasks) and stores the sampler's summary."""
    def stage_and_run(job, chat, sampler):
        for _ in range(ticks):
            sampler.sample_once()
        bench_run.Runner(job.store, None, None, None, sampler=sampler).run(job.doc, job.tasks)
    return stage_and_run


def _tier_run(tier, samples):
    """A --profile ENTRY --tier `tier` run through TM-C2's daemon stand-in, collect's `ps` reader
    over the captured rows (RTM-2), TM-2's nvidia-smi and the ticking stage; returns (run doc,
    the printed report, what the run file holds)."""
    from igorlm import bench_probe
    begin = (202, {"swapped": True, "session_id": "job1", "state": "waiting-idle",
                   "identifier": SRV, "lease_s": 600, "renew_s": 0.2, "max_s": 3600,
                   "idle_wait_s": 1800})
    runner = _ps_fixture_runner([])
    saved = bench_cli._stage_and_run
    bench_cli._stage_and_run = _ticking_stage(len(samples))
    try:
        with stand_in(begin=begin, after_begin=dict(_record(), identifier=SRV)) as d, \
                home() as (tree, out, _err), fake_nvidia_smi(samples):
            job = _tier_job(tree, tier)
            session = _session(d)
            bench_cli._in_session(job, session, bsc.resolve(ENTRY),
                                  ps_reader=lambda lm: bench_probe.read_ps(lm, True,
                                                                           runner=runner))
            bench_cli._close_session(job, session)        # as _profile_run does: the restore
            bench_cli._report(job, None)
            stored = job.store.load(job.doc["run_id"])
            printed = out.getvalue()
    finally:
        bench_cli._stage_and_run = saved
    return job.doc, printed, stored


def tm2_a_tier_run_records_its_cap_and_prints_the_verdict():
    """TM-2 (APPROVED by the user 2026-11-25, OD-12): `bench --profile X --tier 12` end to end
    through the approved TM-C2 session stand-in and the RTM-2 stage pattern, extended to script
    nvidia-smi samples. The run's cap block is the tier's, judged on the engine's ABSOLUTE peak
    (10,640 of 10,649 MiB: within, 9 MiB headroom); LM Studio's node utility is reported apart,
    never added; the run file holds the same; the report prints the verdict line."""
    samples = [(11_000, 9_800, 308), (11_900, 10_640, 310), (11_850, 10_600, 300)]
    doc, printed, stored = _tier_run(12, samples)
    assert doc["cap"] == {"tier_gb": 12, "floor_mib": 11_673, "allowance_mib": 1_024,
                          "budget_mib": 10_649, "footprint_peak_mib": 10_640,
                          "headroom_mib": 9, "verdict": "within", "method": "measured"}, \
        doc["cap"]
    fp = doc["sampler"]["footprint"]
    assert fp["footprint_peak_mib"] == 10_640 and fp["device_used_peak_mib"] == 11_900, fp
    assert fp["graphics_baseline_mib"] == 11_000 - 9_800 - 308, fp
    assert fp["lmstudio_other_peak_mib"] == 310, fp
    assert fp["engine_runtime"] == "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.31.2", fp
    assert stored["cap"] == doc["cap"] and stored["sampler"]["footprint"] == fp
    assert fp["engine_scope"] == "model", "M5: a --profile run keeps the session's engine"
    assert "Tier 12 GB: within" in printed, printed
    assert "10,640" in printed and "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.31.2" in printed
    over_doc, over_printed, _ = _tier_run(12, [(12_000, 10_700, 308)])
    assert over_doc["cap"]["verdict"] == "over" and over_doc["cap"]["headroom_mib"] == -51
    assert "Tier 12 GB: OVER" in over_printed, over_printed


def _finished_tier_doc(tree, tier=12):
    from igorlm import bench_probe
    store = bench_run.RunStore(os.path.join(tree, ".local", "state", "igorlm"))
    return store, bench_run.new_run(store, mode="quick", target="staged",
                                    corpus={"version": "0.1", "split": "public"},
                                    facts={}, tier=tier), bench_probe


def ec1_a_tier_run_without_nvidia_smi_is_unmeasured_end_to_end():
    """EC-1/EC-2 through settle_footprint: no nvidia-smi (the suite's missing binary), so the
    real reader reads null at every tick; the run's cap is unmeasured and the report says the
    run cannot approve a tier. No fake at all."""
    with home() as (tree, _out, _err):
        store, doc, bp = _finished_tier_doc(tree)
        reader = bp.footprint_reader(os.environ)
        sampler = bench_cli._sampler(reader)
        sampler.sample_once()
        bench_run.Runner(store, None, None, None, sampler=sampler).run(doc, [])
        bench_cli.settle_footprint(doc, reader, resumed=False)
    assert doc["cap"]["verdict"] == "unmeasured" and doc["cap"]["footprint_peak_mib"] is None
    assert doc["sampler"]["footprint"]["footprint_peak_mib"] is None
    assert "Tier 12 GB: memory not measured" in "\n".join(bench_cli._footprint_lines(doc))


def rt_the_worker_runs_under_this_checkouts_venv_on_this_system():
    """The bench worker imports the daemon, so it needs the checkout's venv, and a venv keeps
    its interpreter in bin/ on Linux and in Scripts\\ on Windows. Measured 2026-12-20 on
    Windows 11: the Linux path alone left the worker on the system Python and every run
    ended in "No module named 'mcp'" before its first task. Without a venv it is this
    interpreter."""
    import tempfile
    from igorlm.release import tree
    saved = bench_cli.REPO
    with tempfile.TemporaryDirectory() as repo:
        bench_cli.REPO = repo
        try:
            assert bench_cli._worker_python() == sys.executable, "no venv: this interpreter"
            venv = tree.venv_python(repo)
            os.makedirs(os.path.dirname(venv))
            with open(venv, "w", encoding="utf-8") as f:
                f.write("")
            os.chmod(venv, 0o755)
            assert bench_cli._worker_python() == venv, bench_cli._worker_python()
        finally:
            bench_cli.REPO = saved
    expected = "Scripts" if standin.WINDOWS else "bin"
    assert os.path.basename(os.path.dirname(venv)) == expected, venv


def h1_a_resumed_tier_run_is_unmeasured():
    """Gate finding H1: a resumed segment's sampler saw only that segment (an interrupted
    segment's peak is never stored), so its peak is not the run's: the cap is unmeasured even
    when the segment measured, and the footprint line says it covers the segment only. The
    reader's nvidia-smi readout is TM-1's in-test run function (APPROVED 2026-11-25, OD-12)."""
    with home() as (tree, _out, _err):
        _store, doc, bp = _finished_tier_doc(tree)
        reader = bp.FootprintReader("/fake/nvidia-smi", run=lambda argv, timeout: (
            0, "1, /x/llama-server, 9000\n"))
        doc["sampler"] = {"baseline": {"vram_mib": 9500, "footprint_mib": 9000},
                          "peak": {"vram_mib": 9500, "footprint_mib": 9000}, "samples_n": 1}
        reader()
        bench_cli.settle_footprint(doc, reader, resumed=True)
    assert doc["cap"]["verdict"] == "unmeasured", doc["cap"]
    fp = doc["sampler"]["footprint"]
    assert fp["resumed"] is True and fp["footprint_peak_mib"] == 9000, fp
    assert "resumed segment only" in "\n".join(bench_cli._footprint_lines(doc))


def rt4_a_run_without_a_tier_compares_with_0_9_6_runs():
    """RT-4: a run without --tier (no cap block, a footprint block in its sampler) is compared
    with a 0.9.6-shaped run (neither) exactly as two 0.9.6 runs are; the 0.9.6 run's report has
    no tier or footprint line, and the new run's report states its footprint."""
    footprint = {"footprint_peak_mib": 14_806, "device_used_peak_mib": 15_129,
                 "graphics_baseline_mib": 15, "engine_runtime": "llama.cpp-x-2.31.2",
                 "lmstudio_other_peak_mib": 308, "foreign_peak_mib": None, "processes": [],
                 "first_compute_mib": 15_114, "malformed_lines": 0, "reads_failed": 0,
                 "resumed": False}
    new_sampler = {"baseline": {"vram_mib": 1000, "ram_mib": 4000, "footprint_mib": 900},
                   "peak": {"vram_mib": 9000, "ram_mib": 6000, "footprint_mib": 14_806},
                   "samples_n": 10, "footprint": footprint}
    docs = []
    for sampler in (None, new_sampler):
        with home() as (tree, out, err):
            a, b = _compare_pair(tree, sampler=sampler)
            assert "cap" not in b
            rc = bench_cli.main(["compare", a["run_id"], b["run_id"], "--json"])
            assert rc == 0, err.getvalue()
            # parsed after the swap: the JSON's keys sort by run id, whose random suffix
            # decides which of two same-second runs is listed first
            docs.append(json.loads(out.getvalue().replace(a["run_id"], "RUN-A")
                                   .replace(b["run_id"], "RUN-B")))
            report = bench_cli.report_text(b)
        if sampler is None:
            assert "Tier" not in report and "footprint" not in report, report
        else:
            assert "GPU footprint: 14,806 MiB" in report and "llama.cpp-x-2.31.2" in report, \
                report
    assert docs[0] == docs[1], "the comparison does not move (run ids aside)"


def tc14_a_failed_restore_is_the_reports_first_line():
    with home() as (tree, _out, _err):
        doc = _stored_run(tree)
    doc["session"] = {"id": "job1", "requested": ENTRY, "swapped": True, "identifier": IDENT,
                      "began_at": 1.0, "ended_at": 2.0, "ended_by": "end",
                      "restore": {"ok": False, "diffs": ["models.json: changed"]}}
    first = bench_cli.report_text(doc).splitlines()[0]
    assert "restore" in first.lower() and "models.json: changed" in first, first
    doc["session"]["restore"] = {"ok": True, "diffs": []}
    assert bench_cli.report_text(doc).startswith("IgorLM bench run"), "an exact restore"


def tc14_tmc2_a_wrong_model_refuses_before_the_first_task_and_the_restore_is_printed():
    """LM Studio is a closed port here, so the probe cannot read the model (EC-2: `lms` is
    never run): the identity check refuses with "could not read" before any task, the session
    still ends, and its failed restore is printed first."""
    restore = {"ok": False, "diffs": ["models.json: changed"]}
    with stand_in(restore=restore) as d, home() as (tree, out, err):
        rc = bench_cli.main(["--profile", ENTRY, "--target", "staged", "--tools", "locate",
                             "--yes"])
        actions = d.actions()
        runs = bench_run.RunStore(os.path.join(tree, ".local", "state", "igorlm")).index()
    text = err.getvalue()
    assert rc == 2 and ENTRY in text, (rc, text, out.getvalue())
    assert actions[0] == "begin" and actions[-1] == "end", actions
    assert "models.json: changed" in text, text
    assert text.lower().index("restore") < text.index("could not read"), text
    assert "no model LM Studio reports as loaded" not in text, text
    assert runs == [], f"no task ran and no run was saved: {runs}"


def tc_resume_of_a_profile_run_keeps_its_entry():
    with home() as (tree, _out, _err):
        store = bench_run.RunStore(os.path.join(tree, ".local", "state", "igorlm"))
        doc = _stored_run(tree)
        doc.update(target="staged", finished_at=None,
                   session={"id": "job1", "requested": ENTRY, "swapped": True})
        store.save(doc)
        args = bench_cli.parse_args(["--resume", doc["run_id"]])
        bench_cli._from_saved(store, args)
        assert (args.profile, args.target) == (ENTRY, "staged"), (args.profile, args.target)
        os.environ["IGORLM_CATALOG_FILE"] = _catalog_with(
            tree, id="other-chat", load={"context_length": 65536})
        try:
            other = bench_cli.parse_args(["--resume", doc["run_id"], "--profile", "other-chat"])
            bench_cli._from_saved(store, other)
        except bench_cli.Refused as e:
            assert ENTRY in str(e) and "other-chat" in str(e), e
        else:
            raise AssertionError("a profile run resumed under another entry")
        finally:
            os.environ.pop("IGORLM_CATALOG_FILE", None)


def tc16_session_status_and_end():
    rec = _record()            # one stamp: the expected HH:MM must come from the served record
    with stand_in(record=rec) as d, home() as (_, out, _err):
        assert bench_cli.main(["session", "status"]) == 0
        status = out.getvalue()
        out.truncate(0)
        out.seek(0)
        assert bench_cli.main(["session", "end"]) == 0
        ended = out.getvalue()
        ends = d.posts("end")
    hhmm = time.strftime("%H:%M", time.localtime(rec["ends_by"]))
    assert f"benchmark session: {ENTRY}, ends by" in status and hhmm in status, status
    assert ends and ends[0]["body"]["session"] == "job1", ends
    assert "restore" in ended.lower() and "ok" in ended.lower(), ended
    bad = {"ok": False, "diffs": ["models.json: changed"]}
    with stand_in(record=_record(), restore=bad), home() as (_, out, _err):
        assert bench_cli.main(["session", "end"]) == 1
        assert "models.json: changed" in out.getvalue(), out.getvalue()
    with stand_in(), home() as (_, out, _err):
        assert bench_cli.main(["session", "status"]) == 0
        assert "no benchmark session" in out.getvalue(), out.getvalue()
        assert bench_cli.main(["session", "end"]) == 0
        assert "no benchmark session" in out.getvalue(), out.getvalue()
    with stand_in(route=False), home() as (_, _out, err):
        assert bench_cli.main(["session", "status"]) == 2
        assert "update first" in err.getvalue(), err.getvalue()


def tmc2_h1_an_interrupt_during_the_end_resends_it_and_is_recorded():
    """A second Ctrl-C while the end is in flight (gate H1): the end still reaches the daemon,
    the interrupt is recorded, and the atexit backstop has nothing left to send."""
    def interrupt_then_answer():
        _thread.interrupt_main()               # the main thread is waiting for this answer
        time.sleep(0.3)
    with stand_in(on_end=interrupt_then_answer) as d:
        s = _session(d)
        with s:
            pass
        ends = d.posts("end")
    assert ends, "the end reached the daemon"
    assert s.interrupted, "the interrupt was recorded, not lost"
    assert s._delivered, "nothing is left for the atexit backstop"


def tmc2_m5_a_refused_end_does_not_wait():
    why = "no such benchmark session is running here"
    with stand_in(end_refused=why) as d:
        s = _session(d)
        started = time.monotonic()
        with s:
            pass
        took = time.monotonic() - started
        gets = [c for c in d.calls if c["method"] == "GET" and c["path"] == ROUTE]
    assert took < 5 and len(gets) <= 3, (took, len(gets))
    assert s.final is None and why in (s.note or ""), s.note


def tmc2_m3_the_run_stops_before_the_sessions_maximum():
    soon = dict(_record(), ends_by=time.time() + 0.3)
    lost = []
    with stand_in(after_begin=soon, renew_s=0.1) as d:
        s = _session(d, lost)
        with s:
            deadline = time.monotonic() + 3
            while not lost and time.monotonic() < deadline:
                time.sleep(0.02)
        actions = d.actions()
    assert lost and "maximum length" in lost[0], lost
    assert actions.count("end") == 1, actions


LOST_CHILD = """
import sys
sys.path.insert(0, sys.argv[1])
from igorlm import bench_cli
sys.exit(bench_cli.main(["--profile", sys.argv[2], "--target", "staged", "--tools", "locate",
                         "--yes"]))
"""


def tmc2_m4_a_lost_lease_stops_the_cli_run_as_interrupted():
    """The production on_lost chain through bench_cli: SIGTERM to itself, KeyboardInterrupt
    from _interruptible(), exit 130 with the lost reason, and the session ended once."""
    why = "the benchmark session is restoring: it ended and is being restored"
    waiting = _record("waiting-idle", ready=False)       # the CLI is still waiting for X
    tree = fx.fake_home()
    try:
        with stand_in(renew_refused=why, renew_s=0.05, after_begin=waiting, lapse=False) as d:
            env = dict(os.environ, **fx.home_vars(tree), IGORLM_DAEMON_PORT=str(d.port))
            r = subprocess.run([sys.executable, "-c", LOST_CHILD, fx.ROOT, ENTRY], env=env,
                               capture_output=True, text=True, timeout=120)
            actions = d.actions()
    finally:
        fx.rmtree(tree)
    assert r.returncode == bench_cli.EXIT_INTERRUPTED, (r.returncode, r.stderr[-1500:])
    assert why in r.stderr and "interrupted" in r.stderr, r.stderr[-1500:]
    assert actions.count("end") == 1, actions


def tc14_m1_a_resumed_runs_earlier_session_is_kept():
    first = {"id": "job1", "requested": ENTRY, "swapped": True, "identifier": IDENT,
             "restore": {"ok": False, "diffs": ["models.json: changed"]}}
    second = {"id": "job2", "requested": ENTRY, "swapped": True, "identifier": IDENT,
              "restore": None}
    doc = {"session": first}
    bench_cli.set_session(doc, second)
    assert doc["session"] == second and doc["earlier_sessions"] == [first], doc
    bench_cli.set_session(doc, dict(second, restore={"ok": True, "diffs": []}))
    assert len(doc["earlier_sessions"]) == 1, "the same session is updated, not appended"
    with home() as (tree, _out, _err):
        run = _stored_run(tree)
    run.update(doc)
    first_line = bench_cli.report_text(run).splitlines()[0]
    assert "models.json: changed" in first_line, first_line


# ---- bug_bench_host_ram_and_dead_session Phase 1 ---------------------------------------------
import dead_run_fixture as drf  # noqa: E402


def _stored_job(tree, doc):
    """A _Job over `doc` stored in the throwaway HOME's run store (as cmd_run holds it)."""
    store = bench_run.RunStore(os.path.join(tree, ".local", "state", "igorlm"))
    store.save(doc)
    return bench_cli._Job(bench_cli.parse_args([]), store, None, [], None, doc)


def rt03_a_dead_run_gets_no_tier_verdict_and_exits_invalid():
    """RT-03 (FR-2, FR-3, FR-5): a89c02's shape (session restore null, 50 stack errors) is
    invalid; settle_footprint still records the footprint, but the run's cap is `invalid`, the
    report prints "INVALID RUN: <reasons>: this run cannot approve a tier or be compared"
    where the Tier line was and never "within budget", and the run's exit code (what cmd_run
    returns through _report) is EXIT_INVALID."""
    from igorlm import bench_probe
    doc = drf.run_a89c02()
    assert bench_run.validity_of(doc)["valid"] is False
    bench_cli.settle_footprint(doc, bench_probe.FootprintReader(None), resumed=False)
    assert doc["cap"]["verdict"] == "within", "the footprint verdict alone says within"
    with home() as (tree, out, _err):
        job = _stored_job(tree, doc)
        rc = bench_cli._report(job, None)
        stored = job.store.load(doc["run_id"])
    printed = out.getvalue()
    assert rc == bench_cli.EXIT_INVALID and rc not in (0, 1, 2, 130), rc
    assert doc["cap"]["verdict"] == "invalid" and doc["cap"]["footprint_peak_mib"] is None, \
        doc["cap"]
    assert doc["sampler"]["footprint"]["footprint_peak_mib"] == 9_812, "the measurement stays"
    assert stored["validity"]["valid"] is False and stored["cap"]["verdict"] == "invalid"
    line = next(x for x in printed.splitlines() if x.startswith("INVALID RUN: "))
    assert line.endswith(": this run cannot approve a tier or be compared"), line
    assert "restore not known" in line and "chat stack went down" in line, line
    assert "within budget" not in printed and "Tier 12 GB" not in printed, printed


def rt03_a_valid_run_still_exits_0_with_its_verdict():
    doc = drf.healthy(drf.run_a89c02())
    with home() as (tree, out, _err):
        rc = bench_cli._report(_stored_job(tree, doc), None)
    assert rc == 0 and "Tier 12 GB: within budget" in out.getvalue(), out.getvalue()
    assert "INVALID RUN" not in out.getvalue() and doc["validity"] == {"valid": True,
                                                                         "reasons": []}


def ec10_report_of_an_old_invalid_run_shows_the_banner_and_does_not_refuse():
    """EC-10 / EC-9: `bench report` of a stored invalid run (76259c's shape, cap "within" in the
    file) prints it with the INVALID RUN line instead of the tier verdict and exits 0 (reports
    are for inspection); the file is not rewritten."""
    doc = drf.run_76259c()
    with home() as (tree, out, _err):
        _stored_job(tree, doc)
        rc = bench_cli.main(["report", doc["run_id"]])
        stored = bench_run.RunStore(os.path.join(tree, ".local", "state", "igorlm")).load(
            doc["run_id"])
    assert rc == 0 and "INVALID RUN: " in out.getvalue() and "exp-04" in out.getvalue()
    assert "within budget" not in out.getvalue(), out.getvalue()
    assert "validity" not in stored and stored["cap"]["verdict"] == "within", "not rewritten"


def fr4_bench_list_marks_invalid_runs():
    """FR-4: `bench list` shows an invalid run as invalid (an old index entry without the flag
    is judged from its run file)."""
    dead, good = drf.run_a89c02(), drf.healthy(drf.run_76259c())
    with home() as (tree, out, _err):
        _stored_job(tree, good)
        store = _stored_job(tree, dead).store
        with open(store.index_path, encoding="utf-8") as f:
            index = json.load(f)
        for e in index["runs"]:
            e.pop("valid", None)                      # an index written before Phase 1
        with open(store.index_path, "w", encoding="utf-8") as f:
            json.dump(index, f)
        rc = bench_cli.main(["list"])
    rows = {line.split()[0]: line for line in out.getvalue().splitlines()}
    assert rc == 0 and "INVALID" in rows[dead["run_id"]], rows
    assert "INVALID" not in rows[good["run_id"]], rows


def fr4_compare_of_an_invalid_run_refuses_naming_it():
    """FR-4 / RT-05 (CLI half): `bench compare <valid> <invalid>` exits 2 naming the invalid
    run and why."""
    with home() as (tree, _out, err):
        a, b = _compare_pair(tree)
        b["session"] = {"id": "job9", "swapped": True, "identifier": IDENT, "restore": None}
        bench_run.RunStore(os.path.join(tree, ".local", "state", "igorlm")).save(b)
        rc = bench_cli.main(["compare", a["run_id"], b["run_id"]])
    assert rc == 2 and b["run_id"] in err.getvalue() and "invalid" in err.getvalue(), \
        err.getvalue()
    assert "restore not known" in err.getvalue(), err.getvalue()


def rt07_a_swapped_session_whose_restore_could_not_run_says_so():
    """RT-07 (FR-6): swapped, the end `failed` with PS_UNKNOWN and no restore: the line says the
    restore could not run and names the identifier; never "before anything was swapped"."""
    session = bsc.Session(settings_client.Client(fx.closed_port()), ENTRY, "full")
    session.swapped, session.identifier = True, IDENT
    session.final = {"state": "failed", "error": drf.PS_UNKNOWN, "restore": None}
    line = bench_cli._session_outcome(session)
    assert "restore could not run" in line and IDENT in line and drf.PS_UNKNOWN in line, line
    assert "before anything was swapped" not in line, line
    assert "bench session status" in line, line


def _tm1_stage(port):
    """TM-1's host inside the CLI flow (RTM-01): instead of staging, the REAL bench_run.Runner
    runs the job's tasks through TM-1's CannedPort in a thread (tests/test_bench_run.py's
    ThreadLauncher) over the fixture corpus, with the CLI's own sampler and progress."""
    import tempfile
    import test_bench_run as trun

    def stage_and_run(job, _chat, sampler):
        tmp = tempfile.mkdtemp(prefix="bench-cli-tm1-")
        try:
            ws = bench_run.Workspace(corpus=fx.FIXTURE, work=os.path.join(tmp, "work"),
                                     root=tmp)
            bench_run.Runner(job.store, trun.ThreadLauncher(port, ws), job.grade, ws,
                             sampler=sampler, progress=print).run(job.doc, job.tasks)
        finally:
            fx.rmtree(tmp)
    return stage_and_run


def rtm01_a_dead_session_end_to_end_is_an_invalid_run():
    """RTM-01 (APPROVED by the user 2026-11-27, plan § User decisions: extends TM-C2).
    `bench --profile X --tier 12` as _profile_run drives it: TM-C2's daemon stand-in answers
    begin and renew normally and, scripted for this test, answers the end `state: failed,
    error: PS_UNKNOWN, restore: null`; collect's `ps` reader is RTM-1's captured rows (as
    RTM-2/TM-2 run it); TM-1's CannedPort answers 5 tasks, then StackDown. The run stops after
    3 stack errors, the end line is FR-6's, the report says INVALID RUN and the return is
    EXIT_INVALID."""
    import test_bench_run as trun
    from igorlm import bench_probe
    begin = (202, {"swapped": True, "session_id": "job1", "state": "waiting-idle",
                   "identifier": SRV, "lease_s": 600, "renew_s": 0.2, "max_s": 3600,
                   "idle_wait_s": 1800})
    runner = _ps_fixture_runner([])
    with stand_in(begin=begin, after_begin=dict(_record(), identifier=SRV),
                  end_failed=drf.PS_UNKNOWN) as d, home() as (tree, out, err):
        job = _tier_job(tree, 12)
        job.tasks = trun._locate_tasks(12)
        ws = bench_run.Workspace(corpus=fx.FIXTURE, work="", root="")
        job.stage = _tm1_stage(trun.CannedPort(trun._answers(ws, ["ok"] * 5 + ["down"] * 7)))
        session = _session(d)
        rc = bench_cli._guarded(job, lambda: bench_cli._in_session(
            job, session, bsc.resolve(ENTRY),
            ps_reader=lambda lm: bench_probe.read_ps(lm, True, runner=runner)))
        bench_cli._close_session(job, session)
        rc = rc if rc is not None else bench_cli._report(job, None)
        stored = job.store.load(job.doc["run_id"])
        actions = d.actions()
    assert actions[0] == "begin" and actions[-1] == "end", actions
    assert rc == bench_cli.EXIT_INVALID, (rc, err.getvalue())
    assert "restore could not run" in err.getvalue() and SRV in err.getvalue(), err.getvalue()
    assert "before anything was swapped" not in err.getvalue()
    assert "INVALID RUN: " in out.getvalue() and "Tier 12 GB" not in out.getvalue()
    assert len(stored["tasks"]) == 8 and stored["aborted"]["at_task"] == "dead-06", stored
    assert stored["cap"]["verdict"] == "invalid" and stored["validity"]["valid"] is False
    assert stored["session"]["restore"] is None and stored["session"]["error"] == drf.PS_UNKNOWN


# ---- bug_bench_host_ram_and_dead_session Phase 2: the override and the host record (OD-6) ------
def od6_host_memory_check_off_needs_profile():
    """OD-6: --host-memory-check is on by default; off without --profile is refused before the
    daemon is asked (only a session's begin checks host memory)."""
    assert bench_cli.parse_args([]).host_memory_check == "on"
    with stand_in() as d, home() as (_, _out, err):
        rc = bench_cli.main(["--host-memory-check", "off", "--target", "staged", "--yes"])
        calls = list(d.calls)
    assert rc == 2 and "--host-memory-check off" in err.getvalue() and \
        "--profile" in err.getvalue(), err.getvalue()
    assert calls == [], calls


def od6_host_memory_check_off_is_sent_recorded_and_unofficial():
    """OD-6 through TM-C2's stand-in and the ticking stage (the TM-2/RTM-2 pattern): the begin
    body carries host_check false (a default begin carries no such key), the run file records
    host_memory_check "off", and the report prints the host memory line, the check's fact
    line and "host memory check off" among the unofficial reasons."""
    from igorlm import bench_probe
    begin = (202, {"swapped": True, "session_id": "job1", "state": "waiting-idle",
                   "identifier": SRV, "lease_s": 600, "renew_s": 0.2, "max_s": 3600,
                   "idle_wait_s": 1800})
    runner = _ps_fixture_runner([])
    with stand_in(begin=begin, after_begin=dict(_record(), identifier=SRV)) as d, \
            home() as (tree, out, _err):
        job = _tier_job(tree, 12, "--host-memory-check", "off")
        job.stage = _ticking_stage(2)
        session = bench_cli._session_for(job, ENTRY)
        session.poll_s = 0.02
        bench_cli._in_session(job, session, bsc.resolve(ENTRY),
                              ps_reader=lambda lm: bench_probe.read_ps(lm, True, runner=runner))
        bench_cli._close_session(job, session)
        bench_cli._report(job, None)
        stored = job.store.load(job.doc["run_id"])
        body = d.posts("begin")[0]["body"]
        printed = out.getvalue()
    assert body.get("host_check") is False, body
    assert stored["host_memory_check"] == "off", stored.get("host_memory_check")
    assert "host memory check off" in printed.split("unofficial: ", 1)[1].splitlines()[0]
    assert "Host memory check: off (--host-memory-check off)" in printed, printed
    assert "Host memory: engine RSS peak" in printed, printed
    assert set(stored["sampler"]["host"]) >= {"engine_rss_peak_mib", "swap_free_min_mib"}
    assert stored["sampler"]["host"]["engine_scope"] == "model", stored["sampler"]["host"]
    detail = f"{SRV} is already loaded at {ENTRY}'s pins: no session is needed"
    with stand_in(begin=(200, {"swapped": False, "session_id": None, "identifier": SRV,
                               "detail": detail})) as d, home() as (tree, _out, _err):
        with bench_cli._session_for(_tier_job(tree, 12), ENTRY):
            pass
        body = d.posts("begin")[0]["body"]
    assert "host_check" not in body, f"a default begin is unchanged: {body}"


def t_a_stdin_at_nothing_is_not_a_terminal_for_the_swap_question():
    """--profile without --yes asks "Go ahead?" only at a terminal. A stdin at the null device
    is not one on either system (on Windows its isatty() is True, which is why the check goes
    through hostos.terminal.interactive): the run is refused naming --yes, nothing is asked."""
    import argparse
    real = sys.stdin
    with open(os.devnull, "r") as nothing:
        sys.stdin = nothing
        try:
            try:
                bench_cli._confirm_swap(argparse.Namespace(yes=False))
            except bench_cli.Refused as e:
                refused = str(e)
            else:
                refused = None
        finally:
            sys.stdin = real
    assert refused is not None and "--yes" in refused, refused


if __name__ == "__main__":
    fx.run([t_a_stdin_at_nothing_is_not_a_terminal_for_the_swap_question,
rt03_a_dead_run_gets_no_tier_verdict_and_exits_invalid,
            od6_host_memory_check_off_needs_profile,
            od6_host_memory_check_off_is_sent_recorded_and_unofficial,
            rt03_a_valid_run_still_exits_0_with_its_verdict,
            ec10_report_of_an_old_invalid_run_shows_the_banner_and_does_not_refuse,
            fr4_bench_list_marks_invalid_runs,
            fr4_compare_of_an_invalid_run_refuses_naming_it,
            rt07_a_swapped_session_whose_restore_could_not_run_says_so,
            rtm01_a_dead_session_end_to_end_is_an_invalid_run,
            t10_the_defaults_are_a_quick_live_public_run, t10_quick_and_full_together_are_refused,
            t10_resume_of_an_unknown_run_refuses_before_anything_runs,
            t10_the_heldout_split_without_its_location_refuses,
            t_profile_refuses_with_a_plain_reason,
            t_score_prints_the_aggregates_of_a_stored_run,
            t_report_has_every_section_and_says_quick_is_indicative,
            t_list_shows_runs_newest_first, t_igorlmctl_dispatches_bench_to_bench_cli,
            t_bench_corpus_passes_through_to_bench_corpus_cli,
            t_bench_judge_goes_to_bench_judge_main,
            t_run_judge_refuses_before_any_task_without_sdk_or_credentials,
            t_a_judged_run_records_its_verdicts_through_the_tm2_stand_in,
            t_a_second_signal_during_teardown_is_ignored,
            rt_h7_ec7_a_guard_trip_and_a_lease_loss_record_the_first_cause_only,
            t_a_judge_failure_after_the_run_leaves_it_saved_unjudged,
            t_resume_of_a_judged_run_needs_judge_and_batch_needs_judge,
            tc5_compare_needs_two_known_runs, tc5_compare_prints_a_table_and_byte_identical_json,
            tc5_a_refused_comparison_exits_2_with_the_reason,
            rt_c1_compare_emits_through_the_shared_path_with_its_own_prefix,
            tc5_deterministic_compares_a_judged_run_with_an_unjudged_one,
            tmc2_the_lease_is_renewed_on_its_cadence_and_ended_once,
            tc14_the_session_block_has_its_shape,
            tmk_begin_hands_the_other_callers_notice_over_before_the_wait,
            tmk_the_restore_line_names_contention_without_failing,
            tmc2_end_is_called_on_a_run_error_and_on_keyboard_interrupt,
            tmc2_end_is_called_on_sigterm,
            tmc2_ec_c13_a_refused_renew_stops_the_run_as_lost,
            tmc2_no_swap_needs_no_lease,
            tmc2_a_refused_begin_is_shown_word_for_word,
            tc_ec_c14_an_older_daemon_refuses_with_the_update_hint,
            tc17_profile_refusals_before_anything_is_asked,
            tc17_an_unpinned_candidate_is_refused_naming_its_fields,
            tc17_an_approved_profile_id_names_its_entry,
            tc14_identity_must_be_the_requested_entry,
            rt4_an_unread_probe_is_not_reported_as_nothing_loaded,
            rt4_the_report_keeps_unknown_absent_and_outside_the_catalog_apart,
            rtm2_a_profile_run_reaches_its_first_task_on_the_real_ps_rows,
            rt_h5_the_sessions_model_file_is_the_entry_pin_the_probe_named,
            tc14_a_failed_restore_is_the_reports_first_line,
            tc14_tmc2_a_wrong_model_refuses_before_the_first_task_and_the_restore_is_printed,
            tc_resume_of_a_profile_run_keeps_its_entry,
            tc16_session_status_and_end,
            tmc2_h1_an_interrupt_during_the_end_resends_it_and_is_recorded,
            tmc2_m5_a_refused_end_does_not_wait,
            tmc2_m3_the_run_stops_before_the_sessions_maximum,
            tmc2_m4_a_lost_lease_stops_the_cli_run_as_interrupted,
            tc14_m1_a_resumed_runs_earlier_session_is_kept,
            tv4_tier_arguments_are_checked_before_anything_runs,
            tm2_a_tier_run_records_its_cap_and_prints_the_verdict,
            rt4_a_run_without_a_tier_compares_with_0_9_6_runs,
            ec1_a_tier_run_without_nvidia_smi_is_unmeasured_end_to_end,
            h1_a_resumed_tier_run_is_unmeasured,
            rt_the_worker_runs_under_this_checkouts_venv_on_this_system])
