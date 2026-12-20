#!/usr/bin/env python3
"""Tests for igorlm/bench_run.py: tool execution, the run file and resume
(feature_igorlm_bench Task 2.2, FR-6, FR-11; T-14, TM-1, EC-6, EC-12, EC-23).

  * T-14: the run file is written atomically under <state>/bench/runs/, the index lists it,
    an unknown run id refuses, a resume on another commit or fingerprint refuses (EC-12);
  * argument resolution: path arguments land under the staged corpus copy, `{corpus}` in a
    script is the staged root, a draft's out_path lands under the stage's work dir and one that
    escapes it is a corpus error, never a model failure (EC-23); a commit_message task gets a
    throwaway git repo with its base committed and its patch staged; answers are stored with
    corpus paths relative ({corpus}/...), never absolute;
  * TM-1 (APPROVED by the user 2026-11-22, plan § User decisions): **the runner end to end
    with a canned tool port**. What is mocked: the in-process tool functions (server.locate,
    server.digest, ...), replaced by CannedPort, which returns fixed answers and fixed ledger
    rows, hosted in a thread instead of a worker process. Why: a real run needs a loaded LLM
    and the suite must run on hosts with none. Behaviour simulated: a passing answer, a
    failing one, an IGORLM ERROR, a timeout (EC-6: the runner abandons the call, records a
    timeout and starts a fresh worker for the rest), a tool that is "not run" (EC-1), and a
    draft that writes its output file. The grader, the run file, resume and relaunch logic are
    the real ones, and so is the grader (bench_grade, Phase 1).
  * bug_bench_host_ram_and_dead_session Phase 2: RT-09 the mid-run memory guard stops a run
    inside its current task within 5 s of the trigger (FR-7, NFR-2), through TM-1;
  * bug_bench_guard_stall_without_shortage: RTM-01 (APPROVED 2026-11-29, reusing only TM-1
    exactly as RT-09 does) a PSI stall with memory not short does not stop the run, which stays
    valid, records the warning and prints one `warning:` progress line (FR-7, OD-4 (a));
  * feature_shared_lmstudio_keeper room check (user decision 2026-11-26): T-R4 runs_of_model()
    yields the stored runs of a model file newest first from the index, skipping a run file
    that is gone or is not JSON;
  * feature_vram_tiers: T-4 a --tier run carries an unmeasured cap block and the tier is in
    its fingerprint, a run without one keeps 0.9.6's fingerprint (RT-4); EC-4 a resume under
    another tier is refused naming both.

Run: python3 tests/test_bench_run.py
"""
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from igorlm import bench_run as br  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402

FACTS = {"igorlm": {"commit": "a" * 40, "dirty": False},
         "hardware": {"os": "linux", "gpus": [{"name": "GPU", "vram_mib": 16380}],
                      "accelerator": "cuda", "gpu_class": None},
         "lmstudio": {"version": None, "runtime": None},
         "model": {"entry_id": None, "file": "m.gguf", "size": 1, "sha256": "b" * 64},
         "profile": {"id": None, "status": "no approved profile", "settings": None,
                     "settings_sha256": None}}


def _doc(store, mode="quick"):
    return br.new_run(store, mode=mode, target="live", corpus=fx.fixture_info(), facts=FACTS)


# ---- T-14 -----------------------------------------------------------------------------------

def t14_the_run_file_is_atomic_and_indexed():
    with tempfile.TemporaryDirectory() as state:
        store = br.RunStore(state)
        doc = _doc(store)
        store.save(doc)
        path = os.path.join(state, "bench", "runs", doc["run_id"] + ".json")
        assert store.path(doc["run_id"]) == path and os.path.isfile(path)
        assert store.load(doc["run_id"]) == doc
        assert [e["run_id"] for e in store.index()] == [doc["run_id"]]
        doc["tasks"].append({"id": "x"})
        store.save(doc)
        assert len(store.index()) == 1 and store.index()[0]["tasks_done"] == 1, store.index()
        doc["tasks"].append({"id": object()})            # not JSON: the save must fail whole
        try:
            store.save(doc)
        except TypeError:
            pass
        else:
            raise AssertionError("an unserialisable run was saved")
        assert len(store.load(doc["run_id"])["tasks"]) == 1, "the previous file survives"
        leftovers = [n for n in os.listdir(os.path.dirname(path))
                     if not n.endswith((".json", ".bak"))]
        assert not leftovers, leftovers


def t14_run_ids_are_a_utc_stamp_plus_six_hex():
    with tempfile.TemporaryDirectory() as state:
        rid = br.RunStore(state).new_id()
        stamp, _, tail = rid.partition("-")
        assert len(stamp) == 16 and stamp.endswith("Z") and "T" in stamp, rid
        assert len(tail) == 6 and int(tail, 16) >= 0, rid


def t14_an_unknown_run_id_refuses():
    with tempfile.TemporaryDirectory() as state:
        for bad in ("20990101T000000Z-abcdef", "../../etc/passwd", ""):
            try:
                br.RunStore(state).load(bad)
            except br.UnknownRun as e:
                assert "no bench run" in str(e), str(e)
            else:
                raise AssertionError(f"{bad!r} loaded")


def t14_a_resume_on_another_commit_or_fingerprint_refuses():
    with tempfile.TemporaryDirectory() as state:
        store = br.RunStore(state)
        saved = _doc(store)
        fresh = _doc(store)
        assert br.resume_problems(saved, fresh) == []
        other = dict(fresh, igorlm={"commit": "c" * 40, "dirty": False})
        assert any("commit" in p for p in br.resume_problems(saved, other))
        moved = _doc(store)
        moved["model"] = dict(FACTS["model"], sha256="d" * 64)
        moved["fingerprint"] = br.fingerprint(moved)
        assert any("fingerprint" in p for p in br.resume_problems(saved, moved))
        done = dict(saved, finished_at="2026-11-22T11:00:00Z")
        assert any("finished" in p for p in br.resume_problems(done, fresh))


# ---- feature_vram_tiers Task 1.2: the tier in the run and its fingerprint ---------------------
OLD_KEYS = (("hardware", "gpus"), ("hardware", "accelerator"), ("hardware", "gpu_class"),
            ("model", "file"), ("model", "sha256"), ("profile", "id"),
            ("profile", "settings_sha256"), ("corpus", "sha256"), ("corpus", "split"),
            ("mode",), ("target",))


def _old_fingerprint(run):
    """0.9.6's fingerprint, spelled out (the RT-4 reference)."""
    def pick(path):
        value = run
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        return value
    import hashlib
    blob = json.dumps([pick(p) for p in OLD_KEYS], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def tv4_the_tier_is_part_of_the_fingerprint():
    """T-4 (bench_run half): a --tier run carries an unmeasured cap block from the start and
    two runs differing only in the tier fingerprint differently; a run without a tier has no
    cap block and keeps 0.9.6's fingerprint byte for byte (RT-4, NFR-5)."""
    with tempfile.TemporaryDirectory() as state:
        store = br.RunStore(state)
        plain = _doc(store)
        assert "cap" not in plain and plain["fingerprint"] == _old_fingerprint(plain)
        t12 = br.new_run(store, mode="quick", target="staged", corpus=fx.fixture_info(),
                         facts=FACTS, tier=12)
        t8 = br.new_run(store, mode="quick", target="staged", corpus=fx.fixture_info(),
                        facts=FACTS, tier=8)
        assert t12["cap"]["tier_gb"] == 12 and t12["cap"]["verdict"] == "unmeasured", t12["cap"]
        assert t12["cap"]["budget_mib"] == 10_649
        assert t12["fingerprint"] != t8["fingerprint"]
        untiered = br.new_run(store, mode="quick", target="staged", corpus=fx.fixture_info(),
                              facts=FACTS)
        assert t12["fingerprint"] != untiered["fingerprint"]


def ec4_a_resume_with_another_tier_names_both():
    """EC-4: --resume of a tier run with another --tier is refused by the fingerprint, and the
    refusal names both tiers."""
    with tempfile.TemporaryDirectory() as state:
        store = br.RunStore(state)
        saved = br.new_run(store, mode="quick", target="staged", corpus=fx.fixture_info(),
                           facts=FACTS, tier=12)
        same = br.new_run(store, mode="quick", target="staged", corpus=fx.fixture_info(),
                          facts=FACTS, tier=12)
        assert br.resume_problems(saved, same) == []
        for other in (8, None):
            fresh = br.new_run(store, mode="quick", target="staged",
                               corpus=fx.fixture_info(), facts=FACTS, tier=other)
            problems = br.resume_problems(saved, fresh)
            text = "; ".join(problems)
            assert len(problems) == 1 and "12 GB" in text \
                and ("8 GB" if other else "no tier") in text, problems
        moved = br.new_run(store, mode="full", target="staged", corpus=fx.fixture_info(),
                           facts=FACTS, tier=8)
        both = br.resume_problems(saved, moved)
        assert len(both) == 2 and "8 GB" in both[0] and "fingerprint" in both[1], both


# ---- argument resolution --------------------------------------------------------------------

def _ws(tmp):
    return br.Workspace(corpus=fx.FIXTURE, work=os.path.join(tmp, "work"), root=tmp)


ESCAPE = {"id": "run-dra-2", "tool": "draft", "size_class": "S",
          "args": {"instruction": "Escape the stage.", "out_path": "../../escape.json"},
          "checks": [{"kind": "file_parses", "format": "json", "keys": ["name"]}]}


def _task(tid):
    """A fixture task; run-dra-2 is built here (an escaping out_path the loader would refuse)."""
    if tid == ESCAPE["id"]:
        return dict(ESCAPE)
    return next(t for t in fx.fixture_tasks() if t["id"] == tid)


def t_path_arguments_resolve_under_the_staged_corpus():
    with tempfile.TemporaryDirectory() as tmp:
        ws = _ws(tmp)
        kw = br.prepare_task(_task("run-dig-1"), ws)
        assert kw["paths"] == [os.path.join(fx.FIXTURE, "sources", "notes.py")], kw
        kw = br.prepare_task(_task("run-rad-1"), ws)
        # a script is bash's: the corpus root as a Unix tool is given a path
        assert kw["script"] == f"python3 {hosttools.slashed(fx.FIXTURE)}/scripts/count.py", kw
        kw = br.prepare_task(_task("run-clw-1"), ws)
        assert kw["target"] == os.path.join(fx.FIXTURE, "sources") and kw["subject"], kw
        kw = br.prepare_task(_task("run-dra-1"), ws)
        assert kw["out_path"] == os.path.join(ws.work, "run-dra-1", "out", "config.json"), kw
        assert kw["context_paths"] == [os.path.join(fx.FIXTURE, "sources", "notes.py")]
        assert os.path.isdir(os.path.dirname(kw["out_path"]))


def t_an_out_path_escaping_the_stage_is_a_corpus_error():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            br.prepare_task(_task("run-dra-2"), _ws(tmp))
        except br.CorpusTaskError as e:
            assert "out_path" in str(e), str(e)
        else:
            raise AssertionError("EC-23: an escaping out_path was accepted")
        bad = dict(_task("run-dig-1"), args={"paths": ["../../etc/passwd"], "question": "q"})
        try:
            br.prepare_task(bad, _ws(tmp))
        except br.CorpusTaskError as e:
            assert "paths" in str(e)
        else:
            raise AssertionError("a path outside the corpus was accepted")


def t_a_commit_message_task_gets_a_repo_with_its_patch_staged():
    with tempfile.TemporaryDirectory() as tmp:
        kw = br.prepare_task(_task("run-com-1"), _ws(tmp))
        repo = kw["repo_path"]
        assert repo.startswith(tmp) and kw["staged"] is True, kw
        staged = subprocess.run(["git", "-C", repo, "diff", "--cached", "--name-only"],
                                capture_output=True, text=True).stdout.split()
        assert staged == ["greet.py"], staged
        tracked = subprocess.run(["git", "-C", repo, "ls-files"], capture_output=True,
                                 text=True).stdout.split()
        assert sorted(tracked) == ["greet.py", "hello.py"], tracked
        log = subprocess.run(["git", "-C", repo, "log", "--oneline"], capture_output=True,
                             text=True).stdout.strip().splitlines()
        assert len(log) == 1, "the base is the one commit; the patch is staged on top"


def t_answers_are_stored_with_relative_corpus_paths():
    ws = br.Workspace(corpus="/tmp/st-x/corpus", work="/tmp/st-x/work", root="/tmp/st-x")
    text = "/tmp/st-x/corpus/sources/notes.py:3-4 and /tmp/st-x/work/run-dra-1/out/c.json"
    want = "{corpus}/sources/notes.py:3-4 and {stage}/work/run-dra-1/out/c.json"
    assert br.relativize(text, ws) == want, br.relativize(text, ws)
    with tempfile.TemporaryDirectory() as tmp:        # a real stage path, as this system
        ws = _ws(tmp)                                 # and as a script spell it
        work = os.path.join(ws.work, "run-dra-1", "out", "c.json")
        text = (f"{os.path.join(ws.corpus, 'sources', 'notes.py')}:3-4 and {work}; "
                f"python3 {hosttools.slashed(ws.corpus)}/scripts/count.py")
        want = ("{corpus}/sources/notes.py:3-4 and {stage}/work/run-dra-1/out/c.json; "
                "python3 {corpus}/scripts/count.py")
        assert br.relativize(text, ws) == want, br.relativize(text, ws)
        # and as bash prints a folder (`pwd`): a drive path is /c/... in Git for Windows
        printed = hosttools.slashed(ws.work)
        if printed[1:3] == ":/":
            printed = f"/{printed[0].lower()}{printed[2:]}"
        assert br.relativize(f"{printed}\n", ws) == "{stage}/work\n", br.relativize(printed, ws)


def t_the_path_argument_names_match_bench_corpus():
    from igorlm import bench_corpus
    assert br.PATH_ARGS == bench_corpus.PATH_ARGS and br.OUT_ARGS == bench_corpus.OUT_ARGS
    assert br.SCRIPT_TOKEN == bench_corpus.SCRIPT_TOKEN


def t_an_abandoned_call_of_ours_is_not_counted_as_contention():
    from igorlm import bench_probe
    clock, inflight = iter([1.0, 2.0, 3.0, 4.0]), iter([2, 2, 1, 1])
    s = bench_probe.Sampler({"inflight": lambda: next(inflight)}, clock=lambda: next(clock))
    with tempfile.TemporaryDirectory() as tmp:
        r = br.Runner(br.RunStore(tmp), None, None, _ws(tmp), sampler=s, own_inflight=1)
        r._orphans, r._orphan_since = 1, 0.5          # a timeout abandoned a call at 0.5
        r._windows = [(1.5, 2.5)]
        s.sample_once()                               # t=1: 2 in flight, none of ours running
        s.sample_once()                               # t=2: ours + the abandoned one
        assert r.own_in_flight() == 2 and not s.contended(1.5, 2.5, r.own_in_flight())
        r._windows.append((2.5, 3.5))
        s.sample_once()                               # t=3: only ours: the abandoned one ended
        assert r.own_in_flight() == 1, "the abandoned call is gone once a sample shows it"
        s.sample_once()
        assert not s.contended(3.5, 4.5, r.own_in_flight())


# ---- TM-1 -----------------------------------------------------------------------------------

def _row(tool, ok=True, ms=1200, src=4096, ret=200, completion=60):
    return {"tool": tool, "ok": ok, "ms": ms, "source_bytes": src, "returned_chars": ret,
            "est_claude_tokens_avoided": src // 4 - ret // 4, "prompt_tokens": 900,
            "completion_tokens": completion, "paths": ["/abs/never/stored"]}


class CannedPort:
    """TM-1 (APPROVED 2026-11-22): fixed answers and ledger rows in place of server.* tools."""

    def __init__(self, script, not_run=None, budget_s=0.4):
        self.script, self.not_run, self.budget = script, dict(not_run or {}), budget_s
        self.calls, self.prepared = [], []

    def prepare(self, tool, kwargs):
        self.prepared.append(tool)
        return self.not_run.get(tool)

    def budget_s(self, tool, kwargs):
        return self.budget

    def call(self, tool, kwargs):
        self.calls.append(tool)
        answer, row, sleep, out = self.script[tool, self.calls.count(tool)]
        time.sleep(sleep)
        if out is not None:
            with open(kwargs["out_path"], "w") as f:
                f.write(out)
        return answer, row


class ThreadLauncher:
    """TM-1's host: the real worker_loop in a thread with the canned port. kill() abandons
    the thread (its later events are dropped), as killing a worker process would."""

    def __init__(self, port, ws):
        self.port, self.ws, self.launched = port, ws, 0

    def launch(self, tasks):
        self.launched += 1
        return ThreadWorker(self.port, {"tasks": tasks, "workspace": self.ws._asdict()})


class ThreadWorker:
    def __init__(self, port, spec):
        self.q, self.dead = queue.Queue(), threading.Event()
        threading.Thread(target=self._run, args=(port, spec), daemon=True).start()

    def _run(self, port, spec):
        br.worker_loop(spec, port, lambda ev: None if self.dead.is_set() else self.q.put(ev))

    def next_event(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def kill(self):
        self.dead.set()


def _grader():
    return fx.phase1().grade


NOTES = "{corpus}/sources/notes.py"


def _script(ws):
    notes = os.path.join(ws.corpus, "sources", "notes.py")
    return {
        ("locate", 1): (f"{notes}:6-8  restock threshold\n", _row("locate"), 0, None),
        ("locate", 2): (f"{notes}:6-6  wrong place\n", _row("locate"), 0, None),
        ("digest", 1): ("IGORLM ERROR: local stack HTTP 500 — do the work yourself instead.",
                        _row("digest", ok=False, completion=0), 0, None),
        ("digest", 2): ("It adds RETRY_LIMIT, which is 7.", _row("digest", ms=9000), 0, None),
        ("run_and_digest", 1): ("too slow", _row("run_and_digest"), 3.0, None),
        ("draft", 1): ("wrote out/config.json", _row("draft"), 0, '{"name": "bench"}'),
    }


def tm1_the_runner_end_to_end_with_a_canned_tool_port():
    grade = _grader()
    with tempfile.TemporaryDirectory() as tmp:
        ws = br.Workspace(corpus=fx.FIXTURE, work=os.path.join(tmp, "work"), root=tmp)
        port = CannedPort(_script(ws), not_run={"clew_digest": "clew is not installed"})
        launcher = ThreadLauncher(port, ws)
        store = br.RunStore(os.path.join(tmp, "state"))
        doc = _doc(store, mode="full")
        order = ["run-clw-1", "run-rad-1", "run-dig-1", "run-dig-2", "run-dra-1", "run-dra-2",
                 "run-loc-1", "run-loc-2"]
        tasks = [_task(i) for i in order]
        br.Runner(store, launcher, grade, ws).run(doc, tasks)
        saved = store.load(doc["run_id"])
        by_id = {t["id"]: t for t in saved["tasks"]}
        assert by_id["run-loc-1"]["pass"] and not by_id["run-loc-2"]["pass"], by_id
        assert by_id["run-loc-1"]["answer"] == f"{NOTES}:6-8  restock threshold\n"
        assert by_id["run-loc-1"]["claim"] == 4096 // 4 - 200 // 4
        dig = by_id["run-dig-1"]
        assert dig["error"] and not dig["ok"] and not dig["pass"] and not dig["invented"], dig
        assert by_id["run-dig-2"]["pass"] and by_id["run-dig-2"]["ms"] == 9000
        rad = by_id["run-rad-1"]
        assert rad["timeout"] and not rad["pass"] and rad["ms"] is None, rad
        assert by_id["run-dra-1"]["pass"], by_id["run-dra-1"]
        assert by_id["run-dra-1"]["output"] == '{"name": "bench"}'
        assert by_id["run-dra-2"]["corpus_error"] and not by_id["run-dra-2"]["pass"]
        assert "run-clw-1" not in by_id and saved["not_run"] == {
            "clew_digest": "clew is not installed"}, saved["not_run"]
        assert launcher.launched == 2, "a fresh worker after the timeout"
        assert saved["finished_at"], "a complete run is marked finished"
        assert all("pass" in t for t in saved["tasks"]), "every task carries pass (the judge)"
        assert by_id["run-dig-2"]["judged"] and not by_id["run-loc-1"]["judged"], \
            "a task with a rubric is marked judged, for the score"
        assert "/abs/never/stored" not in json.dumps(saved), "no ledger path in the run file"
        assert tmp not in json.dumps(saved["tasks"]), "no absolute stage path in answers"


def tm1_resume_skips_finished_tasks_and_appends_the_rest():
    grade = _grader()
    with tempfile.TemporaryDirectory() as tmp:
        ws = br.Workspace(corpus=fx.FIXTURE, work=os.path.join(tmp, "work"), root=tmp)
        store = br.RunStore(os.path.join(tmp, "state"))
        tasks = fx.fixture_tasks(tools=("locate", "digest"))
        first = CannedPort(_script(ws))
        doc = _doc(store)
        br.Runner(store, ThreadLauncher(first, ws), grade, ws).run(doc, tasks[:2])
        partial = store.load(doc["run_id"])
        partial["finished_at"] = None                 # as an interrupted run leaves it
        store.save(partial)
        assert [t["id"] for t in partial["tasks"]] == ["run-dig-1", "run-dig-2"], partial
        second = CannedPort(_script(ws))
        br.Runner(store, ThreadLauncher(second, ws), grade, ws).run(partial, tasks)
        saved = store.load(doc["run_id"])
        assert [t["id"] for t in saved["tasks"]] == [t["id"] for t in tasks], saved["tasks"]
        assert second.calls == ["locate", "locate"], second.calls
        assert "digest" not in second.prepared, "a finished tool is never set up again"
        assert saved["finished_at"]


# ---- bug_bench_search_clew_checks -----------------------------------------------------------
SHIPPED_0_1 = os.path.join(fx.ROOT, "igorlm", "bench_corpus", "0.1")
SEARCH_TASK = {"id": "srch-x", "tool": "search", "size_class": "S", "args": {},
               "checks": [{"kind": "citations_verified"}]}


def rt_a3_the_search_counts_reach_the_grader_and_the_record():
    """The worker keeps only ROW_FIELDS of a ledger row, and result_record hands the grader
    only SIGNAL_FIELDS: search's hits_cited / hits_unverified must survive both."""
    assert {"hits_cited", "hits_unverified"} <= set(br.SIGNAL_FIELDS), br.SIGNAL_FIELDS
    assert set(br.SIGNAL_FIELDS) <= set(br.ROW_FIELDS), "a signal the worker drops never arrives"
    assert set(fx.phase1().UNVERIFIED_SIGNALS) <= set(br.SIGNAL_FIELDS), "every count graded"
    ws = br.Workspace(corpus="/tmp/st-y/corpus", work="/tmp/st-y/work", root="/tmp/st-y")
    grade = fx.phase1().grade
    answer = "RETRY_LIMIT is set in config.py:3."
    ok_row = {"ok": True, "ms": 900, "hits_cited": 1, "hits_unverified": 0}
    rec = br.result_record(SEARCH_TASK, {"answer": answer, "row": ok_row}, grade, ws)
    assert rec["checks"] == {"citations_verified": "pass"} and rec["pass"], rec
    assert rec["signals"] == {"hits_cited": 1, "hits_unverified": 0}, rec.get("signals")
    bad_row = dict(ok_row, hits_unverified=2)
    rec = br.result_record(SEARCH_TASK, {"answer": answer, "row": bad_row}, grade, ws)
    assert rec["checks"] == {"citations_verified": "fail"}, rec
    assert rec["details"]["citations_verified"] == "2 unverified citation(s)", rec["details"]


def rt_a_a_new_run_records_its_grader_version():
    with tempfile.TemporaryDirectory() as state:
        doc = _doc(br.RunStore(state))
    assert doc["grader_version"] == fx.phase1().GRADER_VERSION, doc


def buc_d2_a_new_run_records_the_clew_and_doxygen_versions():
    """bug_bench_unverified_citations D2: the versions collect() read are in the record; a
    run without them (no clew, no doxygen) records null."""
    with tempfile.TemporaryDirectory() as state:
        store = br.RunStore(state)
        facts = dict(FACTS, clew_version="2.1.0", doxygen_version="1.9.8")
        doc = br.new_run(store, mode="quick", target="live", corpus=fx.fixture_info(),
                         facts=facts)
        bare = _doc(store)
    assert (doc["clew_version"], doc["doxygen_version"]) == ("2.1.0", "1.9.8"), doc
    assert (bare["clew_version"], bare["doxygen_version"]) == (None, None), bare


class _Sandbox:
    """HOME, XDG_STATE_HOME and CLEW_STATE_HOME inside a temp dir for the block (plan § RT:
    no test reads or writes the user's clew registry, state or git config)."""
    KEYS = ("HOME", "XDG_STATE_HOME", "CLEW_STATE_HOME")

    def __enter__(self):
        self.tmp = tempfile.mkdtemp(prefix="bench-run-clew-")
        self.saved = {k: os.environ.get(k) for k in self.KEYS}
        for k in self.KEYS:
            path = os.path.join(self.tmp, k.lower())
            os.makedirs(path)
            os.environ[k] = path
        return self.tmp

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        fx.rmtree(self.tmp)


def _staged_corpus(tmp):
    """A stage's copy of the shipped corpus 0.1, made as bench_stage._build makes it."""
    corpus = os.path.join(tmp, "stage", "corpus")
    shutil.copytree(SHIPPED_0_1, corpus)
    return br.Workspace(corpus=corpus, work=os.path.join(tmp, "stage", "work"),
                        root=os.path.join(tmp, "stage"))


def _git_out(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)


def _marker_above(path):
    """Whether a folder above `path` holds a repository marker. The temp folder lies under
    the user's profile on Windows, and a profile that is itself a git work tree makes clew
    refuse the unmarked copy for another reason than "not a repository"."""
    folder = os.path.dirname(os.path.realpath(path))
    while True:
        if any(os.path.exists(os.path.join(folder, m)) for m in br.CLEW_MARKERS):
            return True
        parent = os.path.dirname(folder)
        if parent == folder:
            return False
        folder = parent


def rt_b1_the_staged_corpus_repo_becomes_a_buildable_git_work_tree():
    from igorlm import clew_state
    with _Sandbox() as tmp:
        ws = _staged_corpus(tmp)
        relay = os.path.join(ws.corpus, "repos", "relay")
        limit = clew_state.build_max_files()
        before = clew_state.build_eligible(relay, max_files=limit)
        assert not before.ok, f"the defect as shipped: {before}"
        if not _marker_above(relay):
            assert before.code == "not_repo", f"the defect as shipped: {before}"
        assert br.ensure_clew_repo(relay, ws.corpus) is None
        after = clew_state.build_eligible(relay, max_files=limit)
        assert after.ok and after.code == "ok" and after.files == 7, after
        assert _git_out(relay, "rev-parse", "HEAD").returncode == 0, "a commit, so a HEAD"
        assert _git_out(relay, "status", "--porcelain").stdout == "", "everything committed"
        author = _git_out(relay, "log", "-1", "--format=%an <%ae>").stdout.strip()
        assert author == "igorlm-bench <bench@localhost>", author
        assert not os.path.exists(os.path.join(SHIPPED_0_1, "repos", "relay", ".git")), \
            "the shipped corpus is never touched"
        shop = os.path.join(ws.corpus, "repos", "shop")
        assert not os.path.exists(os.path.join(shop, ".git")), "only the clew target"


def rt_b2_it_never_inits_outside_the_stage_or_over_an_existing_repo():
    with _Sandbox() as tmp:
        ws = _staged_corpus(tmp)
        outside = os.path.join(tmp, "elsewhere")
        os.makedirs(outside)
        with open(os.path.join(outside, "a.py"), "w") as f:
            f.write("x = 1\n")
        reason = br.ensure_clew_repo(outside, ws.corpus)
        assert reason and "not a directory inside the staged corpus" in reason, reason
        assert not os.path.exists(os.path.join(outside, ".git"))
        reason = br.ensure_clew_repo(ws.corpus, ws.corpus)
        assert reason and "not a directory inside the staged corpus" in reason, \
            f"the corpus root itself would put every repo, repos/shop too, in one .git: {reason}"
        assert not os.path.exists(os.path.join(ws.corpus, ".git"))
        reason = br.ensure_clew_repo(os.path.join(ws.corpus, "repos", "relay"), None)
        assert reason and "no staged corpus" in reason, reason
        relay = os.path.join(ws.corpus, "repos", "relay")
        assert not os.path.exists(os.path.join(relay, ".git"))
        assert br.ensure_clew_repo(relay, ws.corpus) is None
        head = _git_out(relay, "rev-parse", "HEAD").stdout
        assert br.ensure_clew_repo(relay, ws.corpus) is None, "a repo is left as it is"
        assert _git_out(relay, "rev-parse", "HEAD").stdout == head, "no re-init, no new commit"
        assert _git_out(relay, "rev-list", "--count", "HEAD").stdout.strip() == "1"
        marked = os.path.join(ws.corpus, "repos", "shop")
        with open(os.path.join(marked, ".clew.yaml"), "w") as f:
            f.write("scope: {}\n")
        assert br.ensure_clew_repo(marked, ws.corpus) is None
        assert not os.path.exists(os.path.join(marked, ".git")), ".clew.yaml is a marker too"


def rt_b2_without_git_the_clew_target_is_a_reason_never_a_crash():
    """clew stays optional (user decision 2026-11-25): no git on PATH is a not-run reason
    for the clew tools, not an exception that would end the worker."""
    with _Sandbox() as tmp:
        ws = _staged_corpus(tmp)
        relay = os.path.join(ws.corpus, "repos", "relay")
        empty = os.path.join(tmp, "empty-path")
        os.makedirs(empty)
        code = ("import sys; sys.path.insert(0, sys.argv[1]); from igorlm import bench_run; "
                "print(bench_run.ensure_clew_repo(sys.argv[2], sys.argv[3]))")
        # An environment with no git in it, and what this system gives every process
        # (fx.SYSTEM_VARS; none on Linux): without SYSTEMROOT a Windows Python cannot even
        # import ssl ("[SSL] unknown error" on the hosted runner's 3.13).
        env = {**{k: os.environ[k] for k in fx.SYSTEM_VARS if k in os.environ},
               "PATH": empty, "HOME": os.environ["HOME"], "LANG": "C.UTF-8"}
        r = subprocess.run([sys.executable, "-I", "-c", code, fx.ROOT, relay, ws.corpus],
                           capture_output=True, text=True, env=env, timeout=60)
        assert r.returncode == 0, r.stderr
        assert "git" in r.stdout and "could not be made a git work tree" in r.stdout, r.stdout
        assert not os.path.exists(os.path.join(relay, ".git")), "nothing half-made is left"


def rt_b2_a_git_step_that_fails_leaves_no_half_made_repo():
    """git init succeeds, then the commit fails (an empty directory has nothing to commit):
    the reason names git's own words, and the .git it made is removed again."""
    with _Sandbox() as tmp:
        ws = _staged_corpus(tmp)
        empty = os.path.join(ws.corpus, "repos", "empty")
        os.makedirs(empty)
        reason = br.ensure_clew_repo(empty, ws.corpus)
        assert reason and "git commit failed: " in reason, reason
        assert reason.split("git commit failed: ", 1)[1].strip(), f"git's words: {reason}"
        assert not os.path.exists(os.path.join(empty, ".git")), "nothing half-made is left"


# ---- the room check's run reader (feature_shared_lmstudio_keeper, user decision 2026-11-26) ----
def tr4_runs_of_model_reads_the_index_newest_first():
    with tempfile.TemporaryDirectory() as state:
        store = br.RunStore(state)
        ids = []
        for i, name in enumerate(("m.gguf", "other.gguf", "m.gguf", "m.gguf", "m.gguf")):
            doc = _doc(store)
            doc["run_id"] = f"2026112{i}T100000Z-00000{i}"
            doc["model"] = dict(doc["model"], file=name)
            store.save(doc)
            ids.append(doc["run_id"])
        os.remove(store.path(ids[3]))                     # indexed, its file gone
        with open(store.path(ids[4]), "w", encoding="utf-8") as f:
            f.write("{not json")
        got = [d["run_id"] for d in store.runs_of_model({"m.gguf"})]
        assert got == [ids[2], ids[0]], got
        assert list(store.runs_of_model({"x.gguf"})) == []
        with open(store.index_path, encoding="utf-8") as f:
            index = json.load(f)
        index["runs"].insert(0, {"run_id": ids[2], "model": ["m.gguf"]})   # hand-damaged
        with open(store.index_path, "w", encoding="utf-8") as f:
            json.dump(index, f)
        got = [d["run_id"] for d in store.runs_of_model({"m.gguf"})]
        assert got == [ids[2], ids[0]], f"a damaged index entry is skipped: {got}"
    with tempfile.TemporaryDirectory() as state:
        assert list(br.RunStore(state).runs_of_model({"m.gguf"})) == [], "no index: no run"


# ---- bug_bench_host_ram_and_dead_session Phase 1: a dead run stops and is invalid ------------
# The runner tests below use TM-1 (APPROVED 2026-11-22) within its approved purpose: CannedPort
# returns fixed answers, and "an IGORLM ERROR" is one of the behaviours it was approved to
# simulate; here that error is the StackDown wording a worker's never-heal rule produces.
import dead_run_fixture as drf  # noqa: E402
from igorlm import bench_probe as bp  # noqa: E402

ENGINE_PATH = ("/home/user/.lmstudio/extensions/backends/"
               "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.31.2/llama-server")


def _locate_tasks(n):
    """`n` locate tasks of the fixture corpus (run-loc-1's arguments and checks)."""
    base = _task("run-loc-1")
    return [dict(base, id=f"dead-{i:02}") for i in range(1, n + 1)]


def _answers(ws, kinds):
    """A CannedPort script for locate calls 1..len(kinds): "ok" a passing answer, "down" the
    worker's StackDown error, "gone" a RemoteDisconnected."""
    notes = os.path.join(ws.corpus, "sources", "notes.py")
    texts = {"ok": (f"{notes}:6-8  restock threshold\n", _row("locate")),
             "down": (drf.STACK_DOWN, _row("locate", ok=False, completion=0)),
             "gone": (drf.DISCONNECTED, _row("locate", ok=False, completion=0))}
    return {("locate", i): (*texts[k], 0, None) for i, k in enumerate(kinds, 1)}


def _dead_run(tmp, kinds, sampler=None, progress=None):
    ws = br.Workspace(corpus=fx.FIXTURE, work=os.path.join(tmp, "work"), root=tmp)
    store = br.RunStore(os.path.join(tmp, "state"))
    doc = _doc(store, mode="full")
    br.Runner(store, ThreadLauncher(CannedPort(_answers(ws, kinds)), ws), _grader(), ws,
              sampler=sampler, progress=progress).run(doc, _locate_tasks(len(kinds)))
    return store, store.load(doc["run_id"])


def rt01_the_run_stops_after_three_stack_errors_in_a_row():
    """RT-01 (FR-1): 5 answers, then StackDown for every later call (20 tasks): the run stops
    after 3 stack errors in a row, `aborted.at_task` is the 6th task, the other 12 are recorded
    as not run, the run is finished and saved, and it is invalid."""
    with tempfile.TemporaryDirectory() as tmp:
        _store, saved = _dead_run(tmp, ["ok"] * 5 + ["down"] * 15)
    assert len(saved["tasks"]) == 8, [t["id"] for t in saved["tasks"]]
    aborted = saved.get("aborted") or {}
    assert aborted.get("at_task") == "dead-06", aborted
    assert "the chat stack went down at task dead-06" in aborted.get("reason", ""), aborted
    assert aborted.get("not_run") == [f"dead-{i:02}" for i in range(9, 21)], aborted
    assert saved["finished_at"], "an aborted run is finished (its file is complete)"
    validity = br.validity_of(saved)
    assert validity["valid"] is False and "dead-06" in "; ".join(validity["reasons"]), validity
    assert br.DEAD_STACK_AFTER == 3


def rt02_the_run_stops_when_the_engine_process_is_gone():
    """RT-02 (FR-1, Task 1.2): the footprint reader saw engine pid 4186707 alive in a temp
    /proc-shaped tree; the pid's directory is removed after the 2nd task (the engine exits):
    the runner aborts with "the chat engine process exited" before the 3rd task."""
    with tempfile.TemporaryDirectory() as tmp:
        proc = os.path.join(tmp, "proc")
        os.makedirs(os.path.join(proc, "4186707"))
        reader = bp.FootprintReader(None, proc_root=proc)
        assert reader.observe(bp.parse_compute_apps(f"4186707, {ENGINE_PATH}, 9812\n")) == 9812
        assert reader.engine_gone() is False, "alive"
        sampler = bp.Sampler({"footprint_mib": reader})
        lines = []

        def progress(line):
            lines.append(line)
            if len(lines) == 2:
                os.rmdir(os.path.join(proc, "4186707"))      # the engine exits
        _store, saved = _dead_run(tmp, ["ok"] * 6, sampler=sampler, progress=progress)
    assert [t["id"] for t in saved["tasks"]] == ["dead-01", "dead-02"], saved["tasks"]
    aborted = saved.get("aborted") or {}
    assert "the chat engine process exited" in aborted.get("reason", ""), aborted
    assert aborted.get("not_run") == ["dead-03", "dead-04", "dead-05", "dead-06"], aborted
    assert br.validity_of(saved)["valid"] is False


def rt02_an_engine_never_seen_in_proc_is_never_gone():
    """Register 1.2: a pid nvidia-smi names that /proc never showed (another pid namespace, or
    a host without /proc) never reads as an engine that exited."""
    with tempfile.TemporaryDirectory() as tmp:
        reader = bp.FootprintReader(None, proc_root=os.path.join(tmp, "proc"))
        reader.observe(bp.parse_compute_apps(f"4186707, {ENGINE_PATH}, 9812\n"))
        assert reader.engine_gone() is False
        assert bp.FootprintReader(None, proc_root=tmp).engine_gone() is False, "no engine seen"


def rt04_an_engine_killed_mid_run_with_an_exact_restore_is_invalid():
    """RT-04 (FR-2): run 76259c's shape (exp-04 "terminated", exp-05..exp-08 "No models
    loaded", restore ok) is invalid and its reason names exp-04; the healthy copy is valid."""
    run = drf.run_76259c()
    validity = br.validity_of(run)
    assert validity["valid"] is False, validity
    assert any("exp-04" in r for r in validity["reasons"]), validity
    assert br.validity_of(drf.healthy(run)) == {"valid": True, "reasons": []}


def ec1_one_transient_stack_error_then_answers_is_no_abort_and_valid():
    """EC-1: one RemoteDisconnected followed by answers: no abort (3 in a row are needed) and
    the run recovered, so it stays valid; the error is recorded as a task error."""
    with tempfile.TemporaryDirectory() as tmp:
        _store, saved = _dead_run(tmp, ["ok"] * 3 + ["gone"] + ["ok"] * 4)
    assert len(saved["tasks"]) == 8 and "aborted" not in saved, saved.get("aborted")
    assert saved["tasks"][3]["error"] is True
    assert br.validity_of(saved) == {"valid": True, "reasons": []}


def ec2_stack_errors_in_the_last_two_tasks_are_no_abort_but_invalid():
    """EC-2: stack errors only in the last 2 tasks: fewer than 3, so no abort, but the run
    ended without recovering, so it is invalid."""
    with tempfile.TemporaryDirectory() as tmp:
        _store, saved = _dead_run(tmp, ["ok"] * 4 + ["down", "down"])
    assert len(saved["tasks"]) == 6 and "aborted" not in saved
    validity = br.validity_of(saved)
    assert validity["valid"] is False and "dead-05" in "; ".join(validity["reasons"]), validity


def ec3_a_resumed_invalid_run_stays_invalid():
    """EC-3: an aborted run resumed: the earlier abort is kept (earlier_aborts), the resumed
    segment runs the rest, and the run stays invalid."""
    grade = _grader()
    with tempfile.TemporaryDirectory() as tmp:
        ws = br.Workspace(corpus=fx.FIXTURE, work=os.path.join(tmp, "work"), root=tmp)
        store = br.RunStore(os.path.join(tmp, "state"))
        doc = _doc(store, mode="full")
        tasks = _locate_tasks(8)
        port = CannedPort(_answers(ws, ["ok", "down", "down", "down"] + ["ok"] * 4))
        br.Runner(store, ThreadLauncher(port, ws), grade, ws).run(doc, tasks)
        first = store.load(doc["run_id"])
        assert first["aborted"]["at_task"] == "dead-02", first.get("aborted")
        second = CannedPort(_answers(ws, ["ok"] * 4))
        br.Runner(store, ThreadLauncher(second, ws), grade, ws).run(first, tasks)
        saved = store.load(doc["run_id"])
    assert len(saved["tasks"]) == 8 and "aborted" not in saved, saved.get("aborted")
    assert [a["at_task"] for a in saved["earlier_aborts"]] == ["dead-02"], saved
    assert br.validity_of(saved)["valid"] is False


def ec9_an_old_run_is_judged_on_load_and_never_rewritten():
    """EC-9 / OD-8: a stored run without a validity block (a89c02's shape) is invalid when read
    (validity_of derives it), the file is left as it was, and valid_runs() and the index
    leave it out of what may be used."""
    with tempfile.TemporaryDirectory() as state:
        store = br.RunStore(state)
        dead, good = drf.run_a89c02(), drf.healthy(drf.run_76259c())
        good["run_id"] = "20261127T190000Z-000001"
        for run in (dead, good):
            store.save(run)
        with open(store.path(dead["run_id"]), encoding="utf-8") as f:
            before = f.read()
        loaded = store.load(dead["run_id"])
        assert "validity" not in loaded, "nothing is written into an old run on load"
        validity = br.validity_of(loaded)
        assert validity["valid"] is False, validity
        text = "; ".join(validity["reasons"])
        assert "restore not known" in text and "chat stack went down" in text, text
        assert [r["run_id"] for r in store.valid_runs()] == [good["run_id"]]
        with open(store.path(dead["run_id"]), encoding="utf-8") as f:
            assert f.read() == before, "the old run file is never rewritten"
        index = {e["run_id"]: e for e in store.index()}
        assert index[dead["run_id"]]["valid"] is False and index[good["run_id"]]["valid"]


def ec4_a_live_run_without_a_session_is_judged_by_the_same_rules():
    """EC-4: `--target live` (no session block) and the stack goes down: the same breaker and
    validity, with no session reason."""
    with tempfile.TemporaryDirectory() as tmp:
        _store, saved = _dead_run(tmp, ["ok"] * 2 + ["down"] * 4)
    assert saved["target"] == "live" and "session" not in saved, saved.get("target")
    assert saved["aborted"]["at_task"] == "dead-03", saved["aborted"]
    validity = br.validity_of(saved)
    assert validity["valid"] is False and not any("session" in r for r in validity["reasons"])


def gate_l6_vision_errors_and_the_workers_exit_are_not_the_chat_stack():
    """Gate finding L6: describe_image errors are the CPU vision engine's, never "the chat
    stack went down"; the worker's own exit answer (it may quote a stderr tail saying
    "terminated") is not a stack-death error either."""
    refused = ("IGORLM ERROR: ConnectionRefusedError: [Errno 111] Connection refused — do the "
               "work yourself instead.")
    run = drf.healthy(drf.run_76259c())
    for i in range(36, 46):                      # the describe_image block
        run["tasks"][i] = drf.errored(run["tasks"][i], refused)
    assert br.validity_of(run)["valid"] is True, br.validity_of(run)
    exited = {"id": "x", "tool": "locate", "error": True, "timeout": False,
              "answer": "IGORLM ERROR: the bench worker exited: Killed: terminated"}
    assert not br.bench_validity.task_stack_dead(exited)
    assert br.bench_validity.task_stack_dead(dict(exited, answer=drf.TERMINATED))


def t_a_stored_invalid_verdict_from_a_newer_writer_is_kept():
    """A run whose stored validity says invalid for a reason this version cannot derive stays
    invalid with that reason (never silently turned valid)."""
    run = drf.healthy(drf.run_76259c())
    run["validity"] = {"valid": False, "reasons": ["host memory pressure: MemAvailable 900 MiB"]}
    assert br.validity_of(run) == run["validity"]


# ---- bug_bench_host_ram_and_dead_session Phase 2: the mid-run memory guard (FR-7, NFR-2) -------
# TM-1 (APPROVED 2026-11-22) within its approved purpose (fixed answers; the 3rd call's fixed
# answer is slow, as its "timeout" behaviour is); the host reader reads a temp meminfo file.
def _meminfo_text(avail, total=62430):
    return f"MemTotal: {total * 1024} kB\nMemAvailable: {avail * 1024} kB\n"


def rt09_the_memory_guard_stops_the_run_mid_task():
    """RT-09 (FR-7, NFR-2): the sampler's host reader over a temp meminfo file, which is
    rewritten to MemAvailable 900 MiB (of 62,430) after the 2nd task while the 3rd one runs (its
    answer takes 8 s): the run stops inside that task, within 5 s of the rewrite, records
    "host memory pressure", leaves the rest not run, and is invalid."""
    with tempfile.TemporaryDirectory() as tmp:
        meminfo = os.path.join(tmp, "meminfo")
        with open(meminfo, "w") as f:
            f.write(_meminfo_text(30000))
        host = bp.HostReader(meminfo=meminfo, pressure=os.path.join(tmp, "no-psi"),
                             proc_root=os.path.join(tmp, "proc"))
        sampler = bp.Sampler({"ram_mib": host}, interval=0.05)
        ws = br.Workspace(corpus=fx.FIXTURE, work=os.path.join(tmp, "work"), root=tmp)
        script = _answers(ws, ["ok"] * 6)
        answer, row, _sleep, out = script["locate", 3]
        script["locate", 3] = (answer, row, 8.0, out)
        store = br.RunStore(os.path.join(tmp, "state"))
        doc = _doc(store, mode="full")
        low_at = []

        def progress(line):
            if line.startswith("[2/"):
                with open(meminfo, "w") as f:
                    f.write(_meminfo_text(900))
                low_at.append(time.monotonic())
        sampler.start()
        try:
            br.Runner(store, ThreadLauncher(CannedPort(script, budget_s=30), ws), _grader(), ws,
                      sampler=sampler, progress=progress).run(doc, _locate_tasks(6))
        finally:
            sampler.stop()
        took = time.monotonic() - low_at[0]
        saved = store.load(doc["run_id"])
    assert [t["id"] for t in saved["tasks"]] == ["dead-01", "dead-02"], saved["tasks"]
    aborted = saved.get("aborted") or {}
    assert aborted.get("reason", "").startswith(
        "host memory pressure: MemAvailable 900 MiB is under the 1872 MiB floor"), aborted
    assert aborted.get("at_task") == "dead-03", aborted
    assert aborted.get("not_run") == ["dead-03", "dead-04", "dead-05", "dead-06"], aborted
    assert took < 5.0, f"NFR-2: the run stopped {took:.1f} s after the trigger"
    validity = br.validity_of(saved)
    assert validity["valid"] is False and "host memory pressure" in validity["reasons"][0]
    assert saved["sampler"]["host"]["mem_available_min_mib"] == 900, saved["sampler"]


# ---- bug_bench_guard_stall_without_shortage: a stall without shortage is a warning ---------------
# RTM-01 (APPROVED by the user 2026-11-29) reuses ONLY TM-1 (APPROVED 2026-11-22) within its
# approved purpose, exactly as RT-09 does: CannedPort's fixed answers (the 3rd call's fixed answer
# is slow) hosted by ThreadLauncher. The host reader is the real one over temp meminfo and PSI
# files. No other stand-in.
def rtm01_a_stall_without_shortage_warns_once_and_the_run_goes_on():
    """RTM-01 (FR-1, FR-6, FR-7 / OD-4 (a)): RT-09's harness, but the temp meminfo stays at
    21,308 MiB available (3,702 of 8,192 MiB swap free) and after the 2nd task a temp PSI file
    with `full avg10=7.06` appears while the 3rd task's answer takes 8 s: all 6 tasks run, the
    run is not aborted and is valid, sampler.host records the warning, and exactly one
    `warning:` progress line names it."""
    with tempfile.TemporaryDirectory() as tmp:
        meminfo, pressure = os.path.join(tmp, "meminfo"), os.path.join(tmp, "pressure")
        with open(meminfo, "w") as f:
            f.write(_meminfo_text(21308) + f"SwapTotal: {8192 * 1024} kB\n"
                                           f"SwapFree: {3702 * 1024} kB\n")
        host = bp.HostReader(meminfo=meminfo, pressure=pressure,
                             proc_root=os.path.join(tmp, "proc"))
        sampler = bp.Sampler({"ram_mib": host}, interval=0.05)
        ws = br.Workspace(corpus=fx.FIXTURE, work=os.path.join(tmp, "work"), root=tmp)
        script = _answers(ws, ["ok"] * 6)
        answer, row, _sleep, out = script["locate", 3]
        script["locate", 3] = (answer, row, 8.0, out)
        store = br.RunStore(os.path.join(tmp, "state"))
        doc = _doc(store, mode="full")
        lines = []

        def progress(line):
            lines.append(line)
            if line.startswith("[2/"):
                with open(pressure, "w") as f:
                    f.write("some avg10=7.06 avg60=0.00 avg300=0.00 total=1\n"
                            "full avg10=7.06 avg60=0.00 avg300=0.00 total=1\n")
        sampler.start()
        try:
            br.Runner(store, ThreadLauncher(CannedPort(script, budget_s=30), ws), _grader(), ws,
                      sampler=sampler, progress=progress).run(doc, _locate_tasks(6))
        finally:
            sampler.stop()
        saved = store.load(doc["run_id"])
    assert [t["id"] for t in saved["tasks"]] == [f"dead-{i:02}" for i in range(1, 7)], \
        saved["tasks"]
    assert "aborted" not in saved, saved.get("aborted")
    assert br.validity_of(saved)["valid"] is True, br.validity_of(saved)
    warning = saved["sampler"]["host"]["pressure_warning"]
    assert warning.startswith("PSI full avg10 7.06 was over 5 for 3 samples in a row while "
                              "memory was not short"), warning
    warned = [line for line in lines if line.startswith("warning:")]
    assert warned == [f"warning: {warning}"], lines


if __name__ == "__main__":
    fx.run([rt01_the_run_stops_after_three_stack_errors_in_a_row,
            rt09_the_memory_guard_stops_the_run_mid_task,
            rtm01_a_stall_without_shortage_warns_once_and_the_run_goes_on,
            rt02_the_run_stops_when_the_engine_process_is_gone,
            rt02_an_engine_never_seen_in_proc_is_never_gone,
            rt04_an_engine_killed_mid_run_with_an_exact_restore_is_invalid,
            ec1_one_transient_stack_error_then_answers_is_no_abort_and_valid,
            ec2_stack_errors_in_the_last_two_tasks_are_no_abort_but_invalid,
            ec3_a_resumed_invalid_run_stays_invalid,
            ec9_an_old_run_is_judged_on_load_and_never_rewritten,
            t_a_stored_invalid_verdict_from_a_newer_writer_is_kept,
            ec4_a_live_run_without_a_session_is_judged_by_the_same_rules,
            gate_l6_vision_errors_and_the_workers_exit_are_not_the_chat_stack,
            rt_a3_the_search_counts_reach_the_grader_and_the_record,
            rt_b2_a_git_step_that_fails_leaves_no_half_made_repo,
            rt_a_a_new_run_records_its_grader_version,
            buc_d2_a_new_run_records_the_clew_and_doxygen_versions,
            rt_b1_the_staged_corpus_repo_becomes_a_buildable_git_work_tree,
            rt_b2_it_never_inits_outside_the_stage_or_over_an_existing_repo,
            rt_b2_without_git_the_clew_target_is_a_reason_never_a_crash,
            t14_the_run_file_is_atomic_and_indexed, t14_run_ids_are_a_utc_stamp_plus_six_hex,
            t14_an_unknown_run_id_refuses, t14_a_resume_on_another_commit_or_fingerprint_refuses,
            t_path_arguments_resolve_under_the_staged_corpus,
            t_an_out_path_escaping_the_stage_is_a_corpus_error,
            t_a_commit_message_task_gets_a_repo_with_its_patch_staged,
            t_answers_are_stored_with_relative_corpus_paths,
            t_the_path_argument_names_match_bench_corpus,
            t_an_abandoned_call_of_ours_is_not_counted_as_contention,
            tm1_the_runner_end_to_end_with_a_canned_tool_port,
            tm1_resume_skips_finished_tasks_and_appends_the_rest,
            tv4_the_tier_is_part_of_the_fingerprint,
            ec4_a_resume_with_another_tier_names_both,
            tr4_runs_of_model_reads_the_index_newest_first])
