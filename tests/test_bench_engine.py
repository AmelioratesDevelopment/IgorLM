#!/usr/bin/env python3
"""TM-3 for feature_igorlm_bench Phase 2: the REAL server tool code runs in a staged bench
worker against a fake OpenAI-compatible engine behind a real staged balancer (Tasks 2.1, 2.2,
2.4; FR-7, NFR-1, EC-2).

MOCKING (RULE 5): ScriptedCompletions is TM-3 (APPROVED by the user 2026-11-22, plan § User
decisions): a stdlib http.server on an ephemeral 127.0.0.1 port standing in for LM Studio,
extending the tests/balancer_stage.py ScriptedEngine pattern with scripted completions: a
locate request is answered with a range in the file it was fed, anything else with a fixed
digest answer, each with token usage. Why: it exercises staging and ledger-row matching for
real, which TM-1 cannot. Nothing else is doubled: the balancer, the server, the worker
process, its isolation check and the stage are the real ones.

  * the worker proves its isolation, runs locate, digest and run_and_digest through the real
    server and balancer to the fake engine, and each result carries THAT call's ledger row:
    the staged ledger holds exactly one row per call and each result's row is the one with
    its call_id, field for field;
  * the fake real-HOME tree (ledger, raw output, clew state, Claude Code dir) is byte-identical
    after the run; with the Runner (real grader, Phase 1) only <state>/bench/ is new;
  * the CLI end to end (Phase 1 in the tree): `bench --target staged --tools locate,digest`
    prints the progress and the report and writes only its run file under the real state;
  * a dead stack (balancer and engine down) is a recorded IGORLM ERROR at once: the
    worker never heals it (no LM Studio start, model load or unit start, no 300 s wait);
  * vision recovery in a worker never `lms load`s or `lms get`s into the user's LM Studio
    (both targets): server._lms itself runs only ps/ls/version, so no path can; a server
    that renamed a function the worker replaces is refused;
  * a corpus script runs with its working directory in the stage, never the checkout, and a
    .py file it leaves there never shadows a module of the next worker (python -P);
  * --target live with the daemon's vision engine down: describe_image is "not run" and no
    engine is started on the daemon's port (Task 2.4, EC-2).

Run: python3 tests/test_bench_engine.py (needs the venv: the worker imports igorlm/server.py)
"""
import http.server
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from igorlm import bench_run as br  # noqa: E402
from igorlm import bench_stage  # noqa: E402
from igorlm.hostos import paths as hostpaths  # noqa: E402

DIGEST_ANSWER = "The retry limit is 7, set as RETRY_LIMIT in notes.py."
EVENT_TIMEOUT_S = 120
NO_HEAL_PROBE = """
from igorlm import bench_run, server
port = bench_run.ServerPort(server, None)
print(server._kick_stack_resolution(force_launch=True))
print(server._stack_state["detail"] == bench_run.NO_HEAL, server._stack_thread is None)
"""
NO_LOAD_PROBE = """
import os
from igorlm import bench_run, bench_stage, server
port = bench_run.ServerPort(server, os.environ[bench_stage.VISION_MODE_ENV])
print(server._resolve_vision(load=True), server._download_vision(),
      server._vision_state["detail"].startswith(bench_run.NO_HEAL))
print(server._lms("load", "some-model", "--gpu", "max")[0], server._lms("get", "x")[0],
      server._lms("ps", "--json")[0] != bench_run.LMS_REFUSED_RC)
del server._resolve_vision
try:
    bench_run.ServerPort(server, None)
except RuntimeError as e:
    print("refused", "_resolve_vision" in str(e))
"""


class ScriptedCompletions:
    """TM-3 (APPROVED 2026-11-22): a fake LM Studio with scripted chat completions."""

    def __init__(self, model="local-model"):
        self.model, self.lock, self.seen = model, threading.Lock(), []
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def reply(self, body):
        # the messages' own text: in their JSON form a Windows path has every "\" doubled
        text = "\n".join(m["content"] for m in body.get("messages") or []
                         if isinstance(m, dict) and isinstance(m.get("content"), str))
        if "You locate code" in text:
            m = re.search(r"=== FILE: (\S+?notes\.py)", text)
            return f"{m.group(1)}:6-8 — restock_threshold computes the reorder level" if m \
                else "NONE"
        return DIGEST_ANSWER

    def _handler(self):
        engine = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, doc):
                data = json.dumps(doc).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.startswith("/api/v0/models"):
                    return self._send(200, {"data": [{"id": engine.model, "state": "loaded",
                                                      "loaded_context_length": 32768}]})
                if self.path.startswith("/v1/models"):
                    return self._send(200, {"data": [{"id": engine.model}]})
                self._send(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                with engine.lock:
                    engine.seen.append(body)
                content = engine.reply(body)
                self._send(200, {"choices": [{"message": {"role": "assistant",
                                                          "content": content},
                                              "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": 700,
                                           "completion_tokens": len(content.split())}})

        return Handler


def _home_with_engine(engine):
    home = fx.fake_home()
    with open(os.path.join(home, ".config", "igorlm", "backends.toml"), "w") as f:
        f.write(f'[engine.local]\nurl = "{engine.base}"\nmodel = "{engine.model}"\n'
                f'context_budget = 32768\n')
    return home, fx.real_env(home, IGORLM_LMSTUDIO=engine.base + "/v1")


def _events(worker):
    out = []
    while True:
        ev = worker.next_event(EVENT_TIMEOUT_S)
        assert ev is not None, f"no event within {EVENT_TIMEOUT_S} s; got {out}"
        out.append(ev)
        if ev["event"] in ("done", "fatal"):
            return out


def _tasks(*ids):
    return [t for t in fx.fixture_tasks() if t["id"] in ids]


def tm3_the_real_server_answers_in_a_staged_worker_with_its_own_ledger_rows():
    engine = ScriptedCompletions()
    home, env = _home_with_engine(engine)
    try:
        before = fx.listing(home)
        with bench_stage.stage("staged", corpus_root=fx.FIXTURE, real_env=env) as st:
            launcher = br.SubprocessLauncher(st)
            worker = launcher.launch([br._spec(t) for t in _tasks(
                "run-loc-1", "run-dig-1", "run-rad-1")])
            try:
                events = _events(worker)
            finally:
                worker.kill()
            corpus = st.corpus
            with open(os.path.join(st.home, bench_stage.STATE_REL, "ledger.jsonl")) as f:
                ledger = {r["call_id"]: r for r in map(json.loads, f) if r.get("call_id")}
        kinds = [e["event"] for e in events]
        assert kinds == ["hello", "start", "result", "start", "result", "start", "result",
                         "done"], (kinds, events[-1])
        results = {e["id"]: e for e in events if e["event"] == "result"}
        loc = results["run-loc-1"]
        # as an answer prints a path (hostpaths.shown: one spelling on both systems)
        notes = hostpaths.shown(os.path.join(corpus, "sources", "notes.py"))
        assert re.search(re.escape(f"{notes}:") + r"\d+-8\b", loc["answer"]), loc["answer"]
        for tid, tool in (("run-loc-1", "locate"), ("run-dig-1", "digest"),
                          ("run-rad-1", "run_and_digest")):
            row = results[tid]["row"]
            assert row and row["tool"] == tool and row["ok"], (tid, row, results[tid]["answer"])
            staged = ledger[row["call_id"]]
            assert all(staged[k] == v for k, v in row.items()), (tid, row, staged)
            assert isinstance(row["est_claude_tokens_avoided"], int), row
        assert len({results[t]["row"]["call_id"] for t in results}) == 3 == len(ledger), \
            "one staged row per call, each matched to its own call"
        assert "RETRY_LIMIT" in results["run-dig-1"]["answer"]
        assert "exit code: 0" in results["run-rad-1"]["answer"], results["run-rad-1"]["answer"]
        assert len(engine.seen) >= 2, "locate and digest went through the balancer to the engine"
        assert fx.listing(home) == before, "the real HOME tree changed"
    finally:
        engine.stop()
        fx.rmtree(home)


def tm3_a_full_run_leaves_only_bench_state_in_the_real_home():
    bg = fx.phase1()
    engine = ScriptedCompletions()
    home, env = _home_with_engine(engine)
    try:
        bench = os.path.join(".local", "state", "igorlm", "bench")
        before = fx.listing(home)
        store = br.RunStore(os.path.join(home, ".local", "state", "igorlm"))
        doc = br.new_run(store, mode="quick", target="staged", corpus=fx.fixture_info(),
                         facts={"igorlm": {"commit": None, "dirty": None}})
        with bench_stage.stage("staged", corpus_root=fx.FIXTURE, real_env=env) as st:
            ws = br.Workspace(st.corpus, st.work, st.root)
            br.Runner(store, br.SubprocessLauncher(st), bg.grade, ws, own_inflight=0).run(
                doc, _tasks("run-loc-1", "run-dig-1"))
        saved = store.load(doc["run_id"])
        assert [t["pass"] for t in saved["tasks"]] == [True, True], saved["tasks"]
        assert saved["tasks"][0]["claim"] > 0 and saved["finished_at"]
        after = fx.listing(home, skip=(bench,))
        assert after == before, sorted(set(after.items()) ^ set(before.items()))
        assert os.path.isfile(store.path(doc["run_id"]))
    finally:
        engine.stop()
        fx.rmtree(home)


def tm3_the_cli_runs_end_to_end_and_writes_only_its_run_file():
    engine = ScriptedCompletions()
    home, env = _home_with_engine(engine)
    try:
        bench = os.path.join(".local", "state", "igorlm", "bench")
        before = fx.listing(home)
        env.update(IGORLM_BENCH_CORPUS=fx.FIXTURE_ROOT, PYTHONPATH=fx.ROOT)
        r = subprocess.run([sys.executable, "-m", "igorlm.bench_cli", "--target", "staged",
                            "--tools", "locate,digest", "--yes"], env=env, cwd=fx.ROOT,
                           capture_output=True, text=True, errors="replace", timeout=600)
        assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
        for want in ("bench run ", "[1/2] locate run-loc-1: pass", "[2/2] digest run-dig-1",
                     "Offset score", "quick: indicative only", "unofficial"):
            assert want in r.stdout, f"{want!r} missing:\n{r.stdout}"
        assert fx.listing(home, skip=(bench,)) == before, "only <state>/bench/ may change"
        (run_file,) = [n for n in os.listdir(os.path.join(home, bench, "runs"))
                       if n.endswith(".json")]
        with open(os.path.join(home, bench, "runs", run_file)) as f:
            doc = json.load(f)
        assert [t["id"] for t in doc["tasks"]] == ["run-loc-1", "run-dig-1"], doc["tasks"]
        assert doc["finished_at"] and doc["target"] == "staged" and doc["corpus"]["version"]
        assert doc["sampler"]["samples_n"] >= 1
        assert doc["hardware"]["os"] == platform.system().lower(), doc["hardware"]
        assert doc["hardware"]["cpu"] and doc["hardware"]["ram_mib"] > 256, doc["hardware"]
        assert home not in json.dumps(doc["tasks"]), "no absolute path in the run's tasks"
    finally:
        engine.stop()
        fx.rmtree(home)


def tm3_a_dead_stack_is_a_recorded_failure_never_healed():
    engine = ScriptedCompletions()
    home, env = _home_with_engine(engine)
    engine.stop()                                     # LM Studio "down" behind the balancer
    try:
        env["IGORLM_BALANCER"] = fx.closed_url("/v1")   # and the live balancer down too
        with bench_stage.stage("live", corpus_root=fx.FIXTURE, real_env=env) as st:
            worker = br.SubprocessLauncher(st).launch([br._spec(t) for t in _tasks(
                "run-dig-1")])
            t0 = time.monotonic()
            try:
                events = _events(worker)
            finally:
                worker.kill()
            took = time.monotonic() - t0
            probe = subprocess.run([sys.executable, "-c", NO_HEAL_PROBE], env=st.env,
                                   cwd=fx.ROOT, capture_output=True, text=True,
                                   errors="replace", timeout=120)
        assert probe.stdout.split() == ["failed", "True", "True"], (probe.stdout,
                                                                  probe.stderr[-1500:])
        (res,) = [e for e in events if e["event"] == "result"]
        assert res["answer"].startswith("IGORLM ERROR"), res["answer"]
        assert not res["row"]["ok"], res["row"]
        assert took < 60, f"no 300 s wait for a heal that never comes ({took:.0f} s)"
    finally:
        fx.rmtree(home)


def tm3_vision_recovery_never_loads_or_downloads_into_lm_studio():
    engine = ScriptedCompletions()
    home, env = _home_with_engine(engine)
    try:
        for target in ("live", "staged"):
            with bench_stage.stage(target, corpus_root=fx.FIXTURE, real_env=env) as st:
                r = subprocess.run([sys.executable, "-c", NO_LOAD_PROBE], env=st.env,
                                   cwd=st.work, capture_output=True, text=True,
                                   errors="replace", timeout=120)
            assert r.stdout.split() == ["failed", "False", "True", "126", "126", "True",
                                        "refused", "True"], (
                target, r.stdout, r.stderr[-1500:])
    finally:
        engine.stop()
        fx.rmtree(home)


def tm3_a_corpus_script_runs_inside_the_stage_never_the_checkout():
    engine = ScriptedCompletions()
    home, env = _home_with_engine(engine)
    try:
        task = {"id": "rad-pwd", "tool": "run_and_digest", "size_class": "S",
                "args": {"script": "pwd; touch relative-write; "
                                   "echo 'raise SystemExit(9)' > json.py",
                         "question": "Where?"}}
        with bench_stage.stage("staged", corpus_root=fx.FIXTURE, real_env=env) as st:
            worker = br.SubprocessLauncher(st).launch([br._spec(task)])
            try:
                events = _events(worker)
            finally:
                worker.kill()
            (res,) = [e for e in events if e["event"] == "result"]
            # bash names the folder its own way (Git for Windows: /c/Users/..., and /tmp/...
            # for the temp folder this suite's home lies in), so its tail is what is compared
            where = os.path.basename(st.root) + "/" + os.path.basename(st.work)
            assert where in res["answer"], res["answer"]
            assert os.path.exists(os.path.join(st.work, "relative-write"))
            again = br.SubprocessLauncher(st).launch([br._spec(t) for t in _tasks("run-dig-1")])
            try:
                kinds = [e["event"] for e in _events(again)]
            finally:
                again.kill()
            assert kinds[-1] == "done", f"a json.py in the work dir shadowed the stdlib: {kinds}"
        assert not os.path.exists(os.path.join(fx.ROOT, "relative-write")), "wrote the checkout"
    finally:
        engine.stop()
        fx.rmtree(home)


def tm3_live_vision_with_the_daemons_engine_down_is_not_run_and_never_started():
    engine = ScriptedCompletions()
    home, env = _home_with_engine(engine)
    try:
        task = {"id": "img-x", "tool": "describe_image", "size_class": "S",
                "args": {"path": "sources/notes.py", "question": "What is shown?"}}
        with bench_stage.stage("live", corpus_root=fx.FIXTURE, real_env=env) as st:
            worker = br.SubprocessLauncher(st).launch([br._spec(task)])
            try:
                events = _events(worker)
            finally:
                worker.kill()
            pidfile = os.path.join(st.home, bench_stage.STATE_REL, bench_stage.VISION_PIDFILE)
            assert not os.path.exists(pidfile), "an engine was started on the daemon's port"
        (nr,) = [e for e in events if e["event"] == "not_run"]
        assert nr["tool"] == "describe_image" and "daemon" in nr["reason"], nr
        assert not [e for e in events if e["event"] == "start"], events
    finally:
        engine.stop()
        fx.rmtree(home)


def rt_noclew_without_clew_the_clew_tools_are_not_run_and_the_rest_still_run():
    """bug_bench_search_clew_checks, user requirement 2026-11-25: clew stays OPTIONAL. With no
    clew-mcp, a real stage and a real worker report clew_digest "not run" with its reason, make
    nothing a git repository, and still run the next tool. No engine at all is needed: every
    address is a closed port (fx.real_env), so the digest call is a recorded IGORLM ERROR,
    which is a call that RAN (a result), not a skipped tool. Nothing is mocked."""
    home = fx.fake_home()
    try:
        env = fx.real_env(home, IGORLM_CLEW_MCP=os.path.join(home, "no-clew-mcp-here"))
        with bench_stage.stage("live", corpus_root=fx.FIXTURE, real_env=env) as st:
            worker = br.SubprocessLauncher(st).launch([br._spec(t) for t in _tasks(
                "run-clw-1", "run-dig-1")])
            try:
                events = _events(worker)
            finally:
                worker.kill()
            target = os.path.join(st.corpus, "sources")
            assert not os.path.exists(os.path.join(target, ".git")), \
                "no git init when clew is absent: the preparation stays in the clew path"
        kinds = [e["event"] for e in events]
        assert kinds[-1] == "done" and "fatal" not in kinds, events
        (nr,) = [e for e in events if e["event"] == "not_run"]
        assert nr["tool"] == "clew_digest" and "clew is not installed" in nr["reason"], nr
        (res,) = [e for e in events if e["event"] == "result"]
        assert res["id"] == "run-dig-1", res
    finally:
        fx.rmtree(home)


if __name__ == "__main__":
    fx.run([tm3_the_real_server_answers_in_a_staged_worker_with_its_own_ledger_rows,
            tm3_a_full_run_leaves_only_bench_state_in_the_real_home,
            tm3_the_cli_runs_end_to_end_and_writes_only_its_run_file,
            tm3_a_dead_stack_is_a_recorded_failure_never_healed,
            tm3_vision_recovery_never_loads_or_downloads_into_lm_studio,
            tm3_a_corpus_script_runs_inside_the_stage_never_the_checkout,
            tm3_live_vision_with_the_daemons_engine_down_is_not_run_and_never_started,
            rt_noclew_without_clew_the_clew_tools_are_not_run_and_the_rest_still_run])
