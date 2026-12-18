#!/usr/bin/env python3
"""RT-B4 of bug_bench_search_clew_checks: a REAL clew build of the bench corpus's clew repo,
in a real bench stage, through the worker's own preparation (ServerPort.prepare).

Deliberately NOT named test_*.py: it needs clew-mcp and a doxygen with sqlite3 support, runs a
real index build (seconds to minutes), and run-tests.sh must stay hermetic. Run it by hand on a
machine with both (it passed with clew-trace 2.1.0 and doxygen 1.9.8, 2026-11-25; IgorLM
targets clew-trace 2.1.0 or newer).

What it proves: corpus 0.1's `repos/relay`, staged exactly as `igorlmctl bench` stages it,
is made a throwaway git work tree by the runner and then indexed in the STAGE's own clew state
(CLEW_STATE_HOME inside the stage): prepare() returns None (ready), the stage's clew registry
holds the staged root, and the user's real clew state is never touched (the stage's
isolation, plus HOME pointed at a throwaway tree). Missing clew-mcp or doxygen is reported as
NOT RUN, never as a pass. No LM Studio, no model and no port: every address is a closed port.

Run: .venv/bin/python tests/live_bench_clew.py
"""
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from igorlm import bench_stage  # noqa: E402

CORPUS = os.path.join(fx.ROOT, "igorlm", "bench_corpus", "0.1")
TARGET_REL = os.path.join("repos", "relay")
PROBE = """
import json, sys
from igorlm import bench_run, clew_state, server
corpus, target = sys.argv[1], sys.argv[2]
port = bench_run.ServerPort(server, None, corpus=corpus)
reason = port.prepare("clew_digest", {"target": target})
again = port.prepare("clew_explore", {"target": target})
verdict = clew_state.lookup(target)
print(json.dumps({"reason": reason, "again": again, "state": clew_state.state_home(),
                  "indexed": verdict.indexed, "why": verdict.reason}))
"""
BUILD_TIMEOUT_S = 1500


def _clew_mcp():
    found = shutil.which("clew-mcp")
    default = os.path.expanduser("~/.local/bin/clew-mcp")
    return found or (default if os.access(default, os.X_OK) else None)


def rt_b4_the_staged_relay_repo_is_built_in_the_stages_clew_state():
    clew = _clew_mcp()
    if not clew or not shutil.which("doxygen"):
        raise fx.Skip("NOT RUN: needs clew-mcp and doxygen on this machine")
    home = fx.fake_home()
    try:
        env = fx.real_env(home, IGORLM_CLEW_MCP=clew)
        with bench_stage.stage("live", corpus_root=CORPUS, real_env=env) as st:
            target = os.path.join(st.corpus, TARGET_REL)
            r = subprocess.run([sys.executable, "-c", PROBE, st.corpus, target], env=st.env,
                               cwd=fx.ROOT, capture_output=True, text=True,
                               timeout=BUILD_TIMEOUT_S)
            assert r.returncode == 0, r.stderr[-3000:]
            got = json.loads(r.stdout.strip().splitlines()[-1])
            assert got["reason"] is None, f"clew could not be prepared: {got['reason']}"
            assert got["again"] is None, "clew_explore shares the prepared target"
            assert got["state"].startswith(st.root), f"the stage's own clew state: {got}"
            assert os.path.isdir(os.path.join(target, ".git")), "the staged copy is a repo"
            assert got["indexed"], f"the stage's clew state indexes the target: {got}"
        assert not os.path.exists(os.path.join(CORPUS, TARGET_REL, ".git")), \
            "the shipped corpus is never touched"
    finally:
        fx.rmtree(home)


if __name__ == "__main__":
    fx.run([rt_b4_the_staged_relay_repo_is_built_in_the_stages_clew_state])
