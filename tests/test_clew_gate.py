#!/usr/bin/env python3
"""Tests for the clew gate: igorlm/gates/clew_gate.py, the PreToolUse hook on clew's own
`dossier` tool (feature_offset_gaps_round2 Phase 3, FR-3.3).

A direct dossier pulls 10-40 KB of JSON into Claude's context; clew_digest answers the same
structural question server-side. The gate redirects a direct dossier in a clew-INDEXED repo
to clew_digest (clew_explore for a walk), and lets it through on every escape. Pinned:

  T-3.6  decide(), pure (the real clew_state.lookup over a temp registry, the real gate
         journal in a temp state dir; `up` is a plain bool or callable, so no double):
         denies a dossier in an indexed repo and journals the DENY; allows when the repo is
         not indexed, on the kill switch, on a fresh grant, on the identical call repeated
         >= 1 s later, when IgorLM is down, for any other tool, for a slug target,
  EC-3.4 a journal that cannot be written (or read) allows,
  T-3.8  main() as Claude Code runs it: prints the deny JSON only while the daemon and the
         balancer answer; prints nothing, exit 0, on garbage input or a dead daemon,
  NFR-3.1 decide() on the deny path, health probe included, well under 100 ms,
  NFR-G1 the gate parses as Python 3.11 and imports only the stdlib and its own package.

MOCKING (RULE 5): TM-3A APPROVED by the user 2026-11-06 (plan's "User decisions"): the stub
daemon socket and balancer /status of tests/gate_stubs.py, for main()'s deny path only.
Everything else is real: files, the registry, the journal, the subprocess.

Run: python3 tests/test_clew_gate.py
"""
import ast
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
GATE = os.path.join(ROOT, "igorlm", "gates", "clew_gate.py")
if not os.path.exists(GATE):
    print("FAIL clew_gate.py does not exist yet")
    sys.exit(1)

import gate_stubs  # noqa: E402  (TM-3A)
from igorlm import gate_journal as gj  # noqa: E402
from igorlm import gate_kinds as gk  # noqa: E402
from igorlm import view_policy  # noqa: E402
from igorlm.gates import clew_gate  # noqa: E402

DAEMON_SOCK, DAEMON = gate_stubs.start_stub_daemon()
BALANCER_HTTPD, BALANCER = gate_stubs.start_stub_balancer()
DEAD = gate_stubs.free_port()
WORK = os.path.realpath(tempfile.mkdtemp(prefix="igorlm-clew-gate-"))
TOOL = "mcp__plugin_clew_clew__dossier"


def _repo(name):
    """A git checkout under WORK, with a src/ directory."""
    path = os.path.join(WORK, name)
    os.makedirs(os.path.join(path, ".git"), exist_ok=True)
    os.makedirs(os.path.join(path, "src"), exist_ok=True)
    return path


INDEXED, PLAIN = _repo("indexed"), _repo("plain")


def _registry(roots):
    """A clew registry (targets.json + an empty clew.db per root) in its own CLEW_STATE_HOME,
    the on-disk shape clew writes; returns that home."""
    home = tempfile.mkdtemp(prefix="clew-state-", dir=WORK)
    table = {}
    for i, root in enumerate(roots):
        db = os.path.join(home, "targets", f"r{i}", "clew.db")
        os.makedirs(os.path.dirname(db))
        open(db, "w").close()
        table[f"r{i}"] = {"db_path": db, "repo_path": root, "slug": f"r{i}"}
    with open(os.path.join(home, "targets.json"), "w") as f:
        json.dump(table, f)
    return home


CLEW_HOME = _registry([INDEXED])
os.environ["CLEW_STATE_HOME"] = CLEW_HOME


def new_state():
    return tempfile.mkdtemp(prefix="state-", dir=WORK)


def hook(tool_input, cwd=None, session="s-1", tool=TOOL):
    return {"session_id": session, "tool_name": tool, "tool_input": tool_input,
            "cwd": cwd or os.path.join(INDEXED, "src"), "hook_event_name": "PreToolUse"}


def records(state, kind=None):
    return [r for r in gj.tail_records(state) or [] if kind is None or r["k"] == kind]


def t36_a_dossier_in_an_indexed_repo_is_denied_and_journaled():
    """T-3.6: the deny text redirects to clew_digest with the root and the subject, and the
    DENY record (session, the root, the input key) is on disk before the text is returned."""
    state = new_state()
    text = clew_gate.decide(hook({"subject": "power_mgr_tick"}), up=True, state=state)
    assert text and gk.denial_kind(text) == gk.CLEW_DOSSIER, text
    assert "mcp__igorlm__clew_digest(" in text and json.dumps(INDEXED) in text, text
    (rec,) = records(state, gj.DENY)
    assert rec["p"] == INDEXED and rec["s"] == "s-1" and len(rec["h"]) == 16, rec
    sub = clew_gate.decide(hook({"subject": "x", "target": os.path.join(INDEXED, "src")},
                                cwd=PLAIN), up=True, state=new_state())
    assert sub and json.dumps(INDEXED) in sub, "the root comes from target before cwd"
    walk = clew_gate.decide(hook({"subject": "x", "depth": 3}), up=True, state=new_state())
    assert "mcp__igorlm__clew_explore(" in walk, walk
    other = clew_gate.decide(hook({"subject": "x"}, tool="mcp__clew__dossier"), up=True,
                             state=new_state())
    assert other and gk.denial_kind(other) == gk.CLEW_DOSSIER, "both server names are gated"


def t36b_every_escape_allows():
    """T-3.6: not indexed, the kill switch, a fresh grant on the root, IgorLM down, another
    tool, no subject, a slug target and a malformed input all allow, and journal nothing."""
    state = new_state()
    d = clew_gate.decide
    assert d(hook({"subject": "x"}, cwd=PLAIN), up=True, state=state) is None
    assert d(hook({"subject": "x", "target": PLAIN}), up=True, state=state) is None
    assert d(hook({"subject": "x", "target": "indexed-r0"}), up=True, state=state) is None
    assert d(hook({"subject": "x"}), up=False, state=state) is None
    assert d(hook({"text": "x"}, tool="mcp__plugin_clew_clew__search"), up=True,
             state=state) is None
    assert d(hook({"subject": "x"}, tool="Read"), up=True, state=state) is None
    for bad in (None, [], "x", {"tool_name": TOOL}, hook("not a dict"), hook({})):
        assert d(bad, up=True, state=state) is None, bad
    assert records(state) == [], records(state)
    killed = new_state()
    open(os.path.join(killed, view_policy.KILL_SWITCH), "w").close()
    assert d(hook({"subject": "x"}), up=True, state=killed) is None
    granted = new_state()
    gj.write([gj.record(gj.GRANT, INDEXED)], granted)
    assert d(hook({"subject": "x"}), up=True, state=granted) is None
    stale = time.time() + gj.GRANT_WINDOW_S + 5
    assert d(hook({"subject": "x"}), up=True, state=granted, now=stale), "an old grant"


def t36c_the_identical_repeat_passes_after_a_second():
    """T-3.6 (the insist escape): the identical input from the same session, 1 s to 120 s
    after its denial, passes; a parallel twin (under 1 s), another session or another
    input is denied again."""
    state, now = new_state(), time.time()
    inp = hook({"subject": "x", "depth": 1})
    assert clew_gate.decide(inp, up=True, state=state, now=now)
    assert clew_gate.decide(inp, up=True, state=state, now=now + 0.5), "a parallel twin"
    assert clew_gate.decide(inp, up=True, state=state, now=now + 2) is None, "the repeat"
    reordered = hook({"depth": 1, "subject": "x"})
    assert clew_gate.decide(reordered, up=True, state=state, now=now + 3) is None, \
        "the key is the canonical input"
    assert clew_gate.decide(hook({"subject": "x", "depth": 1}, session="s-2"), up=True,
                            state=state, now=now + 3), "another session"
    assert clew_gate.decide(hook({"subject": "y"}), up=True, state=state, now=now + 3)
    assert clew_gate.decide(inp, up=True, state=state, now=now + 200), "past 120 s"


def t36d_health_is_asked_only_when_about_to_deny():
    """NFR-3.1: `up` may be a callable; it is called once, only on the deny path, so an
    allow never waits on the daemon probe."""
    calls = []

    def up():
        calls.append(1)
        return True
    clew_gate.decide(hook({"subject": "x"}, cwd=PLAIN), up=up, state=new_state())
    assert calls == [], "an unindexed repo must not probe"
    assert clew_gate.decide(hook({"subject": "x"}), up=up, state=new_state())
    assert calls == [1], calls


def ec34_an_unwritable_or_unreadable_journal_allows():
    """EC-3.4: no DENY record means no repeat escape, so the dossier passes; an unreadable
    journal cannot show a grant, so it passes too (fail open)."""
    if gate_stubs.CHMOD_BINDS:                    # a read-only state dir, where a mode binds
        state = new_state()
        os.chmod(state, 0o500)
        try:
            assert clew_gate.decide(hook({"subject": "x"}), up=True, state=state) is None
        finally:
            os.chmod(state, 0o700)
    blocked = gate_stubs.unusable_dir(new_state() + "-is-a-file")   # every system, root too
    assert clew_gate.decide(hook({"subject": "x"}), up=True, state=blocked) is None
    assert os.path.isfile(blocked), "nothing was written"
    state = new_state()
    os.makedirs(gj.journal_path(state))           # a directory where the file should be
    assert clew_gate.decide(hook({"subject": "x"}), up=True, state=state) is None


def _run(stdin, home, daemon=None, balancer=None):
    """The hook as Claude Code starts it on this system (igorlm/gates/launch.py)."""
    env = gate_stubs.home_env(home, CLEW_STATE_HOME=CLEW_HOME,
                              IGORLM_DAEMON_PORT=str(daemon or DAEMON),
                              IGORLM_BALANCER_PORT=str(balancer or BALANCER))
    p = subprocess.run(gate_stubs.hook_argv("clew"), input=stdin, capture_output=True,
                       text=True, env=env, timeout=20)
    return p


def t38_main_denies_only_while_igorlm_answers():
    """T-3.8 (TM-3A): with the stub daemon and balancer up, the hook prints the deny JSON;
    with the daemon port dead or the balancer down, nothing; garbage, an empty stdin or an
    input that breaks decide() print nothing and exit 0."""
    assert os.access(GATE, os.X_OK), "the registered hook must be executable"
    data = json.dumps(hook({"subject": "power_mgr_tick"}))
    home = tempfile.mkdtemp(prefix="home-", dir=WORK)
    p = _run(data, home)
    assert p.returncode == 0 and p.stderr == "", (p.returncode, p.stderr)
    out = json.loads(p.stdout)["hookSpecificOutput"]
    assert out["hookEventName"] == "PreToolUse" and out["permissionDecision"] == "deny", out
    assert gk.denial_kind(out["permissionDecisionReason"]) == gk.CLEW_DOSSIER, out
    state = os.path.join(home, ".local", "state", "igorlm")
    assert [r["k"] for r in records(state)] == [gj.DENY], records(state)
    for kw in ({"daemon": DEAD}, {"balancer": DEAD}):
        p = _run(data, tempfile.mkdtemp(prefix="home-", dir=WORK), **kw)
        assert (p.returncode, p.stdout) == (0, ""), (kw, p.returncode, p.stdout, p.stderr)
    broken = json.dumps(hook({"subject": {"no": "hashable"}, "depth": "deep"}))
    for stdin in ("", "{not json", "[1, 2]", broken):
        p = _run(stdin, tempfile.mkdtemp(prefix="home-", dir=WORK))
        assert p.returncode == 0 and p.stdout == "", (stdin, p.stdout, p.stderr)


def nfr31_the_deny_path_is_fast():
    """NFR-3.1: decide() with the real health probe against the stubs, median well under
    100 ms (no network call beyond the local daemon and balancer probe)."""
    env = {"IGORLM_DAEMON_PORT": str(DAEMON), "IGORLM_BALANCER_PORT": str(BALANCER)}
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        text = clew_gate.decide(hook({"subject": "x"}), up=view_policy.Health(env).up,
                                state=new_state())
        times.append((time.perf_counter() - t0) * 1000)
        assert text
    assert statistics.median(times) < gate_stubs.budget_ms(100), times


def nfrg1_the_gate_is_3_11_and_stdlib_only():
    """NFR-G1: the hook runs on the system python3 of any host."""
    with open(GATE) as f:
        tree = ast.parse(f.read(), GATE, feature_version=(3, 11))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    foreign = sorted(m for m in roots if m != "igorlm" and m not in sys.stdlib_module_names)
    assert not foreign, foreign


TESTS = [t36_a_dossier_in_an_indexed_repo_is_denied_and_journaled,
         t36b_every_escape_allows,
         t36c_the_identical_repeat_passes_after_a_second,
         t36d_health_is_asked_only_when_about_to_deny,
         ec34_an_unwritable_or_unreadable_journal_allows,
         t38_main_denies_only_while_igorlm_answers,
         nfr31_the_deny_path_is_fast,
         nfrg1_the_gate_is_3_11_and_stdlib_only]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    BALANCER_HTTPD.shutdown()
    sys.exit(1 if failed else 0)
