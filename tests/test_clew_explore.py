#!/usr/bin/env python3
"""Tests for clew_explore — the local model drives clew (search / dossier / walk callers
and callees) in a bounded loop over ONE clew-mcp session and returns one grounded answer.

Pinned here: the tool-aware single turn (_chat_body / _unpack_turn / _strip_think) without
changing a byte of any existing request; the sanitiser that pins the repository (the model
can never pick `target`, verified 2026-10-09 that clew honours one; the server adds the
pinned root itself when a built sub-index is named, because clew 1.3.0 refuses `sub_index`
without `target`); the evidence ledger and its budgets; and every exit of the loop —
grounded answer, zero-call refusal, no-evidence refusal, ungrounded withhold, forced final
answers on each bound, clew death, balancer errors, empty turns, and refusal of an unindexed
root before anything opens.

Fixtures are real data: reply shapes captured from the live stack on 2026-10-09 (clew
1.0.39 dossier/search JSON; an LM Studio tool-call response through the balancer) and a
real CLEW_STATE_HOME registry of temp files. The repo each test asks about is a temp
directory with no marker of its own, so it is staged where no repository encloses it
(tests/unenclosed.py): otherwise the root clew_explore derives is the enclosing checkout.

Since 2026-11-06 (feature_offset_gaps_round2 Phase 3) it also pins: one shared answer budget
for every turn, default 3,000 and clamped to 6,000 (FR-3.1), and files Claude's own question
named, answered with a note instead of withheld (FR-3.4, the helper clew_digest shares).

MOCKING (RULE 5): TM-04..TM-16 APPROVED by the user 2026-10-09 (plan's approval record:
"I meant to approve all"); TM-3C APPROVED by the user 2026-11-06 (feature_offset_gaps_round2
"User decisions"): D1, which now also records each call's max_tokens, for the final-turn
budget (T-3.1); RTM-01 APPROVED by the user 2026-11-16 (bug_clew_explore_sub_index_target
"User Decisions"): D1, D2 and D3 unchanged, plus a registry entry for a built sub-index
(real fixture files). Only the plan's doubles are used:
  D1 "scripted model"         replaces server._chat_turn
  D2 "scripted clew session"  replaces server._ClewSession
  D3 "spawn recorder"         replaces server._clew_call (any call is a test failure)
plus the existing patterns: _clew_ensure_fresh neutralised, ledger isolated,
CLEW_MCP = this interpreter (a program that exists on Linux and Windows and that this user
may start; it only marks clew as detected and is never run as clew).

Run: .venv/bin/python tests/test_clew_explore.py
"""
import copy
import inspect
import io
import json
import os
import re
import sys
import tempfile
import time
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LOCAL_ONLY_CONFIG = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "test-local-model"
context_budget = 8192
"""


def _write(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
    f.write(text)
    f.close()
    return f.name


# Hermetic before import: no host backends.toml, and a fixed window so nothing asks the
# real balancer for /status.
os.environ["IGORLM_BACKENDS"] = _write(LOCAL_ONLY_CONFIG)
os.environ["IGORLM_MAX_INPUT_TOKENS"] = "100000"
for _k in ("IGORLM_EXPLORE_EVIDENCE_CHARS", "IGORLM_EXPLORE_RESULT_CHARS",
           "IGORLM_EXPLORE_DEADLINE"):
    os.environ.pop(_k, None)
from igorlm import server  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unenclosed  # noqa: E402  (a temp directory that lies in no repository)

AN_EXECUTABLE = sys.executable          # exists + executable on every system, never run

EXPLORE = getattr(server.clew_explore, "fn", server.clew_explore)

# ---- captured fixtures (2026-10-09) ----------------------------------------------------
TOOL_CALL_RESPONSE = {
    "id": "chatcmpl-2qz55nd5gkdm5z7m5h40v", "object": "chat.completion",
    "model": "qwen3.6-35b-a3b",
    "choices": [{"index": 0, "message": {
        "role": "assistant", "content": "", "reasoning_content": "",
        "tool_calls": [{"type": "function", "id": "GQZK8pEnGeuLeYf2FJB6mRiVpcalwTfp",
                        "function": {"name": "dossier",
                                     "arguments": "{\"subject\":\"_repo_root\","
                                                  "\"direction\":\"forward\"}"}}]},
        "logprobs": None, "finish_reason": "tool_calls"}],
    "usage": {"prompt_tokens": 295, "completion_tokens": 39, "total_tokens": 334}}
DOSSIER_FOUND = json.dumps({
    "subject": "_repo_root", "subject_kind": "function", "name": "_repo_root",
    "signature": "igorlm.server._repo_root(path)", "file": "igorlm/server.py",
    "line_start": 1434, "line_end": 1448,
    "callers": [{"name": "clew_digest", "file": "igorlm/server.py", "line": 1582},
                {"name": "_clew_enrich", "file": "igorlm/server.py", "line": 1530}]},
    indent=2)
DOSSIER_NOT_FOUND = json.dumps({"kind": "dossier", "subject": "frobnicate_widget_qq",
                                "found": False, "note": "No dossier."}, indent=2)
DOSSIERS_NONE_FOUND = json.dumps({"kind": "dossiers", "count": 2, "found": 0,
                                  "subject": ["a_qq", "b_qq"], "results": []}, indent=2)
SEARCH_ONE = json.dumps({"kind": "matching symbols", "count": 1, "results": [
    {"name": "_repo_root", "kind": "function", "file": "igorlm/server.py"}]}, indent=2)
SEARCH_NONE = json.dumps({"kind": "matching symbols", "count": 0, "results": []}, indent=2)
SENTINEL = "SENTINEL-FRESHNESS-NOTE "
ROOT = "/pinned/repo-root"            # stands for run.root in the pure sanitiser tests
GROUNDED = "_repo_root is defined at igorlm/server.py:1434; clew_digest and _clew_enrich call it."


# ---- doubles (D1, D2, D3) and the isolation context ---------------------------------
class D1:
    """Scripted model: returns pre-scripted assistant turns in order and records each
    call's messages (snapshotted) and tools. A scripted Exception instance is raised."""
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def __call__(self, model_key, messages, max_tokens, tools=None, timeout=None):
        self.calls.append({"messages": copy.deepcopy(messages), "tools": tools,
                           "timeout": timeout, "max_tokens": max_tokens})
        assert self.script, "model called more times than scripted"
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        content, calls, finish = step
        turn = {"content": content,
                "tool_calls": [{"id": f"call{len(self.calls)}x{i}", "name": n, "arguments": a}
                               for i, (n, a) in enumerate(calls)]}
        return turn, {"prompt_tokens": 10, "completion_tokens": 5}, 3, finish


def tool_turn(*calls, finish="tool_calls"):
    """A scripted tool-calling turn; each call is (name, args-dict-or-raw-string)."""
    return ("", [(n, a if isinstance(a, str) else json.dumps(a)) for n, a in calls], finish)


def answer(text, finish="stop"):
    return (text, [], finish)


class D2:
    """Scripted clew session factory: canned JSON per call, records args, counts opens
    and closes, can raise ClewSessionDead on call k or sleep N s per call."""
    def __init__(self, respond, die_on=None, sleep=0.0):
        self.respond, self.die_on, self.sleep = respond, die_on, sleep
        self.calls, self.opens, self.closes = [], 0, 0

    def __call__(self, root, **kw):
        self.root = root
        return self

    def __enter__(self):
        self.opens += 1
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        self.closes += 1

    def call(self, tool, args, timeout=None):
        self.calls.append((tool, copy.deepcopy(args)))
        nap = (self.sleep[len(self.calls) - 1] if isinstance(self.sleep, list)
               else self.sleep)
        if nap and timeout is not None and nap > timeout:
            time.sleep(timeout)                       # as the real session: give up at timeout
            raise server.ClewCallTimeout(f"scripted: clew call {tool} exceeded {timeout:g}s")
        if nap:
            time.sleep(nap)
        if self.die_on is not None and len(self.calls) >= self.die_on:
            raise server.ClewSessionDead("scripted: clew-mcp exited")
        text = self.respond(tool, args) if callable(self.respond) else self.respond[tool]
        return tool, text, False


def by_tool(tool, args):
    """Default D2 responder: a found search and a found dossier."""
    return SEARCH_ONE if tool == "search" else DOSSIER_FOUND


def write_registry(tmp, root, register=True, sub_indexes=()):
    """A real CLEW_STATE_HOME under `tmp`: targets.json with the whole-repo entry for `root`
    and one entry per name in `sub_indexes`, each with a real (empty) clew.db, in the shape
    clew 1.3.0 writes (`<slug>.<name>` keys carrying `name`). Returns (home, {name: db})."""
    home = os.path.join(tmp, "clew-state")
    table, dbs = {}, {}
    for name in ("",) + tuple(sub_indexes):
        slug = "repo-000000" + (f".{name}" if name else "")
        dbs[name] = os.path.join(home, "targets", slug, "clew.db")
        os.makedirs(os.path.dirname(dbs[name]))
        open(dbs[name], "w").close()
        table[slug] = {"db_path": dbs[name], "repo_path": root, "slug": slug}
        if name:
            table[slug]["name"] = name
    with open(os.path.join(home, "targets.json"), "w") as f:
        json.dump(table if register else {}, f)
    return home, dbs


class _Explore:
    """Isolate ledger + registry + env; install D1/D2/D3; neutralise freshness.
    `sub_indexes` names built sub-indexes to register beside the whole-repo entry."""
    def __init__(self, model, session, register=True, env=None, sub_indexes=()):
        self.model, self.session, self.register, self.env = model, session, register, env or {}
        self.sub_indexes = tuple(sub_indexes)
        self.fresh_calls, self.spawns = [], []

    def __enter__(self):
        self.saved = {k: getattr(server, k) for k in
                      ("LEDGER_DIR", "LEDGER", "CLEW_MCP", "_clew_ensure_fresh",
                       "_clew_call", "_chat_turn", "_ClewSession")}
        self.saved_env = {k: os.environ.get(k) for k in
                          list(self.env) + ["CLEW_STATE_HOME"]}
        os.environ.update(self.env)
        self.tmp = unenclosed.tempdir()
        self.root = os.path.realpath(os.path.join(self.tmp.name, "repo"))
        os.makedirs(self.root)
        home, self.dbs = write_registry(self.tmp.name, self.root, self.register,
                                        self.sub_indexes)
        os.environ["CLEW_STATE_HOME"] = home
        server.LEDGER_DIR = os.path.join(self.tmp.name, "state")
        server.LEDGER = os.path.join(server.LEDGER_DIR, "ledger.jsonl")
        server.CLEW_MCP = AN_EXECUTABLE
        server._clew_ensure_fresh = lambda root, wait: self.fresh_calls.append(root) or SENTINEL
        server._clew_call = lambda root, calls, timeout=120: self.spawns.append(calls) or []
        server._chat_turn = self.model
        server._ClewSession = self.session
        return self

    def run(self, question="Who calls _repo_root?", **kw):
        return EXPLORE(question, target=self.root, **kw)

    def ledger(self):
        if not os.path.exists(server.LEDGER):
            return []
        with open(server.LEDGER) as f:
            return [json.loads(line) for line in f if line.strip()]

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(server, k, v)
        for k, v in self.saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp_keep = self.tmp
        assert self.spawns == [], f"D3: clew-mcp spawned outside the session: {self.spawns}"

    def cleanup(self):
        self.tmp.cleanup()


def transcript(out):
    m = re.search(r"transcript: (\S+\.json)", out)
    assert m, f"no transcript path in output: {out[:300]}"
    with open(m.group(1)) as f:
        return m.group(1), json.load(f)


def tool_msgs(messages):
    return [m for m in messages if m.get("role") == "tool"]


# ---- T-23..T-34: pure helpers (no mocking) -------------------------------------------
def t23_chat_body_is_byte_identical_for_existing_callers():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    for extra in (None, {"stream": False}):
        pre = {"model": "balanced-fast", "messages": msgs, "max_tokens": 500,
               "temperature": 0.2}
        if extra:
            pre.update(extra)
        got = server._chat_body("balanced-fast", msgs, 500, extra, None)
        assert json.dumps(got).encode() == json.dumps(pre).encode(), (got, pre)
        assert "tools" not in got
    tools = [{"type": "function", "function": {"name": "dossier"}}]
    got = server._chat_body("balanced", msgs, 500, None, tools)
    assert got["tools"] == tools


def t24_unpack_turn_normalises_tool_calls_and_drops_reasoning():
    turn, usage, finish = server._unpack_turn(TOOL_CALL_RESPONSE)
    assert turn == {"content": "", "tool_calls": [{
        "id": "GQZK8pEnGeuLeYf2FJB6mRiVpcalwTfp", "name": "dossier",
        "arguments": "{\"subject\":\"_repo_root\",\"direction\":\"forward\"}"}]}, turn
    assert finish == "tool_calls" and usage["prompt_tokens"] == 295
    plain = {"choices": [{"message": {"content": "  the answer \n"}, "finish_reason": "stop"}]}
    turn, usage, finish = server._unpack_turn(plain)
    assert turn == {"content": "the answer", "tool_calls": []} and usage == {}, turn
    noid = {"choices": [{"message": {"content": None, "tool_calls": [
        {"function": {"name": "search", "arguments": "{}"}},
        {"function": {"name": "search", "arguments": {"text": "x"}}}]},
        "finish_reason": "tool_calls"}]}
    turn, _, _ = server._unpack_turn(noid)
    ids = [c["id"] for c in turn["tool_calls"]]
    assert all(ids) and len(set(ids)) == 2, ids
    assert turn["tool_calls"][1]["arguments"] == json.dumps({"text": "x"})
    think = {"choices": [{"message": {"content": "<think>hmm</think>final",
                                      "reasoning_content": "long chain of thought"},
                          "finish_reason": "stop"}]}
    turn, _, _ = server._unpack_turn(think)
    assert set(turn) == {"content", "tool_calls"} and turn["content"] == "final", turn
    echo = server._assistant_echo(server._unpack_turn(TOOL_CALL_RESPONSE)[0])
    assert echo["role"] == "assistant" and "reasoning_content" not in echo
    assert echo["tool_calls"][0]["function"]["name"] == "dossier"
    assert echo["tool_calls"][0]["id"] == "GQZK8pEnGeuLeYf2FJB6mRiVpcalwTfp"


def t25_strip_think():
    assert server._strip_think("<think>a\nb</think>\nanswer") == "answer"
    assert server._strip_think("<think>never closed, budget ran out") == ""
    assert server._strip_think("no tags here") == "no tags here"
    mid = "_strip_think removes a leading <think> block only"
    assert server._strip_think(mid) == mid, "a literal <think> mid-answer must survive"


def t26_parse_tool_args():
    args, err = server._parse_tool_args('{"subject": "x"}')
    assert args == {"subject": "x"} and err is None
    for bad in ("not json", "[1, 2]", '{"subject": "_repo'):
        args, err = server._parse_tool_args(bad)
        assert args is None and err, (bad, err)


def t27_explore_args_dossier():
    f = server._explore_args
    built = {"first-party"}
    args, err = f("dossier", {"subject": "x", "target": "/etc", "bogus": 1}, built, ROOT)
    assert err is None and "target" not in args and "bogus" not in args, args
    assert f("dossier", {"subject": "x", "depth": 0}, built, ROOT)[0]["depth"] == 1
    assert f("dossier", {"subject": "x", "depth": 9}, built, ROOT)[0]["depth"] == 6
    # clew 1.0.39 REFUSES "back" (verified live 2026-10-09: it accepts backward(s)/upstream
    # and forward(s)/downstream), so the sanitiser maps the walk onto clew's spelling.
    for given, sent in (("back", "backward"), ("upstream", "backward"),
                        ("backward", "backward"), ("forward", "forward"),
                        ("downstream", "forward")):
        assert f("dossier", {"subject": "x", "direction": given}, built, ROOT)[0][
            "direction"] == sent, given
    assert f("dossier", {"subject": "x", "direction": "sideways"}, built, ROOT)[1]
    nine = [f"s{i}" for i in range(9)]
    assert f("dossier", {"subject": nine}, built, ROOT)[0]["subject"] == nine[:8]
    assert f("dossier", {"subject": 42}, built, ROOT)[1]
    assert f("dossier", {"subject": ["a", 3]}, built, ROOT)[1]
    assert f("dossier", {}, built, ROOT)[1]
    a = f("dossier", {"subject": "x", "max_body_lines": 5000, "max_neighbors": 99}, built,
          ROOT)[0]
    assert a["max_body_lines"] == 200 and a["max_neighbors"] == 20, a
    assert f("dossier", {"subject": "x"}, built, ROOT)[0]["max_body_lines"] == 80
    kept = f("dossier", {"subject": "x", "sub_index": "first-party"}, built, ROOT)[0]
    assert kept["sub_index"] == "first-party" and kept["target"] == ROOT, kept
    args, err = f("dossier", {"subject": "x", "sub_index": "vendor-x"}, built, ROOT)
    assert args is None and "vendor-x" in err, err
    # JSON `1e999` parses to inf; int(inf) raises OverflowError — an ERROR result, never a crash
    for bad in ({"depth": float("inf")}, {"max_body_lines": float("nan")},
                {"max_neighbors": -float("inf")}):
        args, err = f("dossier", dict({"subject": "x"}, **bad), built, ROOT)
        assert args is None and err, (bad, args)
    args, err = f("dossier", json.loads('{"subject": "x", "depth": 1e999}'), built, ROOT)
    assert args is None and err


def t28_explore_args_search():
    f = server._explore_args
    assert f("search", {"corpus": "symbols"}, set(), ROOT)[1]                # text required
    assert f("search", {"text": "x", "corpus": "everything"}, set(), ROOT)[1]
    args, err = f("search", {"text": "x", "corpus": "prose", "limit": 500,
                             "target": "/etc"}, set(), ROOT)
    assert err is None and args == {"text": "x", "corpus": "prose", "limit": 50}, args
    assert f("search", {"text": "x", "limit": 0}, set(), ROOT)[0]["limit"] == 1
    args, err = f("search", {"text": "x", "limit": -float("inf")}, set(), ROOT)
    assert args is None and err


def t29_explore_args_refuses_other_tools():
    for tool in ("index", "propose_declaration", "rm"):
        args, err = server._explore_args(tool, {"action": "refresh"}, set(), ROOT)
        assert args is None and "dossier" in err and "search" in err, (tool, err)


def t30_call_key():
    k = server._call_key
    assert k("dossier", {"subject": "a", "depth": 2}) == k("dossier", {"depth": 2, "subject": "a"})
    assert k("dossier", {"subject": "a"}) != k("dossier", {"subject": "b"})
    assert k("dossier", {"subject": "a"}) != k("search", {"subject": "a"})


def t31_evidence_cap_found_and_budget():
    ev = server._ExploreEvidence(budget=1000, result_cap=100)
    big = json.dumps({"subject": "x", "subject_kind": "function", "file": "a.c",
                      "body": "y" * 300})
    fed = ev.add("dossier", {"subject": "x"}, big, False)
    assert fed is not None and fed.startswith(big[:100]), fed[:120]
    assert "⚠" in fed and f"{len(big):,}" in fed, fed
    assert ev.any_found is True, "found must be judged on the FULL text"
    assert ev.used == len(fed) and ev.remaining == 1000 - len(fed), (ev.used, ev.remaining)
    assert ev.truncated == 1
    used = ev.used
    small = json.dumps({"subject": "z", "found": False}) + " " * 40
    for _ in range(20):
        r = ev.add("dossier", {"subject": "z"}, small, False)
        if r is None:
            break
    assert r is None and ev.exhausted is True, "an overrunning add must be refused"
    assert ev.used <= 1000 and ev.used >= used


def t32_evidence_budget_from_window():
    saved = {k: os.environ.get(k) for k in ("IGORLM_MAX_INPUT_TOKENS",
                                             "IGORLM_EXPLORE_EVIDENCE_CHARS")}
    try:
        q = "Who calls _repo_root?"
        os.environ["IGORLM_MAX_INPUT_TOKENS"] = "100000"
        # feature_lmstudio_multi_engine Task 3.4 (deliberate edit): model_key is required
        # (H2-10); the migrated value is the same for both kinds, values unchanged.
        window = server._max_input_chars("fast")
        want = min(200_000, window - server._explore_reserve(q, 8))
        got = server._explore_budget(q, 8, model_key="fast")
        assert got == want, (got, want)
        os.environ["IGORLM_EXPLORE_EVIDENCE_CHARS"] = "5000"
        assert server._explore_budget(q, 8, model_key="fast") == 5000
        os.environ["IGORLM_MAX_INPUT_TOKENS"] = "10"
        assert server._explore_budget(q, 8, model_key="fast") == 0
        assert server._ExploreEvidence(budget=0, result_cap=100).exhausted is True
        assert server._ExploreEvidence(budget=-5, result_cap=100).remaining == 0
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def t33_tool_surface():
    tools = server.CLEW_EXPLORE_TOOLS
    json.dumps(tools)
    assert {t["function"]["name"] for t in tools} == {"dossier", "search"}
    assert '"target"' not in json.dumps(tools)
    props = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in tools}
    assert set(props["dossier"]["direction"]["enum"]) == {"forward", "backward"}
    assert set(props["search"]["corpus"]["enum"]) == {"symbols", "prose", "files", "config",
                                                      "locks", "threads"}
    # sub_index is offered only to a root that has a built sub-index
    plain = server._explore_tools(frozenset())
    assert '"sub_index"' not in json.dumps(plain) and '"target"' not in json.dumps(plain)
    assert '"sub_index"' in json.dumps(server._explore_tools(frozenset({"first-party"})))
    assert '"sub_index"' in json.dumps(tools), "the constant must stay the full surface"


def t34_clamps():
    lo = server._explore_clamps(0, 0)
    hi = server._explore_clamps(99, 10 ** 9)
    assert lo[0] == 1 and hi[0] == 16, (lo, hi)
    assert lo[1] >= 100 and hi[1] <= 8000 and lo[1] < hi[1], (lo, hi)
    assert server._explore_clamps(8, 1500) == (8, 1500)


# ---- TM-04..TM-16: the loop (D1/D2/D3, approved) --------------------------------------
def tm04_happy_path():
    model = D1([tool_turn(("search", {"text": "repo root"})),
                tool_turn(("dossier", {"subject": "_repo_root", "direction": "back",
                                       "depth": 2})),
                answer(GROUNDED)])
    sess = D2(by_tool)
    with _Explore(model, sess) as x:
        out = x.run()
        rows = x.ledger()
    try:
        assert out.startswith(SENTINEL), out[:200]
        assert GROUNDED in out and "IGORLM ERROR" not in out, out[:400]
        path, tr = transcript(out)
        tools_called = [r["tool"] for r in tr["records"] if r["type"] == "call"]
        assert tools_called == ["search", "dossier"], tools_called
        assert rows and rows[-1]["ok"] is True and rows[-1]["tool"] == "clew_explore", rows
        assert sess.opens == 1 and sess.closes == 1, (sess.opens, sess.closes)
        assert sess.calls[1] == ("dossier", {"subject": "_repo_root", "direction": "backward",
                                             "depth": 2, "max_body_lines": 80}), sess.calls
        assert all(c["tools"] for c in model.calls), "tools withheld on a normal turn"
        second = model.calls[1]["messages"]
        echo = [m for m in second if m.get("role") == "assistant"][-1]
        assert echo["tool_calls"][0]["id"] == "call1x0"
        assert tool_msgs(second)[0]["tool_call_id"] == "call1x0"
        assert x.fresh_calls == [x.root]
    finally:
        x.cleanup()


def tm05_zero_tool_calls_is_refused():
    model = D1([answer("It is called by foo in src/a.c")])
    sess = D2(by_tool)
    with _Explore(model, sess) as x:
        out = x.run()
        rows = x.ledger()
    try:
        assert out.startswith("IGORLM ERROR"), out[:200]
        assert "src/a.c" not in out and "called by foo" not in out, out
        assert rows[-1]["ok"] is False and rows[-1]["kind"] == "NoToolCalls", rows
        assert sess.calls == [] and sess.closes == sess.opens
    finally:
        x.cleanup()


def tm06_no_found_evidence_is_refused():
    def respond(tool, args):
        if tool == "search":
            return SEARCH_NONE
        return DOSSIERS_NONE_FOUND if isinstance(args["subject"], list) else DOSSIER_NOT_FOUND
    model = D1([tool_turn(("search", {"text": "frobnicate"})),
                tool_turn(("dossier", {"subject": "frobnicate_widget_qq"}),
                          ("dossier", {"subject": ["a_qq", "b_qq"]})),
                answer("frobnicate_widget_qq is defined in src/widget.c:12")])
    with _Explore(model, D2(respond)) as x:
        out = x.run("Who calls frobnicate_widget_qq?")
        rows = x.ledger()
    try:
        assert out.startswith("IGORLM ERROR"), out[:200]
        assert "src/widget.c" not in out, out
        assert rows[-1]["kind"] == "NoEvidence", rows[-1]
    finally:
        x.cleanup()


def tm07_ungrounded_citation_is_withheld():
    model = D1([tool_turn(("dossier", {"subject": "_repo_root"})),
                answer("Called from src/ghost.c:12 and igorlm/server.py:1582.")])
    with _Explore(model, D2(by_tool)) as x:
        out = x.run()
        rows = x.ledger()
    try:
        assert out.startswith("IGORLM ERROR"), out[:200]
        assert "ghost.c" in out and "Called from" not in out, out
        path, _ = transcript(out)
        assert os.path.exists(path)
        assert rows[-1]["kind"] == "UngroundedAnswer", rows[-1]
    finally:
        x.cleanup()


def tm08_step_budget_forces_one_final_turn_without_tools():
    model = D1([tool_turn(("dossier", {"subject": f"s{i}"})) for i in range(3)]
               + [answer(GROUNDED)])
    with _Explore(model, D2(by_tool)) as x:
        out = x.run(max_steps=3)
    try:
        assert len(model.calls) == 4, len(model.calls)
        assert [bool(c["tools"]) for c in model.calls] == [True, True, True, False]
        assert "⚠ step budget exhausted" in out and GROUNDED in out, out[:400]
        assert model.calls[3]["messages"][-1]["role"] == "user"
    finally:
        x.cleanup()


def tm09_evidence_budget_forces_final_and_is_never_overrun():
    big = json.dumps({"subject": "x", "subject_kind": "function",
                      "file": "igorlm/server.py", "body": "z" * 1900})
    model = D1([tool_turn(("dossier", {"subject": "a"})),
                tool_turn(("dossier", {"subject": "b"})),
                answer(GROUNDED)])
    with _Explore(model, D2(lambda t, a: big),
                  env={"IGORLM_EXPLORE_EVIDENCE_CHARS": "3000"}) as x:
        out = x.run()
    try:
        assert "⚠ evidence budget exhausted" in out, out[:400]
        assert GROUNDED in out
        assert model.calls[-1]["tools"] is None
        _, tr = transcript(out)
        fed = sum(len(r["result_fed"]) for r in tr["records"]
                  if r["type"] == "call" and r.get("fed"))
        assert 0 < fed <= 3000, fed
    finally:
        x.cleanup()


def tm10_hostile_and_broken_calls():
    model = D1([
        tool_turn(("dossier", '{"subject": '),                              # malformed
                  ("index", {"action": "refresh"}),                         # unknown tool
                  ("dossier", {"subject": "_repo_root", "target": "/etc"}),  # target dropped
                  ("dossier", {"subject": "_repo_root", "sub_index": "vendor-x"})),
        tool_turn(("dossier", {"subject": "_repo_root"})),                  # duplicate
        answer(GROUNDED)])
    sess = D2(by_tool)
    with _Explore(model, sess) as x:
        out = x.run()
    try:
        assert sess.calls == [("dossier", {"subject": "_repo_root", "max_body_lines": 80})], \
            sess.calls
        results = tool_msgs(model.calls[1]["messages"])
        assert [m["tool_call_id"] for m in results] == [f"call1x{i}" for i in range(4)]
        for i in (0, 1, 3):
            assert results[i]["content"].startswith("ERROR"), results[i]["content"]
        assert "vendor-x" in results[3]["content"]
        dup = tool_msgs(model.calls[2]["messages"])[-1]["content"]
        assert "duplicate" in dup.lower(), dup
        assert GROUNDED in out and "IGORLM ERROR" not in out, out[:300]
    finally:
        x.cleanup()


def tm11_more_than_four_calls_in_one_turn():
    model = D1([tool_turn(*[("dossier", {"subject": f"s{i}"}) for i in range(6)]),
                answer(GROUNDED)])
    sess = D2(by_tool)
    with _Explore(model, sess) as x:
        out = x.run()
    try:
        assert len(sess.calls) == 4, sess.calls
        results = tool_msgs(model.calls[1]["messages"])
        assert [m["tool_call_id"] for m in results] == [f"call1x{i}" for i in range(6)]
        assert all("skipped: max 4 per step" in m["content"] for m in results[4:]), results
        assert GROUNDED in out
    finally:
        x.cleanup()


def tm12_clew_dies_mid_loop():
    # (a) after evidence: forced final answer, loudly PARTIAL
    model = D1([tool_turn(("dossier", {"subject": "_repo_root"})),
                tool_turn(("dossier", {"subject": "other"})),
                answer(GROUNDED)])
    sess = D2(by_tool, die_on=2)
    with _Explore(model, sess) as x:
        out = x.run()
    try:
        assert "⚠ PARTIAL — clew session died" in out and GROUNDED in out, out[:400]
        assert model.calls[-1]["tools"] is None
        assert sess.closes == 1
    finally:
        x.cleanup()
    # (b) before any evidence: fail loud
    model = D1([tool_turn(("dossier", {"subject": "_repo_root"}))])
    sess = D2(by_tool, die_on=1)
    with _Explore(model, sess) as x:
        out = x.run()
        rows = x.ledger()
    try:
        assert out.startswith("IGORLM ERROR"), out[:200]
        assert rows[-1]["ok"] is False and rows[-1]["kind"] == "ClewSessionDead", rows[-1]
        assert len(model.calls) == 1 and sess.closes == 1
    finally:
        x.cleanup()


def tm13_balancer_errors_go_through_err():
    errors = [urllib.error.HTTPError("http://x", 503, "busy", {}, io.BytesIO(b"busy")),
              server.EmptyAnswer("finish=length; retry also empty"),
              server.PolicyUnavailable("routing mode needs balanced-fast")]
    for e in errors:
        model = D1([tool_turn(("dossier", {"subject": "_repo_root"})), e])
        sess = D2(by_tool)
        with _Explore(model, sess) as x:
            out = x.run()
            rows = x.ledger()
        try:
            assert out.startswith("IGORLM ERROR"), (type(e).__name__, out[:200])
            assert rows[-1]["ok"] is False and rows[-1]["kind"] == type(e).__name__, rows[-1]
            assert sess.closes == 1
            if isinstance(e, urllib.error.HTTPError):
                assert "HTTP 503" in out, out
        finally:
            x.cleanup()


def tm14_empty_turns_and_length():
    # (a) empty, nudge, empty again -> fail loud
    model = D1([answer(""), answer("")])
    with _Explore(model, D2(by_tool)) as x:
        out = x.run()
        rows = x.ledger()
    try:
        assert out.startswith("IGORLM ERROR"), out[:200]
        assert model.calls[1]["messages"][-1]["role"] == "user", "no nudge was sent"
        assert rows[-1]["ok"] is False
    finally:
        x.cleanup()
    # (b) final answer cut at max tokens
    model = D1([tool_turn(("dossier", {"subject": "_repo_root"})),
                answer(GROUNDED, finish="length")])
    with _Explore(model, D2(by_tool)) as x:
        out = x.run()
    try:
        assert GROUNDED in out and "⚠ ANSWER CUT OFF" in out, out[:400]
    finally:
        x.cleanup()
    # (c) a tool turn cut at max tokens: truncated args -> error result, loop continues
    model = D1([tool_turn(("dossier", '{"subject": "_repo'), finish="length"),
                tool_turn(("dossier", {"subject": "_repo_root"})),
                answer(GROUNDED)])
    sess = D2(by_tool)
    with _Explore(model, sess) as x:
        out = x.run()
    try:
        assert len(sess.calls) == 1, sess.calls
        assert tool_msgs(model.calls[1]["messages"])[0]["content"].startswith("ERROR")
        assert GROUNDED in out and "IGORLM ERROR" not in out, out[:300]
    finally:
        x.cleanup()


def tm15_deadline_forces_final_and_stops_clew_calls():
    # Two tool turns, then the answer: without the deadline, turn 3 would be a normal
    # turn WITH tools; with it, turn 3 is the forced final (tools withheld).
    model = D1([tool_turn(("dossier", {"subject": f"s{i}"})) for i in range(2)]
               + [answer(GROUNDED)])
    sess = D2(by_tool, sleep=1.5)
    with _Explore(model, sess, env={"IGORLM_EXPLORE_DEADLINE": "2"}) as x:
        out = x.run()
    try:
        assert "⚠ time budget exhausted" in out and GROUNDED in out, out[:400]
        assert len(sess.calls) == 2, sess.calls
        assert model.calls[-1]["tools"] is None
    finally:
        x.cleanup()


def tm15b_model_turn_timeout_forces_final_on_time_bound():
    """FR-9: a MODEL turn that overruns its remaining-deadline cap (TimeoutError) is the
    time bound — forced final from the evidence, not a hard error discarding it."""
    model = D1([tool_turn(("dossier", {"subject": "_repo_root"})),
                TimeoutError(), answer(GROUNDED)])
    sess = D2(by_tool)
    with _Explore(model, sess) as x:
        out = x.run()
    try:
        assert "⚠ time budget exhausted" in out and GROUNDED in out, out[:400]
        assert "900s" not in out and "IGORLM ERROR" not in out, out[:400]
        assert model.calls[-1]["tools"] is None
        assert sess.closes == 1
    finally:
        x.cleanup()
    # ... and with no evidence yet, a loud refusal naming the time bound (never "900s")
    model = D1([TimeoutError()])
    with _Explore(model, D2(by_tool)) as x:
        out = x.run()
        rows = x.ledger()
    try:
        assert out.startswith("IGORLM ERROR") and "900s" not in out, out[:300]
        assert "time" in out.lower(), out[:300]
        assert rows[-1]["ok"] is False and rows[-1]["kind"] == "TimeBudget", rows[-1]
    finally:
        x.cleanup()


def tm15c_clew_call_cut_by_deadline_is_the_time_bound():
    """A clew call cut short because the DEADLINE was near reports the time bound, never
    "PARTIAL — clew session died"."""
    model = D1([tool_turn(("dossier", {"subject": "a"})),
                tool_turn(("dossier", {"subject": "b"})),
                answer(GROUNDED)])
    sess = D2(by_tool, sleep=[0, 5])
    with _Explore(model, sess, env={"IGORLM_EXPLORE_DEADLINE": "2"}) as x:
        out = x.run()
    try:
        assert "⚠ time budget exhausted" in out and GROUNDED in out, out[:400]
        assert "PARTIAL" not in out, out[:400]
        assert model.calls[-1]["tools"] is None
    finally:
        x.cleanup()


def tm15d_final_turn_timeout_and_deadline_cut_without_evidence():
    """The forced FINAL turn overrunning its cap, and a clew call cut by the deadline before
    any evidence, are both the time bound: refusal kind TimeBudget, never "900s"."""
    model = D1([tool_turn(("dossier", {"subject": "_repo_root"})), TimeoutError(),
                TimeoutError()])
    with _Explore(model, D2(by_tool)) as x:
        out = x.run()
        rows = x.ledger()
    try:
        assert out.startswith("IGORLM ERROR") and "900s" not in out, out[:300]
        assert rows[-1]["kind"] == "TimeBudget", rows[-1]
    finally:
        x.cleanup()
    model = D1([tool_turn(("dossier", {"subject": "a"}))])
    with _Explore(model, D2(by_tool, sleep=[5]),
                  env={"IGORLM_EXPLORE_DEADLINE": "2"}) as x:
        out = x.run()
        rows = x.ledger()
    try:
        assert out.startswith("IGORLM ERROR") and "time" in out.lower(), out[:300]
        assert rows[-1]["kind"] == "TimeBudget", rows[-1]
    finally:
        x.cleanup()


def t35_flock_holders_reads_proc_locks():
    """M2 detector on a REAL lock held by a REAL child process (no double). The child takes
    the lock as IgorLM takes one on this system (igorlm.hostos.locks: flock on Linux). Where
    the system lists lock holders (Linux, /proc/locks: hostprocs.LOCK_HOLDERS_KNOWN) the
    holder is found; where it lists none (Windows) no holder is ever known, the answer is the
    empty set, and the timeout rule then kills the child instead of leaving it (t36)."""
    import subprocess
    from igorlm.hostos import procs as hostprocs
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # The interpreter itself (on Windows a venv's python.exe is a launcher whose child would
    # hold the lock, and outlive the launcher's kill by a moment).
    python = getattr(sys, "_base_executable", None) or sys.executable
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "clew.db.buildlock")
        open(path, "w").close()
        assert server._flock_holders(path) == set()
        holder = subprocess.Popen(
            [python, "-c",
             "import os,sys,time; sys.path.insert(0, sys.argv[2]); "
             "from igorlm.hostos import locks; fd=os.open(sys.argv[1], os.O_RDWR); "
             "locks.acquire(fd); print('locked', flush=True); time.sleep(30)",
             path, root], stdout=subprocess.PIPE, text=True)
        try:
            assert holder.stdout.readline().strip() == "locked"
            known = {holder.pid} if hostprocs.LOCK_HOLDERS_KNOWN else set()
            assert server._flock_holders(path) == known, server._flock_holders(path)
            assert known <= server._flock_holders(None), "any-lock form misses it"
            assert server._timeout_action(holder.pid, server._flock_holders()) == (
                "detach" if known else "kill")
        finally:
            holder.kill()
            holder.wait()
            holder.stdout.close()
        assert server._flock_holders(path) == set()
        assert server._flock_holders(os.path.join(d, "absent.buildlock")) == set()


def t36_timeout_action_detaches_only_a_building_child():
    """M2 decision: a timed-out call KILLS the child (NFR-7) unless the child itself holds
    the target's build lock — then it is left to finish detached (bounded lifetime)."""
    act = server._timeout_action
    assert act(child_pid=4242, holders={4242}) == "detach"
    assert act(child_pid=4242, holders={777}) == "kill"        # another process builds
    assert act(child_pid=4242, holders=set()) == "kill"
    assert act(child_pid=None, holders={4242}) == "kill"        # unknown child: NFR-7
    # the lifetime cap counts from SPAWN: a child already at its cap is never detached
    assert act(child_pid=4242, holders={4242}, life_left=0) == "kill"
    # a few seconds of life left is NOT worth detaching for (the refresh job's 3600 s
    # timeout lands milliseconds from the cap): deterministic kill, no misleading log
    assert act(child_pid=4242, holders={4242}, life_left=0.005) == "kill"
    assert act(child_pid=4242, holders={4242}, life_left=server._ClewSession.CLOSE_GRACE) \
        == "kill"
    assert act(child_pid=4242, holders={4242}, life_left=600) == "detach"


def tm16_unindexed_root_never_opens_a_session():
    model = D1([])
    sess = D2(by_tool)
    with _Explore(model, sess, register=False) as x:
        out = x.run()
        rows = x.ledger()
    try:
        assert out.startswith("IGORLM ERROR") and "not indexed" in out, out[:300]
        assert sess.opens == 0 and model.calls == [] and x.fresh_calls == []
        assert rows[-1]["kind"] == "NotIndexed", rows[-1]
    finally:
        x.cleanup()


# ---- feature_offset_gaps_round2 Phase 3 ---------------------------------------------------
def rt30_one_shared_budget_default_3000_clamped_at_6000():
    """RT-3.0 (FR-3.1): the default is 3,000 and the clamp's top 6,000; the docstring says
    every turn shares it. The top stays inside the answer margin the local window keeps
    free (BUDGET_MARGIN_TOKENS), so a bigger answer never shrinks the evidence budget."""
    default = inspect.signature(EXPLORE).parameters["max_answer_tokens"].default
    assert default == 3000, default
    assert server.EXPLORE_ANSWER_TOKENS == (100, 6000), server.EXPLORE_ANSWER_TOKENS
    assert server._explore_clamps(8, 6000) == (8, 6000)
    assert server._explore_clamps(8, 10 ** 9) == (8, 6000)
    assert server._explore_clamps(8, 4500) == (8, 4500), "the old 4,000 top is gone"
    assert server.EXPLORE_ANSWER_TOKENS[1] < server.BUDGET_MARGIN_TOKENS
    q = "Who calls _repo_root?"
    assert server._explore_budget(q, 8, model_key="fast") == min(          # Task 3.4 edit
        200_000, server._max_input_chars("fast") - server._explore_reserve(q, 8))
    doc = " ".join((EXPLORE.__doc__ or "").split())
    assert "max_answer_tokens" in doc and "every model turn" in doc, doc


def t31_every_turn_and_the_forced_final_get_the_clamped_budget():
    """T-3.1 (TM-3C): the tool turns and the forced final turn are each sent the call's
    clamped max_answer_tokens: 3,000 by default, 6,000 for anything above the clamp."""
    for kw, want in (({}, 3000), ({"max_answer_tokens": 10 ** 6}, 6000),
                     ({"max_answer_tokens": 4500}, 4500)):
        model = D1([tool_turn(("dossier", {"subject": "_repo_root"})), answer(GROUNDED)])
        with _Explore(model, D2(by_tool)) as x:
            out = x.run(max_steps=1, **kw)
            (row,) = x.ledger()
        try:
            assert "⚠ step budget exhausted" in out and GROUNDED in out, out[:300]
            assert [c["max_tokens"] for c in model.calls] == [want, want], model.calls
            assert [bool(c["tools"]) for c in model.calls] == [True, False]
            assert row["max_answer_tokens"] == kw.get("max_answer_tokens", 3000), row
        finally:
            x.cleanup()


def t310_explore_answers_question_named_files_with_a_note():
    """FR-3.4 (pure, no double: a real _ExploreRun fed one found dossier): a cited file the
    question names is not refused, and the head says so; one invented file still refuses
    (UngroundedAnswer); a bare word never grounds a file (EC-3.5)."""
    saved = server.LEDGER_DIR, server.LEDGER
    with tempfile.TemporaryDirectory() as tmp:
        server.LEDGER_DIR, server.LEDGER = tmp, os.path.join(tmp, "ledger.jsonl")
        try:
            def run(question):
                r = server._ExploreRun(question, "/r", "fast", 8, 3000, frozenset(), "")
                r.requested = 1
                r.ev.add("dossier", {"subject": "_repo_root"}, DOSSIER_FOUND, False)
                return r
            named = "Is _repo_root read from config/paths.json?"
            text = "Yes: config/paths.json, via igorlm/server.py:1434."
            r = run(named)
            assert server._explore_gate(r, text, None) is None
            out = server._explore_finish(run(named), answer=text, finish="stop")
            assert "config/paths.json, named in your question" in out, out[:400]
            assert out.index("named in your question") < out.index(text), out[:400]
            kind, _ = server._explore_gate(run(named), text + " And src/ghost.c:3.", None)
            assert kind == "UngroundedAnswer"
            kind, _ = server._explore_gate(run("Is it the paths config?"), text, None)
            assert kind == "UngroundedAnswer"
        finally:
            server.LEDGER_DIR, server.LEDGER = saved


# ---- RT-01..RT-07, RTM-01: bug_clew_explore_sub_index_target ---------------------------
# clew 1.3.0 refuses `sub_index` without `target` (live 2026-11-16), so the sanitiser sends
# the pinned root with every sub-index call — and only then.
def rt01_search_with_sub_index_carries_the_pinned_target():
    args, err = server._explore_args("search", {"text": "x", "sub_index": "first-party"},
                                     {"first-party"}, ROOT)
    assert err is None, err
    assert args == {"text": "x", "sub_index": "first-party", "target": ROOT}, args


def rt02_dossier_with_sub_index_carries_the_pinned_target():
    args, err = server._explore_args("dossier", {"subject": "x", "sub_index": "first-party"},
                                     {"first-party"}, ROOT)
    assert err is None, err
    assert args == {"subject": "x", "max_body_lines": 80, "sub_index": "first-party",
                    "target": ROOT}, args


def rt03_target_is_never_the_models():
    f = server._explore_args
    for tool, base in (("search", {"text": "x"}), ("dossier", {"subject": "x"})):
        args, err = f(tool, dict(base, target="/etc", sub_index="first-party"),
                      {"first-party"}, ROOT)
        assert err is None and args["target"] == ROOT, (tool, args, err)
        assert "/etc" not in json.dumps(args), args
        args, err = f(tool, dict(base, target="/etc"), {"first-party"}, ROOT)
        assert err is None and "target" not in args, (tool, args, err)


def rt04_calls_without_sub_index_are_unchanged():
    f = server._explore_args
    for built in (set(), {"first-party"}):
        got = f("search", {"text": "x", "corpus": "prose", "limit": 500}, built, ROOT)
        assert got == ({"text": "x", "corpus": "prose", "limit": 50}, None), got
        assert json.dumps(got[0]) == '{"text": "x", "corpus": "prose", "limit": 50}', got
        got = f("dossier", {"subject": "x"}, built, ROOT)
        assert got == ({"subject": "x", "max_body_lines": 80}, None), got
        assert json.dumps(got[0]) == '{"subject": "x", "max_body_lines": 80}', got


def rt05_unbuilt_sub_index_is_refused_and_nothing_is_emitted():
    f = server._explore_args
    cases = [("vendor-x", {"first-party"}), ("", {"first-party"}), (42, {"first-party"}),
             (["first-party"], {"first-party"}), ("first-party", set()),
             ("first-party", frozenset()), ("vendor-zlib", set())]
    for tool, base in (("search", {"text": "x"}), ("dossier", {"subject": "x"})):
        for si, built in cases:
            args, err = f(tool, dict(base, sub_index=si), built, ROOT)
            assert args is None and err and "sub_index" in err, (tool, si, built, args, err)
            assert ROOT not in err, err


def rt06_sub_index_and_target_are_emitted_together_or_not_at_all():
    f = server._explore_args
    built = {"first-party", "vendor-zlib"}
    table = [("search", {"text": "x"}),
             ("search", {"text": "x", "sub_index": None}),                  # EC-05
             ("search", {"text": "x", "sub_index": None, "target": "/etc"}),
             ("search", {"text": "x", "target": ROOT}),
             ("search", {"text": "x", "sub_index": "first-party"}),
             ("search", {"text": "x", "corpus": "files", "limit": 3,
                         "sub_index": "vendor-zlib", "target": "/etc"}),
             ("dossier", {"subject": "x"}),
             ("dossier", {"subject": "x", "sub_index": None}),
             ("dossier", {"subject": ["a", "b"], "depth": 3, "direction": "back",
                          "sub_index": "first-party"}),
             ("dossier", {"subject": "x", "target": "/etc", "sub_index": "vendor-zlib"}),
             ("dossier", {"subject": "x", "kind": "function", "max_neighbors": 5})]
    with_si = 0
    for tool, raw in table:
        args, err = f(tool, raw, built, ROOT)
        assert err is None, (tool, raw, err)
        assert ("sub_index" in args) == ("target" in args), (tool, raw, args)
        if "sub_index" in args:
            with_si += 1
            assert args["target"] == ROOT and args["sub_index"] == raw["sub_index"], args
    assert with_si == 4, with_si


def rt07_built_set_is_rechecked_per_sub_index_call_and_fails_closed():
    """EC-08 (pure, no double: real registry files, a real _ExploreRun, and NO session —
    a refused call never reaches one, so `sess` is None). The run's built set was read at
    the start; a sub-index whose clew.db has gone since must be refused, because with
    `target` clew would BUILD it."""
    saved = os.environ.get("CLEW_STATE_HOME")
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.realpath(os.path.join(tmp, "repo"))
        os.makedirs(root)
        home, dbs = write_registry(tmp, root, sub_indexes=("first-party",))
        os.environ["CLEW_STATE_HOME"] = home
        try:
            built = server.clew_state.lookup(root).built_sub_indexes
            assert built == frozenset({"first-party"}), built
            run = server._ExploreRun("q?", root, "fast", 8, 3000, built, "")

            def one(args):
                rec = {}
                text = server._explore_one(run, None, {"name": "search",
                                                       "arguments": json.dumps(args)}, rec)
                return text, rec
            os.unlink(dbs["first-party"])                 # the part is no longer built
            assert "first-party" in run.built, "the run's own copy is stale by design"
            text, rec = one({"text": "x", "sub_index": "first-party"})
            assert text.startswith("ERROR") and "first-party" in text, text
            assert "not a built sub-index" in rec["refused"] and "args" not in rec, rec
            open(dbs["first-party"], "w").close()         # built again: still fails closed
            os.unlink(os.path.join(home, "targets.json"))  # when the registry is unreadable
            text, rec = one({"text": "y", "sub_index": "first-party"})
            assert text.startswith("ERROR") and "refused" in rec and "args" not in rec, rec
            assert run.ev.seen == {} and run.bound == "", (run.ev.seen, run.bound)
            # a call without sub_index never reads the registry: it gets the run's own set
            assert server._explore_built(run, {"text": "x"}) is run.built
        finally:
            if saved is None:
                os.environ.pop("CLEW_STATE_HOME", None)
            else:
                os.environ["CLEW_STATE_HOME"] = saved


def rtm01_loop_sends_target_with_sub_index_and_only_then():
    """RTM-01 (APPROVED 2026-11-16): D1 scripts the calls, D2 records what the loop sent,
    D3 fails on any spawn. The registry holds a built `first-party` (real fixture files)."""
    model = D1([tool_turn(("search", {"text": "repo root", "sub_index": "first-party"})),
                tool_turn(("dossier", {"subject": "_repo_root", "sub_index": "first-party",
                                       "target": "/etc"})),
                tool_turn(("search", {"text": "root of repo", "target": "/etc"})),
                answer(GROUNDED)])
    sess = D2(by_tool)
    with _Explore(model, sess, sub_indexes=("first-party",)) as x:
        out = x.run()
    try:
        assert sess.root == x.root, (sess.root, x.root)
        assert sess.calls == [
            ("search", {"text": "repo root", "sub_index": "first-party", "target": x.root}),
            ("dossier", {"subject": "_repo_root", "max_body_lines": 80,
                         "sub_index": "first-party", "target": x.root}),
            ("search", {"text": "root of repo"})], sess.calls
        assert '"sub_index"' in json.dumps(model.calls[0]["tools"])
        assert '"target"' not in json.dumps(model.calls[0]["tools"])
        for m in tool_msgs(model.calls[-1]["messages"]):
            assert not m["content"].startswith("ERROR"), m["content"]
        _, tr = transcript(out)
        sent = [r["args"] for r in tr["records"] if r["type"] == "call"]
        assert [a.get("target") for a in sent] == [x.root, x.root, None], sent
        assert GROUNDED in out and "IGORLM ERROR" not in out, out[:300]
    finally:
        x.cleanup()


TESTS = [t23_chat_body_is_byte_identical_for_existing_callers,
         t24_unpack_turn_normalises_tool_calls_and_drops_reasoning,
         t25_strip_think, t26_parse_tool_args, t27_explore_args_dossier,
         t28_explore_args_search, t29_explore_args_refuses_other_tools, t30_call_key,
         t31_evidence_cap_found_and_budget, t32_evidence_budget_from_window,
         t33_tool_surface, t34_clamps,
         tm04_happy_path, tm05_zero_tool_calls_is_refused, tm06_no_found_evidence_is_refused,
         tm07_ungrounded_citation_is_withheld,
         tm08_step_budget_forces_one_final_turn_without_tools,
         tm09_evidence_budget_forces_final_and_is_never_overrun,
         tm10_hostile_and_broken_calls, tm11_more_than_four_calls_in_one_turn,
         tm12_clew_dies_mid_loop, tm13_balancer_errors_go_through_err,
         tm14_empty_turns_and_length, tm15_deadline_forces_final_and_stops_clew_calls,
         tm15b_model_turn_timeout_forces_final_on_time_bound,
         tm15c_clew_call_cut_by_deadline_is_the_time_bound,
         tm15d_final_turn_timeout_and_deadline_cut_without_evidence,
         t35_flock_holders_reads_proc_locks, t36_timeout_action_detaches_only_a_building_child,
         tm16_unindexed_root_never_opens_a_session,
         rt30_one_shared_budget_default_3000_clamped_at_6000,
         t31_every_turn_and_the_forced_final_get_the_clamped_budget,
         t310_explore_answers_question_named_files_with_a_note,
         rt01_search_with_sub_index_carries_the_pinned_target,
         rt02_dossier_with_sub_index_carries_the_pinned_target,
         rt03_target_is_never_the_models, rt04_calls_without_sub_index_are_unchanged,
         rt05_unbuilt_sub_index_is_refused_and_nothing_is_emitted,
         rt06_sub_index_and_target_are_emitted_together_or_not_at_all,
         rt07_built_set_is_rechecked_per_sub_index_call_and_fails_closed,
         rtm01_loop_sends_target_with_sub_index_and_only_then]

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
    sys.exit(1 if failed else 0)
