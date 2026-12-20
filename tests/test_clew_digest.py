#!/usr/bin/env python3
"""Tests for clew_digest's grounding guarantees (2026-08-31).

Measured failure that motivated these: asked about a symbol the index did not hold,
clew_digest fed the model a 2.1 KB found:false stub and the model invented two source
files with plausible signatures and callers (CLEW_SYSTEM already said "never guess" —
prompts are not a guarantee). These pin the two MECHANICAL gates: a missing symbol is
refused without ever asking the model, and an answer citing files absent from the clew
evidence is withheld, not returned.

Since 2026-10-09 (Defects A+B) it also pins: an unindexed root is refused BEFORE clew-mcp
is spawned (clew's query tools build an absent index on their own), search's enrichment
stays silent and spawn-free there, and the freshness policy refreshes exactly the
fixable states.

Since 2026-10-19 (feature_igorlm_share_boost Phase B) it also pins: `subject` as a string
or a list with `qualified` and `kind`; the name-search fallback, ambiguity expansion and the
per-word search retry, all in ONE clew session; the D-8 co-dossiers (direct callees and the
symbols a question names); and the grant decision for not-found or failed clew answers.

Since 2026-11-06 (feature_offset_gaps_round2 Phase 3) it also pins: an ambiguous identity
or a tie of search candidates narrowed by the file, directory or names the question writes
(FR-3.2: one helper at both sites, then a short dossier of at most 6 candidates against the
identifiers the question names); the grant a NOT_FOUND-flagged answer writes for the gate
(FR-3.3b); and files Claude's own question named, which are answered with a note instead
of withheld (FR-3.4).

MOCKING (RULE 5): TM-B1 APPROVED by the user 2026-10-19 (plan "User decisions", D-14):
recorded clew replies (tests/fixtures/clew_replies.json, captured live through
_ClewSession and keyed by shape) stand in for the clew session (`_Replay`, replacing
server._ClewSession), plus the scripted model reply this suite always used. TM-3B APPROVED
by the user 2026-11-06 (feature_offset_gaps_round2 "User decisions"): the same recorded
replies design, with the 2026-11-06 recordings, for the Phase 3 tests.

Run: .venv/bin/python tests/test_clew_digest.py
"""
import asyncio
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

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


# IGORLM_BACKENDS must be set BEFORE importing the module: server.py now loads
# backends.load() at module level too (for the stack healer's CHAT_MODEL/CHAT_CTX/
# CHAT_PARALLEL defaults), so this suite must not depend on whatever backends.toml
# (if any) happens to exist on the host — same hermeticity rule test_lmstudio_balancer.py
# and test_routing_mode.py already follow.
os.environ["IGORLM_BACKENDS"] = _write(LOCAL_ONLY_CONFIG)
from igorlm import answer_signals, server  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unenclosed  # noqa: E402  (a temp directory that lies in no repository)

# A program that exists on every system and that this user may start: it only marks clew as
# "detected", it is never run as clew. (/bin/sh while IgorLM was Linux-only.)
AN_EXECUTABLE = sys.executable

CLEW = getattr(server.clew_digest, "fn", server.clew_digest)

GOOD_DOSSIER = json.dumps({
    "subject": "power_mgr_tick", "found": True, "file": "src/power_mgr.c",
    "lines": [42, 88], "signature": "void power_mgr_tick(void)",
    "callers": [{"name": "main_loop", "file": "src/main.c", "line": 130}]})

# Recorded 2026-10-19 from this repository's own clew index, keyed by reply shape (TM-B1).
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures",
                       "clew_replies.json")) as _f:
    SHAPES = json.load(_f)["shapes"]


def shape(name):
    """One recorded reply, as clew-mcp's text (JSON, indent 2)."""
    return json.dumps(SHAPES[name]["reply"], indent=2)


def req(tool, **args):
    """The key of one clew request in a `_Replay` script: tool and arguments, exactly."""
    return json.dumps([tool, args], sort_keys=True)


class _Replay:
    """TM-B1: recorded clew replies standing in for the clew session (the
    `_ClewSession(root, open_timeout=...)` factory and the session itself). `script` is a
    list of (tool, text, is_error) served in call order, or a dict {req(...): text} served
    by EXACT request; an unscripted request fails the test. Records every request and
    counts opens; die_on=k makes call k raise ClewSessionDead, as a dead clew-mcp does."""
    def __init__(self, script, die_on=None, error_on=None):
        self.script = list(script) if isinstance(script, list) else dict(script)
        self.die_on, self.error_on, self.requests, self.opens = die_on, error_on, [], 0

    def __call__(self, root, **kw):
        return self

    def __enter__(self):
        self.opens += 1
        return self

    def __exit__(self, *exc):
        return False

    def call(self, tool, args, timeout=None):
        self.requests.append((tool, copy.deepcopy(args)))
        if self.die_on is not None and len(self.requests) >= self.die_on:
            raise server.ClewSessionDead("recorded: clew-mcp exited")
        if self.error_on == len(self.requests):        # a protocol error reply: session lives
            raise RuntimeError("recorded: clew refused the request")
        if isinstance(self.script, list):
            assert self.script, f"unscripted clew call {tool} {args}"
            t, text, err = self.script.pop(0)
            assert t == tool, (t, tool, args)
            return tool, text, err
        key = req(tool, **args)
        assert key in self.script, f"unscripted clew request {key}"
        return tool, self.script[key], False


class _Ctx:
    """Isolate the ledger, neutralize freshness/spawn, script clew + model replies."""
    def __init__(self, clew_results, chat_answer=None, die_on=None, error_on=None):
        self.clew_results, self.chat_answer = clew_results, chat_answer
        self.session = _Replay(clew_results, die_on, error_on)
        self.chat_calls, self.messages = 0, None

    def __enter__(self):
        self.saved = {k: getattr(server, k, None) for k in
                      ("LEDGER_DIR", "LEDGER", "CLEW_MCP", "_clew_ensure_fresh",
                       "_clew_call", "_chat", "_ClewSession", "CLEW_CODOSSIER")}
        self.tmp = tempfile.TemporaryDirectory()
        # clew_digest now refuses an unindexed root BEFORE spawning anything, so the
        # root these tests ask about (target=".") must be registered + built in a real
        # throwaway registry — real files via CLEW_STATE_HOME, not a mock.
        self.registry = _registry(self.tmp.name, [server._repo_root(".")])
        server.LEDGER_DIR = self.tmp.name
        server.LEDGER = os.path.join(self.tmp.name, "ledger.jsonl")
        server.CLEW_MCP = AN_EXECUTABLE                   # exists + executable, never run
        server._clew_ensure_fresh = lambda root, wait: ""
        server._clew_call = lambda root, calls, timeout=120: self.clew_results
        server._ClewSession = self.session

        def chat(model_key, messages, max_tokens, base=None, model_id=None, extra=None):
            self.chat_calls += 1
            self.messages = copy.deepcopy(messages)
            assert self.chat_answer is not None, "the model must not be consulted here"
            return self.chat_answer, {"prompt_tokens": 1, "completion_tokens": 1}, 5, "stop"
        server._chat = chat
        return self

    def prompt(self):
        """The user message the model was given."""
        return self.messages[-1]["content"]

    def rows(self):
        """This context's own ledger rows — never server.LEDGER, which is the real ledger
        again once the context has exited."""
        return _ledger_rows(os.path.join(self.tmp.name, "ledger.jsonl"))

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(server, k, v)
        self.registry.restore()
        self.tmp.cleanup()


class _registry:
    """Point CLEW_STATE_HOME at `parent`/clew-state with a targets.json registering each
    of `built_roots` (with an empty clew.db) — the same on-disk shape clew writes."""
    def __init__(self, parent, built_roots):
        self.prev = os.environ.get("CLEW_STATE_HOME")
        home = os.path.join(parent, "clew-state")
        table = {}
        for i, root in enumerate(built_roots):
            slug = f"fixture{i}-000000"
            db = os.path.join(home, "targets", slug, "clew.db")
            os.makedirs(os.path.dirname(db), exist_ok=True)
            open(db, "w").close()
            table[slug] = {"db_path": db, "repo_path": root, "slug": slug}
        os.makedirs(home, exist_ok=True)
        with open(os.path.join(home, "targets.json"), "w") as f:
            json.dump(table, f)
        os.environ["CLEW_STATE_HOME"] = home

    def restore(self):
        if self.prev is None:
            os.environ.pop("CLEW_STATE_HOME", None)
        else:
            os.environ["CLEW_STATE_HOME"] = self.prev


def _ledger_rows(ledger):
    if not os.path.exists(ledger):
        return []
    with open(ledger) as f:
        return [json.loads(line) for line in f if line.strip()]


def missing_symbol_is_refused_without_asking_the_model():
    # Since Phase B the miss is searched for first (same session); a search that finds
    # nothing still ends in the refusal, and the model is still never asked.
    stub = json.dumps({"subject": "NoSuchFn", "found": False, "hint": "no such symbol"})
    with _Ctx([("dossier", stub, False), ("search", shape("search_zero"), False),
               ("search", shape("search_zero"), False)]) as ctx:
        out = CLEW("who calls NoSuchFn and from which files?", target=".", subject="NoSuchFn")
        (row,) = ctx.rows()
    assert out.startswith("IGORLM ERROR"), out[:120]
    assert "NoSuchFn" in out and "search" in out.lower(), out[:200]
    assert ctx.chat_calls == 0, "model was consulted on an empty dossier"
    assert row["kind"] == "SymbolNotFound", row


def ungrounded_file_citations_are_withheld():
    with _Ctx([("dossier", GOOD_DOSSIER, False)],
              chat_answer="Callers live in src/ghost_dispatch.c:88 and src/power_mgr.c:42.") as ctx:
        out = CLEW("who calls power_mgr_tick?", target=".", subject="power_mgr_tick")
    assert out.startswith("IGORLM ERROR"), out[:120]
    assert "ghost_dispatch.c" in out, out[:200]
    assert "Callers live in" not in out, "fabricated claim must not be presented"


def grounded_answer_is_returned_intact():
    # Control: the guard must not block answers whose citations all exist in evidence.
    with _Ctx([("dossier", GOOD_DOSSIER, False)],
              chat_answer="Defined in src/power_mgr.c:42; called from src/main.c:130.") as ctx:
        out = CLEW("where is power_mgr_tick defined?", target=".", subject="power_mgr_tick")
    assert "IGORLM ERROR" not in out, out[:200]
    assert "src/power_mgr.c:42" in out


def ungrounded_paths_helper_basics():
    f = server._ungrounded_paths
    ev = GOOD_DOSSIER
    assert f("see src/power_mgr.c:42 and src/main.c", ev) == []
    assert f("see src/ghost.c:1 then src/power_mgr.c", ev) == ["src/ghost.c"]
    assert f("no file citations at all — just prose about callers", ev) == []


# ---- Defect A / B (feature_clew_explore plan, Phase 1) ---------------------------------
# TM-01..TM-03: APPROVED by the user 2026-10-09 (plan's mock-test approval record).
# Doubles used: D3 (a `_clew_call` recorder — a spawn would show up as a recorded call)
# and the existing `_Ctx` neutralised `_clew_ensure_fresh`. TM-03 uses the existing
# scripted-`_clew_call` double only: the real `_clew_status` and `clew_state` run.

def tm01_unindexed_root_is_refused_before_any_spawn():
    """TM-01 (FR-1, FR-3): no status, refresh or query call may reach clew-mcp. The
    unindexed root lies in no repository (tests/unenclosed.py): it is its own root."""
    with _Ctx([]) as ctx, unenclosed.tempdir() as unindexed:
        spawned, fresh_calls = [], []
        server._clew_call = lambda root, calls, timeout=120: spawned.append(calls) or []
        server._clew_ensure_fresh = lambda root, wait: fresh_calls.append(root) or ""
        plain = CLEW("who calls x?", target=unindexed, subject="x")
        # T-13 (feature_clew_index_build FR-9): a `.clew.yaml` makes the root one that
        # clew_build may build, and only then does the refusal name that call.
        open(os.path.join(unindexed, ".clew.yaml"), "w").close()
        out = CLEW("who calls x?", target=unindexed, subject="x")
        rows = _ledger_rows(server.LEDGER)
    assert out.startswith("IGORLM ERROR"), out[:200]
    assert "not indexed" in out and "clew_build(target=" in out, out[:300]
    assert "never builds" not in out, out[:300]
    assert plain.startswith("IGORLM ERROR") and "not indexed" in plain, plain[:300]
    assert "not a repository root" in plain and "clew_build(target=" not in plain, plain[:400]
    assert spawned == [], f"clew-mcp was spawned for an unindexed root: {spawned}"
    assert ctx.session.opens == 0, "a clew session was opened for an unindexed root"
    assert fresh_calls == [], "freshness check ran (it spawns) for an unindexed root"
    assert ctx.chat_calls == 0
    assert rows and rows[-1]["ok"] is False and rows[-1]["tool"] == "clew_digest", rows
    assert rows[-1]["kind"] == "NotIndexed", rows[-1]


def tm02_enrich_never_spawns_for_an_unindexed_root():
    """TM-02 (FR-2): _clew_enrich swallows everything, so only a recorder can prove it."""
    with _Ctx([]), unenclosed.tempdir() as unindexed:
        spawned = []
        server._clew_call = lambda root, calls, timeout=120: spawned.append(calls) or []
        server._clew_ensure_fresh = CLEW_ENSURE_FRESH          # the REAL one: it spawns
        got = server._clew_enrich("some_ident", unindexed)
    assert got == ("", ""), got
    assert spawned == [], f"clew-mcp was spawned for an unindexed root: {spawned}"


def tm03_ensure_fresh_wiring_per_state():
    """TM-03 (FR-4): the refresh started (if any) is refresh_args(state), and the note
    returned is freshness_note(state, detail, job_state)."""
    from igorlm import clew_state
    status = {"repo_path": "/r", "exists": True, "build_version": 7,
              "expected_build_version": 7, "source_changed_files": 0,
              "newest_changed_source": None, "stale": False}
    cases = {
        "current": dict(status),
        "data": dict(status, stale=True, source_changed_files=2, newest_changed_source="a.c",
                     staleness=[{"axis": "data", "message": "m"}]),
        "schema_older": dict(status, stale=True, build_version=6),
        "schema_newer": dict(status, stale=True, build_version=8),
        "code": dict(status, staleness=[{"axis": "code", "message": "m"}]),
        "not_built": dict(status, exists=False, stale=True, build_version=None),
        "unknown": dict(status, stale=True),
    }
    with _Ctx([]):
        server._clew_ensure_fresh = CLEW_ENSURE_FRESH
        for want, st in cases.items():
            refreshes = []

            def clew_call(root, calls, timeout=120, st=st, refreshes=refreshes):
                (tool, args), = calls
                if args == {"action": "status"}:
                    return [("index", json.dumps(st), False)]
                refreshes.append(args)
                return [("index", json.dumps({"action": "refresh", "ok": True}), False)]
            server._clew_call = clew_call
            server._clew_jobs.clear()
            note = server._clew_ensure_fresh("/r-" + want, 10)
            state, detail = clew_state.classify_status(st)
            assert state == want, (want, state)
            expect_args = clew_state.refresh_args(state)
            assert refreshes == ([expect_args] if expect_args else []), (want, refreshes)
            job = "done" if expect_args else "none"
            assert note == clew_state.freshness_note(state, detail, job), (want, note)
        server._clew_jobs.clear()


CLEW_ENSURE_FRESH = server._clew_ensure_fresh


# ---- feature_igorlm_share_boost Phase B -----------------------------------------------
def dossier(subject, body=200, **extra):
    """The dossier request clew_digest sends: the primary/resolution form (200 body lines),
    or a co-dossier (body=60)."""
    return req("dossier", subject=subject, **extra, depth=1, max_body_lines=body)


def search(text, limit=25):
    return req("search", text=text, corpus="symbols", limit=limit)


def _raw(out):
    return re.search(r"kept at (\S+)", out).group(1)


def rtb1_found_symbol_request_and_answer_are_unchanged():
    """RT-B1: a found symbol whose question needs no co-dossier sends exactly main's one
    request (byte for byte), opens one session, feeds the model main's prompt and returns
    main's answer; with `search=` too, main's two requests in main's order."""
    answer = "Defined in src/power_mgr.c:42; called from src/main.c:130."
    q = "where is power_mgr_tick defined?"
    with _Ctx([("dossier", GOOD_DOSSIER, False)], answer) as ctx:
        out = CLEW(q, target=".", subject="power_mgr_tick", evidence=False)
        root = server._repo_root(".")
        rows = ctx.rows()
    assert ctx.session.requests == [("dossier", {"subject": "power_mgr_tick", "depth": 1,
                                                 "max_body_lines": 200})], ctx.session.requests
    assert ctx.session.opens == 1
    joined = f"=== clew dossier ===\n{GOOD_DOSSIER}"
    assert ctx.prompt() == f"REPO: {root}\n{joined}\n\nQUESTION: {q}", ctx.prompt()[:300]
    body = answer_signals.strip_footer(out)
    assert body == f"clew results: {len(joined):,} chars kept at {_raw(out)}\n\n{answer}", body
    (row,) = rows
    assert row["source_bytes"] == len(joined) and "resolved_via" not in row, row
    with _Ctx([("search", shape("search_rows_name"), False),
               ("dossier", GOOD_DOSSIER, False)], answer) as ctx:
        CLEW(q, target=".", subject="power_mgr_tick", search="power", evidence=False)
    assert ctx.session.requests == [
        ("search", {"text": "power", "corpus": "symbols", "limit": 25}),
        ("dossier", {"subject": "power_mgr_tick", "depth": 1, "max_body_lines": 200})]


def tb10_schema_subject_string_or_list_qualified_kind():
    """T-B10 (FR-17): `subject` takes a string or a list of strings; `qualified` and `kind`
    are optional strings passed through to the dossier."""
    tools = {t.name: t.input_schema for t in asyncio.run(server.server.list_tools())}
    props = tools["clew_digest"]["properties"]
    kinds = {json.dumps(a, sort_keys=True) for a in props["subject"].get("anyOf", [])}
    assert json.dumps({"type": "string"}) in kinds, props["subject"]
    assert json.dumps({"items": {"type": "string"}, "type": "array"}) in kinds, props["subject"]
    for name in ("qualified", "kind"):
        assert props[name].get("type") == "string" and props[name].get("default") == "", props
        assert name not in tools["clew_digest"].get("required", []), name


def tb10b_list_subject_qualified_and_kind_are_passed_through():
    """FR-17: a list subject is one dossier request; `qualified` and `kind` go to it
    verbatim; bad shapes are refused before anything opens."""
    with _Ctx([("dossier", shape("dossiers_both_found"), False)], "ok") as ctx:
        CLEW("who calls these?", target=".", subject=["_clew_status", "refresh_args"])
    assert ctx.session.requests[0] == ("dossier", {"subject": ["_clew_status", "refresh_args"],
                                                   "depth": 1, "max_body_lines": 200})
    with _Ctx([("dossier", shape("dossier_qualified_pick"), False)], "ok") as ctx:
        CLEW("who calls main?", target=".", subject="main",
             qualified="igorlm.effectiveness.main", kind="function")
    assert ctx.session.requests[0] == ("dossier", {
        "subject": "main", "qualified": "igorlm.effectiveness.main", "kind": "function",
        "depth": 1, "max_body_lines": 200}), ctx.session.requests
    for bad in ({"subject": [f"n{i}" for i in range(9)]},
                {"subject": ["a", "b"], "qualified": "x.a"}, {"subject": ["a", 3]}):
        with _Ctx([]) as ctx:
            out = CLEW("q?", target=".", **bad)
        assert out.startswith("IGORLM ERROR") and ctx.session.opens == 0, (bad, out[:200])


def tmb1_missing_name_is_resolved_by_search_in_the_same_session():
    """TM-B1 / FR-18 / FR-21: a dotted name clew misses is searched (the whole name, then
    its last component), ranked, dossiered — all in ONE session — and answered with a note
    naming what it was answered for; the row says resolved_via=search."""
    callees = ["_detach", "_flock_holders", "_timeout_action", "close", "ClewSessionDead",
               "ClewCallTimeout"]
    script = {dossier("_ClewSession.call"): shape("dossier_dotted_not_found"),
              search("_ClewSession.call"): shape("search_zero"),
              search("call"): shape("search_rows_call"),
              dossier("call", kind="function"): shape("dossier_ambiguous_two"),
              dossier(callees, body=60): shape("dossiers_both_found")}
    answer = "call is defined at igorlm/server.py:4052; a timeout raises ClewCallTimeout."
    with _Ctx(script, answer) as ctx:
        out = CLEW("what happens in _ClewSession.call on a timeout?", target=".",
                   subject="_ClewSession.call", evidence=False)
        (row,) = ctx.rows()
    assert ctx.session.opens == 1 and ctx.chat_calls == 1, (ctx.session.opens, out[:300])
    assert [r[0] for r in ctx.session.requests] == ["dossier", "search", "search", "dossier",
                                                    "dossier"], ctx.session.requests
    assert "subject `_ClewSession.call` is not in the index; answered for `call`" in out, out
    assert "=== clew dossier (resolved from _ClewSession.call) ===" in ctx.prompt()
    assert "=== clew dossier (callees of call) ===" in ctx.prompt()
    assert row["ok"] is True and row["resolved_via"] == "search", row
    assert row["co_dossiers"] == 6 and "NOT_FOUND" not in row["flags"], row
    assert out.rstrip().endswith(answer) or answer in out


def tmb1_more_than_three_tied_candidates_are_listed_without_the_model():
    """EC-B4 (FR-18): more than 3 candidates tied at the best rank come back as a list to
    pick from; no dossier is pulled and the model is never asked (SymbolAmbiguous)."""
    script = {dossier("mai"): shape("dossier_not_found"),
              search("mai"): shape("search_rows_name")}
    with _Ctx(script) as ctx:
        out = CLEW("what does mai do?", target=".", subject="mai")
        (row,) = ctx.rows()
    assert out.startswith("IGORLM ERROR") and ctx.chat_calls == 0, out[:300]
    for name in ("_is_main_process", "client_main", "MAIN_AGENT"):
        assert name in out, (name, out[:600])
    assert "subject=" in out, out[:600]
    assert (row["ok"], row["kind"]) == (False, "SymbolAmbiguous"), row
    assert len(ctx.session.requests) == 2, ctx.session.requests


def tmb1_file_rows_only_refuse_naming_the_files():
    """EC-B3 (FR-18): a search that finds only files (not followable) — and a spelling
    search that finds nothing — refuses with the nearest files, without the model."""
    script = {dossier("live_clew"): shape("dossier_not_found"),
              search("live_clew"): shape("search_files_only"),
              search("liv cle", limit=50): shape("search_zero")}
    with _Ctx(script) as ctx:
        out = CLEW("who calls live_clew?", target=".", subject="live_clew")
        (row,) = ctx.rows()
    assert out.startswith("IGORLM ERROR") and ctx.chat_calls == 0, out[:300]
    assert "tests/live_clew.py" in out and "igorlm/clew_state.py" in out, out[:600]
    assert row["kind"] == "SymbolNotFound", row


def tmb1_a_close_spelling_is_resolved():
    """FR-18 (the close tier): a misspelt name is found through a search on the leading
    letters of its parts and answered for the close match, with the note."""
    rows = json.dumps({"kind": "matching symbols", "count": 2, "results": [
        {"name": "clew_digest", "kind": "function", "file": "igorlm/server.py"},
        {"name": "test_clew_digest::_Ctx", "kind": "class", "file": "tests/test_clew_digest.py"}]})
    script = {dossier("clew_digset"): shape("dossier_not_found"),
              search("clew_digset"): shape("search_zero"),
              search("cle dig", limit=50): rows,
              dossier("clew_digest", kind="function"): GOOD_DOSSIER}
    with _Ctx(script, "Defined in src/power_mgr.c:42.") as ctx:
        out = CLEW("where is clew_digset defined?", target=".", subject="clew_digset")
        (row,) = ctx.rows()
    assert "answered for `clew_digest`" in out and row["resolved_via"] == "search", out[:400]


def tmb1_ambiguous_with_two_signatures_dossiers_both():
    """EC-B5 (FR-19): a found name with 2 same-name identities: the other one is dossiered
    through `qualified` and the answer covers both (resolved_via=qualified)."""
    script = {dossier("call"): shape("dossier_ambiguous_two"),
              dossier("call", qualified="test_clew_explore.D2.call"):
                  shape("dossier_qualified_pick")}
    with _Ctx(script, "Two: igorlm/server.py:4052 and tests/test_clew_explore.py:146.") as ctx:
        out = CLEW("what does call do?", target=".", subject="call", evidence=False)
        (row,) = ctx.rows()
    assert ctx.chat_calls == 1 and row["resolved_via"] == "qualified", (out[:300], row)
    assert "`call` names 2 symbols" in out, out[:400]
    assert "=== clew dossier (qualified test_clew_explore.D2.call) ===" in ctx.prompt()
    assert len(ctx.session.requests) == 2, ctx.session.requests      # no callees: 2 primaries


def tmb1_more_than_three_signatures_are_returned_to_pick_from():
    """FR-19: more than 3 same-name identities and a question naming none of them: the
    signatures come back for `qualified=`, without the model (SymbolAmbiguous)."""
    with _Ctx({dossier("main"): shape("dossier_ambiguous_many")}) as ctx:
        out = CLEW("what does main do?", target=".", subject="main")
        (row,) = ctx.rows()
    assert out.startswith("IGORLM ERROR") and ctx.chat_calls == 0, out[:300]
    assert "qualified=" in out and "igorlm.effectiveness.main" in out, out[:800]
    assert "9" in out and row["kind"] == "SymbolAmbiguous", (out[:300], row)


def tmb1_a_question_naming_one_identity_narrows_to_it():
    """FR-19: the question names one identity's module: only it is dossiered (through
    `qualified`), the first-picked one is dropped from the evidence, and its callees are
    co-dossiered (D-8)."""
    callees = ["_parse", "colour_wanted", "report_data", "terminal_lines"]
    script = {dossier("main"): shape("dossier_ambiguous_many"),
              dossier("main", qualified="igorlm.effectiveness.main"):
                  shape("dossier_qualified_pick"),
              dossier(callees, body=60): shape("dossiers_both_found")}
    with _Ctx(script, "It is igorlm/effectiveness.py:2041.") as ctx:
        out = CLEW("what does main in effectiveness.py do?", target=".", subject="main",
                   evidence=False)
    assert ctx.chat_calls == 1, out[:300]
    assert "igorlm.balancer.main()" not in ctx.prompt(), "the dropped identity was fed"
    assert "igorlm.effectiveness.main(argv)" in ctx.prompt()
    assert "=== clew dossier (callees of main) ===" in ctx.prompt()


def tmb1_list_subject_resolves_only_the_missing_names():
    """EC-B1 (FR-17/18): in a list subject only the names clew missed are searched; one
    that stays missing is noted, not refused, because the others were found."""
    script = {dossier(["_clew_call", "no_such_fn_xyz"]): shape("dossiers_partial"),
              search("no_such_fn_xyz"): shape("search_zero"),
              search("suc xyz", limit=50): shape("search_zero")}
    with _Ctx(script, "_clew_call is at igorlm/server.py:4141.") as ctx:
        out = CLEW("who calls these?", target=".", subject=["_clew_call", "no_such_fn_xyz"],
                   evidence=False)
    assert ctx.chat_calls == 1, out[:300]
    assert "not in the index: no_such_fn_xyz" in out, out[:400]
    assert search("_clew_call") not in [req(t, **a) for t, a in ctx.session.requests]


def tmb1_zero_hit_multiword_search_is_retried_word_by_word():
    """FR-20: a search of several words that matched nothing as a whole is retried with up
    to 3 distinctive words (clew's own per-token counts pick them); the answer says so."""
    text = "clew session spawn timeout widget"
    script = {search(text): shape("search_zero_multiword"),
              search("widget"): shape("search_zero"),
              search("spawn"): shape("search_rows_qualified_class"),
              search("timeout"): shape("search_rows_call")}
    with _Ctx(script, "_ClewSession is in igorlm/server.py.") as ctx:
        out = CLEW("where is the clew session spawned?", target=".", search=text,
                   evidence=False)
        (row,) = ctx.rows()
    assert "retried word by word: widget, spawn, timeout" in out, out[:400]
    assert "=== clew search (word: spawn) ===" in ctx.prompt()
    assert "(word: widget)" not in ctx.prompt(), "a zero-hit word adds nothing"
    assert row["resolved_via"] == "per_word" and "NOT_FOUND" not in row["flags"], row


def tmd8_callees_and_question_symbols_are_co_dossiered():
    """D-8: a found subject's direct callees and the symbols the question names are
    dossiered after it in the same session; the subject's section stays first and
    unchanged; the row charges only the subject's chars as avoided source (honest)."""
    primary = shape("dossier_found_callees")
    script = {dossier("_clew_ensure_fresh"): primary,
              dossier(["_clew_call", "_clew_status"], body=60): shape("dossiers_both_found"),
              dossier("CLEW_REFRESH_WAIT", body=60): shape("dossier_found_callees")}
    with _Ctx(script, "It refreshes in the background (igorlm/server.py:3784).") as ctx:
        CLEW("what does _clew_ensure_fresh do, and is CLEW_REFRESH_WAIT its wait?",
             target=".", subject="_clew_ensure_fresh", evidence=False)
        (row,) = ctx.rows()
    assert ctx.session.opens == 1 and len(ctx.session.requests) == 3, ctx.session.requests
    first = f"=== clew dossier ===\n{primary}"
    assert ctx.prompt().split("\n", 1)[1].startswith(first), ctx.prompt()[:200]
    assert "=== clew dossier (named in the question) ===" in ctx.prompt()
    assert row["source_bytes"] == len(first) and row["co_dossiers"] == 3, row


def tmd8_switch_off_and_a_dead_follow_up_keep_the_subject_answer():
    """D-8: IGORLM_CLEW_CODOSSIER=off sends only the subject's request; a clew session
    that dies on a follow-up call keeps the subject's answer and says the follow-ups
    stopped."""
    script = {dossier("_clew_ensure_fresh"): shape("dossier_found_callees")}
    with _Ctx(script, "It refreshes (igorlm/server.py:3784).") as ctx:
        server.CLEW_CODOSSIER = False
        CLEW("what does _clew_ensure_fresh do?", target=".", subject="_clew_ensure_fresh")
    assert len(ctx.session.requests) == 1, ctx.session.requests
    with _Ctx(script, "It refreshes (igorlm/server.py:3784).", die_on=2) as ctx:
        out = CLEW("what does _clew_ensure_fresh do?", target=".", subject="_clew_ensure_fresh",
                   evidence=False)
        (row,) = ctx.rows()
    assert ctx.chat_calls == 1 and row["ok"] is True, out[:300]
    assert "clew follow-up calls stopped" in out, out[:400]
    script[dossier("CLEW_REFRESH_WAIT", body=60)] = shape("dossier_found_callees")
    with _Ctx(script, "It refreshes (igorlm/server.py:3784).", error_on=2) as ctx:
        out = CLEW("what does _clew_ensure_fresh do with CLEW_REFRESH_WAIT?", target=".",
                   subject="_clew_ensure_fresh", evidence=False)
        (row,) = ctx.rows()
    assert ctx.chat_calls == 1 and row["ok"] is True, out[:300]     # the error cost one call
    assert len(ctx.session.requests) == 3 and "stopped" not in out, ctx.session.requests
    assert "=== clew dossier (named in the question) ===" in ctx.prompt()


def tmb1_an_unknown_qualified_refuses_with_the_real_identities():
    """M1 (quality gate, FR-19): a `qualified` clew does not know is refused without the
    model, never answered for another identity under a "not in the index" note, and no
    name search runs: the refusal lists the identities the index holds under that name
    (SymbolAmbiguous when several, SymbolNotFound when one or none)."""
    script = {dossier("main", qualified="nonexistent.main"): shape("dossier_qualified_not_found"),
              dossier("main"): shape("dossier_ambiguous_many"),
              search("main"): shape("search_rows_name"),                 # what main fell
              dossier("main", kind="function"): shape("dossier_ambiguous_many")}  # into
    with _Ctx(script, "main is at igorlm/balancer.py:700.") as ctx:
        out = CLEW("what does main do?", target=".", subject="main",
                   qualified="nonexistent.main")
        (row,) = ctx.rows()
    assert out.startswith("IGORLM ERROR") and ctx.chat_calls == 0, out[:300]
    assert "not in the index; answered for" not in out, out[:300]
    assert "nonexistent.main" in out and "igorlm.effectiveness.main" in out, out[:800]
    assert "qualified=" in out and row["kind"] == "SymbolAmbiguous", (out[:300], row)
    assert [t for t, _ in ctx.session.requests] == ["dossier", "dossier"], ctx.session.requests
    script = {dossier("_clew_ensure_fresh", qualified="old.fresh"):
                  shape("dossier_qualified_not_found"),
              dossier("_clew_ensure_fresh"): shape("dossier_found_callees")}
    with _Ctx(script, "ok") as ctx:
        out = CLEW("what does it do?", target=".", subject="_clew_ensure_fresh",
                   qualified="old.fresh")
        (row,) = ctx.rows()
    assert out.startswith("IGORLM ERROR") and ctx.chat_calls == 0, out[:300]
    assert "igorlm.server._clew_ensure_fresh(root, wait)" in out, out[:600]
    assert "old.fresh" in out and row["kind"] == "SymbolNotFound", (out[:300], row)
    script = {dossier("zz_none", qualified="a.zz_none"): shape("dossier_qualified_not_found"),
              dossier("zz_none"): shape("dossier_not_found")}
    with _Ctx(script, "ok") as ctx:
        out = CLEW("who calls zz_none?", target=".", subject="zz_none", qualified="a.zz_none")
        (row,) = ctx.rows()
    assert out.startswith("IGORLM ERROR") and ctx.chat_calls == 0, out[:300]
    assert "a.zz_none" in out and row["kind"] == "SymbolNotFound", (out[:300], row)
    assert [t for t, _ in ctx.session.requests] == ["dossier", "dossier"], ctx.session.requests


def tmd8_a_file_name_in_the_question_is_not_co_dossiered():
    """M2 (quality gate, D-8): a backticked file name or path in the question adds no
    co-dossier request; only the subject and its callees are read."""
    script = {dossier("_clew_ensure_fresh"): shape("dossier_found_callees"),
              dossier(["_clew_call", "_clew_status"], body=60): shape("dossiers_both_found")}
    with _Ctx(script, "It refreshes (igorlm/server.py:3784).") as ctx:
        CLEW("what does `_clew_ensure_fresh` in `server.py` or `igorlm/server.py` do?",
             target=".", subject="_clew_ensure_fresh", evidence=False)
    assert [req(t, **a) for t, a in ctx.session.requests] == list(script), \
        ctx.session.requests


def tb30_grant_decision_for_clew_answers():
    """T-B30 (FR-21, B.3): a clew tool answer flagged NOT_FOUND, or an IGORLM ERROR,
    grants direct clew access for its repo root; a normal answer, a non-clew tool, a
    NOT_FOUND phrase only inside the server's evidence block, or no target grant nothing."""
    g = server._clew_grant_root
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, ".git"))
        sub = os.path.join(d, "src")
        os.makedirs(sub)
        foot = "\n[ms:0123456789ab]"
        assert g("clew_digest", {"target": sub}, "X is not present in the results." + foot) == d
        assert g("clew_explore", {"target": d}, "IGORLM ERROR: clew died" + foot) == d
        assert g("clew_digest", {"target": d}, "Defined at a.c:3." + foot) is None
        assert g("digest", {"paths": [d]}, "IGORLM ERROR: x") is None
        fenced = ("Defined at a.c:3.\n\n── evidence: 1 cited ──\n✓ a.c:3\n3\t/* does not "
                  "contain x */\n── end evidence ──" + foot)
        assert g("clew_digest", {"target": d}, fenced) is None
        assert g("clew_digest", {}, "IGORLM ERROR: x") is None


# ---- feature_offset_gaps_round2 Phase 3 (TM-3B, approved 2026-11-06) --------------------
FIVE = ("_budget_chars", "_budget_error", "_budget_left", "_explore_budget", "_fetch_budget")
FIVE_MAIN = ("igorlm.balancer.main", "igorlm.effectiveness.main",
             "igorlm.routing_mode.main", "subagent_brief.main", "igorlm.ledger_stats.main")
MAIN_PROBES = {"igorlm.effectiveness.main": "dossier_qualified_pick"}


def _main_probe(q):
    return MAIN_PROBES.get(q) or "probe_" + q.replace(".", "_")


def _grants(ctx):
    from igorlm import gate_journal
    return [r for r in gate_journal.tail_records(ctx.tmp.name) or [] if r["k"] == "grant"]


def rt31_a_not_found_answer_grants_its_repo_root():
    """RT-3.1 (FR-3.3b, B.3): a clew_digest answer flagged NOT_FOUND writes a `grant` for
    the repo root, so the dossier the caller falls back to passes the clew gate; a normal
    answer grants nothing; a refusal (IGORLM ERROR) still grants once, at the same site;
    a relative target names no root the daemon can resolve, so it grants nothing."""
    root = server._repo_root(".")
    found = "power_mgr_tick's caller is not present in the results."
    with _Ctx([("dossier", GOOD_DOSSIER, False)], chat_answer=found) as ctx:
        out = CLEW("who calls power_mgr_tick?", target=root, subject="power_mgr_tick")
        grants, (row,) = _grants(ctx), ctx.rows()
    assert "NOT_FOUND" in row["flags"] and not out.startswith("IGORLM ERROR"), out[:200]
    assert [g["p"] for g in grants] == [os.path.realpath(root)], grants
    with _Ctx([("dossier", GOOD_DOSSIER, False)], chat_answer=found) as ctx:
        CLEW("who calls power_mgr_tick?", target=".", subject="power_mgr_tick")
        assert _grants(ctx) == [], "a relative target grants nothing"
    with _Ctx([("dossier", GOOD_DOSSIER, False)],
              chat_answer="Defined in src/power_mgr.c:42.") as ctx:
        CLEW("where is power_mgr_tick defined?", target=root, subject="power_mgr_tick")
        assert _grants(ctx) == []
    stub = json.dumps({"subject": "NoSuchFn", "found": False})
    with _Ctx([("dossier", stub, False), ("search", shape("search_zero"), False),
               ("search", shape("search_zero"), False)]) as ctx:
        out = CLEW("who calls NoSuchFn?", target=root, subject="NoSuchFn")
        grants = _grants(ctx)
    assert out.startswith("IGORLM ERROR"), out[:200]
    assert [g["p"] for g in grants] == [os.path.realpath(root)], grants


def t34_a_tie_is_narrowed_by_the_file_the_question_names():
    """T-3.4 (FR-3.2): a 5-way tie of search candidates (each with its file) is narrowed by
    the file the question names and answered for that one, with a note; the same tie with
    a question that names nothing is still refused (SymbolAmbiguous) without the model."""
    script = {dossier("_budget"): shape("dossier_not_found"),
              search("_budget"): shape("search_rows_tie_five"),
              dossier("_budget_chars", kind="function"): shape("probe_budget_chars")}
    with _Ctx(script, "It sizes the window (igorlm/gates/read_gate.py:62).") as ctx:
        out = CLEW("what does _budget in read_gate.py do?", target=".", subject="_budget",
                   evidence=False)
        (row,) = ctx.rows()
    assert ctx.chat_calls == 1 and row["ok"] is True, (out[:300], row)
    assert "answered for `_budget_chars`" in out and "picked by your question" in out, out
    assert [req(t, **a) for t, a in ctx.session.requests] == list(script), ctx.session.requests
    with _Ctx({dossier("_budget"): shape("dossier_not_found"),
               search("_budget"): shape("search_rows_tie_five")}) as ctx:
        out = CLEW("what does _budget do?", target=".", subject="_budget")
        (row,) = ctx.rows()
    assert out.startswith("IGORLM ERROR") and ctx.chat_calls == 0, out[:300]
    assert row["kind"] == "SymbolAmbiguous" and len(ctx.session.requests) == 2, row


def t34b_a_tie_is_narrowed_by_the_neighbours_the_question_names():
    """FR-3.2 stage 2: the question names nothing that tells the 5 candidates apart by
    file, but names `budget_tokens`; each candidate gets a short dossier (20 body lines) and
    the one whose callers or callees hold it is answered for."""
    probes = {dossier(n, body=20, kind="function"): shape("probe" + n) for n in FIVE}
    script = {dossier("_budget"): shape("dossier_not_found"),
              search("_budget"): shape("search_rows_tie_five"), **probes,
              dossier("_fetch_budget", kind="function"): shape("probe_fetch_budget"),
              dossier("budget_tokens", body=60): shape("dossiers_both_found")}
    with _Ctx(script, "It is _fetch_budget (igorlm/view_policy.py:509).") as ctx:
        out = CLEW("which _budget helper does budget_tokens use?", target=".",
                   subject="_budget", evidence=False)
        (row,) = ctx.rows()
    assert row["ok"] is True and "answered for `_fetch_budget`" in out, (out[:400], row)
    assert [req(t, **a) for t, a in ctx.session.requests] == list(script), ctx.session.requests


def ec31_ec32_stage_two_is_bounded_and_fails_closed():
    """EC-3.1: over 6 tied candidates no probe is sent (refused at once). EC-3.2: a probe
    that fails (a protocol error reply) abandons stage 2 for the stage-1 refusal, never an
    exception and never the model."""
    with _Ctx({dossier("_budget"): shape("dossier_not_found"),
               search("_budget"): shape("search_rows_contains_tie")}) as ctx:
        out = CLEW("which _budget helper does budget_tokens use?", target=".", subject="_budget")
        (row,) = ctx.rows()
    assert row["kind"] == "SymbolAmbiguous" and len(ctx.session.requests) == 2, (out[:200], row)
    probes = {dossier(n, body=20, kind="function"): shape("probe" + n) for n in FIVE}
    script = {dossier("_budget"): shape("dossier_not_found"),
              search("_budget"): shape("search_rows_tie_five"), **probes}
    with _Ctx(script, error_on=3) as ctx:
        out = CLEW("which _budget helper does budget_tokens use?", target=".", subject="_budget")
        (row,) = ctx.rows()
    assert out.startswith("IGORLM ERROR") and ctx.chat_calls == 0, out[:300]
    assert row["kind"] == "SymbolAmbiguous" and len(ctx.session.requests) == 3, row
    with _Ctx({dossier("main"): shape("dossier_ambiguous_many")}) as ctx:
        out = CLEW("which main calls report_data?", target=".", subject="main")
        (row,) = ctx.rows()
    assert row["kind"] == "SymbolAmbiguous" and len(ctx.session.requests) == 1, row


def t35_an_ambiguous_identity_is_narrowed_by_file_or_neighbours():
    """T-3.5 (FR-3.2): a found name with 5 identities: the question's file name picks one
    (dossiered through `qualified`, its callees co-dossiered); a question naming nothing is
    refused; a question naming a callee picks the identity whose callees hold it (stage 2)."""
    script = {dossier("main"): shape("dossier_ambiguous_five"),
              dossier("main", qualified="igorlm.ledger_stats.main"):
                  shape("probe_igorlm_ledger_stats_main"),
              dossier(["ledger_path", "read_rows", "savings_text"], body=60):
                  shape("dossiers_both_found")}
    with _Ctx(script, "It prints savings (igorlm/ledger_stats.py:1).") as ctx:
        out = CLEW("what does main in ledger_stats.py do?", target=".", subject="main",
                   evidence=False)
        (row,) = ctx.rows()
    assert row["ok"] is True and "answered for igorlm.ledger_stats.main" in out, out[:400]
    assert [req(t, **a) for t, a in ctx.session.requests] == list(script), ctx.session.requests
    with _Ctx({dossier("main"): shape("dossier_ambiguous_five")}) as ctx:
        out = CLEW("what does main do?", target=".", subject="main")
        (row,) = ctx.rows()
    assert row["kind"] == "SymbolAmbiguous" and ctx.chat_calls == 0, (out[:300], row)
    probes = {dossier("main", body=20, qualified=q): shape(_main_probe(q)) for q in FIVE_MAIN}
    script = {dossier("main"): shape("dossier_ambiguous_five"), **probes,
              dossier("main", qualified="igorlm.effectiveness.main"):
                  shape("dossier_qualified_pick"),
              dossier(["_parse", "colour_wanted", "report_data", "terminal_lines"], body=60):
                  shape("dossiers_both_found")}
    with _Ctx(script, "effectiveness's (igorlm/effectiveness.py:2041).") as ctx:
        out = CLEW("which main calls report_data?", target=".", subject="main", evidence=False)
        (row,) = ctx.rows()
    assert row["ok"] is True and "answered for igorlm.effectiveness.main" in out, out[:400]
    assert [req(t, **a) for t, a in ctx.session.requests] == list(script), ctx.session.requests


def rt32_paths_named_in_the_question_are_grounded_by_it():
    """RT-3.2 (FR-3.4, pure): when EVERY ungrounded path is one the question names (by file
    name with its extension, or by path), the answer stands with a visible note; any path
    in neither the evidence nor the question refuses as before. EC-3.5: a bare word
    (`main`) never grounds `main.c`; the extension or a path separator is needed."""
    g = server._grounded_by_question
    assert g(["src/a.c", "cfg/b.json"], "why does src/a.c read b.json?") == (
        ["src/a.c", "cfg/b.json"], [])
    assert g(["src/a.c", "src/ghost.c"], "what does a.c do?") == (["src/a.c"], ["src/ghost.c"])
    assert g(["src/main.c"], "what does main do?") == ([], ["src/main.c"])
    assert g(["src/main.c"], "main.cpp or main.h?") == ([], ["src/main.c"])
    assert g(["src/main.c"], "is it in src/main.c?") == (["src/main.c"], [])
    assert g([], "anything") == ([], [])
    v = server._ungrounded_verdict
    ev = GOOD_DOSSIER
    assert v("see src/power_mgr.c:42", ev, "q") == ([], "")
    bad, note = v("reads cfg/board.json and src/power_mgr.c:42", ev, "does it read board.json?")
    assert bad == [] and "cfg/board.json" in note and "named in your question" in note, note
    assert v("src/ghost.c:1 and cfg/board.json", ev, "board.json?") == (
        ["cfg/board.json", "src/ghost.c"], "")


def t310_question_named_files_are_answered_invented_ones_still_refused():
    """T-3.10 (FR-3.4 through clew_digest): two cited files absent from the evidence but
    named in the question: answered, the note in the head, `ungrounded_in_question: 2` on
    the ok row; one invented file beside a question-named one: withheld (UngroundedAnswer),
    with no such field on the failure row."""
    q = "does power_mgr_tick read config/power.json or board_cfg.c?"
    answer = "It reads config/power.json via src/board_cfg.c:12 (src/power_mgr.c:42)."
    with _Ctx([("dossier", GOOD_DOSSIER, False)], chat_answer=answer) as ctx:
        out = CLEW(q, target=".", subject="power_mgr_tick", evidence=False)
        (row,) = ctx.rows()
    assert not out.startswith("IGORLM ERROR") and answer in out, out[:300]
    assert "named in your question, absent from the clew evidence" in out, out[:400]
    assert out.index("named in your question") < out.index(answer), "the note is in the head"
    assert row["ok"] is True and row["ungrounded_in_question"] == 2, row
    invented = answer + " Also src/ghost_dispatch.c:88."
    with _Ctx([("dossier", GOOD_DOSSIER, False)], chat_answer=invented) as ctx:
        out = CLEW(q, target=".", subject="power_mgr_tick")
        (row,) = ctx.rows()
    assert out.startswith("IGORLM ERROR") and "ghost_dispatch.c" in out, out[:300]
    assert row["kind"] == "UngroundedAnswer" and "ungrounded_in_question" not in row, row


# ---- bug_bench_unverified_citations RT-07: the clamp end to end, with the REAL clew --------
# Live-gated: it builds a real clew index (seconds) of a temporary git copy of the bench
# corpus's relay repo, so it runs only when asked (IGORLM_LIVE_CLEW=1) on a machine with
# clew-mcp and doxygen on PATH; otherwise it says SKIP and passes, as clew is optional. HOME,
# XDG_* and CLEW_STATE_HOME point into the temp tree, so no real clew state is touched. No
# stand-in: the real _ClewSession and clew-mcp answer, and no model is called (the gather
# path stops before the model).
_RELAY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "igorlm",
                      "bench_corpus", "0.1", "repos", "relay")


def _lines(path):
    """The line count the evidence verifier gives a file: newlines, plus an unterminated
    last line."""
    with open(path, "rb") as f:
        data = f.read()
    return data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)


def _extents(obj):
    """Every (file, end, field, name) a clew reply carries, at any depth."""
    if isinstance(obj, dict):
        if isinstance(obj.get("file"), str):
            for field in ("line_end", "end_line"):
                if isinstance(obj.get(field), int):
                    yield obj["file"], obj[field], field, obj.get("name")
        for v in obj.values():
            yield from _extents(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _extents(v)


def _live_relay(tmp):
    """A git copy of the corpus relay repo under `tmp`, and the env pointing into `tmp`."""
    root = os.path.join(tmp, "relay")
    shutil.copytree(_RELAY, root)
    ident = ["-c", "user.name=igorlm-test", "-c", "user.email=test@example.invalid",
             "-c", "init.defaultBranch=main", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "corpus"]):
        subprocess.run(["git", *ident, *args], cwd=root, check=True, capture_output=True)
    env = {k: os.path.join(tmp, k.lower()) for k in
           ("HOME", "XDG_STATE_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "CLEW_STATE_HOME")}
    for path in env.values():
        os.makedirs(path)
    return root, env


def rt07_live_no_fed_line_end_runs_past_its_file():
    """RT-07 (Defect B, live): for checksum and unpack_body (last in their files) and the
    serve and main co-dossiers (log_stats, parse_args: last in theirs), no line_end or
    end_line that clew_digest feeds the model runs past its file."""
    clew = shutil.which("clew-mcp")
    if os.environ.get("IGORLM_LIVE_CLEW") != "1" or not clew or not shutil.which("doxygen"):
        print("SKIP rt07: opt in with IGORLM_LIVE_CLEW=1, with clew-mcp and doxygen on PATH")
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.realpath(tmp)
        root, env = _live_relay(tmp)
        saved = ({k: os.environ.get(k) for k in env}, server.CLEW_MCP, server.LEDGER_DIR,
                 server.LEDGER)
        os.environ.update(env)
        server.CLEW_MCP, server.LEDGER_DIR = clew, os.path.join(tmp, "ledger")
        server.LEDGER = os.path.join(server.LEDGER_DIR, "ledger.jsonl")
        try:
            built = server.clew_build(target=root, wait_s=600)
            assert not built.startswith("IGORLM ERROR"), built
            seen = set()
            for question, subject in (("Which functions call checksum?", "checksum"),
                                      ("Which functions call unpack_body?", "unpack_body"),
                                      ("What does serve do?", "serve"),
                                      ("What does main do?", "main")):
                req = server._ClewRequest(question, [subject], "", "symbols", 1, "", "",
                                          "fast", 600, True)
                for section in server._clew_gather(root, req).sections:
                    for rel, end, field, name in _extents(json.loads(section.text)):
                        n = _lines(os.path.join(root, rel))
                        assert end <= n, f"{subject}: {field} {end} past {rel} ({n} lines)"
                        seen.add(name)
            assert {"checksum", "unpack_body", "log_stats", "parse_args"} <= seen, seen
        finally:
            for k, v in saved[0].items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            server.CLEW_MCP, server.LEDGER_DIR, server.LEDGER = saved[1:]


TESTS = [missing_symbol_is_refused_without_asking_the_model,
         rt07_live_no_fed_line_end_runs_past_its_file,
         ungrounded_file_citations_are_withheld,
         grounded_answer_is_returned_intact,
         ungrounded_paths_helper_basics,
         tm01_unindexed_root_is_refused_before_any_spawn,
         tm02_enrich_never_spawns_for_an_unindexed_root,
         tm03_ensure_fresh_wiring_per_state,
         rtb1_found_symbol_request_and_answer_are_unchanged,
         tb10_schema_subject_string_or_list_qualified_kind,
         tb10b_list_subject_qualified_and_kind_are_passed_through,
         tmb1_missing_name_is_resolved_by_search_in_the_same_session,
         tmb1_more_than_three_tied_candidates_are_listed_without_the_model,
         tmb1_file_rows_only_refuse_naming_the_files,
         tmb1_a_close_spelling_is_resolved,
         tmb1_ambiguous_with_two_signatures_dossiers_both,
         tmb1_more_than_three_signatures_are_returned_to_pick_from,
         tmb1_a_question_naming_one_identity_narrows_to_it,
         tmb1_list_subject_resolves_only_the_missing_names,
         tmb1_zero_hit_multiword_search_is_retried_word_by_word,
         tmd8_callees_and_question_symbols_are_co_dossiered,
         tmd8_switch_off_and_a_dead_follow_up_keep_the_subject_answer,
         tmb1_an_unknown_qualified_refuses_with_the_real_identities,
         tmd8_a_file_name_in_the_question_is_not_co_dossiered,
         tb30_grant_decision_for_clew_answers,
         rt31_a_not_found_answer_grants_its_repo_root,
         t34_a_tie_is_narrowed_by_the_file_the_question_names,
         t34b_a_tie_is_narrowed_by_the_neighbours_the_question_names,
         ec31_ec32_stage_two_is_bounded_and_fails_closed,
         t35_an_ambiguous_identity_is_narrowed_by_file_or_neighbours,
         rt32_paths_named_in_the_question_are_grounded_by_it,
         t310_question_named_files_are_answered_invented_ones_still_refused]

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
