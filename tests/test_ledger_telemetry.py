#!/usr/bin/env python3
"""Tests for IgorLM ledger failure telemetry.

The ledger historically recorded only SUCCESSES, so "IgorLM keeps breaking"
could not be quantified from it (2026-08-31: 27 real model-load failures were
invisible here). These tests pin the contract for recording failures WITHOUT
corrupting the savings arithmetic that reads the same file.

Phase 5 of feature_igorlm_effectiveness (T-49..T-56, RT-03, RT-04): every tool call
leaves exactly ONE ledger row carrying a per-call `call_id`, early returns included (108
errors had no row in the 2026-10-09 investigation), and every answer ends with the footer
`[ms:<call_id>]`, so the effectiveness analyzer joins a transcript's answer to its row
exactly. The rows also carry request and outcome fields (FR-20). Each test runs a real tool
on a path that needs no LLM answer; the ledger and the routing-mode file are pointed at temp
paths. Nothing is mocked.

Run: .venv/bin/python tests/test_ledger_telemetry.py
"""
import ast, asyncio, datetime as dt, hashlib, inspect, json, os, re, sys, tempfile
import threading, time, urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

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
# The input budget from the environment, so no tool here asks the live balancer for it.
os.environ["IGORLM_MAX_INPUT_TOKENS"] = "100000"
from igorlm import server
from igorlm import answer_signals as sig
from igorlm import cost, eff_classify, eff_events
from igorlm import effectiveness as eff


def isolate(d):
    server.LEDGER_DIR = d
    server.LEDGER = os.path.join(d, "ledger.jsonl")
    return server.LEDGER


def rows(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def success_row_marked_ok():
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        server._ledger("digest", 1000, {"prompt_tokens": 10, "completion_tokens": 5}, 100, 42)
        r = rows(p)
        assert len(r) == 1, f"expected 1 row, got {len(r)}"
        assert r[0]["ok"] is True, "success rows must be marked ok=True"


def failure_row_recorded():
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        server._ledger_fail("digest", "HTTPError", "local stack HTTP 400: model load failed",
                            ms=1200, note="some.log")
        r = rows(p)
        assert len(r) == 1, f"expected 1 row, got {len(r)}"
        assert r[0]["ok"] is False, "failure rows must be marked ok=False"
        assert r[0]["kind"] == "HTTPError", f"kind was {r[0].get('kind')!r}"
        assert "HTTP 400" in r[0]["detail"], "detail must carry the error text"
        assert r[0]["est_claude_tokens_avoided"] == 0, "a failed call saved nothing"


def err_records_when_given_tool():
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        exc = urllib.error.HTTPError("http://x", 400, "Bad Request", {}, None)
        msg = server._err(exc, tool="run_and_digest")
        assert msg.startswith("IGORLM ERROR"), "must still return the loud error string"
        r = rows(p)
        assert len(r) == 1 and r[0]["ok"] is False, "must record one failure row"
        assert r[0]["tool"] == "run_and_digest", f"tool was {r[0].get('tool')!r}"


def err_without_tool_records_nothing():
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        server._err(ValueError("boom"))
        assert rows(p) == [], "no tool name means no ledger row (avoids double counting)"


def ledger_never_raises():
    server.LEDGER_DIR = "/proc/cannot-create-here"
    server.LEDGER = "/proc/cannot-create-here/ledger.jsonl"
    server._ledger_fail("digest", "X", "y")
    server._ledger("digest", 1, {}, 1, 1)


def savings_excludes_failures():
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        server._ledger("digest", 4000, {"prompt_tokens": 1, "completion_tokens": 1}, 40, 10)
        server._ledger("digest", 4000, {"prompt_tokens": 1, "completion_tokens": 1}, 40, 10)
        server._ledger_fail("digest", "HTTPError", "HTTP 400")
        out = server.savings_report()
        assert "3 calls" not in out, f"failures must not inflate the call count:\n{out}"
        assert "2 calls" in out, f"expected 2 successful calls in report:\n{out}"
        assert "fail" in out.lower(), f"report must surface the failure rate:\n{out}"


def legacy_rows_count_as_success():
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        with open(p, "w") as f:
            f.write(json.dumps({"ts": 1.0, "tool": "digest", "source_bytes": 100,
                                "est_claude_tokens_avoided": 25, "ms": 5}) + "\n")
        out = server.savings_report()
        assert "1 calls" in out, f"legacy row (no 'ok' key) must count as success:\n{out}"


def raw_outputs_are_reaped_and_the_ledger_is_never_touched():
    """run_and_digest/search/clew_digest keep their full raw output on disk and return
    the path — deliberate audit trails, and nothing ever removed them: 463 files /
    23 MB measured on a live install 2026-09-02. Retention is now bounded. But this is
    the SAME directory that holds ledger.jsonl, the routing mode and the vision pidfile,
    which uninstall preserves on purpose, so reaping must be incapable of touching them
    — that is what the prefix allow-list buys and what this pins."""
    keep_files, keep_secs = server.RAW_KEEP_FILES, server.RAW_KEEP_SECONDS
    try:
        server.RAW_KEEP_FILES, server.RAW_KEEP_SECONDS = 5, 3600
        with tempfile.TemporaryDirectory() as d:
            isolate(d)
            sacred = ["ledger.jsonl", "mode", "vision-server.pid", "vision-server.log"]
            for name in sacred:
                with open(os.path.join(d, name), "w") as f:
                    f.write("keep me\n")
            base = time.time() - 100
            fresh = []
            for i in range(12):
                fd, path = server._new_raw_file("run-", ".out")
                os.close(fd)
                os.utime(path, (base + i, base + i))    # deterministic newest-first order
                fresh.append(path)
            fd, stale = server._new_raw_file("search-", ".out")
            os.close(fd)
            os.utime(stale, (0, 0))                     # older than any retention window
            server._reap_raw_outputs()
            left = sorted(n for n in os.listdir(d) if n.startswith(server.RAW_PREFIXES))
            assert len(left) <= 5, f"retention cap not enforced: {left}"
            assert os.path.basename(stale) not in left, "an aged-out file must be reaped"
            assert os.path.basename(fresh[-1]) in left, "the newest file must survive"
            for name in sacred:
                assert os.path.exists(os.path.join(d, name)), f"reaping removed {name}"
    finally:
        server.RAW_KEEP_FILES, server.RAW_KEEP_SECONDS = keep_files, keep_secs


# ---- Phase 5: one row per call, the call_id footer ------------------------------------
FOOTER = re.compile(r"\[ms:([0-9a-f]{12})\]")


def footer_id(out):
    """The call_id of an answer whose LAST line is the footer; fails otherwise."""
    last = out.splitlines()[-1] if out else ""
    m = FOOTER.fullmatch(last)
    assert m, f"the answer's last line is not the [ms:<id>] footer: {last!r}"
    return m.group(1)


def tree_with(d, text):
    """A real directory holding one file with `text`; returns the directory."""
    tree = os.path.join(d, "tree")
    os.makedirs(tree, exist_ok=True)
    with open(os.path.join(tree, "a.txt"), "w") as f:
        f.write(text)
    return tree


def t49_an_early_return_error_leaves_one_row_and_the_footer():
    """T-49: digest of a path that does not exist returns before any LLM call. Before
    Phase 5 that return wrote no row."""
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        out = server.digest(paths=[os.path.join(d, "absent", "x.c")], question="q")
        cid = footer_id(out)
        assert out.startswith("IGORLM ERROR"), out
        r = rows(p)
        assert len(r) == 1, f"expected exactly 1 row, got {len(r)}: {r}"
        assert r[0]["ok"] is False and r[0]["kind"] == "early_return", r[0]
        assert r[0]["tool"] == "digest" and r[0]["call_id"] == cid, r[0]
        assert sig.parse_footer(out) == cid
        # A failure saved nothing, as _ledger_fail rows say; `igorlmctl savings` and the
        # performance report sum failure rows too, so a negative value would drift their totals.
        assert r[0]["est_claude_tokens_avoided"] == 0, r[0]
        assert r[0]["returned_chars"] == len(sig.strip_footer(out)), r[0]


def t49b_every_tools_early_refusal_leaves_one_row_and_the_footer():
    """T-49 across the tools: each one's first refusal needs no LLM, no clew and no vision
    engine. describe_image's missing file goes through #7's _vision_fail (its own row);
    the others wrote no row before Phase 5."""
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        taken = os.path.join(d, "taken.txt")
        with open(taken, "w") as f:
            f.write("x\n")
        calls = [
            ("describe_image", lambda: server.describe_image(path=os.path.join(d, "no.png"))),
            ("draft", lambda: server.draft(instruction="i", out_path=taken)),
            ("clew_digest", lambda: server.clew_digest(question="q", target=d)),
            ("clew_explore", lambda: server.clew_explore(question=" ", target=d)),
            ("commit_message", lambda: server.commit_message(repo_path=d)),
            ("search", lambda: server.search(pattern="x", paths=[os.path.join(d, "no")],
                                             question="q"))]
        for n, (tool, call) in enumerate(calls, 1):
            out = call()
            cid = footer_id(out)
            assert out.startswith("IGORLM ERROR"), (tool, out)
            r = rows(p)
            assert len(r) == n, f"{tool}: {len(r)} rows after {n} calls"
            assert (r[-1]["tool"], r[-1]["ok"], r[-1]["call_id"]) == (tool, False, cid), r[-1]
        with open(taken) as f:
            assert f.read() == "x\n", "draft overwrote an existing file"


def t50_a_short_answer_that_is_not_an_error_is_an_ok_early_return():
    """T-50: a search with no matches answers without the LLM, and is not an error."""
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        out = server.search(pattern="absent-needle-7", paths=[tree_with(d, "hay\n")],
                            question="q")
        cid = footer_id(out)
        assert out.startswith("no matches"), out
        r = rows(p)
        assert len(r) == 1, f"expected exactly 1 row, got {len(r)}: {r}"
        assert r[0]["ok"] is True and r[0]["kind"] == "early_return", r[0]
        assert r[0]["call_id"] == cid and r[0]["source_bytes"] == 0, r[0]
        body = sig.strip_footer(out)
        assert r[0]["returned_chars"] == len(body), r[0]
        assert r[0]["est_claude_tokens_avoided"] == -(len(body) // 4), r[0]


def t51_a_path_that_ledgers_its_own_failure_still_leaves_one_row():
    """T-51: run_and_digest's timeout writes its own failure row, then returns an error.
    The wrapper must not add a second one."""
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        out = server.run_and_digest(script="sleep 3", question="q", timeout_s=1)
        cid = footer_id(out)
        r = rows(p)
        assert len(r) == 1, f"expected exactly 1 row, got {len(r)}: {r}"
        assert r[0]["ok"] is False and r[0]["kind"] == "Timeout", r[0]
        assert r[0]["call_id"] == cid, r[0]
        assert os.path.dirname(r[0]["raw_path"] or "") == d, r[0]


def registered_tools():
    """{name: function} for every tool the server lists. server.tool() registers the
    function it returns, so the module attribute of that name is the registered one."""
    return {t.name: getattr(server, t.name) for t in asyncio.run(server.server.list_tools())}


def tool_decorators():
    """{function name: [decorator source, ...]} for every function in server.py whose
    decorators include _tool() (server.tool() before feature_igorlm_share_boost C.2: every
    tool is now registered through the heartbeat adapter), read from the source (no import)."""
    with open(server.__file__) as f:
        tree = ast.parse(f.read())
    return {fn.name: [ast.unparse(d) for d in fn.decorator_list] for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef)
            and {"_tool()", "server.tool()"} & {ast.unparse(d) for d in fn.decorator_list}}


def t52_every_registered_tool_is_tracked():
    """T-52: the one-row/footer wrapper is on every tool the server registers, UNDER
    @_tool() (formerly @server.tool()): above it, the bare function would be registered
    while the module name still pointed at the wrapper. One tool also goes through FastMCP's
    own call_tool, so the registered function itself is shown to answer with the footer and
    one row."""
    tools = registered_tools()
    assert len(tools) >= 11, sorted(tools)
    bare = [name for name, fn in tools.items() if not getattr(fn, "__igorlm_tracked__", False)]
    assert not bare, f"tools without the _tracked wrapper: {bare}"
    decorated = tool_decorators()
    assert sorted(decorated) == sorted(tools), (sorted(decorated), sorted(tools))
    order = {name: decs for name, decs in decorated.items()
             if len(decs) != 2 or decs[0] != "_tool()"
             or not re.fullmatch(r"_tracked(\(.*\))?", decs[1])}
    assert not order, f"decorators must be exactly @_tool() then @_tracked: {order}"
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        res = asyncio.run(server.server.call_tool(
            "digest", {"paths": [os.path.join(d, "absent.c")], "question": "q"}))
        text = "\n".join(c.text for c in res.content if getattr(c, "text", None))
        cid = footer_id(text)
        r = rows(p)
        assert len(r) == 1 and r[0]["call_id"] == cid, r


def t53_request_fields_are_recorded_and_a_row_stays_small():
    """T-53 (FR-20): paths (first 10), n_paths, question size and hash, model and
    max_answer_tokens; a row never exceeds 2 KB, however large the request."""
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        missing = [os.path.join(d, f"m{i}.c") for i in range(15)]
        q = "what does it do?"
        server.digest(paths=missing, question=q, model="smart", max_answer_tokens=777)
        server.search(pattern="absent-needle-7", paths=[tree_with(d, "hay\n")], question="q")
        dg, se = rows(p)
        assert dg["paths"] == missing[:10] and dg["n_paths"] == 15, dg
        assert dg["question_chars"] == len(q), dg
        assert dg["question_sha1"] == hashlib.sha1(q.encode()).hexdigest(), dg
        assert (dg["model"], dg["max_answer_tokens"]) == ("smart", 777), dg
        assert se["paths"] == [os.path.join(d, "tree")] and se["n_paths"] == 1, se
        assert (se["model"], se["max_answer_tokens"], se["question_chars"]) == ("fast", 1500, 1)
        huge = ["/" + "x" * 400 + f"/{i}.c" for i in range(12)]
        server.digest(paths=huge, question="q" * 5000)
        with open(p) as f:
            last = f.read().splitlines()[-1]
        assert len(last.encode()) <= 2048, f"a {len(last.encode())}-byte row"
        assert json.loads(last)["n_paths"] == 12
        wide = ["/" + "é" * 300 + f"/{i}.c" for i in range(12)]
        server.digest(paths=wide, question="q", model="ü" * 500)
        with open(p) as f:
            last = f.read().splitlines()[-1]
        assert len(last.encode()) <= 2048, f"a {len(last.encode())}-byte non-ASCII row"
        row = json.loads(last)
        assert row["trimmed"] is True and row["n_paths"] == 12 and row["call_id"], row


def t53b_a_row_fits_2_kb_whatever_its_text():
    """FR-20's 2 KB bound holds by construction: json escapes each non-ASCII char to 6
    bytes, and a body may record a long kind, detail and note. The row is trimmed (and says
    so) until it fits, keeping its identity, counts and call_id."""
    @server._tracked
    def wide(paths: list[str], question: str, model: str = "fast") -> str:
        server._ledger_fail("wide", "Ü" * 300, "é" * 300, 5, "é" * 80)
        return ("IGORLM ERROR: wide; raw output: /" + "é" * 150 + "/r.out\n"
                + " ".join(f"/{'é' * 50}/f{i}.c:{i}" for i in range(20)))

    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        out = wide(paths=["/" + "é" * 300 for _ in range(12)], question="q", model="ü" * 500)
        with open(p) as f:
            last = f.read().splitlines()[-1]
        assert len(last.encode()) <= 2048, f"a {len(last.encode())}-byte row"
        row = json.loads(last)
        assert row["trimmed"] is True and row["call_id"] == footer_id(out), row
        assert (row["tool"], row["ok"], row["n_paths"]) == ("wide", False, 12), row


def t53c_huge_numbers_neither_overflow_the_row_nor_lose_it():
    """A number is only a number up to a sane size: a 4,000-digit max_answer_tokens would
    blow the 2 KB bound (no trim shortens an int), and a 5,000-digit run after `path:` made
    int() raise inside the outcome fields, losing the call's row."""
    @server._tracked
    def numbers(question: str, max_answer_tokens: int = 2000) -> str:
        server._call_facts(nlines=10 ** 3999)             # a fact is bounded like the text
        return ("a.py:" + "9" * 5000 + " and b.py:12\n~" + "7" * 5000
                + " result lines scanned")

    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        out = numbers(question="q", max_answer_tokens=10 ** 3999)
        r = rows(p)
        assert len(r) == 1, f"the row was lost: {r}"
        row = r[0]
        assert row["call_id"] == footer_id(out) and row["max_answer_tokens"] is None, row
        assert row["cited"] == [["b.py", 12]] and row["nlines"] is None, row
        with open(p) as f:
            assert len(f.read().splitlines()[-1].encode()) <= 2048


def t53d_free_text_is_cut_before_citations_and_paths():
    """An oversized row loses its long free text first (draft writes its unbounded
    out_path as the note); the citations and paths, the useful lists, go last."""
    @server._tracked
    def noted(paths: list[str], question: str) -> str:
        server._ledger("noted", 100, {}, 10, 1, "n" * 2500)
        return " ".join(f"f{i}.c:{i}" for i in range(5))

    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        noted(paths=["/a/x.c", "/a/y.c", "/a/z.c"], question="q")
        (row,) = rows(p)
        assert row["trimmed"] is True and len(row["note"]) <= 80, row
        assert len(row["cited"]) == 5 and len(row["paths"]) == 3, row


def t53e_a_trimmed_row_keeps_both_lists_and_the_citation_count():
    """Search answers cite absolute paths (~100+ chars each), so a call over deep paths
    overflows 2 KB with both lists. Trimming halves the LONGER list each time, so neither
    is emptied while the other is intact, and n_cited keeps the untrimmed count."""
    deep = ("/opt/work/repos/some_long_project_name/components/subsystem/module_x/drivers"
            "/peripherals/serial_bus_controller")
    @server._tracked
    def deep_search(paths: list[str], question: str) -> str:
        server._ledger("deep_search", 100, {}, 10, 1)
        return " ".join(f"{deep}/file_{i:02d}.c:{i + 1}" for i in range(20))

    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        deep_search(paths=[f"{deep}/dir_{i}" for i in range(10)], question="q")
        with open(p) as f:
            last = f.read().splitlines()[-1]
        row = json.loads(last)
        assert len(last.encode()) <= 2048 and row["trimmed"] is True, len(last.encode())
        assert len(row["cited"]) >= 5 and len(row["paths"]) >= 5, \
            f"lopsided: {len(row['cited'])} cites, {len(row['paths'])} paths"
        assert (row["n_cited"], row["n_paths"]) == (20, 10), row


def t54_outcome_fields_come_from_the_answer_and_the_tool():
    """T-54 (FR-20): a search with hits whose LLM call is refused before any HTTP (the
    routing mode names a policy this config cannot derive) goes through _err. The row
    still records the raw-hits path and line count the tool knew, and flags equal to
    answer_signals.flags() of the returned text."""
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        tree = tree_with(d, "needle-x one\nneedle-x two\n")
        real = server.routing_mode.STATE_FILE
        server.routing_mode.STATE_FILE = os.path.join(d, "mode")
        with open(server.routing_mode.STATE_FILE, "w") as f:
            f.write("remote-only\n")
        try:
            out = server.search(pattern="needle-x", paths=[tree], question="where?")
        finally:
            server.routing_mode.STATE_FILE = real
        cid = footer_id(out)
        assert out.startswith("IGORLM ERROR") and "remote-fast" in out, out
        r = rows(p)
        assert len(r) == 1, r
        row = r[0]
        assert row["ok"] is False and row["kind"] == "PolicyUnavailable", row
        assert row["call_id"] == cid, row
        raw = row["raw_path"]
        assert raw and os.path.dirname(raw) == d and os.path.basename(raw).startswith("search-")
        with open(raw) as f:
            assert row["nlines"] == f.read().count("\n") > 0, row
        assert row["flags"] == sig.flags(out) and "ERROR" in row["flags"], row
        assert row["cited"] == [] and row["answer_has_code"] is False, row


def t55_parallel_calls_get_their_own_ids_rows_and_footers():
    """T-55 (Risk 5.1): concurrent calls on separate threads never cross call_ids."""
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        n, outs = 8, {}
        gate = threading.Barrier(n)

        def call(i):
            gate.wait()
            outs[i] = server.digest(paths=[os.path.join(d, f"absent{i}.c")], question=f"q{i}")

        threads = [threading.Thread(target=call, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        r = rows(p)
        by_id = {row["call_id"]: row for row in r}
        assert len(r) == n and len(by_id) == n, f"{len(r)} rows, {len(by_id)} distinct ids"
        for i, out in outs.items():
            row = by_id[footer_id(out)]
            assert row["paths"] == [os.path.join(d, f"absent{i}.c")], (i, row)


def t55b_one_call_never_writes_two_rows():
    """A body that tries to record twice still leaves one row: the first."""
    @server._tracked
    def two_rows(question: str) -> str:
        server._ledger_fail("two_rows", "First", "first failure")
        server._ledger("two_rows", 10, {}, 5, 1)
        return "IGORLM ERROR: first failure"

    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        out = two_rows(question="q")
        r = rows(p)
        assert len(r) == 1 and r[0]["kind"] == "First", r
        assert r[0]["call_id"] == footer_id(out), r


def t55c_an_escaped_exception_is_a_loud_error_with_one_row():
    """FAIL LOUD (design contract 5): an exception that escapes a tool body comes back as an
    IGORLM ERROR with the footer, and leaves one ok:false row; before Phase 5 it reached
    the client as a bare MCP error with no row at all."""
    @server._tracked
    def explodes(question: str) -> str:
        raise ValueError("boom")

    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        out = explodes(question="q")
        assert out.startswith("IGORLM ERROR: ValueError: boom"), out
        r = rows(p)
        assert len(r) == 1 and r[0]["ok"] is False and r[0]["kind"] == "ValueError", r
        assert r[0]["call_id"] == footer_id(out), r


def t55d_a_report_tool_is_footered_but_adds_no_row():
    """doctor, savings_report and cost_report are not IgorLM calls (D2): their answers
    carry the footer, but the wrapper writes no row for them, so the savings and cost
    figures do not count the reports themselves."""
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        server._ledger("digest", 4000, {"prompt_tokens": 1, "completion_tokens": 1}, 40, 10)
        out = server.savings_report()
        footer_id(out)
        assert "1 calls" in out, out
        assert len(rows(p)) == 1, f"the report wrote a row of its own: {rows(p)}"


def t55e_an_early_row_keeps_the_local_tokens_its_call_spent():
    """An early return after the LLM answered (draft's empty or cut-off draft) records the
    tokens the local model spent, which _chat notes for the call, not 0."""
    @server._tracked
    def spent(question: str) -> str:
        server._call_facts(usage={"prompt_tokens": 7000, "completion_tokens": 900})
        return "IGORLM ERROR: empty draft from local model"

    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        spent(question="q")
        (row,) = rows(p)
        assert (row["prompt_tokens"], row["completion_tokens"]) == (7000, 900), row
        assert "usage" not in row, row


def t55f_only_sync_tools_can_be_tracked():
    """FastMCP awaits an async tool itself; _tracked would put an un-awaited coroutine's
    repr into the answer. It refuses at decoration time instead."""
    async def later(question: str) -> str:
        return "x"
    try:
        server._tracked(later)
    except TypeError as e:
        assert "sync" in str(e), e
    else:
        raise AssertionError("_tracked accepted an async function")


def t55g_an_unknown_call_fact_fails_loud():
    """A fact the row does not know would be dropped in silence: a typo fails instead."""
    try:
        server._call_facts(raw_pth="/x")
    except ValueError as e:
        assert "raw_pth" in str(e), e
    else:
        raise AssertionError("_call_facts accepted an unknown key")


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat().replace("+00:00", "Z")


def t56_the_emitted_footer_joins_its_row_exactly():
    """The emit side and the parse side share answer_signals: a real tool answer, read back
    as a transcript tool_result, joins its ledger row by call_id, even with an old-style row
    (no call_id) closer in time."""
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        missing = os.path.join(d, "absent.c")
        out = server.digest(paths=[missing], question="q")
        (row,) = rows(p)
        block = {"type": "tool_use", "id": "toolu_1", "name": "mcp__igorlm__digest",
                 "input": {"paths": [missing], "question": "q"}}
        use = eff_events.use_summary(block, {"cwd": d, "timestamp": iso(row["ts"] - 1),
                                             "message": {"id": "msg_1", "model": "m"}})
        res = eff_events.result_summary(
            {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": False,
             "content": [{"type": "text", "text": out}]},
            {"timestamp": iso(row["ts"] + 0.2)}, use)
        assert res["ft"] == row["call_id"], res
        assert res["fl"] == ["ERROR"] and "[ms:" not in res["esig"], res
        rec = {"tool": "digest", "ts": row["ts"] - 1, "res_ts": row["ts"] + 0.2,
               "footer": res["ft"], "note_key": ""}
        decoy = {"ts": row["ts"] + 0.2, "tool": "digest", "source_bytes": 1, "ok": True}
        eff_classify.join_ledger([rec], [decoy, row])
        assert rec["join"] == "exact" and rec["lid"] == row["call_id"], rec


def ledger_readers(rows_, home):
    """What every ledger reader reports for these rows: the savings tool (its footer
    stripped), the shared windows, the cost totals, the CLI's windows and the
    effectiveness report's ledger-side figures."""
    state = os.path.join(home, ".local", "state", "igorlm")
    os.makedirs(state, exist_ok=True)
    p = isolate(state)
    with open(p, "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows_))
    data = eff.report_data(days=None, roots=[os.path.join(home, "none")],
                           index_path=os.path.join(home, "eff.json"), ledger_path=p,
                           allow_cold=True, settle_s=0)
    return (sig.strip_footer(server.savings_report()), server._savings_windows(),
            cost.ledger_totals(p), cost.ledger_totals(p, days=7), savings_cli_windows(home),
            data["local"], data["errors"]["ledger_failed_by_kind"],
            data["join"]["ledger_rows"])


def savings_cli_windows(home):
    """`igorlmctl savings`'s windows on the ledger under `home`: ledger_stats.savings_windows,
    the one count the MCP tool and the performance report share (feature_performance_report
    D-7)."""
    from igorlm import ledger_stats
    path = os.path.join(home, ".local", "state", "igorlm", "ledger.jsonl")
    return [list(w) for w in ledger_stats.savings_windows(ledger_stats.read_rows(path),
                                                          time.time())]


def rt03_ledger_readers_ignore_the_new_fields():
    """RT-03: rows carrying every Phase 5 field give the same totals, in every reader, as
    the same rows without them; and rows without call_id (every row before Phase 5) still
    read."""
    now = time.time()
    base = [
        {"ts": now - 60, "tool": "digest", "source_bytes": 4000, "prompt_tokens": 10,
         "completion_tokens": 5, "returned_chars": 40, "est_claude_tokens_avoided": 990,
         "ms": 1200, "note": "n", "ok": True},
        {"ts": now - 50, "tool": "search", "source_bytes": 9000, "prompt_tokens": 9,
         "completion_tokens": 4, "returned_chars": 400, "est_claude_tokens_avoided": 2150,
         "ms": 900, "note": "pat", "ok": True},
        {"ts": now - 40, "tool": "digest", "source_bytes": 0, "prompt_tokens": 0,
         "completion_tokens": 0, "returned_chars": 0, "est_claude_tokens_avoided": 0,
         "ms": 5, "note": "", "ok": False, "kind": "HTTPError", "detail": "HTTP 400"},
        {"ts": now - 30, "tool": "digest", "source_bytes": 100,
         "est_claude_tokens_avoided": 25, "ms": 5},                      # legacy: no "ok"
        {"ts": now - 20, "tool": "search", "source_bytes": 0, "prompt_tokens": 0,
         "completion_tokens": 0, "returned_chars": 60, "est_claude_tokens_avoided": -15,
         "ms": 3, "note": "", "ok": True, "kind": "early_return"}]       # Phase 5 shape
    extra = {"call_id": "0123456789ab", "paths": ["/w/a.c"], "n_paths": 1,
             "question_chars": 3, "question_sha1": "a" * 40, "model": "fast",
             "max_answer_tokens": 2000, "flags": ["NOT_FOUND"], "cited": [["a.c", 3]],
             "answer_has_code": False, "raw_path": None, "nlines": None,
             "finish_reason": "stop", "files_matched": 1, "unmatched": 0}
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        before = ledger_readers(base, a)
        after = ledger_readers([dict(r, **extra) for r in base], b)
    assert before == after, f"\nwithout the new fields: {before}\nwith them: {after}"
    # By hand: an ok row with a kind is a success (4 calls, avoided 990+2150+25-15), and
    # only the ok:false row is a failure.
    totals = after[2]
    assert (totals["calls"], totals["failed"], totals["avoided"]) == (4, 1, 3150), totals
    assert "4 calls" in after[0] and "1 calls" in after[0], after[0]
    assert after[6] == {"HTTPError": 1}, after[6]


def tool_snapshot(srv):
    return {t.name: (t.description, t.input_schema, t.output_schema)
            for t in asyncio.run(srv.list_tools())}


def rt04_the_wrapper_leaves_every_tool_schema_unchanged():
    """RT-04: FastMCP derives each tool's schema from the function it is given. The schema
    of every wrapped tool equals the one the same function gets without the wrapper. The
    bare side's description is compared in the inspect.cleandoc form _tool() serves
    (bug_tool_schemas_docstring_indent), since a bare registration keeps the raw __doc__."""
    from mcp.server.mcpserver import MCPServer
    bare = MCPServer(name="bare")
    for fn in registered_tools().values():
        bare.tool()(fn.__wrapped__)
    before = {name: (inspect.cleandoc(desc or ""), ins, outs)
              for name, (desc, ins, outs) in tool_snapshot(bare).items()}
    after = tool_snapshot(server.server)
    assert sorted(before) == sorted(after), (sorted(before), sorted(after))
    for name in before:
        assert before[name] == after[name], f"{name}: the schema changed under _tracked"


def rt09_savings_report_text_is_unchanged_by_the_shared_count():
    """RT-09 (feature_performance_report, D-7): _savings_windows now delegates to
    ledger_stats.savings_windows; the MCP savings_report text is exactly what it was (the
    same format strings, failed calls excluded as before)."""
    now = time.time()
    led = [{"ts": now - 60, "tool": "digest", "source_bytes": 4000,
            "est_claude_tokens_avoided": 990, "ms": 1200, "ok": True},
           {"ts": now - 50, "tool": "digest", "source_bytes": 0, "est_claude_tokens_avoided": 0,
            "ms": 5, "ok": False, "kind": "HTTPError", "detail": "HTTP 400"},
           {"ts": now - 3 * 86400, "tool": "search", "source_bytes": 9000,
            "est_claude_tokens_avoided": 2150, "ms": 900, "ok": True},
           {"ts": now - 30 * 86400, "tool": "digest", "source_bytes": 100,
            "est_claude_tokens_avoided": 25, "ms": 5}]                 # legacy: no "ok"
    with tempfile.TemporaryDirectory() as d:
        p = isolate(d)
        with open(p, "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in led))
        out = sig.strip_footer(server.savings_report())
        windows = server._savings_windows()
    assert windows == ([1, 990], [2, 3140], [3, 3165]), windows
    per = [f"  {'search':16} {1:>5} calls  {9000/1e6:>8.2f} MB processed  ~{2150:>10,} Claude "
           "tokens avoided",
           f"  {'digest':16} {2:>5} calls  {4100/1e6:>8.2f} MB processed  ~{1015:>10,} Claude "
           "tokens avoided"]
    expected = ("IgorLM ledger — 3 calls\n" + "\n".join(per)
                + f"\n  {'failed':16} {1:>5} calls  ({25.0:.1f}% of 4)  [HTTPError x1]"
                + f"\n  {'today':16} {1:>5} calls  {'':>8}           ~{990:>10,} tokens avoided"
                + f"\n  {'last 7 days':16} {2:>5} calls  {'':>8}           ~{3140:>10,} tokens "
                "avoided"
                + f"\n  {'ALL-TIME':16} {3:>5} calls  {'':>8}           ~{3165:>10,} tokens "
                "avoided")
    assert out.rstrip() == expected, f"\n{out}\n---\n{expected}"


TESTS = [
    ("success row marked ok=True",            success_row_marked_ok),
    ("failure row recorded with kind+detail", failure_row_recorded),
    ("_err(tool=...) records a failure row",  err_records_when_given_tool),
    ("_err() without tool records nothing",   err_without_tool_records_nothing),
    ("ledger writes never raise",             ledger_never_raises),
    ("savings_report excludes failures",      savings_excludes_failures),
    ("legacy rows count as successes",        legacy_rows_count_as_success),
    ("raw outputs reaped, ledger untouched",  raw_outputs_are_reaped_and_the_ledger_is_never_touched),
    ("T-49 early error: 1 row + footer",      t49_an_early_return_error_leaves_one_row_and_the_footer),
    ("T-49b every tool's early refusal",      t49b_every_tools_early_refusal_leaves_one_row_and_the_footer),
    ("T-50 early ok answer: 1 row + footer",  t50_a_short_answer_that_is_not_an_error_is_an_ok_early_return),
    ("T-51 self-ledgered failure: 1 row",     t51_a_path_that_ledgers_its_own_failure_still_leaves_one_row),
    ("T-52 every tool is tracked",            t52_every_registered_tool_is_tracked),
    ("T-53 request fields, row <= 2 KB",      t53_request_fields_are_recorded_and_a_row_stays_small),
    ("T-53b any row fits 2 KB",               t53b_a_row_fits_2_kb_whatever_its_text),
    ("T-53c huge numbers keep the row",       t53c_huge_numbers_neither_overflow_the_row_nor_lose_it),
    ("T-53d free text is cut first",          t53d_free_text_is_cut_before_citations_and_paths),
    ("T-53e trimming keeps both lists",       t53e_a_trimmed_row_keeps_both_lists_and_the_citation_count),
    ("T-54 outcome fields",                   t54_outcome_fields_come_from_the_answer_and_the_tool),
    ("T-55 parallel calls stay apart",        t55_parallel_calls_get_their_own_ids_rows_and_footers),
    ("T-55b never two rows per call",         t55b_one_call_never_writes_two_rows),
    ("T-55c escaped exception: loud + row",   t55c_an_escaped_exception_is_a_loud_error_with_one_row),
    ("T-55d report tools: footer, no row",    t55d_a_report_tool_is_footered_but_adds_no_row),
    ("T-55e early row keeps local tokens",    t55e_an_early_row_keeps_the_local_tokens_its_call_spent),
    ("T-55f only sync tools are tracked",     t55f_only_sync_tools_can_be_tracked),
    ("T-55g unknown call fact fails loud",    t55g_an_unknown_call_fact_fails_loud),
    ("T-56 emitted footer joins exactly",     t56_the_emitted_footer_joins_its_row_exactly),
    ("RT-03 readers ignore the new fields",   rt03_ledger_readers_ignore_the_new_fields),
    ("RT-04 tool schemas unchanged",          rt04_the_wrapper_leaves_every_tool_schema_unchanged),
    ("RT-09 savings_report text unchanged (D-7)",
     rt09_savings_report_text_is_unchanged_by_the_shared_count),
]

fails = 0
for label, fn in TESTS:
    try:
        fn()
        print(f"  [ok  ] {label}")
    except AssertionError as e:
        fails += 1
        print(f"  [FAIL] {label}\n         {e}")
    except Exception as e:
        fails += 1
        print(f"  [ERR ] {label}\n         {type(e).__name__}: {e}")
print(f"\n{len(TESTS)-fails}/{len(TESTS)} passed")
sys.exit(1 if fails else 0)
