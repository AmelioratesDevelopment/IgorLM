#!/usr/bin/env python3
"""Tests for the progress heartbeat (feature_igorlm_share_boost Phase C, C.2; FR-22, NFR-7).

Claude Code drops an http MCP call that sends neither a response nor progress for 300 s, so a
slow but working digest was aborted. Every tool is now registered through server._tool(),
whose async adapter runs the unchanged sync body on the SDK's worker pool and, while it runs,
sends a progress notification every IGORLM_HEARTBEAT_S (15 s, clamped to 5-60 s) up to the
call's own deadline (D-12). Pinned:

  TM-C1  a slow call's heartbeats reach the client's progress handler, with rising progress
         and an elapsed-time message, and stop when the body returns; the result is exactly
         what the SDK's own registration of the same function returns,
  EC-C5  a call shorter than the interval sends nothing,
  EC-C3  a call without a progress token runs and answers normally,
  EC-C4  a body that raises: the tracked IGORLM ERROR answer, or the SDK's own error for an
         untracked body, is unchanged, and the heartbeat stops,
  EC-C6  report_progress raising (the SDK's call_tool has no request, so the real
         report_progress raises) is swallowed and the result is delivered,
  NFR-7  no thread per call: the call runs on as many threads as the SDK's own sync path,
  D-12   the heartbeat stops at the call's deadline horizon (TOTAL_DEADLINE plus any
         script timeout_s), and the interval knob is clamped.

MOCKING (RULE 5): TM-C1 is APPROVED by the user (2026-10-19, the plan's D-14): a test-only
slow tool, blocking on a threading.Event, registered through server._tool() on a throwaway
MCPServer and called through the SDK's in-memory Client with a progress handler. Nothing
else is stood in: the adapter, the SDK, Context.report_progress, the dispatcher and the
worker threads are real. Intervals are shortened through _tool()'s interval argument.

Run: .venv/bin/python tests/test_heartbeat.py
"""
import asyncio
import os
import re
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
_CONFIG = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
_CONFIG.write('[engine.local]\nurl = "http://127.0.0.1:1234"\nmodel = "test-local-model"\n'
              "context_budget = 8192\n")
_CONFIG.close()
os.environ["IGORLM_BACKENDS"] = _CONFIG.name
from igorlm import heartbeat, server  # noqa: E402
from mcp.client import Client  # noqa: E402
from mcp.server.mcpserver import Context, MCPServer  # noqa: E402

INTERVAL = 0.2
FOOTER = re.compile(r"\[ms:[0-9a-f]+\]")


def slow_tool_for(release, threads=None):
    """TM-C1: the test-only slow tool. It blocks until `release` is set (10 s at most) and
    records the threads alive while it runs."""
    def slow_tool(label: str) -> str:
        """A test-only slow tool: blocks until the test releases it."""
        if threads is not None:
            threads.append(threading.active_count())
        if not release.wait(10):
            return "never released"
        return f"done {label}"
    return slow_tool


def throwaway(fn, interval=INTERVAL):
    """A throwaway MCPServer with `fn` registered through server._tool()."""
    srv = MCPServer(name="heartbeat-test")
    server._tool(srv, interval=interval)(fn)
    return srv


def bare(fn):
    """The same function registered the SDK's own way: the reference behaviour."""
    srv = MCPServer(name="heartbeat-bare")
    srv.tool()(fn)
    return srv


def call(srv, name, args, on_progress=None, linger=0.0):
    """(result, notifications seen at return, notifications seen `linger` s later)."""
    got = []

    async def handler(progress, total, message):
        got.append((progress, total, message))
        if on_progress:
            on_progress(got)

    async def main():
        async with Client(srv) as c:
            res = await c.call_tool(name, args,
                                    progress_callback=handler if on_progress else None)
            at_return = list(got)
            await asyncio.sleep(linger)
            return res, at_return

    res, at_return = asyncio.run(main())
    return res, at_return, got


def same_result(a, b, normalize=lambda s: s):
    ta = [normalize(c.text) for c in a.content]
    tb = [normalize(c.text) for c in b.content]
    assert (ta, a.is_error) == (tb, b.is_error), ((ta, a.is_error), (tb, b.is_error))


def tm_c1_heartbeats_reach_the_client_until_the_body_returns():
    release = threading.Event()
    fn = slow_tool_for(release)
    res, at_return, got = call(throwaway(fn), "slow_tool", {"label": "x"},
                               on_progress=lambda g: len(g) >= 2 and release.set(),
                               linger=INTERVAL * 3)
    assert len(at_return) >= 2, at_return
    assert got == at_return, f"a heartbeat after the body returned: {got[len(at_return):]}"
    progress = [p for p, _, _ in got]
    assert progress == sorted(set(progress)), f"progress must rise: {progress}"
    for p, total, message in got:
        assert total is None and re.fullmatch(r"slow_tool: running \d+s", message), message
    release.set()
    reference, _, _ = call(bare(fn), "slow_tool", {"label": "x"})
    same_result(res, reference)
    assert res.structured_content == reference.structured_content == {"result": "done x"}


def ec_c5_a_call_shorter_than_the_interval_sends_nothing():
    release = threading.Event()
    release.set()
    res, at_return, got = call(throwaway(slow_tool_for(release), interval=1.0), "slow_tool",
                               {"label": "quick"}, on_progress=lambda g: None, linger=1.3)
    assert got == [] and res.content[0].text == "done quick", (got, res)


def ec_c3_without_a_progress_token_the_call_answers_normally():
    release = threading.Event()
    timer = threading.Timer(INTERVAL * 4, release.set)
    timer.start()
    t0 = time.monotonic()
    res, _, _ = call(throwaway(slow_tool_for(release)), "slow_tool", {"label": "nt"})
    assert time.monotonic() - t0 >= INTERVAL * 3, "the body must outlive several intervals"
    assert not res.is_error and res.content[0].text == "done nt", res


def boom_tool(label: str) -> str:
    """A test-only tool whose body raises."""
    time.sleep(INTERVAL * 3)
    raise RuntimeError(f"boom {label}")


def ec_c4_a_raising_body_keeps_its_answer_and_stops_the_heartbeat():
    with tempfile.TemporaryDirectory() as d:
        server.LEDGER_DIR, server.LEDGER = d, os.path.join(d, "ledger.jsonl")
        tracked = server._tracked(boom_tool)
        res, at_return, got = call(throwaway(tracked), "boom_tool", {"label": "t"},
                                   on_progress=lambda g: None, linger=INTERVAL * 3)
        reference, _, _ = call(bare(tracked), "boom_tool", {"label": "t"})
    assert "IGORLM ERROR" in res.content[0].text and "boom t" in res.content[0].text, res
    same_result(res, reference, normalize=lambda s: FOOTER.sub("[ms:id]", s))
    assert len(at_return) >= 1 and got == at_return, (at_return, got)
    res, _, _ = call(throwaway(boom_tool), "boom_tool", {"label": "u"})
    reference, _, _ = call(bare(boom_tool), "boom_tool", {"label": "u"})
    assert res.is_error and "boom u" in res.content[0].text, res
    same_result(res, reference)


def ec_c6_report_progress_raising_is_swallowed():
    srv = throwaway(slow_tool_for(threading.Event()))
    try:
        asyncio.run(Context(mcp_server=srv).report_progress(1.0))
        raise AssertionError("premise: report_progress raises without a request")
    except ValueError:
        pass
    release = threading.Event()
    srv = throwaway(slow_tool_for(release))
    timer = threading.Timer(INTERVAL * 4, release.set)
    timer.start()
    out = asyncio.run(srv.call_tool("slow_tool", {"label": "raising"}))
    assert not out.is_error and out.content[0].text == "done raising", out


def nfr7_no_extra_thread_per_call():
    counts = {}
    for label, make in (("adapter", throwaway), ("sdk", bare)):
        release, threads = threading.Event(), []
        timer = threading.Timer(INTERVAL * 3, release.set)
        timer.start()
        call(make(slow_tool_for(release, threads)), "slow_tool", {"label": label})
        timer.join()
        counts[label] = threads[0]
    assert counts["adapter"] == counts["sdk"], counts


def d12_the_heartbeat_stops_at_the_deadline_horizon():
    release = threading.Event()
    srv = MCPServer(name="heartbeat-horizon")
    fn = slow_tool_for(release)
    srv.add_tool(heartbeat.adapter(fn, interval=0.1, horizon=lambda kwargs: 0.35),
                 name="slow_tool", description=fn.__doc__)
    timer = threading.Timer(1.2, release.set)
    timer.start()
    res, at_return, got = call(srv, "slow_tool", {"label": "h"}, on_progress=lambda g: None)
    assert res.content[0].text == "done h", res
    assert 1 <= len(got) <= 4 and all(p <= 0.6 for p, _, _ in got), got
    T = server.TOTAL_DEADLINE
    assert server._heartbeat_horizon({}) == T
    assert server._heartbeat_horizon({"timeout_s": 600}) == T + 600
    for bad in ("x", None, -5, True):
        assert server._heartbeat_horizon({"timeout_s": bad}) == T, bad


def d12_the_interval_knob_is_clamped():
    env = heartbeat.ENV
    assert heartbeat.interval_s({}) == heartbeat.DEFAULT_S == 15.0
    assert heartbeat.interval_s({env: "1"}) == heartbeat.MIN_S == 5.0
    assert heartbeat.interval_s({env: "600"}) == heartbeat.MAX_S == 60.0
    assert heartbeat.interval_s({env: "30"}) == 30.0
    for junk in ("", "abc", "nan", "inf", "-3"):
        assert heartbeat.interval_s({env: junk}) in (15.0, 5.0), junk
    assert heartbeat.interval_s({env: "abc"}) == 15.0


TESTS = [tm_c1_heartbeats_reach_the_client_until_the_body_returns,
         ec_c5_a_call_shorter_than_the_interval_sends_nothing,
         ec_c3_without_a_progress_token_the_call_answers_normally,
         ec_c4_a_raising_body_keeps_its_answer_and_stops_the_heartbeat,
         ec_c6_report_progress_raising_is_swallowed,
         nfr7_no_extra_thread_per_call,
         d12_the_heartbeat_stops_at_the_deadline_horizon,
         d12_the_interval_knob_is_clamped]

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
    os.unlink(_CONFIG.name)
    sys.exit(1 if failed else 0)
