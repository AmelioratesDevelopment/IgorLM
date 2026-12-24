#!/usr/bin/env python3
"""Tests for igorlm/transcripts.py — the one walker over Claude Code's transcripts.

The cost report under-counted October 2026 by $1,526 because its glob only reached
`<project>/<session>.jsonl`, while subagent and workflow transcripts live two and four
directories deeper. A naive recursive glob would overshoot instead: workflow journals and
stray `.jsonl` files in project dirs are not transcripts. The properties pinned here:

  * discovery is by explicit path SHAPE, and every file is classified (kind, project,
    session, workflow, agent), deterministically,
  * a `.jsonl` under a session dir that matches no shape is COUNTED, so a layout change
    shows up as a number instead of silently vanishing,
  * the tail reader consumes only complete lines; a half-written last line is read once,
    later, when it is whole (it used to be skipped and then lost forever),
  * the walker is consumer-agnostic: each consumer brings its own needles, row callback
    and cursor dict, and keys it adds to a cursor entry survive the walker untouched.

Every fixture is a real temp-dir tree; nothing is mocked.

Run: python3 tests/test_transcripts.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import transcripts as tx


def put(root, rel, rows=(), raw=None):
    """Write a file under root; rows are JSON objects, one per line. The bytes are the ones
    Claude Code writes on both systems: UTF-8, lines ended by a bare newline."""
    p = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        if raw is not None:
            f.write(raw)
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return p


def usage_row(mid, out=1):
    return {"type": "assistant", "timestamp": "2026-10-01T12:00:00Z",
            "message": {"id": mid, "model": "claude-opus-5-5",
                        "usage": {"input_tokens": 1, "output_tokens": out}}}


def tool_row(n):
    return {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": f"t{i}", "name": "Read", "input": {}} for i in range(n)]}}


def rel_to(root, path):
    """`path` under `root`, spelled with `/` on both systems (the layout's own spelling)."""
    return os.path.relpath(path, root).replace(os.sep, "/")


def tree(d):
    """The four real shapes plus the decoys that a recursive glob would wrongly read."""
    root = os.path.join(d, "projects")
    put(root, "p1/s1.jsonl", [usage_row("m1")])
    put(root, "p1/s1/subagents/agent-a.jsonl", [usage_row("m2")])
    put(root, "p1/s1/subagents/workflows/wf_x/agent-b.jsonl", [usage_row("m3")])
    put(root, "p1/s1/subagents/workflows/wf_x/journal.jsonl", [usage_row("decoy-journal")])
    put(root, "p1/s1/tool-results/t1.txt", raw="not a transcript\n")
    put(root, "p1/bench/deep/x.jsonl", [usage_row("decoy-deep")])
    put(root, "p2/s2.jsonl", [usage_row("m4")])
    return root


# ---- discovery -------------------------------------------------------------------

def discover_classifies_every_shape_deterministically():
    """T-01 (FR-7)."""
    with tempfile.TemporaryDirectory() as d:
        root = tree(d)
        got = tx.discover([root])
        again = tx.discover([root])
        assert got == again, "discovery order must be deterministic"
        assert [f.path for f in got] == sorted(f.path for f in got), [f.path for f in got]
        rel = {rel_to(root, f.path): (f.kind, f.project, f.session, f.workflow,
                                      f.agent, f.root) for f in got}
        assert rel == {
            "p1/s1.jsonl": ("main", "p1", "s1", "", "", root),
            "p1/s1/subagents/agent-a.jsonl": ("subagent", "p1", "s1", "", "agent-a", root),
            "p1/s1/subagents/workflows/wf_x/agent-b.jsonl":
                ("workflow", "p1", "s1", "wf_x", "agent-b", root),
            "p2/s2.jsonl": ("main", "p2", "s2", "", "", root),
        }, rel
        journals = tx.discover([root], kinds=("workflow_journal",))
        assert [rel_to(root, f.path) for f in journals] == \
            ["p1/s1/subagents/workflows/wf_x/journal.jsonl"], journals
        assert tx.discover([os.path.join(d, "missing")]) == []


def unrecognized_counts_only_odd_jsonl_under_session_dirs():
    """T-02 (FR-7): a new nesting under a session dir is counted; tool-results text, the
    journal and a `.jsonl` in a non-session project subdir are not."""
    with tempfile.TemporaryDirectory() as d:
        root = tree(d)
        assert tx.unrecognized([root]) == 0, tx.unrecognized([root])
        put(root, "p1/s1/odd/x.jsonl", [usage_row("m9")])
        assert tx.unrecognized([root]) == 1, tx.unrecognized([root])


# ---- the tail reader -------------------------------------------------------------

def a_partial_last_line_is_read_exactly_once_when_complete():
    """RT-14 (D8): the old text-mode reader consumed a half-written trailing line, failed
    to parse it, and moved its offset to EOF, so that response was never counted."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        whole = json.dumps(usage_row("m1")) + "\n"
        second = json.dumps(usage_row("m2", out=300))
        path = put(root, "p/s.jsonl", raw=whole + second[:25])
        rows, end = tx.read_complete_lines(path, 0)
        assert [r["message"]["id"] for _, _, r in rows] == ["m1"]
        assert end == len(whole.encode()), (end, len(whole))

        state, seen = {}, []
        tx.scan(state, [root], on_row=lambda tf, e, r: seen.append(r["message"]["id"]))
        assert seen == ["m1"], seen
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(second[25:] + "\n")
        tx.scan(state, [root], on_row=lambda tf, e, r: seen.append(r["message"]["id"]))
        assert seen == ["m1", "m2"], f"the completed line must be read exactly once: {seen}"
        assert state[path]["offset"] == os.path.getsize(path)


def needles_prefilter_and_bad_json_is_counted_not_fatal():
    with tempfile.TemporaryDirectory() as d:
        path = put(d, "s.jsonl", raw='{"usage": broken\n' + json.dumps(tool_row(1)) + "\n"
                   + json.dumps(usage_row("m1")) + "\n")
        stats = {"parse_errors": 0}
        rows, _ = tx.read_complete_lines(path, 0, needles=(b'"usage"',), stats=stats)
        got = [(s, e, r["message"]["id"]) for s, e, r in rows]
        assert [g[2] for g in got] == ["m1"], got
        assert stats["parse_errors"] == 1, stats
        with open(path, "rb") as f:
            raw = f.read()
        s, e, _ = got[0]
        assert raw[s:e].endswith(b"\n") and b'"m1"' in raw[s:e], "start/end are byte offsets"


# ---- the incremental cursor ------------------------------------------------------

def scan_skips_untouched_resets_on_truncation_and_reports_deletion():
    """T-03 (FR-22): the walker owns size/mtime/offset and the file context; every other
    key in an entry belongs to the consumer and must survive untouched."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        path = put(root, "p/s.jsonl", [usage_row("m1"), usage_row("m2")])
        state, rows, resets, gone = {}, [], [], []

        def run():
            return tx.scan(state, [root], needles=(b'"usage"',),
                           on_row=lambda tf, e, r: rows.append(r["message"]["id"]),
                           on_reset=lambda tf, e: resets.append(dict(e)),
                           on_gone=lambda p, e: gone.append((p, dict(e))))

        st = run()
        assert rows == ["m1", "m2"] and st["files"]["main"] == 1 and st["rows"] == 2, (rows, st)
        assert st["bytes_read"] == os.path.getsize(path), st
        e = state[path]
        assert (e["kind"], e["project"], e["session"], e["workflow"]) == ("main", "p", "s", "")
        e["mine"] = {"pending": 42}
        st = run()
        assert rows == ["m1", "m2"] and st["bytes_read"] == 0, "untouched file must not be read"
        put(root, "p/s.jsonl", [usage_row("m3")])          # rewritten SHORTER: truncation
        run()
        assert len(resets) == 1 and resets[0]["mine"] == {"pending": 42}, resets
        assert rows == ["m1", "m2", "m3"], rows
        assert state[path]["mine"] == {"pending": 42}, "consumer keys must survive the walker"
        os.remove(path)
        run()
        assert gone and gone[0][0] == path and gone[0][1]["mine"] == {"pending": 42}, gone
        assert path not in state, "a deleted file's cursor is dropped"


def a_second_consumer_shares_the_walker_with_its_own_cursor():
    """T-04 (FR-22): the effectiveness analyzer will count tool calls over the same tree.
    It must plug into transcripts.scan with its own needles and state, not a second walk."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        put(root, "p/s.jsonl", [usage_row("m1"), tool_row(2)])
        put(root, "p/s/subagents/agent-a.jsonl", [tool_row(3), usage_row("m2")])
        usage_state, tool_state, usage_ids, tools = {}, {}, [], []

        def count_tools(tf, entry, row):
            blocks = (row.get("message") or {}).get("content") or []
            n = sum(1 for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use")
            entry["tool_uses"] = entry.get("tool_uses", 0) + n
            tools.append((tf.kind, n))

        tx.scan(usage_state, [root], needles=(b'"usage"',),
                on_row=lambda tf, e, r: usage_ids.append(r["message"]["id"]))
        tx.scan(tool_state, [root], needles=(b'"tool_use"',), on_row=count_tools)
        assert sorted(usage_ids) == ["m1", "m2"], usage_ids
        assert sorted(tools) == [("main", 2), ("subagent", 3)], tools
        assert sum(e["tool_uses"] for e in tool_state.values()) == 5
        assert all("tool_uses" not in e for e in usage_state.values()), \
            "two consumers' cursors must be independent"


# ---- agent identity (feature_subagent_briefing: FR-8) ------------------------------

def meta(root, rel, text):
    """A `<stem>.meta.json` beside a transcript, as Claude Code writes it at spawn."""
    return put(root, rel, raw=text)


def the_walker_records_each_agents_stem_and_type():
    """T-11 (FR-8) + EC-8: `agent` is the transcript stem and `agent_type` comes from its
    meta.json; a main session reads as main; a missing, corrupt or odd meta file reads as
    unknown, and the scan reads every file regardless."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        sub, wf = "p/s/subagents/", "p/s/subagents/workflows/wf_1/"
        put(root, "p/s.jsonl", [tool_row(1)])
        for stem in ("agent-a1", "agent-c3", "agent-d4", "agent-e5"):
            put(root, sub + stem + ".jsonl", [tool_row(1)])
        put(root, wf + "agent-b2.jsonl", [tool_row(1)])
        meta(root, sub + "agent-a1.meta.json", json.dumps({"agentType": "Explore",
                                                          "description": "x"}))
        meta(root, wf + "agent-b2.meta.json", json.dumps({"agentType": "workflow-subagent"}))
        meta(root, sub + "agent-d4.meta.json", "{not json")
        meta(root, sub + "agent-e5.meta.json", json.dumps({"agentType": 5}))
        state = {}
        stats = tx.scan(state, [root])
        assert stats["files_read"] == 6 and stats["unrecognized"] == 0, stats
        got = {os.path.basename(p): (e["agent"], e["agent_type"]) for p, e in state.items()}
        assert got == {"s.jsonl": ("", "main"), "agent-a1.jsonl": ("agent-a1", "Explore"),
                       "agent-b2.jsonl": ("agent-b2", "workflow-subagent"),
                       "agent-c3.jsonl": ("agent-c3", "unknown"),
                       "agent-d4.jsonl": ("agent-d4", "unknown"),
                       "agent-e5.jsonl": ("agent-e5", "unknown")}, got
        assert all(k in tx.WALKER_KEYS for k in ("agent", "agent_type"))


def a_known_agent_type_is_read_once_and_an_unknown_one_is_retried():
    """T-11 (FR-8): the meta file is read only while the entry lacks a type (it is written
    at spawn), so a later rewrite does not change a known type; a type still unknown is
    looked up again the next time its transcript grows."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        sub = "p/s/subagents/"
        a = put(root, sub + "agent-a1.jsonl", [tool_row(1)])
        c = put(root, sub + "agent-c3.jsonl", [tool_row(1)])
        meta(root, sub + "agent-a1.meta.json", json.dumps({"agentType": "Explore"}))
        state = {}
        tx.scan(state, [root])
        meta(root, sub + "agent-a1.meta.json", json.dumps({"agentType": "Plan"}))
        meta(root, sub + "agent-c3.meta.json", json.dumps({"agentType": "general-purpose"}))
        for path in (a, c):
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(tool_row(1)) + "\n")
        tx.scan(state, [root])
        assert state[a]["agent_type"] == "Explore", state[a]
        assert state[c]["agent_type"] == "general-purpose", state[c]


TESTS = [discover_classifies_every_shape_deterministically,
         unrecognized_counts_only_odd_jsonl_under_session_dirs,
         a_partial_last_line_is_read_exactly_once_when_complete,
         needles_prefilter_and_bad_json_is_counted_not_fatal,
         scan_skips_untouched_resets_on_truncation_and_reports_deletion,
         a_second_consumer_shares_the_walker_with_its_own_cursor,
         the_walker_records_each_agents_stem_and_type,
         a_known_agent_type_is_read_once_and_an_unknown_one_is_retried]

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
