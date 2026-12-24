#!/usr/bin/env python3
"""Tests for cost.py's v2 transcript scanner: one count per API response, everywhere.

Claude Code writes one API response as ~2.2 transcript lines (one per content block), all
sharing `message.id`, with `output_tokens` growing line by line. The v1 scanner summed every
line (x1.96 on October), never looked below `<project>/<session>.jsonl`, dropped a deleted
transcript's history with it, and skipped half-written lines forever. The fixtures below
mirror real rows: an id spans 2-4 lines with growing output, `speed` and
`output_tokens_details` appear only on later lines, and cache writes carry 1h/5m splits.

Pinned here:
  * an id is counted once, at its MAX output (62% of output sits on later lines, so
    "first line wins" would swap one large error for another), across files and scans,
  * subagent and workflow transcripts are counted and attributed by kind; journals and
    stray `.jsonl` are not,
  * history survives the transcript being deleted, and the index survives corruption,
    schema upgrades and concurrent scanners without double counting,
  * an INDEPENDENT computation inside the test agrees with report_data to 1e-6 (RT-12).

Every fixture is a real temp-dir tree; nothing is mocked. Run: python3 tests/test_cost_scan.py
"""
import atexit
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
# Hermetic: point cost.py at a temp Claude settings file BEFORE importing it (the path is
# read at import), so no test ever reads the real ~/.claude/settings.json.
SETTINGS = os.path.join(tempfile.mkdtemp(prefix="igorlm-test-"), "settings.json")
with open(SETTINGS, "w") as _f:
    json.dump({"cleanupPeriodDays": 30}, _f)
os.environ["IGORLM_CLAUDE_SETTINGS"] = SETTINGS
# Nothing this suite runs may open a real browser (the one opener obeys this).
os.environ["IGORLM_NO_OPEN"] = "1"
atexit.register(shutil.rmtree, os.path.dirname(SETTINGS), True)
from igorlm import cost
from igorlm.hostos import locks
sys.path.insert(0, os.path.join(REPO, "tests"))
import file_trouble

# Dated relative to today: the scanner keeps a 30-day window, and a fixed date fell out of
# it on 2026-11-06 (RT-19 broke on main with no code change).
_D0 = datetime.date.today()
DAY1, DAY2, DAY3 = [f"{_D0 - datetime.timedelta(days=n)}T12:00:00" for n in (5, 4, 3)]


def line(mid, model="claude-opus-5-5", ts=DAY1, inp=3, out=0, think=None, cread=0, c1h=0,
         c5m=0, speed=None, tier="standard", geo="not_available", web=None, iters=None,
         credit=None, req=None):
    """One assistant transcript line, shaped like a real one."""
    u = {"input_tokens": inp, "cache_creation_input_tokens": c1h + c5m,
         "cache_read_input_tokens": cread,
         "cache_creation": {"ephemeral_5m_input_tokens": c5m, "ephemeral_1h_input_tokens": c1h},
         "output_tokens": out, "service_tier": tier, "inference_geo": geo}
    if think is not None:
        u["output_tokens_details"] = {"thinking_tokens": think}
    if speed is not None:
        u["speed"] = speed
    if web is not None:
        u["server_tool_use"] = {"web_search_requests": web[0], "web_fetch_requests": web[1]}
    if iters is not None:
        u["iterations"] = iters
    if credit is not None:
        u["fallback_credit"] = credit
    msg = {"model": model, "usage": u}
    if mid is not None:
        msg["id"] = mid
    row = {"type": "assistant", "timestamp": ts, "sessionId": "s", "message": msg}
    if req is not None:
        row["requestId"] = req
    return row


def response(mid, outs, model="claude-opus-5-5", ts=DAY1, think=None, speed=None, **kw):
    """All the lines of one response: output grows; thinking and speed on the last only."""
    rows = [line(mid, model, ts, out=o, **kw) for o in outs[:-1]]
    return rows + [line(mid, model, ts, out=outs[-1], think=think, speed=speed, **kw)]


def write(root, rel, rows):
    p = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return p


def kw(d):
    return {"roots": [os.path.join(d, "projects")], "index_path": os.path.join(d, "idx.json"),
            "ledger_path": os.path.join(d, "none.jsonl"),
            "pricing_path": os.path.join(d, "absent.toml")}


def scan(d, days=None):
    return cost.scan_claude_usage(roots=[os.path.join(d, "projects")],
                                  index_path=os.path.join(d, "idx.json"), days=days)


def total(u, k):
    return sum(c.get(k, 0) for c in u["models"].values())


def h(mid):
    return hashlib.blake2b(mid.encode(), digest_size=8).hexdigest()


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


# ---- dedupe ----------------------------------------------------------------------

def one_response_spread_over_lines_counts_once_at_max_output():
    """RT-01 (D3/D9): 3 lines of one id, output 5 -> 120 -> 300, thinking on line 3 only."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl", response("msg_a", [5, 120, 300], think=40, cread=1000, c1h=50))
        u = scan(d)
    c = u["models"]["claude-opus-5-5"]
    assert (c["msgs"], c["output"], c["thinking"]) == (1, 300, 40), c
    assert (c["input"], c["cache_read"], c["cache_1h"]) == (3, 1000, 50), \
        "input and cache are identical across an id's lines and must not be summed"


def a_replayed_response_in_another_file_counts_once():
    """RT-02 (D3 cross-file): a resumed session replays earlier responses into a new file
    with new row uuids but the same message id. (a) both files in one scan; (b) the
    replay appears in a later scan, after the original was already credited."""
    for later in (False, True):
        with tempfile.TemporaryDirectory() as d:
            root = os.path.join(d, "projects")
            write(root, "p/s1.jsonl", response("msg_x", [5, 200]) + response("msg_y", [9]))
            replay = response("msg_x", [5, 200]) + response("msg_w", [1, 11])
            if later:
                scan(d)
            write(root, "p/s2.jsonl", replay)
            u = scan(d)
            assert (total(u, "msgs"), total(u, "output")) == (3, 220), (later, u["models"])


def a_line_of_a_closed_response_appended_later_is_not_counted_again():
    """RT-09: rescans never double count, even when an appended chunk repeats a line of a
    response that was already closed and credited in an earlier scan."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl", response("msg_a", [5, 100]) + response("msg_b", [7]))
        first = scan(d)
        again = scan(d)
        assert first["models"] == again["models"], "a no-change rescan must be identical"
        write(root, "p/s.jsonl", [line("msg_a", out=100)] + response("msg_c", [2, 20]))
        u = scan(d)
    assert (total(u, "msgs"), total(u, "output")) == (3, 127), u["models"]


def a_response_still_streaming_is_provisional_then_final():
    """RT-13 (FR-9): the file ends mid-response. The scan includes it provisionally; once
    the rest arrives it is counted once at its final size (not 5, not 305)."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl", [line("msg_a", out=5)])
        u = scan(d)
        assert (total(u, "msgs"), total(u, "output")) == (1, 5), u["models"]
        write(root, "p/s.jsonl", [line("msg_a", out=300)] + response("msg_b", [4, 40]))
        u = scan(d)
    assert (total(u, "msgs"), total(u, "output")) == (2, 340), u["models"]


def rows_without_ids_count_per_line_and_request_id_is_the_fallback_key():
    """T-12 (FR-8, EC-1): no message.id -> requestId is the key; with neither, each line is
    its own response (the older fixtures' semantics, kept)."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl", [line(None, out=5, req="req_1"), line(None, out=50, req="req_1"),
                                  line(None, out=7), line(None, out=7)])
        u = scan(d)
    assert (total(u, "msgs"), total(u, "output")) == (3, 64), u["models"]


def a_non_contiguous_repeat_in_one_pass_credits_only_the_growth():
    """T-15 (EC-5): an id that reappears later in the same file, with more output, adds
    its growth to the bucket it was first credited to; the total is the max."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl", [line("msg_a", out=5), line("msg_b", out=7),
                                  line("msg_a", out=50, think=9), line("msg_c", out=1)])
        u = scan(d)
    c = u["models"]["claude-opus-5-5"]
    assert (c["msgs"], c["output"], c["thinking"]) == (3, 58, 9), c


def a_replay_with_a_later_timestamp_moves_the_seen_entry():
    """T-14 (EC-6): counted once, and the seen-set entry moves to the later day so that
    pruning by the older day cannot readmit the replay."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s1.jsonl", response("msg_x", [1, 10], ts=DAY1) + [line("msg_y", out=2)])
        scan(d)
        write(root, "p/s2.jsonl", response("msg_x", [1, 10], ts=DAY3) + [line("msg_z", out=3)])
        u = scan(d)
        seen = load_json(os.path.join(d, "idx.json"))["seen"]
    assert (total(u, "msgs"), total(u, "output")) == (3, 15), u["models"]
    day1, day3 = cost._day_of_iso(DAY1), cost._day_of_iso(DAY3)
    assert h("msg_x") in seen.get(day3, "") and h("msg_x") not in seen.get(day1, ""), seen


def synthetic_rows_are_ignored_entirely():
    """RT-21 (D6b): Claude Code's <synthetic> API-error rows carry zero tokens; they must
    not create a model bucket or count as messages."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl", [line("msg_s1", model="<synthetic>", inp=0),
                                  line("msg_s2", model="<synthetic>", inp=0), line("msg_a", out=4)])
        u = scan(d)
    assert "<synthetic>" not in u["models"], u["models"]
    assert total(u, "msgs") == 1, u["models"]


# ---- discovery and attribution ---------------------------------------------------

def subagent_and_workflow_transcripts_are_counted_by_kind():
    """RT-03 (D2): main, subagent and workflow transcripts all count, each under its kind.
    The workflow journal and a deep non-transcript .jsonl hold usage-shaped rows and must
    NOT count."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl", response("msg_m", [1, 10]))
        write(root, "p/s/subagents/agent-a.jsonl", response("msg_s", [2, 20]))
        write(root, "p/s/subagents/workflows/wf_x/agent-b.jsonl", response("msg_w", [3, 30]))
        write(root, "p/s/subagents/workflows/wf_x/journal.jsonl", [line("msg_j", out=999)])
        write(root, "p/bench/deep/x.jsonl", [line("msg_d", out=888)])
        u = scan(d)
    assert u["files"] == 3, u["files"]
    got = {k: (c["msgs"], c["output"]) for k, c in u["by_kind"].items()}
    assert got == {"main": (1, 10), "subagent": (1, 20), "workflow": (1, 30)}, got
    assert total(u, "output") == 60, u["models"]


def a_fallback_response_bills_each_iteration_at_its_own_model():
    """RT-17 (D10): a refusal fallback row's top-level usage is the LAST iteration only;
    the declined first iteration is billed separately at its own model."""
    iters = [{"type": "message", "model": "claude-fable-5-1", "input_tokens": 1000,
              "output_tokens": 50, "cache_read_input_tokens": 0,
              "cache_creation_input_tokens": 0,
              "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0}},
             {"type": "fallback_message", "model": "claude-opus-5-5", "input_tokens": 100,
              "output_tokens": 2000, "cache_read_input_tokens": 0,
              "cache_creation_input_tokens": 0,
              "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0}}]
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl", [line("msg_f", inp=100, out=10),
                                  line("msg_f", inp=100, out=2000, iters=iters)])
        u = scan(d)
        data = cost.report_data(days=None, **kw(d))
    fable, opus = u["models"]["claude-fable-5-1"], u["models"]["claude-opus-5-5"]
    assert (fable["msgs"], fable["input"], fable["output"], fable["fallback_iters"]) == \
        (0, 1000, 50, 1), fable
    assert (opus["msgs"], opus["input"], opus["output"]) == (1, 100, 2000), opus
    want = (1000 * 10 + 50 * 50) / 1e6 + (100 * 4 + 2000 * 20) / 1e6
    assert abs(data["claude_usd"] - want) < 1e-9, (data["claude_usd"], want)


def fast_on_any_line_prices_the_whole_response_fast():
    """RT-11 (scan half, EC-13): `speed` appears on later lines only; "fast" on the last
    line makes the whole response fast. An identical standard response is the control."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        tok = {"cread": 100_000, "c1h": 1_000}
        write(root, "p/s.jsonl", response("msg_f", [10, 50_000], speed="fast", **tok)
              + response("msg_s", [10, 50_000], speed="standard", **tok))
        data = cost.report_data(days=None, **kw(d))
        u = scan(d)
    one = (3 * 4 + 50_000 * 20 + 100_000 * 4 * 0.05 + 1_000 * 4 * 2.0) / 1e6
    assert abs(data["claude_usd"] - 3 * one) < 1e-9, (data["claude_usd"], one)
    assert sorted(g["speed"] for g in u["groups"]) == ["fast", "standard"], u["groups"]


def usage_dimensions_and_side_counters_are_captured():
    """T-05 (FR-12): max thinking; speed, service tier and inference geo as dimensions;
    web search/fetch counts; non-null fallback_credit; prompts over 100K tokens."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl",
              [line("msg_a", out=5, geo="global"),
               line("msg_a", out=60, think=33, geo="global", web=(2, 1), credit={"usd": 1})]
              + response("msg_b", [1, 9], cread=150_000, credit=None))
        u = scan(d)
    c = u["models"]["claude-opus-5-5"]
    assert (c["thinking"], c["web_search"], c["web_fetch"]) == (33, 2, 1), c
    assert (c["fallback_credit"], c["big_prompt"]) == (1, 1), c
    dims = sorted((g["speed"], g["tier"], g["geo"]) for g in u["groups"])
    assert dims == [("standard", "standard", "global"),
                    ("standard", "standard", "not_available")], dims


def per_kind_and_per_project_both_sum_to_the_total():
    """T-06 (FR-12/14)."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p1/s.jsonl", response("msg_1", [1, 100], cread=10_000))
        write(root, "p1/s/subagents/agent-a.jsonl",
              response("msg_2", [1, 200], model="claude-fable-5-1"))
        write(root, "p2/t.jsonl", response("msg_3", [1, 300], c5m=5_000))
        write(root, "p2/t/subagents/workflows/wf_q/agent-z.jsonl", response("msg_4", [1, 400]))
        u = scan(d)
        priced = cost.price_claude(u, cost.load_pricing(os.path.join(d, "absent.toml")))
    for dim in ("by_kind", "by_project"):
        assert sum(c["output"] for c in u[dim].values()) == total(u, "output") == 1000, u[dim]
    assert set(u["by_project"]) == {"p1", "p2"}, u["by_project"]
    for dim in ("per_kind", "per_project"):
        assert abs(sum(priced[dim].values()) - priced["total"]) < 1e-9, (dim, priced)


# ---- the oracle ------------------------------------------------------------------

ORACLE_RATES = {"claude-opus-5-5": (4, 20, 0.05), "claude-fable-5-1": (10, 50, 0.025),
                "claude-haiku-4-5": (1, 5, 0.10)}


def oracle(written):
    """An independent computation from the rows the test itself wrote: dedupe by message
    id keeping the max-output line, fast if any line said so, literal rates."""
    best = {}
    for kind, rows in written:
        for r in rows:
            m = r["message"]
            if m["model"] == "<synthetic>":
                continue
            u, cur = m["usage"], best.get(m["id"])
            if cur is None:
                best[m["id"]] = cur = {"kind": kind, "model": m["model"], "u": u, "fast": False}
            elif u["output_tokens"] > cur["u"]["output_tokens"]:
                cur["u"] = u
            cur["fast"] = cur["fast"] or u.get("speed") == "fast"
    per_kind = {}
    for r in best.values():
        i, o, rd = ORACLE_RATES[re.sub(r"-\d{8}$", "", r["model"])]
        u, cc = r["u"], r["u"]["cache_creation"]
        usd = (u["input_tokens"] * i + u["output_tokens"] * o
               + u["cache_read_input_tokens"] * i * rd
               + cc["ephemeral_5m_input_tokens"] * i * 1.25
               + cc["ephemeral_1h_input_tokens"] * i * 2.0) / 1e6
        per_kind[r["kind"]] = per_kind.get(r["kind"], 0.0) + usd * (2 if r["fast"] else 1)
    return per_kind


def report_data_agrees_with_an_independent_computation():
    """RT-12 (oracle): main + subagent + workflow, in-file and cross-file duplicates, a fast
    response, a dated model id, synthetic rows, two days."""
    c = {"cread": 40_000, "c1h": 2_000, "c5m": 700}
    main1 = (response("msg_1", [3, 80, 400], think=20, **c)
             + response("msg_2", [10, 900], model="claude-fable-5-1", ts=DAY2, **c)
             + [line("msg_syn", model="<synthetic>", inp=0)]
             + response("msg_3", [5, 70], speed="fast", **c))
    main2 = response("msg_1", [3, 80, 400], think=20, **c) + response("msg_4", [1, 15], ts=DAY2)
    sub = (response("msg_5", [2, 30, 33], model="claude-haiku-4-5-20251001", **c)
           + response("msg_6", [4, 44], ts=DAY2))
    wf = response("msg_7", [6, 66, 666], **c) + response("msg_8", [8, 88], model="claude-fable-5-1")
    written = [("main", main1), ("main", main2), ("subagent", sub), ("workflow", wf)]
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s1.jsonl", main1)
        write(root, "p/s2.jsonl", main2)
        write(root, "p/s1/subagents/agent-a.jsonl", sub)
        write(root, "p/s1/subagents/workflows/wf_1/agent-b.jsonl", wf)
        data = cost.report_data(days=None, **kw(d))
    want = oracle(written)
    assert abs(data["claude_usd"] - sum(want.values())) < 1e-6, (data["claude_usd"], want)
    for kind, usd in want.items():
        assert abs(data["per_kind"][kind] - usd) < 1e-6, (kind, data["per_kind"], want)


# ---- history and the index -------------------------------------------------------

def deleting_a_transcript_keeps_its_history():
    """RT-08 (D5): buckets were stored per file, so a transcript removed by Claude Code's
    30-day cleanup took its months with it. Totals must not move when the file goes."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        path = write(root, "p/s.jsonl", response("msg_a", [5, 100], c1h=1000)
                     + response("msg_b", [3, 30], ts=DAY2))
        before, months_before = scan(d), cost.monthly(**kw(d))
        os.remove(path)
        after, months_after = scan(d), cost.monthly(**kw(d))
    assert after["models"] == before["models"], (before["models"], after["models"])
    assert after["transcripts_found"], "the index still holds history, so transcripts count"
    assert [(m["month"], m["claude_usd"]) for m in months_after] == \
        [(m["month"], m["claude_usd"]) for m in months_before], (months_before, months_after)


def seen_days_before_the_oldest_live_transcript_are_pruned():
    """T-10 (NFR-4, EC-24): the seen-set is bounded by the live-transcript horizon; with no
    live transcripts at all, nothing is pruned."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        old = write(root, "p/old.jsonl", [line("msg_o1", ts="2026-08-01T12:00:00", out=1),
                                          line("msg_o2", ts="2026-08-01T12:00:00", out=2)])
        new = write(root, "p/new.jsonl", [line("msg_n1", ts=DAY1, out=3),
                                          line("msg_n2", ts=DAY1, out=4)])
        scan(d)
        os.remove(old)
        u = scan(d)
        idx = load_json(os.path.join(d, "idx.json"))
        assert set(idx["seen"]) == {cost._day_of_iso(DAY1)}, idx["seen"]
        assert total(u, "output") == 10, "pruning the seen-set must never drop buckets"
        os.remove(new)
        u = scan(d)
        idx = load_json(os.path.join(d, "idx.json"))
    assert set(idx["seen"]) == {cost._day_of_iso(DAY1)}, idx["seen"]
    assert total(u, "output") == 10 and u["transcripts_found"], u


def a_v1_index_triggers_exactly_one_full_rebuild():
    """RT-16 (FR-17): a v1 index has no message ids and inflated per-file buckets, so it is
    kept as .v1.bak and rebuilt once from the live transcripts."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        path = write(root, "p/s.jsonl", response("msg_a", [5, 100]) + response("msg_b", [9]))
        st, idx_path = os.stat(path), os.path.join(d, "idx.json")
        inflated = {DAY1[:10]: {"claude-opus-5-5": {"msgs": 4, "output": 114}}}
        v1 = {"files": {path: {"offset": st.st_size, "size": st.st_size, "mtime": st.st_mtime,
                               "days": inflated}}}
        save_json(idx_path, v1)
        first = scan(d)
        saved = load_json(idx_path)
        second = scan(d)
        assert load_json(idx_path + ".v1.bak") == v1, "the old index must be kept"
    assert saved["schema"] == 2 and saved["rebuilt"]["from_schema"] == 1, saved.get("rebuilt")
    assert (total(first, "msgs"), total(first, "output")) == (2, 109), first["models"]
    assert first["stats"]["bytes_read"] > 0 and second["stats"]["bytes_read"] == 0, \
        (first["stats"], second["stats"])
    assert second["models"] == first["models"]


def a_corrupt_index_is_preserved_rebuilt_and_announced():
    """RT-20 (FR-18, EC-14): an unparseable index was silently replaced, taking any history
    it held. It must be renamed .corrupt-*, rebuilt, and the report must say so."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl", response("msg_a", [5, 100]))
        with open(os.path.join(d, "idx.json"), "w") as f:
            f.write("{broken")
        data = cost.report_data(days=None, **kw(d))
        corrupt = [n for n in os.listdir(d) if n.startswith("idx.json.corrupt-")]
        assert corrupt and read_bytes(os.path.join(d, corrupt[0])) == b"{broken", os.listdir(d)
    assert data["scan_stats"]["index_warning"], data["scan_stats"]
    assert "corrupt" in data["scan_stats"]["index_warning"]
    assert total({"models": data["usage"]}, "output") == 100, data["usage"]
    # The warning is shown once, on the run that found the corruption: report() rescans a
    # healthy index, so check the text from a fresh corruption.
    with tempfile.TemporaryDirectory() as d:
        write(os.path.join(d, "projects"), "p/s.jsonl", response("msg_a", [5, 100]))
        with open(os.path.join(d, "idx.json"), "w") as f:
            f.write("{broken")
        text = cost.report(days=None, color=False, **kw(d))
    assert "corrupt" in text.lower(), text


def concurrent_scanners_leave_one_consistent_index():
    """T-11 (FR-18, EC-15): the daemon, its scan child and the CLI can scan at once. Serialized
    by a lock and written atomically, the result equals a single scan; no tmp files remain."""
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as solo:
        for base in (d, solo):
            root = os.path.join(base, "projects")
            for i in range(6):
                write(root, f"p/s{i}.jsonl", response(f"msg_{i}a", [1, 10 + i], c1h=100)
                      + response(f"msg_{i}b", [2, 20 + i]))
            write(root, "p/s0/subagents/agent-q.jsonl", response("msg_q", [3, 33]))
        errors = []

        def worker():
            try:
                scan(d)
            except Exception as e:           # surfaced below; a thread must not swallow it
                errors.append(repr(e))

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        scan(solo)
        got = load_json(os.path.join(d, "idx.json"))
        want = load_json(os.path.join(solo, "idx.json"))
        leftovers = [n for n in os.listdir(d) if n.endswith(".tmp")]
    assert not errors, errors
    assert got["buckets"] == want["buckets"] and got["seen"] == want["seen"], (got, want)
    assert not leftovers, leftovers


def cost_py_still_runs_as_a_script():
    """RT-19 (FR-21 guard): `igorlmctl cost` runs `python3 igorlm/cost.py`, where
    sys.path[0] is igorlm/, so importing the walker needs the repo-root shim."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl", response("msg_a", [5, 100]))
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(IGORLM_CLAUDE_PROJECTS=root, IGORLM_USAGE_INDEX=os.path.join(d, "i.json"),
                   IGORLM_LEDGER=os.path.join(d, "none.jsonl"),
                   IGORLM_PRICING=os.path.join(d, "absent.toml"))
        r = subprocess.run([sys.executable, os.path.join(REPO, "igorlm", "cost.py"), "--json"],
                           capture_output=True, text=True, timeout=60, cwd=d, env=env)
    assert "No module named" not in r.stderr, r.stderr
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    assert data["usage"]["claude-opus-5-5"]["output"] == 100, data["usage"]


# ---- quality-gate follow-ups (H1, H2, M1, M2, M4, L1, L2, L3, L11) ---------------------


def coverage_from_is_build_date_minus_retention_and_then_fixed():
    """H1: history older than Claude Code's cleanupPeriodDays was deleted before the
    index existed. The index records where its coverage starts, from the settings file
    (default 30 days), and keeps that date once stored."""
    today = cost._dt.date.today()
    with tempfile.TemporaryDirectory() as d:
        s = os.path.join(d, "settings.json")
        save_json(s, {"cleanupPeriodDays": 10})
        assert cost._coverage_start(s) == (today - cost._dt.timedelta(days=10)).isoformat()
        thirty = (today - cost._dt.timedelta(days=30)).isoformat()
        assert cost._coverage_start(os.path.join(d, "absent.json")) == thirty
        for bad in ("{not json", "[1, 2]", "{}"):
            with open(s, "w") as f:
                f.write(bad)
            assert cost._coverage_start(s) == thirty, bad
        # End to end: a fresh index stores it (the settings path comes from the env).
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl", response("msg_a", [5, 100]))
        save_json(s, {"cleanupPeriodDays": 10})
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(IGORLM_CLAUDE_PROJECTS=root, IGORLM_USAGE_INDEX=os.path.join(d, "i.json"),
                   IGORLM_LEDGER=os.path.join(d, "none.jsonl"),
                   IGORLM_PRICING=os.path.join(d, "absent.toml"), IGORLM_CLAUDE_SETTINGS=s)
        r = subprocess.run([sys.executable, os.path.join(REPO, "igorlm", "cost.py"), "--json"],
                           capture_output=True, text=True, timeout=60, cwd=d, env=env)
        assert r.returncode == 0, r.stderr
        ten = (today - cost._dt.timedelta(days=10)).isoformat()
        assert json.loads(r.stdout)["coverage_from"] == ten, r.stdout[:300]
        assert load_json(os.path.join(d, "i.json"))["coverage_from"] == ten
        # Once stored it never moves, including across saves.
        idx_path = os.path.join(d, "idx.json")
        scan(d)
        idx = load_json(idx_path)
        idx["coverage_from"] = "2026-01-01"
        save_json(idx_path, idx)
        write(root, "p/s.jsonl", response("msg_b", [1, 7]))
        assert scan(d)["stats"]["files_read"] == 1
        assert load_json(idx_path)["coverage_from"] == "2026-01-01"


def a_huge_or_invalid_retention_never_crashes_a_scan():
    """R1: `cleanupPeriodDays: 999999` (a common "keep forever" value) overflowed the date
    subtraction, so every scan failed before saving. A positive int beyond the safe bound
    means "no deletion horizon": coverage starts at the earliest usage day the first build
    observed. Anything else that is not a sane positive int (non-int, bool, float, string,
    <= 0, no key, a missing or malformed file) means Claude Code's own default (30 days).
    The suites never read the real ~/.claude/settings.json."""
    assert cost.CLAUDE_SETTINGS_PATH == SETTINGS, cost.CLAUDE_SETTINGS_PATH
    today = cost._dt.date.today()
    thirty = (today - cost._dt.timedelta(days=30)).isoformat()
    cases = [(999999, None), (10**9, None), (-5, 30), (0, 30), ("ten", 30), (True, 30),
             (45.5, 30), (45.0, 30), (None, 30), (45, 45)]
    with tempfile.TemporaryDirectory() as d:
        s = os.path.join(d, "settings.json")
        for value, want in cases:
            save_json(s, {"cleanupPeriodDays": value})
            assert cost._retention_days(s) == want, (value, cost._retention_days(s))
            got = cost._coverage_start(s, earliest="2026-08-03")
            expect = "2026-08-03" if want is None else (
                today - cost._dt.timedelta(days=want)).isoformat()
            assert got == expect, (value, got)
        assert cost._coverage_start(s + ".absent", earliest="2026-08-03") == thirty
        with open(s, "w") as f:
            f.write("{not json")
        assert cost._coverage_start(s, earliest="2026-08-03") == thirty
        # End to end, the way the scan and the CLI run: no crash, index written.
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl", [line("msg_a", ts="2026-08-03T12:00:00", out=5),
                                  line("msg_b", ts=DAY1, out=7)])
        first_day = cost._day_of_iso("2026-08-03T12:00:00")
        expected = {999999: first_day, 10**9: first_day, -5: thirty, "ten": thirty}
        for i, value in enumerate(expected):
            save_json(s, {"cleanupPeriodDays": value})
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            env.update(IGORLM_CLAUDE_PROJECTS=root, IGORLM_CLAUDE_SETTINGS=s,
                       IGORLM_USAGE_INDEX=os.path.join(d, f"i{i}.json"),
                       IGORLM_LEDGER=os.path.join(d, "none.jsonl"),
                       IGORLM_PRICING=os.path.join(d, "absent.toml"))
            r = subprocess.run([sys.executable, os.path.join(REPO, "igorlm", "cost.py"),
                                "--json"], capture_output=True, text=True, timeout=60, cwd=d,
                               env=env)
            assert r.returncode == 0, (value, r.stderr[-400:])
            assert json.loads(r.stdout)["coverage_from"] == expected[value], (value, r.stdout[:200])
            assert load_json(os.path.join(d, f"i{i}.json"))["coverage_from"] == expected[value]


def an_index_touched_by_old_code_self_heals_exactly():
    """H2: until the daemon restarts, a pre-v2 cost.py can scan the v2 index. It
    gives a file it sees first a v1 entry (offset at EOF, a "days" key), which v2 then
    skipped forever, and its main-only glob drops subagent entries. Such entries are
    dropped on load so the file is re-read; the seen-set keeps the re-read exact."""
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as solo:
        for base in (d, solo):
            root = os.path.join(base, "projects")
            write(root, "p/a.jsonl", response("msg_a1", [1, 10]) + response("msg_a2", [2, 20]))
            write(root, "p/a/subagents/agent-s.jsonl", response("msg_s1", [3, 30])
                  + response("msg_s2", [4, 200]))
        scan(d)
        late = {}
        for base in (d, solo):
            late[base] = write(os.path.join(base, "projects"), "p/b.jsonl",
                               response("msg_b1", [5, 6000]) + response("msg_b2", [6, 66]))
        idx_path = os.path.join(d, "idx.json")
        idx, st = load_json(idx_path), os.stat(late[d])
        idx["files"][late[d]] = {"offset": st.st_size, "size": st.st_size, "mtime": st.st_mtime,
                                 "days": {DAY1[:10]: {"claude-opus-5-5": {"output": 6066}}}}
        sub = os.path.join(d, "projects", "p", "a", "subagents", "agent-s.jsonl")
        idx["files"].pop(sub)
        save_json(idx_path, idx)
        healed, want = scan(d), scan(solo)
        again = scan(d)
    assert healed["models"] == want["models"], (healed["models"], want["models"])
    assert (total(healed, "msgs"), total(healed, "output")) == (6, 6326), healed["models"]
    assert "older IgorLM" in (healed["stats"]["index_warning"] or ""), healed["stats"]
    assert again["models"] == want["models"] and not again["stats"]["index_warning"]


def a_corrupt_index_is_restored_from_bak_before_rebuilding():
    """M1: a rebuild from live transcripts loses the history of deleted ones, which .bak
    still holds. Restore .bak first; and never let the recovery overwrite a good .bak."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        gone = write(root, "p/old.jsonl",
                     response("msg_o1", [1, 500]) + response("msg_o2", [1, 50]))
        scan(d)
        write(root, "p/new.jsonl", response("msg_n1", [1, 10]))
        scan(d)                                   # .bak now holds old.jsonl's entry
        os.remove(gone)
        before = scan(d)
        idx_path = os.path.join(d, "idx.json")
        with open(idx_path, "w") as f:
            f.write("{broken")
        restored = scan(d)
        bak_after_recovery = load_json(idx_path + ".bak")
        write(root, "p/new.jsonl", response("msg_n2", [1, 3]))
        later = scan(d)
        corrupt = [n for n in os.listdir(d) if n.startswith("idx.json.corrupt-")]
    assert restored["models"] == before["models"], (before["models"], restored["models"])
    assert "restored from .bak" in restored["stats"]["index_warning"], restored["stats"]
    assert corrupt, "the corrupt file is still preserved"
    assert bak_after_recovery["buckets"], "the recovery must not overwrite a good .bak"
    assert total(later, "output") == total(before, "output") + 3, later["models"]


def a_different_roots_set_runs_in_memory_and_never_double_counts():
    """M2 / EC-17: the same index scanned with other roots used to credit the first set as
    deleted and prune its seen ids, so scanning the first set again double counted. Now
    the stored roots are compared: other roots run in memory and the index is untouched."""
    with tempfile.TemporaryDirectory() as d:
        r1, r2 = os.path.join(d, "projects"), os.path.join(d, "other")
        idx = os.path.join(d, "i.json")
        write(r1, "p/s.jsonl", response("msg_a", [1, 10]) + response("msg_b", [2, 20])
              + response("msg_c", [3, 30]))
        write(r2, "q/t.jsonl", [line("msg_z", ts=DAY3, out=3000), line("msg_y", ts=DAY3, out=1)])
        first = cost.scan_claude_usage(roots=[r1], index_path=idx)
        saved = read_bytes(idx)
        other = cost.scan_claude_usage(roots=[r2], index_path=idx)
        untouched = read_bytes(idx) == saved
        again = cost.scan_claude_usage(roots=[r1], index_path=idx)
    assert untouched, "a different roots set must not rewrite the shared index"
    assert (total(other, "msgs"), total(other, "output")) == (2, 3001), other["models"]
    assert "in memory" in (other["stats"]["index_warning"] or ""), other["stats"]
    assert again["models"] == first["models"], (first["models"], again["models"])


def bak_holds_the_previous_index_version():
    """M4 / FR-18: each save that changes something keeps the previous version as .bak."""
    with tempfile.TemporaryDirectory() as d:
        root, idx = os.path.join(d, "projects"), os.path.join(d, "idx.json")
        write(root, "p/s.jsonl", response("msg_a", [1, 10]))
        scan(d)
        v1 = read_bytes(idx)
        assert not os.path.exists(idx + ".bak")
        write(root, "p/s.jsonl", response("msg_b", [1, 20]))
        scan(d)
        assert read_bytes(idx + ".bak") == v1
        v2 = read_bytes(idx)
        scan(d)                                   # nothing changed: no save, .bak kept
        assert read_bytes(idx + ".bak") == v1 and read_bytes(idx) == v2
        write(root, "p/s.jsonl", response("msg_c", [1, 30]))
        scan(d)
        assert read_bytes(idx + ".bak") == v2


def a_newer_schema_index_is_left_untouched():
    """M4: an index written by a NEWER cost.py must never be overwritten by older code."""
    with tempfile.TemporaryDirectory() as d:
        root, idx = os.path.join(d, "projects"), os.path.join(d, "idx.json")
        write(root, "p/s.jsonl", response("msg_a", [1, 10]))
        save_json(idx, {"schema": 3, "files": {}, "buckets": {}, "seen": {}, "future": True})
        before = read_bytes(idx)
        u = scan(d)
        after = read_bytes(idx)
    assert after == before, "the newer index must stay byte-identical"
    assert "newer" in (u["stats"]["index_warning"] or ""), u["stats"]
    assert total(u, "output") == 10, "figures still come from this run, in memory"


def a_read_only_state_dir_still_renders():
    """M4 / EC-16: no writable state dir -> the report renders from memory, with a warning."""
    with tempfile.TemporaryDirectory() as d:
        root, state = os.path.join(d, "projects"), os.path.join(d, "state")
        write(root, "p/s.jsonl", response("msg_a", [1, 10]))
        os.mkdir(state)
        with file_trouble.refusing(state) as refused:
            if not refused:
                print("  (skipped: this user is not refused by a directory's permissions)")
                return
            k = dict(kw(d), index_path=os.path.join(state, "idx.json"))
            data = cost.report_data(days=None, **k)
            text = cost.report(days=None, color=False, **k)
            listed = os.listdir(state)
    assert not listed, listed
    assert "not saved" in (data["scan_stats"]["index_warning"] or ""), data["scan_stats"]
    assert data["usage"]["claude-opus-5-5"]["output"] == 10
    assert "not saved" in " ".join(text.split()), text


def a_v1_index_that_cannot_be_backed_up_is_not_overwritten():
    """L1: if the .v1.bak copy fails, the old index must not be overwritten (and the
    warning must not claim a copy was kept)."""
    with tempfile.TemporaryDirectory() as d:
        root, idx = os.path.join(d, "projects"), os.path.join(d, "idx.json")
        write(root, "p/s.jsonl", response("msg_a", [1, 10]))
        save_json(idx, {"files": {}})
        os.mkdir(idx + ".v1.bak")                 # a directory there makes the copy fail
        before = read_bytes(idx)
        u = scan(d)
        after = read_bytes(idx)
    assert after == before, "without a backup the v1 index must stay as it was"
    warning = u["stats"]["index_warning"] or ""
    assert "not overwritten" in warning and "kept as" not in warning, warning
    assert total(u, "output") == 10


def a_held_lock_times_out_into_an_unsaved_run():
    """L2: a stalled lock holder must not block the daemon's cost_report forever."""
    import time
    with tempfile.TemporaryDirectory() as d:
        root, idx = os.path.join(d, "projects"), os.path.join(d, "idx.json")
        write(root, "p/s.jsonl", response("msg_a", [1, 10]))
        scan(d)
        write(root, "p/s.jsonl", response("msg_b", [1, 20]))
        before = read_bytes(idx)
        with open(idx + ".lock", "a") as held:
            locks.acquire(held.fileno())
            t0 = time.monotonic()
            got = cost._scan_index([root], idx, lock_timeout=0.3)
            waited = time.monotonic() - t0
        after = read_bytes(idx)
    assert waited < 5, waited
    assert "lock" in (got["stats"]["index_warning"] or ""), got["stats"]
    assert after == before, "a run without the lock must not save"
    u = cost.scan_claude_usage(days=None, _scan=got)
    assert total(u, "output") == 30, "it still reports this run's figures"


def a_malformed_usage_row_does_not_abort_the_scan():
    """L3: one row with the wrong types used to raise before the save, on every run."""
    bad = {"type": "assistant", "timestamp": DAY1, "message": {
        "id": "msg_m", "model": 5, "usage": {
            "input_tokens": "7", "output_tokens": "x", "cache_creation": "oops",
            "server_tool_use": [1], "output_tokens_details": "no", "speed": 3,
            "iterations": [{"model": 9, "input_tokens": 1, "cache_creation": 4}, "junk"]}}}
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        write(root, "p/s.jsonl", response("msg_a", [1, 10]) + [bad] + response("msg_b", [1, 20]))
        u = scan(d)
    assert (total(u, "msgs"), total(u, "output")) == (3, 30), u["models"]


def a_half_written_line_mid_response_counts_once_at_final_size():
    """Gate recommendation: the partial-line rule end to end through the consumer."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects")
        path = write(root, "p/s.jsonl", [line("msg_a", out=5)])
        tail = json.dumps(line("msg_a", out=300)) + "\n"
        with open(path, "a") as f:
            f.write(tail[:40])
        first = scan(d)
        with open(path, "a") as f:
            f.write(tail[40:] + json.dumps(line("msg_b", out=7)) + "\n")
        second = scan(d)
    assert (total(first, "msgs"), total(first, "output")) == (1, 5), first["models"]
    assert (total(second, "msgs"), total(second, "output")) == (2, 307), second["models"]


def _is_python_3_11(program):
    """Whether `program` really starts a Python 3.11 (a launcher left behind by a removed
    install is on PATH under that name and starts nothing)."""
    try:
        r = subprocess.run([program, "-c", "import sys; print(sys.version_info[:2])"],
                           capture_output=True, text=True, timeout=60)
    except OSError:
        return False
    return r.returncode == 0 and r.stdout.strip() == "(3, 11)"


def cost_py_compiles_on_python_3_11():
    """L11 / NFR-1: install.sh and the README allow python 3.11, where an f-string that
    reuses its outer quote inside a nested f-string is a SyntaxError (3.12-only syntax)."""
    import glob
    import shutil
    found = [shutil.which("python3.11")] + sorted(glob.glob(os.path.expanduser(
        "~/.local/share/uv/python/cpython-3.11*/bin/python3.11")))
    py = next((p for p in found if p and _is_python_3_11(p)), None)
    if not py:
        print("  (skipped: no python3.11 interpreter on this host)")
        return
    for name in ("cost.py", "transcripts.py"):
        src = os.path.join(REPO, "igorlm", name)
        r = subprocess.run([py, "-c", "import ast,sys; "
                            "ast.parse(open(sys.argv[1], encoding='utf-8').read())", src],
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, f"{name} does not parse on {py}:\n{r.stderr[-600:]}"


TESTS = [one_response_spread_over_lines_counts_once_at_max_output,
         a_replayed_response_in_another_file_counts_once,
         a_line_of_a_closed_response_appended_later_is_not_counted_again,
         a_response_still_streaming_is_provisional_then_final,
         rows_without_ids_count_per_line_and_request_id_is_the_fallback_key,
         a_non_contiguous_repeat_in_one_pass_credits_only_the_growth,
         a_replay_with_a_later_timestamp_moves_the_seen_entry,
         synthetic_rows_are_ignored_entirely,
         subagent_and_workflow_transcripts_are_counted_by_kind,
         a_fallback_response_bills_each_iteration_at_its_own_model,
         fast_on_any_line_prices_the_whole_response_fast,
         usage_dimensions_and_side_counters_are_captured,
         per_kind_and_per_project_both_sum_to_the_total,
         report_data_agrees_with_an_independent_computation,
         deleting_a_transcript_keeps_its_history,
         seen_days_before_the_oldest_live_transcript_are_pruned,
         a_v1_index_triggers_exactly_one_full_rebuild,
         a_corrupt_index_is_preserved_rebuilt_and_announced,
         concurrent_scanners_leave_one_consistent_index,
         cost_py_still_runs_as_a_script,
         coverage_from_is_build_date_minus_retention_and_then_fixed,
         a_huge_or_invalid_retention_never_crashes_a_scan,
         an_index_touched_by_old_code_self_heals_exactly,
         a_corrupt_index_is_restored_from_bak_before_rebuilding,
         a_different_roots_set_runs_in_memory_and_never_double_counts,
         bak_holds_the_previous_index_version,
         a_newer_schema_index_is_left_untouched,
         a_read_only_state_dir_still_renders,
         a_v1_index_that_cannot_be_backed_up_is_not_overwritten,
         a_held_lock_times_out_into_an_unsaved_run,
         a_malformed_usage_row_does_not_abort_the_scan,
         a_half_written_line_mid_response_counts_once_at_final_size,
         cost_py_compiles_on_python_3_11]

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
