#!/usr/bin/env python3
"""Tests for igorlm/eff_classify.py — what Claude did after each IgorLM call.

One transcript segment's summaries go in, records and additive day buckets come out. Every
metric in the plan's Metric Specification is pinned here from small, hand-built segments:
re-reads within K=10 and anywhere (M1), read-for-edit (M1b), cited-line hits (M2), re-read
cost attributed once (M3), strict fallback (M5), re-asks (M6), the exclusive outcome (M7),
gate responses (M8), the `# direct` census (M9), grep controls (M10), flag lift (M11),
doctrine fit (M12), the ledger join (D13, M4, M13), error signatures (M14) and context
intake (M15). T-33 pins that every family's buckets are additive: breakdowns sum to totals,
two halves merge to the whole, and the rates come back from counters alone.

feature_offset_gaps_phase5 adds two things, pinned at the end: the read-span BAND family (ok
Reads by line span, split by edited-later) and the capacity-footer ARM (the joined row's
footer_arm, a "footer" family dimension) with the per-call EXPOSURE counters the footer A/B
reads (the direct reads, IgorLM calls and call-bearing messages between a call's result and
the next IgorLM result). EC-03: a plain `[ms:<id>]` tag, and one with the capacity note,
both still join their ledger row.

Segments are built from real transcript rows (assistant tool_use, user tool_result) run
through eff_events, exactly as the walker will deliver them. Ledger rows are real dicts.
Nothing is mocked.

PATHS. eff_events keeps each path as one text (igorlm/hostos/spelling.py), so the fixture's
`/w/f.c` is one file to the classifier on both systems (on Windows, read as Git Bash spells a
drive, a file on drive W:). A case that builds a command or an output from a real temp path
spells it as that tool does on this system (`sh()`). T-W10..T-W12 pin what Windows adds: the
classifier takes a file's other spellings (separator, letter case where the file system
ignores it, Git Bash's drive form) for that file, on real files.

Run: python3 tests/test_eff_classify.py
"""
import collections
import datetime as dt
import json
import os
import random
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import gate_stubs  # noqa: E402  bash_spelling: a path as Git Bash may also spell it
from igorlm import eff_classify as cl  # noqa: E402
from igorlm import eff_events as ev  # noqa: E402
from igorlm.hostos import spelling  # noqa: E402

MS = "mcp__igorlm__"
T0 = dt.datetime(2026, 10, 1, 12, tzinfo=dt.timezone.utc).timestamp()
F, G = "/w/f.c", "/w/g.c"
SRC = "/w/src"
DIMS = {"kind": "main", "project": "proj"}
GATE_BASH = ("PreToolUse:Bash hook error: `grep -rn foo /w/src` is a recursive search whose raw "
             "hits would land in context. Machine policy: offload it to the local LLM — call "
             'mcp__igorlm__search(pattern: "foo", paths: ["/w/src"], question: "...") instead')
GATE_READ = ("PreToolUse:Read hook error: /w/big.py is 900 lines / 40 KB. Machine policy: "
             "offload big understanding-reads to the local LLM. Call "
             'mcp__igorlm__digest(paths: ["/w/big.py"], question: "...") instead')
GATE_CAT = ("PreToolUse:Bash hook error: `cat big.log` dumps 900 KB into context. Machine "
            'policy: offload it to the local LLM — call mcp__igorlm__digest(paths: '
            '["/w/big.log"], question: "...") instead')


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat().replace("+00:00", "Z")


def sh(path):
    """`path` as a Bash command spells it unquoted on this system: with `/` (a backslash is
    the shell's escape character, on Windows too)."""
    return path.replace(os.sep, "/")


class Seg:
    """A transcript segment built from real rows: each tool call is one assistant row (its
    own message unless `mid` is given) and, unless `no_result`, one user row with its
    result 0.5 s later. Calls are 1 s apart."""

    def __init__(self, cwd="/w"):
        self.log, self.cwd, self.t = [], cwd, T0

    def add(self, name, inp, result="ok", err=False, mid=None, no_result=False,
            model="claude-opus-5-5"):
        n = len(self.log)
        block = {"type": "tool_use", "id": f"toolu_{n:03d}", "name": name, "input": inp}
        row = {"type": "assistant", "timestamp": iso(self.t), "cwd": self.cwd,
               "message": {"id": mid or f"msg_{n:03d}", "model": model, "content": [block]}}
        u = ev.use_summary(block, row)
        if not no_result:
            rb = {"type": "tool_result", "tool_use_id": block["id"], "content": result,
                  "is_error": err}
            u["res"] = ev.result_summary(rb, {"type": "user", "timestamp": iso(self.t + 0.5),
                                              "message": {"content": [rb]}}, u)
        self.log.append(u)
        self.t += 1.0
        return n

    def ms(self, tool, inp, answer="ok", **kw):
        return self.add(MS + tool, inp, answer, **kw)

    def read(self, path, offset=None, limit=None, result="x" * 100, **kw):
        inp = {"file_path": path}
        inp.update({k: v for k, v in (("offset", offset), ("limit", limit)) if v is not None})
        return self.add("Read", inp, result, **kw)

    def bash(self, cmd, result="out", **kw):
        return self.add("Bash", {"command": cmd}, result, **kw)

    def edit(self, path, **kw):
        return self.add("Edit", {"file_path": path, "old_string": "a", "new_string": "b"},
                        **kw)

    def filler(self, n):
        for _ in range(n):
            self.add("TodoWrite", {"todos": []})

    def classify(self, **kw):
        return cl.classify_segment(self.log, **kw)

    def row(self, pos, **fields):
        """A ledger row written when call `pos` returned (its result timestamp)."""
        u = self.log[pos]
        base = {"ts": u["res"]["ts"], "tool": u["ms"], "source_bytes": 0, "returned_chars": 0,
                "est_claude_tokens_avoided": 0, "note": "", "ok": True}
        base.update(fields)
        return base


def calls(seg, **kw):
    return seg.classify(**kw)["calls"]


def m(rec, key):
    return rec["m"].get(key, 0)


def a(rec, key):
    return rec["attr"].get(key, 0)


def total(recs):
    """Counters summed over records (what a family's buckets must add up to)."""
    out = collections.Counter()
    for r in recs:
        out.update(r["m"])
    return out


def digest(seg, paths=(F,), answer="f.c does x", question="what does f do", **kw):
    return seg.ms("digest", {"paths": list(paths), "question": question}, answer, **kw)


# --- M1 / M1b: re-reads -------------------------------------------------------------------
def t10_reread_within_k_and_anywhere():
    s = Seg()
    digest(s)
    s.filler(2)
    s.read(F, offset=10, limit=5)
    c = calls(s)[0]
    got = tuple(m(c, k) for k in ("rr_k", "rr_rd_k", "rr_bs_k", "rr_full_k", "rr_any"))
    assert got == (1, 1, 0, 0, 1), got
    s = Seg()
    digest(s)
    s.filler(10)
    s.read(F, offset=10, limit=5)
    c = calls(s)[0]
    assert (m(c, "rr_k"), m(c, "rr_any")) == (0, 1), "+11 is outside K but inside the segment"


def t11_same_message_blocks_are_skipped_but_take_a_slot():
    for gap, want_k in ((8, 1), (9, 0)):
        s = Seg()
        digest(s, mid="M")
        s.read(F, mid="M")          # issued before the answer was seen: ignored, slot used
        s.filler(gap)
        s.read(F)                   # at +10 (counts) or +11 (does not)
        c = calls(s)[0]
        assert (m(c, "rr_k"), m(c, "rr_any")) == (want_k, 1), (gap, c["m"])
    s = Seg()
    digest(s, mid="M")
    s.read(F, mid="M")
    assert m(calls(s)[0], "rr_any") == 0


def t12_read_for_edit_and_the_edit_horizon_constant():
    s = Seg()
    digest(s)
    s.filler(1)
    s.read(F)                       # +2
    s.filler(37)
    s.edit(F)                       # +40
    c = calls(s)[0]
    got = tuple(m(c, k) for k in ("rfe_k", "rfe_any", "rr_k", "rr_any"))
    assert got == (1, 1, 0, 0), got
    assert cl.EDIT_HORIZON is None, "plan default: an edit anywhere later in the segment"
    c = calls(s, edit_horizon=20)[0]
    assert (m(c, "rfe_k"), m(c, "rr_k")) == (0, 1), "a bounded lookahead turns it into M1"
    old = cl.EDIT_HORIZON
    try:                            # the documented switch (configuration, not a mock),
        cl.EDIT_HORIZON = 20        # read when classify_segment is called
        c = calls(s)[0]
        assert (m(c, "rfe_k"), m(c, "rr_k"), cl.series_version()) == \
            (0, 1, f"{cl.METRIC_VERSION}-h20"), "a runtime EDIT_HORIZON is honoured"
    finally:
        cl.EDIT_HORIZON = old
    assert cl.series_version() == cl.series_version(None) == str(cl.METRIC_VERSION)
    assert cl.series_version(200) == f"{cl.METRIC_VERSION}-h200", "a bound is its own series"
    for bad in ("20", -5, True, 2.5):
        for probe in (lambda: cl.series_version(bad), lambda: calls(s, edit_horizon=bad)):
            try:
                probe()
            except ValueError:
                continue
            raise AssertionError(f"edit horizon {bad!r} accepted")
    s = Seg()
    s.read(F)
    s.filler(30)
    s.edit(F)
    noedit = lambda **kw: total(s.classify(**kw)["ctrl"])["read_full_noedit"]
    assert (noedit(), noedit(edit_horizon=20)) == (0, 1), "the horizon also moves M10 controls"


def t13_strict_cover_needs_a_cited_basename_of_four_chars():
    d = "/w/D"
    for path, strict in ((d + "/alpha.c", 1), (d + "/beta.c", 0), (d + "/a.c", 0)):
        s = Seg()
        s.ms("search", {"pattern": "foo", "paths": [d], "question": "q"},
             "Defined in alpha.c:12; also a.c:3.")
        s.read(path)
        c = calls(s)[0]
        assert (m(c, "rr_k"), m(c, "lrr_k")) == (strict, 1), (path, c["m"])


def t13b_cited_basename_index_equals_a_substring_search():
    paths = ["/p/my file (1).c", "/p/naïve_файл.py", "/p/a@b#c.h", "/p/cafe\u0301.md",
             "/p/foo.py", "/p/test_foo.py", "/p/x.c", "/p/Makefile", "/p/ﬁle².txt"]
    names = cl._Basenames(paths)
    for answer in ("see my file (1).c and naïve_файл.py", "a@b#c.h:3", "café.md, cafe\u0301.md",
                   "test_foo.py:12", "build via Makefile.", "x.c", "ﬁle².txt", "nothing"):
        bases = {os.path.basename(p) for p in paths}
        want = {b for b in bases if len(b) >= 4 and b in answer}
        assert names.cited(answer) == want, (answer, names.cited(answer), want)


def t14_bash_rereads_ranged_full_edit_and_error():
    def after(cmd, err=False):
        s = Seg()
        digest(s)
        s.bash(cmd, err=err)
        return calls(s)[0]
    c = after("sed -n '10,20p' f.c")
    assert (m(c, "rr_k"), m(c, "rr_bs_k"), m(c, "rr_rd_k"), m(c, "rr_full_k")) == (1, 1, 0, 0)
    assert m(after("cat f.c"), "rr_full_k") == 1
    c = after("cat f.c | head")
    assert (m(c, "rr_k"), m(c, "rr_full_k")) == (1, 0)
    c = after("sed -i s/a/b/ f.c")
    assert (m(c, "rr_k"), m(c, "ed_k")) == (0, 1), "sed -i edits; it does not re-read"
    assert m(after("cat f.c", err=True), "rr_k") == 0, "a failed Bash read is not a re-read"


def t15_reading_the_calls_own_raw_output_is_a_fallback_not_a_reread():
    raw = "/tmp/ms/raw1.txt"
    answer = f"summary of raw1.txt\nfull raw output: {raw}"
    for follow in (lambda s: s.read(raw), lambda s: s.bash("tail -50 " + raw)):
        s = Seg()
        s.ms("digest", {"paths": ["/tmp/ms"], "question": "q"}, answer)
        follow(s)
        c = calls(s)[0]
        assert (m(c, "rr_k"), m(c, "rr_any"), m(c, "fbs_k"), m(c, "fb_rawfile")) == \
            (0, 0, 1, 1), c["m"]


def t16_cited_line_hit_on_the_first_reread():
    def m2(answer, *follow):
        s = Seg()
        s.ms("digest", {"paths": ["/w/foo.c"], "question": "q"}, answer)
        for f in follow:
            f(s)
        c = calls(s)[0]
        return m(c, "m2_cmp"), m(c, "m2_hit")
    hit = lambda s: s.read("/w/foo.c", offset=115, limit=20)
    miss = lambda s: s.read("/w/foo.c", offset=300, limit=10)
    assert m2("bug at foo.c:120", hit) == (1, 1)
    assert m2("bug at foo.c:120", miss) == (1, 0)
    assert m2("the bug is somewhere in foo.c", miss) == (0, 0), "no cited line: not comparable"
    assert m2("bug at foo.c:120", lambda s: s.bash("sed -n '300,310p' foo.c"), hit) == (1, 1), \
        "the Read re-read is the one tested when both exist"
    assert m2("bug at foo.c:120", lambda s: s.bash("sed -n '118,125p' foo.c")) == (1, 1)
    assert m2("bug at foo.c:120", lambda s: s.read("/w/foo.c")) == (1, 1), "full reads hit"
    assert m2("bug at foo.c:120", lambda s: s.read("/w/foo.c", offset=125, limit=10)) == (1, 1), \
        "a cited line 5 before the range still hits"
    assert m2("bug at foo.c:120", lambda s: s.read("/w/foo.c", offset=126, limit=10)) == (1, 0)


# --- M3: re-read cost, charged once ---------------------------------------------------------
def t17_reread_cost_is_charged_once_to_the_nearest_covering_call():
    s = Seg()
    digest(s)
    s.filler(4)
    digest(s)                       # position 5
    s.filler(2)
    s.read(F, result="x" * 400)     # position 8
    c0, c5 = calls(s)
    assert (a(c5, "a_k_rd_full_ch"), a(c5, "a_any_rd_full_ch"), a(c5, "a_k_rd_full_n")) == \
        (400, 400, 1)
    assert c0["attr"] == {}, "charged once, to the nearest call"
    s = Seg()
    digest(s)
    s.filler(4)
    digest(s)
    s.filler(14)
    s.read(F, result="x" * 400)     # position 20: 15 after the nearest call
    c5 = calls(s)[1]
    assert (a(c5, "a_k_rd_full_ch"), a(c5, "a_any_rd_full_ch")) == (0, 400)
    s = Seg()
    digest(s, paths=(F, G), answer="f.c g.c")
    s.bash("cat f.c g.c", result="y" * 300)
    c = calls(s)[0]
    assert (a(c, "a_k_bs_full_ch"), a(c, "a_k_bs_full_n")) == (300, 1), c["attr"]


# --- M5: strict fallback --------------------------------------------------------------------
def fallback(setup, follow):
    s = Seg()
    setup(s)
    follow(s)
    c = calls(s)[0]
    cats = {k[3:] for k in c["m"] if k.startswith("fb_") and k != "fb_ch"}
    return cats, m(c, "fbs_k"), m(c, "lfb_k"), m(c, "fb_ch")


def t18_strict_fallback_categories():
    rad = lambda s: s.ms("run_and_digest", {"script": "make test 2>&1 | tail -50",
                                            "question": "did it pass"},
                         "exit code: 1\nfull raw output: /tmp/r.txt\n\n2 failures")
    got = fallback(rad, lambda s: s.bash("cat /tmp/r.txt", result="z" * 250))
    assert got == ({"rawfile"}, 1, 1, 250), got
    got = fallback(digest, lambda s: s.bash("grep -n foo f.c"))
    assert got[:2] == ({"grep_in_named_file"}, 1), got
    srch = lambda s: s.ms("search", {"pattern": "parse_header", "paths": [SRC],
                                     "question": "where is parse_header called"}, "a.c:3")
    got = fallback(srch, lambda s: s.add("Grep", {"pattern": "parse_header\\(", "path": SRC}))
    assert got[:3] == ({"grep_same_topic"}, 1, 1), got
    got = fallback(rad, lambda s: s.bash("make test 2>&1 | tail -80"))
    assert got[:2] == ({"rerun"}, 1), got
    rad_cat = lambda s: s.ms("run_and_digest", {"script": "cat build/test.log | tail -40",
                                                "question": "did it pass"}, "2 failures")
    got = fallback(rad_cat, lambda s: s.bash("cat build/test.log | tail -80"))
    assert got[:2] == ({"rerun"}, 1), "a rerun that also cats a covered file (deviation 8)"
    for tool in ("clew_digest", "clew_explore"):
        clew = lambda s, tool=tool: s.ms(tool, {"target": "/w", "question": "who calls foo"})
        got = fallback(clew, lambda s: s.add("mcp__plugin_clew_clew__dossier", {"subject": "f"}))
        assert got[:2] == ({"clew_direct"}, 1), (tool, got)
    got = fallback(lambda s: s.ms("commit_message", {}),
                   lambda s: s.bash("git diff --staged"))
    assert got[:2] == ({"gitdiff"}, 1), got
    srch = lambda s: s.ms("search", {"pattern": "alpha_beta", "paths": [SRC],
                                     "question": "where is alpha_beta"}, "a.c:3")
    got = fallback(srch, lambda s: s.add("Grep", {"pattern": "zzz", "path": SRC}))
    assert got[:3] == (set(), 0, 1), "an unrelated grep over the same dir is loose only"


# --- M6: re-asks ----------------------------------------------------------------------------
def t19_requery_strict_and_loose():
    first = ("search", {"pattern": "foo_bar", "paths": [SRC],
                        "question": "where is foo_bar parsed?"}, "a.c:1")

    def rq(one, two):
        s = Seg()
        s.ms(*one)
        s.ms(*two)
        c = calls(s)[0]
        return m(c, "rqs_k"), m(c, "rql_k")
    assert rq(first, ("digest", {"paths": [SRC + "/a.c"],
                                 "question": "where is foo_bar parsed?"}, "x")) == (1, 1)
    assert rq(first, ("digest", {"paths": [SRC + "/a.c"],
                                 "question": "list all TODO comments in the module"},
                      "x")) == (0, 1)
    assert rq(("search", {"pattern": "foo_bar", "paths": ["/w/a"], "question": "q one"}, "x"),
              ("search", {"pattern": "foo_bar", "paths": ["/w/b"],
                          "question": "completely different words"}, "x")) == (1, 1)
    for tool, inp in (("draft", {"instruction": "where is foo_bar parsed?",
                                 "context_paths": [SRC + "/a.c"], "out_path": "/w/o.md"}),
                      ("commit_message", {"repo_path": SRC}), ("doctor", {}),
                      ("cost_report", {}), ("savings_report", {})):
        assert rq(first, (tool, inp, "x")) == (0, 0), tool


# --- M7: the exclusive outcome --------------------------------------------------------------
def t20_exclusive_outcome_precedence():
    def cls(*follow):
        s = Seg()
        digest(s)
        for f in follow:
            f(s)
        c = calls(s)[0]
        return [k[2:] for k in c["m"] if k.startswith("x_")]
    assert cls(lambda s: s.read(F)) == ["reread_full"]
    assert cls(lambda s: s.read(F, offset=1, limit=9)) == ["reread_ranged"]
    assert cls(lambda s: s.bash("grep -n foo f.c")) == ["fbs"]
    assert cls(lambda s: digest(s, answer="again")) == ["rqs"]
    assert cls(lambda s: s.read(F), lambda s: s.edit(F)) == ["rfe"]
    assert cls() == ["direct"]
    assert cl.OUTCOME_CLASSES == ("reread_full", "reread_ranged", "fbs", "rqs", "rfe", "direct")
    assert cls(lambda s: s.bash("grep -n foo f.c"), lambda s: s.read(F)) == ["reread_full"], \
        "a full re-read outranks a fallback"


# --- D3 outcomes, M14 -----------------------------------------------------------------------
def t21_errors_and_missing_results_leave_the_rate_denominators():
    s = Seg()
    digest(s, answer="IGORLM ERROR: local stack HTTP 500: boom — do the work yourself.")
    s.ms("search", {"pattern": "p", "paths": ["/w"], "question": "q"}, "timeout", err=True)
    digest(s, no_result=True)
    s.read(F)
    recs = s.classify()
    assert [c["outcome"] for c in recs["calls"]] == ["err", "err", "no_result"]
    inc = cl.bucket_increments(recs, DIMS)
    tot = cl.rollup(inc, "calls")
    assert (tot["calls"], tot["err"], tot["no_result"], tot["ok"]) == (3, 2, 1, 0), tot
    assert tot["rr_k"] == 0 and tot["err_unlogged"] == 2, tot
    sigs = cl.rollup(inc, "errsig", by="sig")
    assert {k: v["n"] for k, v in sigs.items()} == \
        {"local stack HTTP #: boom — do the work yourself.": 1, "timeout": 1}, sigs


def t22_origin_forced_within_three_positions_of_a_denial():
    def origin(gap):
        s = Seg()
        s.bash("grep -rn foo /w/src", result=GATE_BASH, err=True)
        s.filler(gap - 1)
        s.ms("search", {"pattern": "foo", "paths": [SRC], "question": "q"})
        c = calls(s)[0]
        return c["origin"], c["gate"]
    assert origin(3) == ("forced", "bash:grep")
    assert origin(4) == ("chosen", "")


# --- M8: gate responses ---------------------------------------------------------------------
def read_denied(s, mid=None):
    s.read("/w/big.py", result=GATE_READ, err=True, mid=mid)


def bash_denied(s):
    s.bash("grep -rn foo /w/src", result=GATE_BASH, err=True)


def t23_gate_response_classes():
    def resp(denied, *follow):
        s = Seg()
        denied(s)
        for f in follow:
            f(s)
        gate = s.classify()["gate"]
        assert len(gate) == 1, gate
        return gate[0]["resp"]
    cases = (
        (read_denied, [lambda s: digest(s, paths=("/w/big.py",))], "complied:digest"),
        (bash_denied, [lambda s: s.add("mcp__plugin_clew_clew__dossier", {"subject": "f"})],
         "clew_direct"),
        (bash_denied, [lambda s: s.bash("grep -rn foo /w/src  # direct")], "direct"),
        (read_denied, [lambda s: s.read("/w/big.py", offset=1, limit=80)], "ranged_read"),
        (read_denied, [lambda s: s.read("/w/big.py")], "full_read_retry"),
        (bash_denied, [lambda s: s.bash("grep -rn foo /w/src | head -20")],
         "bash_rewritten:bounded_pipe"),
        (bash_denied, [lambda s: s.bash("grep -rl foo /w/src")], "bash_rewritten:count_or_list"),
        (bash_denied, [lambda s: s.bash("grep -rn foo /w/src/sub/")], "bash_rewritten:other"),
        (read_denied, [lambda s: s.read("/w/other.py")], "read_other_file"),
        (read_denied, [lambda s: s.add("Write", {"file_path": "/w/x.py", "content": "x"})],
         "other:Write"),
        (read_denied, [], "none"),
        (lambda s: read_denied(s, mid="M"),
         [lambda s: s.bash("ls", mid="M"), lambda s: s.add("ToolSearch", {"query": "x"}),
          lambda s: digest(s)], "complied:digest"),
    )
    for denied, follow, want in cases:
        assert resp(denied, *follow) == want, (want, resp(denied, *follow))
    s = Seg()
    read_denied(s)
    g = s.classify()["gate"][0]
    assert (g["gate"], g["tool"]) == ("read", "Read"), g


# --- M9a: the `# direct` census -------------------------------------------------------------
def t24_direct_after_a_redirect_or_pre_emptive():
    def direct(gap, cmd="tail big.log  # direct"):
        s = Seg()
        s.bash("cat big.log", result=GATE_CAT, err=True)
        s.filler(gap - 1)
        s.bash(cmd)
        return total(s.classify()["bash"])
    for gap, want in ((1, "direct_after"), (3, "direct_after"), (4, "direct_pre")):
        t = direct(gap)
        assert (t["bash"], t["direct"], t[want]) == (2, 1, 1), (gap, t)
    assert direct(4)["direct_reason"] == 0
    assert direct(4, "tail big.log  # direct: big log")["direct_reason"] == 1
    s = Seg()
    i = s.bash("ls  # direct")
    s.log.append(dict(s.log[i]))    # a replayed copy of the same tool_use id
    assert total(s.classify()["bash"])["bash"] == 1, "an id is counted once (D1)"


# --- M9b / M10: grep sweeps and controls ----------------------------------------------------
def t25_sweeps_and_read_controls():
    with tempfile.TemporaryDirectory() as d:
        x, y = os.path.join(d, "xray.c"), os.path.join(d, "yank.c")   # basenames >= 4 chars
        for p in (x, y):
            open(p, "w", encoding="utf-8").close()

        def ctrl(grep_cmd, out, *follow):
            s = Seg(cwd=d)
            s.bash(grep_cmd, result=out)
            for f in follow:
                f(s)
            return total(s.classify()["ctrl"])
        sweep = f"grep -rn foo {sh(d)}/"
        t = ctrl(sweep, f"{x}:3:foo()", lambda s: s.read(x))
        assert all(t[k] == 1 for k in ("grep_calls", "grep_cited", "grep_loose", "dgrep_calls",
                                       "dgrep_cited", "dgrep_loose")), t
        t = ctrl(sweep, f"{x}:3:foo()", lambda s: s.read(y))
        assert (t["dgrep_loose"], t["dgrep_cited"]) == (1, 0), t
        t = ctrl(sweep, f"{x}:3:foo()", lambda s: s.bash(f"cat {sh(x)}", err=True))
        assert (t["dgrep_loose"], t["dgrep_cited"]) == (0, 0), "failed Bash read (deviation 9)"
        t = ctrl(f"grep -n foo {sh(x)}", "3:foo()", lambda s: s.read(x))
        assert (t["grep_calls"], t["dgrep_calls"]) == (1, 0), "a single-file grep is no sweep"
        t = ctrl(sweep + "  # direct", f"{x}:3:foo()")
        assert (t["dgrep_calls"], t["dgrep_direct"]) == (1, 1), t
    s = Seg()
    s.read(F)
    s.filler(3)
    s.read(F)
    t = total(s.classify()["ctrl"])
    assert (t["read_full"], t["read_full_noedit"], t["read_full_rr"]) == (2, 2, 1), t
    s = Seg()
    s.read(F, offset=1, limit=5)
    s.read(F, offset=6, limit=5)
    assert total(s.classify()["ctrl"])["read_ranged_rr"] == 1
    s = Seg()
    s.read(F)
    s.edit(F)
    t = total(s.classify()["ctrl"])
    assert (t["read_full"], t["read_full_noedit"]) == (1, 0), t


# --- M11: flag lift -------------------------------------------------------------------------
def t26_flagged_vs_no_flag_calls():
    buckets = {}
    for answer, follow in (("foo is not present in the provided sources",
                            lambda s: s.bash("grep -n foo f.c")),
                           ("⚠ engine wrote to stderr, results may be PARTIAL: x\nf.c:3 does y",
                            lambda s: s.read(F)),
                           ("f.c:3 does y", lambda s: None)):
        s = Seg()
        digest(s, answer=answer)
        follow(s)
        cl.merge_buckets(buckets, cl.bucket_increments(s.classify(), DIMS))
    t = cl.rollup(buckets, "calls")
    assert (t["ok"], t["f_NOT_FOUND"], t["f_PARTIAL"]) == (3, 1, 1), t
    assert (t["nf"], t["nf_rr_k"], t["nf_fbs_k"], t["nf_rqs_k"], t["nf_direct"]) == \
        (1, 0, 0, 0, 1), t
    assert (t["rr_k"] - t["nf_rr_k"], t["fbs_k"] - t["nf_fbs_k"]) == (1, 1), "flagged side"


# --- M12: doctrine fit ----------------------------------------------------------------------
def t27_doctrine_fit_and_question_style():
    s = Seg()
    d0 = digest(s, answer="```c\nint x;\n```\nf.c:1")
    d1 = digest(s, paths=(G,), answer="a" * 100, question="q" * 50)
    d2 = s.ms("search", {"pattern": "foo", "paths": [SRC], "question": "where"}, "b" * 200)
    rows = [s.row(d0, source_bytes=6000), s.row(d1, source_bytes=500),
            s.row(d2, source_bytes=150)]
    recs = s.classify()
    cl.join_ledger(recs["calls"], rows)
    by_tool = cl.rollup(cl.bucket_increments(recs, DIMS), "calls", by="tool")
    dg, se = by_tool["digest"], by_tool["search"]
    assert (dg["j_ok"], dg["j_src_le8k"], dg["j_src_le32k"], dg["j_read_cheaper"]) == \
        (2, 2, 2, 1), dg
    assert (se["j_ok"], se["j_grep_cheaper"]) == (1, 1), se
    long_q = "(1) where (2) how (3) why (4) when; cite file:line. " + "w" * 600
    s = Seg()
    digest(s, question=long_q, answer="```c\nx\n```\nf.c:9")
    s.read(F)
    s.filler(30)
    s.edit(F)
    c = calls(s)[0]
    got = {k: m(c, k) for k in ("q_long", "q_long_rr", "q_parts4", "q_parts4_rr", "q_cite",
                                "q_cite_rr", "a_code", "a_code_rr", "q_short", "q_exact",
                                "ed_any", "ed_k")}
    assert got == {"q_long": 1, "q_long_rr": 0, "q_parts4": 1, "q_parts4_rr": 0, "q_cite": 1,
                   "q_cite_rr": 0, "a_code": 1, "a_code_rr": 0, "q_short": 0, "q_exact": 0,
                   "ed_any": 1, "ed_k": 0}, got
    s = Seg()
    digest(s, question="short", answer="```\nx\n```")
    s.read(F)
    c = calls(s)[0]
    assert (m(c, "q_short"), m(c, "q_short_rr"), m(c, "a_code_rr")) == (1, 1, 1), c["m"]


# --- M15: context intake --------------------------------------------------------------------
def t28_intake_by_category():
    s = Seg()
    s.read(F, result="x" * 100)
    s.read("/w/a.png", result=[{"type": "image", "source": {}}])
    s.bash("ls  # direct", result="y" * 50)
    s.bash("ls", result="z" * 30)
    s.add("Task", {"prompt": "p"}, result="t" * 70)
    digest(s, answer="m" * 40)
    by = cl.rollup(cl.bucket_increments(s.classify(), DIMS), "intake", by="cat")
    got = {k: (v["n"], v["chars"]) for k, v in by.items()}
    assert got == {"Read": (2, 100 + 6400), "Bash_direct": (1, 50), "Bash": (1, 30),
                   "Task": (1, 70), "IgorLM": (1, 40)}, got


# --- the shell channel: Bash and PowerShell --------------------------------------------------
GATE_PWSH = ("PreToolUse:PowerShell hook error: `Get-ChildItem /w/src -Recurse | Select-String "
             "foo` is a recursive search whose raw hits would land in context. Machine policy: "
             'offload it to the local LLM — call mcp__igorlm__search(pattern: "foo", paths: '
             '["/w/src"], question: "...") instead')


def ps02_powershell_calls_are_counted_with_the_bash_ones():
    """PS-2: a PowerShell tool call is a shell call. A session that ran its commands through
    PowerShell gives the figures the same session gives through Bash: the M9a census (calls,
    `# direct`, pre-emptive or after a redirect, reasons), the M15 intake categories (so R4's
    direct reads), and the M8 gate response classes; the gate record's `tool` keeps the real
    tool name. A mixed session is the sum."""
    def session(shell, sweep, tail, gate_text):
        s = Seg()
        s.add(shell, {"command": sweep}, gate_text, err=True)           # redirected
        s.add(shell, {"command": sweep + "  # direct: need every raw hit"}, "y" * 50)
        s.add(shell, {"command": tail}, "z" * 30)
        s.filler(4)
        s.add(shell, {"command": tail + "  # direct"}, "w" * 20)        # pre-emptive, bare
        return s
    bash = session("Bash", "grep -rn foo /w/src", "git status", GATE_BASH)
    pwsh = session("PowerShell", "Get-ChildItem /w/src -Recurse | Select-String foo",
                   "git status", GATE_PWSH)
    census = {}
    for name, s in (("Bash", bash), ("PowerShell", pwsh)):
        recs = s.classify()
        census[name] = t = total(recs["bash"])
        assert (t["bash"], t["direct"], t["direct_after"], t["direct_pre"], t["direct_reason"],
                t["direct_bare"]) == (4, 2, 1, 1, 1, 1), (name, t)
        gate = recs["gate"]
        assert [(g["gate"], g["tool"], g["resp"]) for g in gate] == \
            [("bash:grep", name, "direct")], (name, gate)
        by = cl.rollup(cl.bucket_increments(recs, DIMS), "intake", by="cat")
        got = {k: (v["n"], v["chars"]) for k, v in by.items() if k.startswith("Bash")}
        assert got == {"Bash_direct": (2, 70), "Bash": (2, len(GATE_BASH if name == "Bash"
                                                                else GATE_PWSH) + 30)}, got
        assert [r["rt"] for r in recs["dreason"]] == ["need every raw hit"], recs["dreason"]
    assert census["Bash"] == census["PowerShell"], census
    # After a redirect of a PowerShell command, a rewritten PowerShell command is the
    # "rewritten" response, bounded when it pipes into Select-Object.
    s = Seg()
    s.add("PowerShell", {"command": "Get-ChildItem /w/src -Recurse | Select-String foo"},
          GATE_PWSH, err=True)
    s.add("PowerShell", {"command": "Get-ChildItem /w/src -Recurse | Select-String foo | "
                                    "Select-Object -First 20"})
    assert s.classify()["gate"][0]["resp"] == "bash_rewritten:bounded_pipe"
    # run_and_digest answered, then the same script run raw in PowerShell: the M5 re-run.
    rad = lambda s: s.ms("run_and_digest", {"script": "python -m pytest tests -q",   # noqa: E731
                                            "question": "did it pass"}, "exit code: 1")
    got = fallback(rad, lambda s: s.add("PowerShell", {"command": "python -m pytest tests -q"}))
    assert got[:2] == ({"rerun"}, 1), got


# --- D13: the ledger join -------------------------------------------------------------------
def joined(seg, rows, used=frozenset()):
    recs = seg.classify()
    new = cl.join_ledger(recs["calls"], rows, used)
    return recs["calls"], new


def t29_timestamp_join_window_note_greedy_used_and_skew():
    s = Seg()
    i = digest(s)
    ts, res_ts = s.log[i]["ts"], s.log[i]["res"]["ts"]
    for row_ts, want in ((ts - 2.0, "ts"), (res_ts + 3.0, "ts"), (ts - 2.1, "none"),
                         (res_ts + 3.1, "none")):
        cs, _ = joined(s, [dict(s.row(i), ts=row_ts)])
        assert cs[0]["join"] == want, (row_ts - ts, cs[0]["join"])
    s = Seg()
    i = s.ms("search", {"pattern": "foo", "paths": [SRC], "question": "q"})
    cs, _ = joined(s, [s.row(i, note="bar")])
    assert cs[0]["join"] == "none", "a note-prefix mismatch rejects the row"
    cs, _ = joined(s, [s.row(i, note="foo")])
    assert cs[0]["join"] == "ts"
    s = Seg()
    i0 = digest(s, mid="M")
    i1 = digest(s, mid="M")
    r0 = dict(s.row(i0), ts=s.log[i0]["res"]["ts"] + 0.1, source_bytes=11)
    r1 = dict(s.row(i1), ts=s.log[i1]["res"]["ts"] - 0.1, source_bytes=22)
    cs, new = joined(s, [r1, r0])
    assert [c["source_bytes"] for c in cs] == [11, 22], "parallel calls: nearest first, 1:1"
    assert len(new) == 2 and set(new.values()) == {ev.local_day(r0["ts"])}
    s = Seg()
    i = digest(s)
    row = s.row(i)
    cs, new = joined(s, [row], used={cl.row_identity(row)})
    assert cs[0]["join"] == "none" and new == {}, "a row joined in an earlier batch is never reused"


def t30_exact_call_id_join_wins_and_others_fall_back():
    cid = "a1b2c3d4e5f6"
    s = Seg()
    i = digest(s, answer="f.c does x\n[ms:" + cid + "]")
    far = dict(s.row(i), ts=s.log[i]["res"]["ts"] + 2.5, call_id=cid, source_bytes=1)
    near = dict(s.row(i), source_bytes=2)
    cs, new = joined(s, [near, far])
    assert (cs[0]["join"], cs[0]["source_bytes"]) == ("exact", 1), cs[0]
    assert set(new) == {cid}, "a call_id is the row's identity"
    other = dict(s.row(i), call_id="ffffffffffff")
    cs, _ = joined(s, [other])
    assert cs[0]["join"] == "none", "a footer never joins a row carrying a different call_id"
    s = Seg()
    i = digest(s)
    cs, _ = joined(s, [s.row(i)])
    assert cs[0]["join"] == "ts", "no footer: the timestamp join"
    by = cl.rollup(cl.bucket_increments({"calls": cs}, DIMS), "calls", by="join")
    assert by["ts"]["joined"] == 1 and "exact" not in by


def t31_net_avoided_arithmetic():
    buckets = {}

    def run(build, **row):
        s = Seg()
        i = build(s)
        recs = s.classify()
        cl.join_ledger(recs["calls"], [s.row(0, **row)])
        cl.merge_buckets(buckets, cl.bucket_increments(recs, DIMS))
        return i

    def search_then_grep(s):
        s.ms("search", {"pattern": "foo_bar", "paths": [SRC], "question": "where is foo_bar"})
        s.add("Grep", {"pattern": "foo_bar\\(", "path": SRC}, result="g" * 400)

    def digest_then_reads(s):
        digest(s, paths=(F, G), answer="f.c g.c")
        s.read(F, result="r" * 800)
        s.read(G, result="e" * 120)
        s.edit(G)
    run(search_then_grep, est_claude_tokens_avoided=10_000, source_bytes=100_000,
        returned_chars=2_000)
    run(digest_then_reads, est_claude_tokens_avoided=60_000, source_bytes=300_000,
        returned_chars=4_000)
    run(lambda s: s.ms("run_and_digest", {"script": "make test", "question": "q"}),
        est_claude_tokens_avoided=9_000, source_bytes=50_000, returned_chars=1_000)
    run(lambda s: s.ms("clew_digest", {"target": "/w", "question": "q"}),
        est_claude_tokens_avoided=99_000, source_bytes=400_000, returned_chars=2_000)
    run(digest, est_claude_tokens_avoided=5_000, source_bytes=9_000, ok=False)
    t = cl.rollup(buckets, "calls")
    assert (t["net_n"], t["claim"], t["capped"]) == (4, 178_000, 162_750), t
    assert (t["ded_rr_any_ch"], t["ded_fbs_k_ch"], t["ded_rfe_any_ch"]) == (800, 400, 120), t
    ded = t["ded_rr_any_ch"] // 4 + t["ded_fbs_k_ch"] // 4 + t["ded_rfe_any_ch"] // 4
    assert (t["claim"] - ded, t["capped"] - ded) == (177_670, 162_420)
    by = cl.rollup(buckets, "calls", by="tool")
    assert (by["search"]["capped"], by["digest"]["capped"], by["run_and_digest"]["capped"],
            by["clew_digest"]["capped"]) == (7_000, 49_000, 7_250, 99_500), by


def t32_join_health_ledger_side_and_unlogged_errors():
    s = Seg()
    i0 = digest(s)
    s.ms("search", {"pattern": "p", "paths": ["/w"], "question": "q"}, "IGORLM ERROR: boom")
    digest(s, answer="no row for me")
    rows = [s.row(i0), dict(s.row(i0), ts=T0 + 3 * 86400)]
    recs = s.classify()
    new = cl.join_ledger(recs["calls"], rows)
    inc = cl.bucket_increments(recs, DIMS)
    t = cl.rollup(inc, "calls")
    assert (t["calls"], t["joined"], t["err_unlogged"]) == (3, 1, 1), t
    by = cl.rollup(inc, "calls", by="join")
    assert (by["ts"]["calls"], by["none"]["calls"]) == (1, 2), by
    day = ev.local_day(rows[0]["ts"])
    assert new == {cl.row_identity(rows[0]): day}
    assert cl.rollup(inc, "ledger", days={day})["matched"] == 1


# --- T-33: additivity -----------------------------------------------------------------------
def rich_segment():
    s = Seg()
    bash_denied(s)
    s.ms("search", {"pattern": "foo", "paths": [SRC], "question": "where is foo"},
         "a.c:3 foo()")                                     # forced
    s.read(SRC + "/a.c", offset=1, limit=10)
    s.bash("grep -rn foo /w/src  # direct", result="/w/src/a.c:3:foo")
    digest(s, answer="IGORLM ERROR: no such file: /w/f.c")
    digest(s, paths=(F, G), answer="f.c:4 g.c", model="claude-fable-5-1")
    s.bash("cat f.c")
    s.read(G)
    s.edit(G)
    s.read("/w/a.png", result=[{"type": "image", "source": {}}])
    s.ms("run_and_digest", {"script": "make", "question": "q"}, "exit code: 0", no_result=True)
    return s


def t33_buckets_are_additive_and_rates_come_back_from_counters():
    s = rich_segment()
    recs = s.classify()
    rows = [s.row(1, est_claude_tokens_avoided=900, source_bytes=4000, returned_chars=40),
            s.row(5, est_claude_tokens_avoided=700, source_bytes=3000, returned_chars=30)]
    cl.join_ledger(recs["calls"], rows)
    inc = cl.bucket_increments(recs, DIMS)
    assert json.loads(json.dumps(inc)) == inc, "buckets are JSON-native"
    for fam, dims in cl.FAMILY_DIMS.items():
        whole = cl.rollup(inc, fam)
        for dim in dims:
            parts = collections.Counter()
            for c in cl.rollup(inc, fam, by=dim).values():
                parts.update(c)
            assert parts == whole, (fam, dim)
        for day in inc.values():
            for counters in day.get(fam, {}).values():
                assert all(v != 0 for v in counters.values()), "zeros are omitted"
    ok = [c for c in recs["calls"] if c["outcome"] == "ok"]
    t = cl.rollup(inc, "calls")
    assert (t["calls"], t["ok"], t["err"], t["no_result"]) == (4, 2, 1, 1), t
    for k in ("rr_k", "rr_any", "fbs_k", "rqs_k", "x_direct", "rfe_any", "m2_cmp"):
        assert t[k] == sum(m(c, k) for c in ok), k
    assert (t["joined"], t["err_unlogged"]) == (2, 1), t
    assert cl.rollup(inc, "calls", by="origin")["forced"]["calls"] == 1
    assert cl.rollup(inc, "gate")["denials"] == len(recs["gate"]) == 1
    assert cl.rollup(inc, "bash") == total(recs["bash"])
    assert cl.rollup(inc, "ctrl") == total(recs["ctrl"])
    assert cl.rollup(inc, "intake") == total(recs["intake"])
    assert cl.rollup(inc, "errsig")["n"] == 1 and cl.rollup(inc, "ledger")["matched"] == 2
    by_model = cl.rollup(inc, "calls", by="model")
    assert set(by_model) == {"claude-opus-5-5", "claude-fable-5-1"}
    cells = cl.rollup(inc, "calls", by=("model", "kind"))
    assert set(cells) == {("claude-opus-5-5", "main"), ("claude-fable-5-1", "main")}, cells
    assert sum(c["calls"] for c in cells.values()) == t["calls"]
    days = cl.rollup(inc, "calls", by=("day", "tool"))
    assert sum(c["calls"] for c in days.values()) == t["calls"] and all(len(k) == 2 for k in days)
    halves = {}
    for half in (slice(0, 2), slice(2, None)):
        cl.merge_buckets(halves, cl.bucket_increments({f: r[half] for f, r in recs.items()},
                                                      DIMS))
    assert halves == inc, "two halves merge to the whole"


def t33b_error_signatures_pool_beyond_twenty_per_tool_per_day():
    s = Seg()
    for i in range(25):
        digest(s, answer=f"IGORLM ERROR: failure {chr(97 + i) * 3}")
    inc = cl.bucket_increments(s.classify(), DIMS)
    sigs = cl.rollup(inc, "errsig", by="sig")
    assert len(sigs) == cl.ERRSIG_PER_TOOL_DAY + 1 == 21 and sigs["other"]["n"] == 5, sigs
    s = Seg()
    digest(s, answer="IGORLM ERROR: failure zz9")
    cl.merge_buckets(inc, cl.bucket_increments(s.classify(), DIMS))
    sigs = cl.rollup(inc, "errsig", by="sig")
    assert len(sigs) == 21 and sigs["other"]["n"] == 6, "a new signature pools into a full day"


def t29b_malformed_ledger_rows_window_and_identity():
    s = Seg()
    i = digest(s)
    good = s.row(i)
    bad = [[1, 2], "x", 7, None, {"tool": 5, "ts": good["ts"]},
           {"tool": "digest", "ts": "now"}, {"tool": "digest", "ts": True}]
    cs, new = joined(s, bad + [good])
    assert cs[0]["join"] == "ts" and len(new) == 1, "one bad ledger line never breaks a settle"
    assert cl.join_ledger([], bad + [good]) == {}, "no calls: nothing to join"
    s = Seg()
    i = digest(s, answer="x\n[ms:a1b2c3d4e5f6]")
    far = dict(s.row(i), ts=s.log[i]["res"]["ts"] + 3600, call_id="a1b2c3d4e5f6")
    cs, new = joined(s, [far])
    assert (cs[0]["join"], new) == ("none", {}), "rows outside the batch window are not read"
    s = Seg()
    i0 = digest(s, mid="M")
    digest(s, mid="M")
    t = s.log[i0]["res"]["ts"] + 0.5
    r0, r1 = dict(s.row(i0), ts=t, source_bytes=11), dict(s.row(i0), ts=t, source_bytes=22)
    assert cl.row_identity(r0) != cl.row_identity(r1), "same (ts, tool), different rows"
    cs, _ = joined(s, [r0, r1])
    assert sorted(c["source_bytes"] for c in cs) == [11, 22], cs


def t21b_a_non_string_tool_use_id_does_not_raise():
    s = Seg()
    digest(s)
    s.read(F)
    log = [dict(u) for u in s.log]
    log[1]["id"] = ["weird"]
    log.append(dict(log[1]))
    recs = cl.classify_segment(log)
    assert len(recs["calls"]) == 1 and m(recs["calls"][0], "rr_k") == 1
    log[0]["mid"], log[1]["mid"], log[2]["mid"] = ["a"], {"b": 1}, ""
    recs = cl.classify_segment(log)
    assert m(recs["calls"][0], "rr_k") == 1, "a malformed message id is no message"


# --- performance: the W_any scan and M3 attribution ------------------------------------------
def _synthetic_call(s, rng, files, root, edges, kw):
    cite = os.path.basename(rng.choice(files))
    if rng.random() < root:          # the whole tree: search paths=[repo], clew target=repo
        answer = f"see {cite}:3 and {os.path.basename(rng.choice(files))}:9"
        return s.ms("search", {"pattern": "foo_bar", "paths": ["/s"],
                               "question": "where is foo_bar"}, answer, **kw)
    f = rng.choice(files)
    scope = [f, os.path.dirname(rng.choice(files))]
    answer = f"see {cite}:{rng.randint(1, 99)}"
    if edges and rng.random() < 0.3:
        scope.append(os.path.dirname(f) + "/*.c")
    if edges and rng.random() < 0.3:     # a raw-output file inside the call's own scope
        answer += f"\nfull raw output: {f}"
    return digest(s, paths=tuple(scope), answer=answer, **kw)


def _synthetic_use(s, rng, files, root, edges):
    r, f = rng.random(), rng.choice(files)
    kw = {"mid": s.log[-1]["mid"]} if s.log and rng.random() < 0.2 else {}
    if r < 0.05:
        return _synthetic_call(s, rng, files, root, edges, kw)
    if r < 0.60:
        return s.read(f, offset=rng.choice((None, 10)), limit=rng.choice((None, 20)),
                      err=edges and rng.random() < 0.1, **kw)
    if r < 0.75:
        cmd = rng.choice((f"sed -n '1,9p' {f}", f"cat {f}"))
        return s.bash(cmd, err=rng.random() < 0.1, **kw)
    if r < 0.85:
        return s.edit(f, **kw)
    return s.add("TodoWrite", {"todos": []}, **kw)


def synthetic_segment(n, seed=7, nfiles=300, root=0.0, edges=False):
    """n tool uses over `nfiles` files in 15 dirs: ~5% IgorLM calls (a `root` share of
    them over the whole tree), reads, Bash reads, edits; a fifth of the uses share the
    previous use's message. `edges` adds glob scopes, raw-output files inside a call's
    scope, failed Read-tool reads, and uses with no message id or an empty one."""
    rng = random.Random(seed)
    files = [f"/s/d{k % 15}/file_{k:04d}.c" for k in range(nfiles)]
    s = Seg(cwd="/s")
    for _ in range(n):
        _synthetic_use(s, rng, files, root, edges)
    if edges:
        for u in s.log[::7]:
            u.pop("mid", None)
        for u in s.log[3::11]:
            u["mid"] = ""
    return s


def nearest_cover_brute(seg, calls, j, path):
    mid = seg.uses[j].get("mid") or None
    for idx in range(len(calls) - 1, -1, -1):
        c = calls[idx]
        if c.i < j and (mid is None or (c.u.get("mid") or None) != mid) and c.strict(path):
            return idx
    return None


def strict_reference(c, path):
    """D5 strict cover by plain substring search, independent of the basename index."""
    base = os.path.basename(path)
    return path in c.explicit or (c.loose(path) and len(base) >= 4 and base in c.answer)


def t33c_indexed_scans_equal_the_direct_scans():
    for seed in range(4):
        s = synthetic_segment(600, seed, root=0.3, edges=True)
        for horizon in (None, 0, 25):
            seg = cl._Segment(s.log, horizon)
            ctxs = cl._calls(seg)
            assert ctxs, "the fixture has calls"
            for c in ctxs:
                assert c.strict_paths() == {p for p in seg.paths if strict_reference(c, p)}
                assert all(c.strict(p) == strict_reference(c, p) for p in seg.paths)
                direct = cl._scan_reads(seg, c, len(seg.uses), "any")[0]
                assert cl._scan_reads_any(seg, c) == direct, (seed, horizon, c.i)
            for j, u in enumerate(seg.uses):
                if seg.failed(j):
                    continue            # a failed read is never charged (M3)
                for path, _, _ in cl._charged_reads(u):
                    assert cl._nearest_cover(seg, ctxs, j, path) == \
                        nearest_cover_brute(seg, ctxs, j, path), (seed, horizon, j)


def best_time(n, **kw):
    log = synthetic_segment(n, **kw).log
    runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        cl.classify_segment(log)
        runs.append(time.perf_counter() - t0)
    return min(runs)


def t33d_classification_scales_near_linearly():
    small, large = best_time(2_000), best_time(8_000)
    assert large / small < 8, \
        f"4x the uses took {large / small:.1f}x the time ({small:.3f}s -> {large:.3f}s)"


def t33e_whole_tree_calls_scale_near_linearly():
    """Calls over the whole tree cover every path; the tree grows with the session here."""
    small = best_time(2_000, nfiles=500, root=1.0)
    large = best_time(8_000, nfiles=2_000, root=1.0)
    assert large / small < 8, \
        f"4x the uses took {large / small:.1f}x the time ({small:.3f}s -> {large:.3f}s)"


def ab03_the_evidence_arm_is_a_call_dimension_from_the_joined_row():
    """feature_evidence_pack A/B: a call's arm is its joined ledger row's evidence_arm (the
    exact footer join first, then the time join); a row without the field is "pre", a call
    with no row "unjoined". Buckets written before the dimension existed read back the same
    way. A single-file digest whose answer names lines without the file counts `blr`."""
    s = Seg()
    digest(s, answer="f.c:1 does x\n[ms:aaaaaaaaaaa1]")
    digest(s, answer="f.c:2 does y")
    digest(s, answer="f.c:3 does z")
    digest(s, answer="f.c:4 does w\n[ms:aaaaaaaaaaa4]")
    recs = s.classify()
    rows = [s.row(0, call_id="aaaaaaaaaaa1", evidence_arm="on"),
            s.row(1, evidence_arm="holdout"), s.row(2)]
    cl.join_ledger(recs["calls"], rows)
    got = [(r["join"], r["arm"]) for r in recs["calls"]]
    assert got == [("exact", "on"), ("ts", "holdout"), ("ts", "pre"), ("none", "unjoined")], got
    inc = cl.bucket_increments(recs, DIMS)
    by_arm = {k: c["calls"] for k, c in cl.rollup(inc, "calls", by="arm").items()}
    assert by_arm == {"on": 1, "holdout": 1, "pre": 1, "unjoined": 1}, by_arm
    assert cl.FAMILY_DIMS["calls"][-1] == "arm"
    old = {"2026-10-01": {"calls": {
        json.dumps(["digest", "main", "p", "m", "fast", "chosen", "", "exact"]): {"calls": 2},
        json.dumps(["search", "main", "p", "m", "fast", "chosen", "", "none"]): {"calls": 1}}}}
    by_arm = {k: c["calls"] for k, c in cl.rollup(old, "calls", by="arm").items()}
    assert by_arm == {"pre": 2, "unjoined": 1}, by_arm
    s = Seg()
    digest(s, answer="it is set at line 12")
    digest(s, paths=(F, G), answer="it is set at line 3")
    digest(s, answer="f.c:12 sets it")
    assert [m(r, "blr") for r in calls(s)] == [1, 0, 0]


# --- feature_subagent_briefing: intake dims agent + briefed (FR-9) ---------------------------
# Intake keys exactly as the shipped code wrote them, before "agent" and "briefed" existed:
# [cat, kind, project, model]. Installed hosts hold months of these; they must keep counting.
OLD_INTAKE = {
    "2026-10-01": {"intake": {'["Read","main","p","claude-opus-5-5"]': {"n": 7, "chars": 700},
                              '["Read","subagent","p","claude-opus-5-5"]': {"n": 5, "chars": 50},
                              '["IgorLM","workflow","q","claude-opus-5-5"]': {"n": 2,
                                                                                "chars": 90},
                              '["Grep","subagent","q","claude-opus-5-5"]': {"n": 3, "chars": 30}}},
    "2026-10-02": {"intake": {'["Bash","main","p","claude-opus-5-5"]': {"n": 4, "chars": 400},
                              '["Read","workflow","p","claude-opus-5-5"]': {"n": 1, "chars": 10}}}}
OLD_TOTALS = {"Read": {"n": 13, "chars": 760}, "IgorLM": {"n": 2, "chars": 90},
              "Grep": {"n": 3, "chars": 30}, "Bash": {"n": 4, "chars": 400}}


def fs12_intake_keys_gain_agent_and_briefed_and_old_keys_read_unknown_pre():
    """T-12 (FR-9): a new-shape key rolls up by agent and briefed; an old 4-dim key reads as
    agent "unknown", briefed "pre"; a writer given neither writes those same defaults, and a
    record's own briefed value wins over the file-level dims."""
    assert cl.FAMILY_DIMS["intake"] == ("cat", "kind", "project", "model", "agent", "briefed")
    assert cl.DIM_DEFAULTS == {"agent": "unknown", "briefed": "pre"}
    new = cl._key("intake", {"cat": "Read", "kind": "subagent", "project": "p",
                             "model": "m", "agent": "Explore", "briefed": "yes"})
    assert json.loads(new) == ["Read", "subagent", "p", "m", "Explore", "yes"]
    buckets = {"2026-10-14": {"intake": {new: {"n": 3}, '["Read","subagent","p","m"]': {"n": 2}}}}
    by = cl.rollup(buckets, "intake", by=("agent", "briefed"))
    assert by == {("Explore", "yes"): {"n": 3}, ("unknown", "pre"): {"n": 2}}, by
    assert json.loads(cl._key("intake", {"cat": "Read"}))[4:] == ["unknown", "pre"]
    recs = {"intake": [{"id": "x", "day": "2026-10-14", "model": "m", "cat": "Read",
                        "briefed": "no", "m": {"n": 1}}]}
    inc = cl.bucket_increments(recs, {"kind": "subagent", "project": "p", "agent": "Plan",
                                      "briefed": "pre"})
    assert list(inc["2026-10-14"]["intake"]) == ['["Read","subagent","p","m","Plan","no"]']


def rt2_m15_intake_totals_per_category_survive_the_dim_append():
    """RT-2 (FR-9): M15's per-category totals over a fixture of keys written before the
    change are exactly what they were, and the same counts written in the new shape (or
    mixed with old keys) roll up to the same totals."""
    by = cl.rollup(OLD_INTAKE, "intake", by="cat")
    assert {k: dict(v) for k, v in by.items()} == OLD_TOTALS, by
    rewritten = {}
    for day, fams in OLD_INTAKE.items():
        for key, counters in fams["intake"].items():
            cat, kind, project, model = json.loads(key)
            briefed = "n/a" if kind == "main" else "no"
            cl.merge_buckets(rewritten, {day: {"intake": {cl._key("intake", {
                "cat": cat, "kind": kind, "project": project, "model": model,
                "agent": "main" if kind == "main" else "Explore",
                "briefed": briefed}): counters}}})
    for view in (rewritten, cl.merge_buckets(json.loads(json.dumps(OLD_INTAKE)), {})):
        by = cl.rollup(view, "intake", by="cat")
        assert {k: dict(v) for k, v in by.items()} == OLD_TOTALS, by


# --- feature_igorlm_share_boost Phase A: insist, locate's L1/L2 (FR-12) --------------
LOCATE_ANSWER = ("2 ranges in 2 files: Read each with offset=START, limit=END-START+1\n"
                 "/w/f.c:10-40  the parser\n/w/g.c:100-130  config\n[ms:0123456789ab]")


def t_a41_insist_is_the_identical_read_after_a_range_denial():
    """T-A41: the identical Read after a read:range denial is `insist`; another range is a
    ranged read; complying is complied:locate; the whole-file rule keeps its classes."""
    from igorlm import gate_kinds as gk
    deny = "PreToolUse:Read hook error: " + gk.read_range("/w/big.py", 1, 300, 300, 18, 120)

    def resp(*follow):
        s = Seg()
        s.read("/w/big.py", offset=1, limit=300, result=deny, err=True)
        for f in follow:
            f(s)
        (g,) = s.classify()["gate"]
        return g["gate"], g["resp"]
    assert resp(lambda s: s.read("/w/big.py", offset=1, limit=300)) == ("read:range", "insist")
    assert resp(lambda s: s.read("/w/big.py", offset=1, limit=90)) == ("read:range",
                                                                        "ranged_read")
    assert resp(lambda s: s.ms("locate", {"paths": ["/w/big.py"], "question": "q"})) == (
        "read:range", "complied:locate")
    s = Seg()
    read_denied(s)
    s.read("/w/big.py")
    assert s.classify()["gate"][0]["resp"] == "full_read_retry"


def t_a42_locate_l1_l2_and_located_reads_are_not_rereads():
    """T-A42 (A.8): L1 is a Read inside a located range (±20) within K; L2 a Read of a
    located file outside every range. A located Read is not an earlier digest's re-read,
    a locate after a digest is not a re-ask, and locate records bucket in their own family."""
    s = Seg()
    digest(s, paths=(F,))
    s.ms("locate", {"paths": [F, G], "question": "where is the parser?"}, LOCATE_ANSWER)
    s.read(F, offset=12, limit=20)
    out = s.classify()
    by_tool = {c["tool"]: c for c in out["calls"]}
    loc, dg = by_tool["locate"], by_tool["digest"]
    assert (m(loc, "l1"), m(loc, "l2")) == (1, 0), loc["m"]
    assert m(loc, "rr_k") == 0 and m(loc, "x_direct") == 1, \
        "the located Read is locate's designed outcome (L1), not its re-read (FR-4.2)"
    assert (m(dg, "rr_k"), m(dg, "rqs_k"), m(dg, "x_direct")) == (0, 0, 1), dg["m"]
    inc = cl.bucket_increments(out, DIMS)
    assert set(cl.rollup(inc, "calls", by="tool")) == {"digest"}
    assert (cl.rollup(inc, "locate")["l1"], cl.rollup(inc, "locate")["ok"]) == (1, 1)
    cases = [([(F, 200, 50)], (0, 1)), ([(G, 95, 40), (F, 300, 10)], (1, 1)),
             ([(os.path.join(SRC, "x.c"), 1, 500)], (0, 0))]
    for follow, want in cases:
        s = Seg()
        s.ms("locate", {"paths": [F, G], "question": "q"}, LOCATE_ANSWER)
        for path, offset, limit in follow:
            s.read(path, offset=offset, limit=limit)
        (c,) = calls(s)
        assert (m(c, "l1"), m(c, "l2")) == want, (follow, c["m"])


# --- feature_igorlm_share_boost C.5/C.6: the bare-direct fix-it and the reasons ----------
def _fixit():
    from igorlm import gate_kinds
    return "PreToolUse:Bash hook error: " + gate_kinds.bare_direct_fixit()


def t_c19_a_bare_direct_fixit_is_not_a_redirect_and_its_retry_counts_once():
    """T-C19 (FR-27): the fix-it gives no gate denial (R1's and compliance's denominator),
    no response class, and makes no call "forced"; the denied bare call is not a `# direct`
    use (R2's numerator); its reasoned retry counts once, after-redirect only when a REAL
    redirect precedes it."""
    s = Seg()
    s.bash("ls -la  # direct", result=_fixit(), err=True)
    s.bash("ls -la  # direct: listing is tiny")
    digest(s)
    rec = s.classify()
    g, b = total(rec["gate"]), total(rec["bash"])
    assert g.get("denials", 0) == 0 and g["fixits"] == 1, g
    assert not [k for k in g if k.startswith("resp:")], g
    assert (b["bash"], b["direct"], b["direct_pre"], b["direct_after"],
            b["direct_reason"]) == (2, 1, 1, 0, 1), b
    assert rec["calls"][0]["origin"] == "chosen", "a fix-it does not force the next call"

    def r1_inputs(*between):
        s = Seg()
        s.bash("cat big.log", result=GATE_CAT, err=True)
        for f in between:
            f(s)
        s.bash("cat big.log  # direct: need the raw log")
        rec = s.classify()
        g, b = total(rec["gate"]), total(rec["bash"])
        return (g["denials"], g.get("resp:direct", 0), b["direct"], b["direct_after"],
                b.get("direct_pre", 0))
    plain = r1_inputs()
    with_fixit = r1_inputs(lambda s: s.bash("cat big.log  # direct", result=_fixit(),
                                            err=True))
    assert plain == (1, 1, 1, 1, 0), plain
    assert with_fixit == plain, (with_fixit, plain)


def t_c19b_a_fixit_between_a_redirect_and_the_reply_is_not_the_response():
    """T-C19 (FR-27, gate H1): the refused bare `# direct` ran nothing, so it is neither the
    response to the redirect before it nor a bypass: redirect, fix-it, digest is classed as the
    digest (complied) and leaves R1's bypass share and gate compliance as without the fix-it."""
    def responses(*between):
        s = Seg()
        s.bash("cat big.log", result=GATE_CAT, err=True)
        for f in between:
            f(s)
        digest(s)
        g = total(s.classify()["gate"])
        return g["denials"], {k: v for k, v in g.items() if k.startswith("resp:")}
    plain = responses()
    with_fixit = responses(lambda s: s.bash("cat big.log  # direct", result=_fixit(), err=True))
    assert plain == (1, {"resp:complied:digest": 1}), plain
    assert with_fixit == plain, (with_fixit, plain)


def t_c16_reason_categories_split_pre_emptive_from_after_a_redirect():
    """FR-26: each counted `# direct` use adds rc:<category> (and rca:<category> when it is
    after a redirect) to the bash family, and one `dreason` record [rc, rt] for the report's
    examples; a bare marker is category `bare` and, having no text, no dreason record."""
    s = Seg()
    s.bash("cat big.log", result=GATE_CAT, err=True)
    s.bash("cat big.log  # direct: need exact lines to quote")
    s.filler(4)
    s.bash("tail x.log  # direct")
    s.bash("wc -l f.c  # direct (small file, 40 lines)")
    rec = s.classify()
    b = total(rec["bash"])
    assert (b["rc:verbatim"], b["rca:verbatim"]) == (1, 1), b
    assert (b["rc:bare"], b.get("rca:bare", 0), b["rc:small"]) == (1, 0, 1), b
    got = sorted((r["rc"], r["rt"], r["m"]["n"]) for r in rec["dreason"])
    assert got == [("small", "small file, 40 lines", 1),
                   ("verbatim", "need exact lines to quote", 1)], "a bare marker has no text"
    inc = cl.bucket_increments(rec, DIMS)
    texts = cl.rollup(inc, "dreason", by=("rc", "rt"))
    assert texts[("verbatim", "need exact lines to quote")]["n"] == 1, texts


def t_c16b_reason_texts_pool_beyond_the_daily_cap():
    """The dreason family keeps at most REASONS_PER_CATEGORY_DAY distinct texts per category
    and day; the rest pool under the empty text, so a chatty day cannot bloat the index."""
    s = Seg()
    cap = cl.REASONS_PER_CATEGORY_DAY
    for i in range(cap + 5):
        s.bash(f"echo {i}  # direct: reason number {i:03d} here")
    inc = cl.bucket_increments(s.classify(), DIMS)
    texts = cl.rollup(inc, "dreason", by=("rc", "rt"))
    named = [k for k in texts if k[1]]
    assert len(named) == cap and texts[("other", "")]["n"] == 5, (len(named), texts)


# --- feature_offset_gaps_round2 Phase 4: the fix-it by day, locate and pass-through rows -----
DAY = 86400.0


def rt_41_bare_direct_and_fixits_are_counted_per_day():
    """RT-4.1 (FR-4.1): the bash family counts `direct_bare` (a counted `# direct` with no
    reason: `dr and not rs`) and the gate family `fixits`, each in its own day's bucket: 3
    bare uses that ran on day A, then on day B one refused bare use (the fix-it) and its
    reasoned retry. A refused bare use is a fix-it only: it is not a `# direct` use."""
    s = Seg()
    for _ in range(3):
        s.bash("ls -la  # direct")
    s.bash("ls -la  # direct: listing is tiny")
    day_a = ev.local_day(T0)
    s.t = T0 + 20 * DAY
    s.bash("ls -la  # direct", result=_fixit(), err=True)
    s.bash("ls -la  # direct: listing is tiny")
    day_b = ev.local_day(T0 + 20 * DAY)
    rec = s.classify()
    inc = cl.bucket_increments(rec, DIMS)
    bash = cl.rollup(inc, "bash", by="day")
    assert (bash[day_a]["direct"], bash[day_a]["direct_bare"], bash[day_a]["direct_reason"]) \
        == (4, 3, 1), bash[day_a]
    assert (bash[day_b]["direct"], bash[day_b].get("direct_bare", 0)) == (1, 0), bash[day_b]
    gate = cl.rollup(inc, "gate", by="day")
    assert gate[day_b]["fixits"] == 1 and day_a not in gate, gate
    assert cl.rollup(inc, "bash")["direct"] == total(rec["bash"])["direct"] == 5


def ec_42_a_bare_marker_with_a_reason_word_in_a_comment_is_not_bare():
    """The `bare` counter is exactly `dr and not rs`: `# directory` is no marker, and a
    reason of 3+ words keeps the use out of it."""
    s = Seg()
    s.bash("ls  # directory listing")
    s.bash("tail x.log  # direct: huge log, need the raw tail")
    s.bash("tail x.log  # direct")
    b = total(s.classify()["bash"])
    assert (b["direct"], b["direct_reason"], b["direct_bare"]) == (2, 1, 1), b


def rt_42_locate_calls_carry_the_standard_counters_and_keep_l1_l2():
    """RT-4.2 (FR-4.2): a window with two locate calls. The first is followed by a Read
    inside a cited range (L1, locate's designed outcome, so NOT a re-read) and a whole-file
    Read of a fed file outside every range (L2 and a full re-read); the second by nothing
    (acted directly). Both get the standard counters beside l1/l2; M3 still charges no
    locate (its Reads are its outcome), and the bucket stays in the `locate` family, apart
    from A1, A2 and re-read @10."""
    s = Seg()
    s.ms("locate", {"paths": [F, G], "question": "where is the parser?"}, LOCATE_ANSWER)
    s.read(F, offset=12, limit=20)
    s.read(G)
    s.filler(10)
    s.ms("locate", {"paths": [SRC], "question": "where is the lexer?"}, LOCATE_ANSWER)
    out = s.classify()
    first, second = [c for c in out["calls"] if c["tool"] == "locate"]
    assert [m(first, k) for k in ("l1", "l2", "rr_k", "rr_full_k", "rr_any", "x_reread_full")] \
        == [1, 1, 1, 1, 1, 1], first["m"]
    assert (m(second, "l1"), m(second, "l2"), m(second, "x_direct")) == (0, 0, 1), second["m"]
    assert not any(k.startswith("a_") for k in first["attr"]) and first["attr"] == {}, first
    rows = [s.row(0, est_claude_tokens_avoided=900, source_bytes=4000, returned_chars=40)]
    cl.join_ledger(out["calls"], rows)
    inc = cl.bucket_increments(out, DIMS)
    assert cl.rollup(inc, "calls") == collections.Counter(), "locate stays out of `calls`"
    loc = cl.rollup(inc, "locate")
    assert (loc["calls"], loc["ok"], loc["l1"], loc["l2"], loc["rr_k"], loc["rr_full_k"],
            loc["x_direct"], loc["x_reread_full"]) == (2, 2, 1, 1, 1, 1, 1, 1), loc
    assert (loc["net_n"], loc["claim"]) == (1, 900), "NET counters for the joined call"


def _excerpt_row(s, pos, **extra):
    row = s.row(pos, source_bytes=90_000, returned_chars=1_500, est_claude_tokens_avoided=20_000,
                narrow="hit", excerpt=True, excerpt_chars=900,
                excerpted=[[F, 10, 40]])
    row.update(extra)
    return row


def t_42_the_excerpt_sub_row_counts_a_reread_of_an_excerpted_range():
    """T-4.2 (FR-4.2): a joined locate row with `excerpt: true` puts its call in the
    ("locate", "excerpt") sub-row, in addition to the plain locate row. `ex_n` counts the
    sub-row's calls that returned an excerpt and `ex_rr` those followed within K by a Read
    OVERLAPPING an excerpted range: a whole-file Read overlaps, a Read of another range or
    file does not, and a locate without the field is only in the plain row."""
    s = Seg()
    a = s.ms("locate", {"paths": [F], "question": "q one", "excerpt": True}, LOCATE_ANSWER)
    s.read(F, offset=35, limit=10)                       # 35-44 overlaps the excerpted 10-40
    s.filler(10)
    b = s.ms("locate", {"paths": [F, G], "question": "q two", "excerpt": True}, LOCATE_ANSWER)
    s.read(F, offset=200, limit=10)                      # the same file, another range
    s.read(G, offset=100, limit=5)                       # another file
    s.filler(10)
    c = s.ms("locate", {"paths": [F], "question": "q three", "excerpt": True}, LOCATE_ANSWER)
    s.filler(10)
    d = s.ms("locate", {"paths": [F], "question": "q four"}, LOCATE_ANSWER)
    s.read(F)                                            # a whole-file read after a plain one
    out = s.classify()
    rows = [_excerpt_row(s, a), _excerpt_row(s, b),
            _excerpt_row(s, c, excerpted=[]),            # asked, nothing fit
            s.row(d, narrow="off")]
    cl.join_ledger(out["calls"], rows)
    variants = [r.get("variant") for r in out["calls"]]
    assert variants == ["excerpt", "excerpt", "excerpt", None], variants
    inc = cl.bucket_increments(out, DIMS)
    sub = cl.rollup(inc, "variant", by=("tool", "variant"))
    assert set(sub) == {("locate", "excerpt")}, sub
    x = sub[("locate", "excerpt")]
    assert (x["calls"], x["ok"], x["ex_n"], x["ex_rr"]) == (3, 3, 2, 1), x
    plain = cl.rollup(inc, "locate")
    assert (plain["calls"], plain["ex_n"], plain["ex_rr"]) == (4, 2, 1), plain
    assert cl.FAMILY_DIMS["variant"] == ("tool", "variant")


def t_42b_the_excerpt_reread_window_is_k_and_paths_match_a_relative_ledger_path():
    """A Read more than K positions after the call is not counted, and an excerpted path the
    ledger kept as the caller gave it (relative) matches the Read's absolute path by its
    tail; a different file of the same basename in another directory does not."""
    deep = "/w/d/f.c"                  # two directories deep, so a relative tail has one
    answer = LOCATE_ANSWER.replace(F, deep)
    s = Seg()
    a = s.ms("locate", {"paths": [deep], "question": "q", "excerpt": True}, answer)
    s.filler(cl.K + 2)
    s.read(deep, offset=12, limit=5)                     # outside W_K
    b = s.ms("locate", {"paths": [deep], "question": "q again", "excerpt": True}, answer)
    s.read(deep, offset=12, limit=5)                     # inside W_K
    s.filler(cl.K + 2)
    c = s.ms("locate", {"paths": [deep], "question": "q third", "excerpt": True}, answer)
    s.read("/w/other/f.c", offset=12, limit=5)
    out = s.classify()
    rows = [_excerpt_row(s, a, excerpted=[["f.c", 10, 40]]),
            _excerpt_row(s, b, excerpted=[["d/f.c", 10, 40]]),
            _excerpt_row(s, c, excerpted=[["d/f.c", 10, 40]])]
    cl.join_ledger(out["calls"], rows)
    inc = cl.bucket_increments(out, DIMS)
    x = cl.rollup(inc, "variant", by=("tool", "variant"))[("locate", "excerpt")]
    assert (x["ex_n"], x["ex_rr"]) == (3, 1), x


def t_43_the_passthrough_sub_row_counts_calls_and_nets_zero():
    """T-4.3 (FR-4.2): a joined run_and_digest row with `kind: "passthrough"` is in the
    ("run_and_digest", "passthrough") sub-row AND in the plain run_and_digest row of the
    `calls` family (counted once in ALL). It claimed nothing and returned the output itself,
    so its capped claim is 0 by construction (not the small negative the byte arithmetic
    gives), and a failed row of another kind never makes the sub-row."""
    s = Seg()
    p = s.ms("run_and_digest", {"script": "wc -l f.c", "question": "how many lines"},
             "exit code: 0\n40 f.c")
    q = s.ms("run_and_digest", {"script": "make test", "question": "did it pass"},
             "exit code: 0\npassed")
    r = s.ms("run_and_digest", {"script": "make lint", "question": "clean?"},
             "IGORLM ERROR: boom", err=True)
    out = s.classify()
    rows = [s.row(p, kind="passthrough", source_bytes=120, returned_chars=130,
                  est_claude_tokens_avoided=0, prompt_tokens=0, completion_tokens=0),
            s.row(q, source_bytes=40_000, returned_chars=400, est_claude_tokens_avoided=9_000),
            s.row(r, ok=False, kind="DeadlineExceeded", source_bytes=0)]
    cl.join_ledger(out["calls"], rows)
    assert [rec.get("variant") for rec in out["calls"]] == ["passthrough", None, None]
    inc = cl.bucket_increments(out, DIMS)
    sub = cl.rollup(inc, "variant", by=("tool", "variant"))
    assert set(sub) == {("run_and_digest", "passthrough")}, sub
    x = sub[("run_and_digest", "passthrough")]
    assert (x["calls"], x["ok"], x["claim"], x.get("capped", 0), x["net_n"]) == (1, 1, 0, 0, 1), x
    plain = cl.rollup(inc, "calls", by="tool")["run_and_digest"]
    assert (plain["calls"], plain["ok"], plain["err"], plain["net_n"]) == (3, 2, 1, 2), plain
    assert (plain["claim"], plain["capped"]) == (9_000, min(40_000, cl.RUN_CAP) // 4 - 400 // 4)
    assert cl.rollup(inc, "calls")["calls"] == 3, "ALL counts each call once"


PASS_TEXT = ("exit code: 0\n(passed through: output under 2,000 bytes, no model call)\n"
             "full raw output: /tmp/run-1.out\n\nPARTIAL results; no matches; TRUNCATED; "
             "IGORLM ERROR in the log\nsee f.c:10-12\n```\ncode\n```\n")


def _noisy_pair():
    """A pass-through and a model-path run_and_digest whose result text is the same noisy
    command output (the second is the control), and the ledger rows each joins."""
    s = Seg()
    p = s.ms("run_and_digest", {"script": "make -n", "question": "any"}, PASS_TEXT)
    q = s.ms("run_and_digest", {"script": "make test", "question": "did it pass"}, PASS_TEXT)
    out = s.classify()
    rows = [s.row(p, kind="passthrough", source_bytes=300, returned_chars=420,
                  est_claude_tokens_avoided=0, prompt_tokens=0, completion_tokens=0),
            s.row(q, source_bytes=9_000, returned_chars=400, est_claude_tokens_avoided=2_000)]
    return s, out, rows


def t_44_a_passthrough_reads_no_answer_signals_from_the_commands_output():
    """FR-2.2 follow-up: a pass-through's tool-result text is the command's own output, not an
    IgorLM answer. Once its ledger row says `passthrough` (the earliest point the variant is
    known: the join), the call's flags, error signature, IGORLM ERROR outcome, code-fence
    counters are cleared, so the per-tool flag incidence, the no-flag lift,
    the error rate (A5) and the error signatures ignore it. The same text on a model-path
    call (the control) still counts."""
    s, out, rows = _noisy_pair()
    pt, model = out["calls"]
    assert pt["outcome"] == "err" and {"PARTIAL", "NOT_FOUND", "ERROR"} <= set(pt["flags"]), pt
    assert m(pt, "a_code") == 1 and m(pt, "a_code_rr") == 0, pt["m"]    # what the text alone says
    cl.join_ledger(out["calls"], rows)
    assert pt["variant"] == "passthrough" and "variant" not in model
    assert (pt["outcome"], pt["flags"], pt["esig"]) == ("ok", [], None), pt
    assert "a_code" not in pt["m"], pt["m"]
    assert (m(pt, "nf"), m(pt, "nf_direct")) == (1, 1) and "tx_err" not in pt, pt
    assert model["outcome"] == "err" and "PARTIAL" in model["flags"] and model["esig"], model
    assert m(model, "a_code") == 1, "the control is unchanged"
    inc = cl.bucket_increments(out, DIMS)
    sub = cl.rollup(inc, "variant", by=("tool", "variant"))[("run_and_digest", "passthrough")]
    assert (sub["calls"], sub["ok"], sub.get("err", 0), sub["nf"]) == (1, 1, 0, 1), sub
    assert not [k for k in sub if k.startswith(("f_", "a_code"))], sub
    plain = cl.rollup(inc, "calls", by="tool")["run_and_digest"]
    assert (plain["calls"], plain["ok"], plain["err"], plain["nf"]) == (2, 1, 1, 1), plain
    assert [plain[k] for k in ("f_PARTIAL", "f_NOT_FOUND", "f_TRUNCATED", "f_ERROR")] == [1] * 4
    assert sum(c["n"] for c in cl.rollup(inc, "errsig", by="sig").values()) == 1, \
        "only the control's signature"


def t_44b_a_passthrough_the_harness_called_an_error_stays_an_error():
    """The harness's own is_error is not text from the command: a pass-through joined to a
    `passthrough` row whose result block was an error keeps its error outcome and the ERROR
    flag, and loses only the flags its output text raised. An unjoined call is unchanged
    (nothing says it was a pass-through)."""
    s = Seg()
    p = s.ms("run_and_digest", {"script": "make -n", "question": "any"}, PASS_TEXT, err=True)
    u = s.ms("run_and_digest", {"script": "make -n", "question": "again"}, PASS_TEXT)
    out = s.classify()
    cl.join_ledger(out["calls"], [s.row(p, kind="passthrough", source_bytes=300,
                                        returned_chars=420, est_claude_tokens_avoided=0)])
    hard, unjoined = out["calls"]
    assert (hard["outcome"], hard["flags"], "tx_err" in hard) == ("err", ["ERROR"], False), hard
    assert unjoined["join"] == "none" and unjoined["outcome"] == "err", unjoined
    assert {"PARTIAL", "NOT_FOUND"} <= set(unjoined["flags"]), unjoined
    plain = cl.rollup(cl.bucket_increments(out, DIMS), "calls", by="tool")["run_and_digest"]
    assert (plain["err"], plain["f_ERROR"], plain["f_PARTIAL"]) == (2, 2, 1), plain   # + unjoined
    assert "nf" not in plain and "a_code" not in plain, "an error call adds no metric counters"


def ec_42_rows_without_the_new_fields_land_in_the_plain_rows_only():
    """EC-4.2 (NFR-G5): a ledger written before the feature (no excerpt, no kind) joins and
    buckets exactly as before: no variant family at all, no variant key on the record, and
    `excerpt: false` is a plain locate."""
    s = Seg()
    a = s.ms("locate", {"paths": [F], "question": "q"}, LOCATE_ANSWER)
    b = s.ms("run_and_digest", {"script": "make", "question": "q"}, "exit code: 0")
    c = s.ms("locate", {"paths": [F], "question": "q2", "excerpt": False}, LOCATE_ANSWER)
    out = s.classify()
    cl.join_ledger(out["calls"], [s.row(a, source_bytes=9_000), s.row(b, source_bytes=500),
                                  s.row(c, excerpt=False, excerpted=[], narrow="off")])
    assert not any("variant" in r or "excerpted" in r for r in out["calls"]), out["calls"]
    inc = cl.bucket_increments(out, DIMS)
    assert not any("variant" in fams for fams in inc.values()), inc
    assert cl.rollup(inc, "locate")["calls"] == 2
    assert cl.rollup(inc, "variant") == collections.Counter()


# --- feature_offset_gaps_phase5: read-span bands, the footer arm and its exposures --------------
def _bands(s):
    inc = cl.bucket_increments(s.classify(), DIMS)
    return {k: dict(c) for k, c in cl.rollup(inc, "band", by="band").items()}


def t_5_01_ok_reads_are_banded_by_span_and_split_by_edited_later():
    """FR-3 / T-04 (classification half): a ranged Read is `le60`, `61-120` or `gt120` by its
    line span (limit lines), a Read with no range is `whole`; a read of a file edited later
    counts under `edited`; a failed Read and a non-Read are not reads here."""
    s = Seg()
    s.read("/w/a.c", offset=1, limit=40)
    s.read("/w/b.c", offset=10, limit=100)
    s.read("/w/c.c", offset=1, limit=100)
    s.read("/w/d.c", offset=1, limit=300)
    s.read("/w/e.c")
    s.read("/w/f.c", offset=1, limit=100, result="boom", err=True)
    s.bash("sed -n '1,300p' /w/g.c")
    s.edit("/w/c.c")
    got = _bands(s)
    assert got == {"le60": {"reads": 1}, "61-120": {"reads": 2, "edited": 1},
                   "gt120": {"reads": 1}, "whole": {"reads": 1}}, got


def t_5_02_band_edges_are_60_61_120_121():
    """The edges: 60 lines is `le60`, 61 and 120 are `61-120`, 121 is `gt120`; an offset with
    no limit reads up to 2,000 lines (eff_events' range), so `gt120`."""
    s = Seg()
    for k, limit in enumerate((60, 61, 120, 121)):
        s.read(f"/w/f{k}.c", offset=5, limit=limit)
    s.read("/w/g.c", offset=50)
    got = {k: v["reads"] for k, v in _bands(s).items()}
    assert got == {"le60": 1, "61-120": 2, "gt120": 2}, got
    assert cl.FAMILY_DIMS["band"][0] == "band"


def t_5_03_the_footer_arm_comes_from_the_joined_row_and_either_tag_joins():
    """EC-03 (NFR-4): a call's farm is its joined row's footer_arm (on, holdout, off); a row
    without the field, a garbage one and an unjoined call are `off`. The plain tag a daemon
    wrote before this change and the tag with the capacity note both join by call_id."""
    note = "1 of 2 engines idle \u00b7 0 waiting"
    s = Seg()
    digest(s, answer="f.c:1 does x\n[ms:aaaaaaaaaaa1]", question="q one")
    digest(s, answer=f"f.c:2 does y\n[ms:aaaaaaaaaaa2 \u00b7 {note}]", question="q two")
    digest(s, answer="f.c:3 does z\n[ms:aaaaaaaaaaa3]", question="q three")
    digest(s, answer="f.c:4 does w\n[ms:aaaaaaaaaaa4]", question="q four")
    digest(s, answer="f.c:5 does v", question="q five")
    recs = s.classify()
    assert [r["footer"] for r in recs["calls"]] == [
        "aaaaaaaaaaa1", "aaaaaaaaaaa2", "aaaaaaaaaaa3", "aaaaaaaaaaa4", None]
    rows = [s.row(0, call_id="aaaaaaaaaaa1", footer_arm="holdout"),
            s.row(1, call_id="aaaaaaaaaaa2", footer_arm="on", footer_shown=True),
            s.row(2, call_id="aaaaaaaaaaa3"), s.row(3, call_id="aaaaaaaaaaa4", footer_arm=7)]
    cl.join_ledger(recs["calls"], rows)
    got = [(r["join"], r.get("farm", cl.FARM_OFF)) for r in recs["calls"]]
    assert got == [("exact", "holdout"), ("exact", "on"), ("exact", "off"), ("exact", "off"),
                   ("none", "off")], got
    inc = cl.bucket_increments(recs, DIMS)
    by = {k: c["calls"] for k, c in cl.rollup(inc, "footer", by="farm").items()}
    assert by == {"holdout": 1, "on": 1, "off": 3}, by
    old = {"2026-10-01": {"footer": {}}}
    assert cl.rollup(old, "footer", by="farm") == {}


def _fx(rec):
    return {k: rec["m"].get(k, 0) for k in ("fx_n", "fx_reads", "fx_calls", "fx_msg", "fx_msg2")}


def t_5_04_exposure_counters_span_result_to_the_next_calls_message():
    """T-09 (attribution): the exposure of an IgorLM result is every use after its message
    up to and including the next call-bearing message: direct reads (R4's categories), the
    IgorLM calls, the call-bearing messages and those with two or more calls (PAR). Only
    the LAST call of a message opens one, so a parallel pair is one exposure."""
    s = Seg()
    digest(s, answer="f.c:1 x\n[ms:000000000001]", question="q one")
    s.read("/w/a.c")
    s.read("/w/b.c")
    s.bash("ls /w")
    digest(s, answer="f.c:2 y\n[ms:000000000002]", question="q two", mid="msg_par")
    digest(s, answer="f.c:3 z\n[ms:000000000003]", question="q three", mid="msg_par")
    s.read("/w/c.c")
    digest(s, answer="f.c:4 w\n[ms:000000000004]", question="q four")
    c1, c2a, c2b, c3 = calls(s)
    assert _fx(c1) == {"fx_n": 1, "fx_reads": 3, "fx_calls": 2, "fx_msg": 1, "fx_msg2": 1}, c1["m"]
    assert _fx(c2a) == {k: 0 for k in _fx(c2a)}, "not the last call of its message"
    assert _fx(c2b) == {"fx_n": 1, "fx_reads": 1, "fx_calls": 1, "fx_msg": 1, "fx_msg2": 0}, \
        c2b["m"]
    assert _fx(c3) == {"fx_n": 1, "fx_reads": 0, "fx_calls": 0, "fx_msg": 0, "fx_msg2": 0}, \
        "the last call of the segment: an exposure with nothing after it"


def t_5_05_exposure_counters_add_up_in_the_footer_family():
    """The footer family sums a call's counters under its arm: ok calls, acted directly (A1)
    and the fx_* counters; two halves merge to the whole."""
    s = Seg()
    digest(s, answer="f.c:1 x\n[ms:000000000001]", question="q one")
    s.read("/w/a.c")
    digest(s, paths=(G,), answer="g.c:2 y\n[ms:000000000002]", question="q two")
    recs = s.classify()
    cl.join_ledger(recs["calls"], [s.row(0, call_id="000000000001", footer_arm="on"),
                                   s.row(2, call_id="000000000002", footer_arm="holdout")])
    by = cl.rollup(cl.bucket_increments(recs, DIMS), "footer", by="farm")
    on, hold = by["on"], by["holdout"]
    assert (on["ok"], on["x_direct"], on["fx_n"], on["fx_reads"], on["fx_calls"]) == (
        1, 1, 1, 1, 1), on
    assert (hold["ok"], hold["fx_n"], hold.get("fx_reads", 0)) == (1, 1, 0), hold


# ---- one file, every spelling Claude Code records (what Windows adds) ----------------------
def _real_tree(d):
    """A real file with capitals in its path, one directory down. (directory, file)."""
    d = os.path.realpath(d)
    path = os.path.join(d, "Src", "Main.c")
    os.makedirs(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("int main(void) { return 0; }\n")
    return d, path


def _taken_for(path):
    """{name: spelling} of the spellings THIS system takes for the real file `path`: its own;
    on Windows also `/` separators, another letter case, a lower-case drive (the file system
    judges), and Git Bash's `/c/...` form (hostos.shell.native_path names the same file,
    pinned by tests/test_hostos_shell.py). On Linux only the first."""
    cands = {"native": path, "forward slashes": path.replace(os.sep, "/"),
             "other case": path.swapcase(), "first letter lowered": path[:1].lower() + path[1:]}
    out = {n: p for n, p in cands.items() if os.path.exists(p) and os.path.samefile(p, path)}
    out["the shell's"] = gate_stubs.bash_spelling(path)
    return out


def tw10_a_reread_in_any_spelling_is_a_reread_of_the_answered_file():
    """T-W10: IgorLM answered about a file; Claude then reads it. Whatever spelling the
    digest call, the answer's citation and the follow-up used, it is a strict re-read of
    that file, the cited line is compared with the lines read, and a Bash or PowerShell view
    counts on its channel. Another file is not. The measurement the report exists for."""
    with tempfile.TemporaryDirectory() as d:
        d, path = _real_tree(d)
        spellings = _taken_for(path)
        assert os.sep == "/" or len(spellings) == 5, spellings
        cited = {os.path.basename(p) for p in spellings.values()}     # Main.c, mAIN.C, ...
        for asked in spellings.values():
            for name, spelled in spellings.items():
                for cite in sorted(cited):
                    s = Seg(cwd=d)
                    s.ms("digest", {"paths": [asked], "question": "q"}, f"the bug is at {cite}:12")
                    s.read(spelled, offset=10, limit=5)
                    c = calls(s)[0]
                    assert (m(c, "rr_k"), m(c, "rr_rd_k"), m(c, "rr_full_k"), m(c, "x_direct")) \
                        == (1, 1, 0, 0), (asked, name, cite, c["m"])
                    assert (m(c, "m2_cmp"), m(c, "m2_hit")) == (1, 1), (name, cite, c["m"])
                    assert a(c, "a_k_rd_ranged_n") == 1, "its cost is charged to the call (M3)"
        for cmd, tool in ((f"cat {sh(path)}", "Bash"), (f'sed -n "1,9p" "{path}"', "Bash"),
                          (f"cat {gate_stubs.bash_spelling(path)}", "Bash"),
                          (f"Get-Content {path}", "PowerShell")):
            s = Seg(cwd=d)
            s.ms("search", {"pattern": "main", "paths": [d], "question": "q"}, "see Main.c:1")
            s.add(tool, {"command": cmd})
            c = calls(s)[0]
            assert (m(c, "rr_k"), m(c, "rr_bs_k"), m(c, "lrr_k")) == (1, 1, 1), (cmd, c["m"])
        s = Seg(cwd=d)
        s.ms("digest", {"paths": [path], "question": "q"}, "see Main.c:1")
        s.read(os.path.join(d, "Src", "Other.c"))
        s.edit(os.path.join(d, "Src", "Main.c"))
        c = calls(s)[0]
        assert (m(c, "rr_k"), m(c, "ed_k"), m(c, "x_direct")) == (0, 1, 1), c["m"]


def tw11_a_located_range_and_an_excerpt_match_the_read_in_any_spelling():
    """T-W11: locate prints a path the one way IgorLM prints paths (hostos.paths.shown) and
    the ledger keeps an excerpted path as the caller gave it; the Read that follows spells
    the file the system's way. It is the located Read (L1), and the excerpt's re-read."""
    from igorlm.hostos import paths as hostpaths
    with tempfile.TemporaryDirectory() as d:
        d, path = _real_tree(d)
        answer = f"1 range in 1 file:\n{hostpaths.shown(path)}:10-40  the parser\n[ms:0123456789ab]"
        for name, spelled in _taken_for(path).items():
            s = Seg(cwd=d)
            pos = s.ms("locate", {"paths": [path], "question": "q", "excerpt": True}, answer)
            s.read(spelled, offset=12, limit=20)
            out = s.classify()
            (c,) = out["calls"]
            assert (m(c, "l1"), m(c, "l2"), m(c, "rr_k")) == (1, 0, 0), (name, c["m"])
            for kept in (path, hostpaths.shown(path), os.path.join("Src", "Main.c"), "Src/Main.c"):
                out = s.classify()
                cl.join_ledger(out["calls"], [_excerpt_row(s, pos, excerpted=[[kept, 10, 40]])])
                x = cl.rollup(cl.bucket_increments(out, DIMS), "variant")
                assert (x["ex_n"], x["ex_rr"]) == (1, 1), (name, kept, x)
            out = s.classify()
            cl.join_ledger(out["calls"], [_excerpt_row(
                s, pos, excerpted=[[os.path.join("Other", "Main.c"), 10, 40]])])
            x = cl.rollup(cl.bucket_increments(out, DIMS), "variant")
            assert (x["ex_n"], x["ex_rr"]) == (1, 0), "another directory's Main.c is no re-read"


def tw12_raw_output_gate_targets_and_grep_citations_in_any_spelling():
    """T-W12: the other places a path in a transcript is matched with one in a call. The
    answer's raw-output file read back is a fallback, never a re-read; the response to a
    gate denial is judged against the denied file; a file read after a sweep is "cited" when
    the search's output named it."""
    from igorlm import gate_kinds as gk
    from igorlm.hostos import paths as hostpaths
    with tempfile.TemporaryDirectory() as d:
        d, path = _real_tree(d)
        raw = os.path.join(d, "raw", "hits1.txt")
        answer = f"summary of hits1.txt\nfull raw output: {hostpaths.shown(raw)}"
        follows = [lambda s: s.read(raw), lambda s: s.bash("tail -50 " + sh(raw)),
                   lambda s: s.bash(f'tail -50 "{raw}"'),
                   lambda s: s.add("PowerShell", {"command": f"Get-Content {raw} -Tail 50"})]
        for k, follow in enumerate(follows):
            s = Seg(cwd=d)
            s.ms("digest", {"paths": [os.path.dirname(raw)], "question": "q"}, answer)
            follow(s)
            c = calls(s)[0]
            assert (m(c, "rr_k"), m(c, "rr_any"), m(c, "fbs_k"), m(c, "fb_rawfile")) == \
                (0, 0, 1, 1), (k, c["m"])
        denial = "PreToolUse:Read hook error: " + gk.read_whole(path, 900, 40, 500, 120)
        for name, spelled in _taken_for(path).items():
            s = Seg(cwd=d)
            s.read(path, result=denial, err=True)
            s.read(spelled, offset=1, limit=40)
            g = total(s.classify()["gate"])
            assert (g["denials"], g["resp:ranged_read"]) == (1, 1), (name, g)
            s = Seg(cwd=d)
            s.bash(f"grep -rn main {sh(d)}/", result=f"{path}:1:int main(void)")
            s.read(spelled)
            t = total(s.classify()["ctrl"])
            assert (t["dgrep_calls"], t["dgrep_loose"], t["dgrep_cited"]) == (1, 1, 1), (name, t)


TESTS = [t10_reread_within_k_and_anywhere,
         rt_41_bare_direct_and_fixits_are_counted_per_day,
         ec_42_a_bare_marker_with_a_reason_word_in_a_comment_is_not_bare,
         rt_42_locate_calls_carry_the_standard_counters_and_keep_l1_l2,
         t_42_the_excerpt_sub_row_counts_a_reread_of_an_excerpted_range,
         t_42b_the_excerpt_reread_window_is_k_and_paths_match_a_relative_ledger_path,
         t_43_the_passthrough_sub_row_counts_calls_and_nets_zero,
         t_44_a_passthrough_reads_no_answer_signals_from_the_commands_output,
         t_44b_a_passthrough_the_harness_called_an_error_stays_an_error,
         ec_42_rows_without_the_new_fields_land_in_the_plain_rows_only,
         t_c19_a_bare_direct_fixit_is_not_a_redirect_and_its_retry_counts_once,
         t_c19b_a_fixit_between_a_redirect_and_the_reply_is_not_the_response,
         t_c16_reason_categories_split_pre_emptive_from_after_a_redirect,
         t_c16b_reason_texts_pool_beyond_the_daily_cap,
         t_a41_insist_is_the_identical_read_after_a_range_denial,
         t_a42_locate_l1_l2_and_located_reads_are_not_rereads,
         ab03_the_evidence_arm_is_a_call_dimension_from_the_joined_row,
         t11_same_message_blocks_are_skipped_but_take_a_slot,
         t12_read_for_edit_and_the_edit_horizon_constant,
         t13_strict_cover_needs_a_cited_basename_of_four_chars,
         t13b_cited_basename_index_equals_a_substring_search,
         t14_bash_rereads_ranged_full_edit_and_error,
         t15_reading_the_calls_own_raw_output_is_a_fallback_not_a_reread,
         t16_cited_line_hit_on_the_first_reread,
         t17_reread_cost_is_charged_once_to_the_nearest_covering_call,
         t18_strict_fallback_categories,
         t19_requery_strict_and_loose,
         t20_exclusive_outcome_precedence,
         t21_errors_and_missing_results_leave_the_rate_denominators,
         t22_origin_forced_within_three_positions_of_a_denial,
         t23_gate_response_classes,
         t24_direct_after_a_redirect_or_pre_emptive,
         t25_sweeps_and_read_controls,
         t26_flagged_vs_no_flag_calls,
         t27_doctrine_fit_and_question_style,
         t28_intake_by_category,
         ps02_powershell_calls_are_counted_with_the_bash_ones,
         t29_timestamp_join_window_note_greedy_used_and_skew,
         t30_exact_call_id_join_wins_and_others_fall_back,
         t31_net_avoided_arithmetic,
         t32_join_health_ledger_side_and_unlogged_errors,
         t33_buckets_are_additive_and_rates_come_back_from_counters,
         t33b_error_signatures_pool_beyond_twenty_per_tool_per_day,
         t29b_malformed_ledger_rows_window_and_identity,
         t21b_a_non_string_tool_use_id_does_not_raise,
         t33c_indexed_scans_equal_the_direct_scans,
         t33d_classification_scales_near_linearly,
         t33e_whole_tree_calls_scale_near_linearly,
         fs12_intake_keys_gain_agent_and_briefed_and_old_keys_read_unknown_pre,
         rt2_m15_intake_totals_per_category_survive_the_dim_append,
         t_5_01_ok_reads_are_banded_by_span_and_split_by_edited_later,
         t_5_02_band_edges_are_60_61_120_121,
         t_5_03_the_footer_arm_comes_from_the_joined_row_and_either_tag_joins,
         t_5_04_exposure_counters_span_result_to_the_next_calls_message,
         t_5_05_exposure_counters_add_up_in_the_footer_family,
         tw10_a_reread_in_any_spelling_is_a_reread_of_the_answered_file,
         tw11_a_located_range_and_an_excerpt_match_the_read_in_any_spelling,
         tw12_raw_output_gate_targets_and_grep_citations_in_any_spelling]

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
