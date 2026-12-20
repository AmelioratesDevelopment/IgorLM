#!/usr/bin/env python3
"""Tests for igorlm/locate.py — locate's pure pipeline: parse, verify, shape, render.

The local model names ranges; this module keeps only the ones the evidence verifier finds
in the exact lines the model was fed, pads, merges and caps them, and renders the answer
Claude reads. Pinned (feature_igorlm_share_boost Phase A):

  T-A10 render: a one-line header, then `path:a-b  label` lines, no prose, ≤ 250 tokens for
        8 hits,
  T-A11 parse: labels after any separator, ≤ 10 words, code stripped, list markers ignored,
  T-A12 verify against MemoryLines built from real files: not fed, past EOF, invalid range
        and an ambiguous basename are each dropped and counted,
  T-A13 shape: ±2 padding clamped to the file, overlapping or adjacent ranges merged,
        `wide` over 80 lines, capped at max_hits after merging,
  EC-A14..A16, EC-A18, and the honest avoided-token arithmetic (FR-6);
  feature_offset_gaps_round2 Phase 1: T-1.4 verification, padding and range chars over
        keyword windows (WindowLines), T-1.6 the verbatim excerpt and its caps.

  T-W1  (the Windows port) a range names the fed file as it was given, as IgorLM prints it,
        or by its name; the hit keeps the fed path (the journal's key) and every printed
        line carries the one printed spelling, which parses and verifies again.

Real files and literal model answers as input data. Nothing is mocked.

Run: python3 tests/test_locate.py
"""
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import answer_signals as sig  # noqa: E402
from igorlm import evidence  # noqa: E402
from igorlm import locate  # noqa: E402
from igorlm.hostos import paths as hostpaths  # noqa: E402

LINE_RE = re.compile(r"^/\S+:\d+-\d+  \S.*$")


def fed_of(paths_lines):
    """MemoryLines input as server._gather builds it: {path: (lines, total)}."""
    return {p: (list(ls), len(ls)) for p, ls in paths_lines.items()}


def source_lines(n):
    return [f"line {i} of the file" for i in range(1, n + 1)]


def t_a10_render_is_a_header_and_range_lines_only():
    """T-A10 (FR-1)."""
    path = "/home/u/proj/igorlm/server.py"
    hits = [locate.Hit(path, 10 * i + 1, 10 * i + 9, "the eight word label for this one range",
                       False) for i in range(8)]
    out = locate.render(hits, dropped=0, n_files=1)
    rows = out.split("\n")
    assert len(rows) == 9, rows
    assert "offset" in rows[0] and "limit" in rows[0], rows[0]
    for row in rows[1:]:
        assert LINE_RE.match(row), row
    assert len(out) / 4 <= 250, f"{len(out) / 4:.0f} tokens for 8 hits"
    wide = locate.render([locate.Hit(path, 1, 90, "big block", True)], 2, 3)
    assert wide.split("\n")[1] == f"{path}:1-90  big block (wide)", wide
    assert "2 cited ranges dropped" in wide.split("\n")[-1], wide


def t_a11_parse_labels_separators_and_code():
    """T-A11 (FR-1): one range per line, its label from the rest of the line."""
    text = "\n".join([
        "Here are the ranges:",
        "/a/x.py:10-20 — parses the config",
        "- `/a/x.py:30-40` - builds `def f(x):` the request",
        "2. /a/y.py:7 single line",
        "/a/z.py:5–9: " + " ".join(f"w{i}" for i in range(15)),
        "/a/q.py lines 50-60 a sentence form",
    ])
    got = [(s.path, s.start, s.end, label) for s, label in locate.parse(text)]
    assert got[0] == ("/a/x.py", 10, 20, "parses the config"), got[0]
    assert got[1] == ("/a/x.py", 30, 40, "builds def f x the request"), got[1]
    assert got[2] == ("/a/y.py", 7, 7, "single line"), got[2]
    assert got[3][3] == " ".join(f"w{i}" for i in range(10)), got[3]
    assert got[4][:3] == ("/a/q.py", 50, 60), got[4]
    assert len(got) == 5, got
    assert locate.parse("NONE") == [] and locate.parse("  none.\n") == []


def t_a12_verify_drops_and_counts_what_the_model_was_not_fed():
    """T-A12 / EC-A14 (FR-2): only ranges inside the fed lines survive."""
    with tempfile.TemporaryDirectory() as d:
        x, ua, ub = (os.path.join(d, n) for n in ("x.py", "a/util.py", "b/util.py"))
        fed = fed_of({x: source_lines(100), ua: source_lines(10), ub: source_lines(10)})
        text = "\n".join([f"{x}:1-5 good one", "x.py:20-30 by basename",
                          "/elsewhere/other.py:1-2 not fed", f"{x}:500-510 past the end",
                          f"{x}:120-80 reversed", "util.py:1-2 ambiguous basename"])
        kept, dropped = locate.verify(locate.parse(text), evidence.MemoryLines(fed))
        assert [(k.path, k.start, k.end) for k in kept] == [(x, 1, 5), (x, 20, 30)], kept
        assert dropped == 4, dropped


def t_a12b_a_partial_input_verifies_only_the_shown_part():
    """EC-A16: a file cut by the input cap verifies only inside the lines shown."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "big.c")
        fed = {p: (source_lines(50), None)}
        kept, dropped = locate.verify(locate.parse(f"{p}:10-20 a\n{p}:60-70 b"),
                                      evidence.MemoryLines(fed))
        assert [(k.start, k.end) for k in kept] == [(10, 20)] and dropped == 1, (kept, dropped)


def t_a13_shape_pads_merges_marks_wide_and_caps():
    """T-A13 / EC-A15 (FR-3)."""
    P = locate.Kept
    totals = {"/a": 100, "/b": 300}
    hits = locate.shape([P("/a", 1, 5, "top"), P("/a", 98, 100, "end")], totals, 8)
    assert [(h.start, h.end) for h in hits] == [(1, 7), (96, 100)], hits
    hits = locate.shape([P("/a", 10, 20, "one"), P("/a", 21, 30, "two"),
                         P("/b", 10, 20, "other file")], totals, 8)
    assert [(h.path, h.start, h.end, h.label) for h in hits] == [
        ("/a", 8, 32, "one"), ("/b", 8, 22, "other file")], hits
    hits = locate.shape([P("/a", 10, 20, "one"), P("/a", 25, 30, "adjacent")], totals, 8)
    assert [(h.start, h.end) for h in hits] == [(8, 32)], "adjacent after padding merges"
    hits = locate.shape([P("/b", 10, 100, "big")], totals, 8)
    assert hits[0].wide and (hits[0].start, hits[0].end) == (8, 102), hits
    assert not locate.shape([P("/b", 10, 80, "fits")], totals, 8)[0].wide, "75 lines"
    many = [P("/b", 10 * i + 1, 10 * i + 2, f"r{i}") for i in range(30)]
    hits = locate.shape(many, totals, 8)
    assert len(hits) == 8 and hits[0].label == "r0", hits
    assert locate.shape(many, totals, 3)[2].label == "r2"


def ec_a18_none_renders_one_line_and_no_hits():
    """EC-A18 / FR-5: NONE, or nothing verified, is one 'nothing located' line, not an error."""
    out = locate.render([], dropped=0, n_files=3)
    assert out.startswith("nothing located in 3 files") and "\n" not in out, out
    assert "digest" in out and "IGORLM ERROR" not in out, out
    out = locate.render([], dropped=2, n_files=1)
    assert out.startswith("nothing located in 1 file ") and "2 cited ranges dropped" in out


def t_a13b_honest_avoided_tokens():
    """FR-6: (fed chars - located-range chars - returned chars) / 4, and the located
    ranges' chars come from the fed lines."""
    fed = {"/a": (["x" * 9] * 100, 100)}
    hits = [locate.Hit("/a", 1, 10, "l", False), locate.Hit("/a", 51, 60, "m", False)]
    assert locate.range_chars(hits, fed) == 200, locate.range_chars(hits, fed)
    assert locate.avoided(10_000, 200, 400) == (10_000 - 200 - 400) // 4
    assert locate.avoided(100, 200, 400) < 0, "signed, like every ledger row"


def t_a10b_the_prompt_is_short_and_format_only():
    """A.3: the system prompt asks for path:START-END lines, the cap, and NONE."""
    prompt = locate.system_prompt(5)
    assert "START-END" in prompt and "NONE" in prompt and "5" in prompt, prompt
    assert len(prompt) < 1500, len(prompt)


def sparse_fed(path, spans, total):
    """WindowLines input as the narrowed gather builds it: {path: ({line: text}, total)}."""
    return {path: ({n: f"line {n} of the file" for lo, hi in spans for n in range(lo, hi + 1)},
                   total)}


def t_1_4d_sparse_answer_verifies_each_span_and_pads_inside_its_window():
    """T-1.4 (FR-1.4, NFR-1.2; feature_offset_gaps_round2): over keyword windows, a range
    straddling a gap is dropped and counted, a range in a later window still verifies (one
    span per verdict, so a hole before it cannot drop it), padding never reaches an unshown
    line, and range_chars counts shown lines only."""
    p = "/w/big.py"
    fed = sparse_fed(p, [(70, 130), (2870, 2930)], 3000)
    got = locate.answer(f"{p}:2899-2905 the function\n{p}:125-140 straddles the gap\n"
                        f"{p}:71-72 top edge\n{p}:2929-2930 bottom edge", fed, 8)
    assert [(h.start, h.end) for h in got.hits] == [(2897, 2907), (70, 74), (2927, 2930)], \
        got.hits
    assert "(1 cited range dropped: not in the lines read)" in got.text, got.text
    assert got.read_chars == sum(len(f"line {n} of the file") + 1 for n in
                                 [*range(2897, 2908), *range(70, 75), *range(2927, 2931)])
    assert locate.range_chars([locate.Hit(p, 128, 135, "x", False)], fed) == \
        sum(len(f"line {n} of the file") + 1 for n in (128, 129, 130)), "shown lines only"


def t_1_6b_excerpt_is_verbatim_capped_and_names_the_read():
    """T-1.6 (FR-1.5): the hits in answer order, verbatim from the fed lines behind an
    `N<TAB>` gutter, inside the evidence fence (so every answer signal reads around it), at
    most 40 lines; the hit the cap cuts names the Read that finishes it."""
    p = "/w/a.py"
    source = [f"def line_{i}(): return {i}" for i in range(1, 301)]
    fed = {p: (source, 300)}
    got = locate.answer(f"{p}:100-160 second\n{p}:10-14 first", fed, 8, excerpt=True)
    rows = got.text.split("\n")
    assert rows[0].startswith("2 ranges in 1 file") and "excerpt" in rows[0], rows[0]
    gutter = [r for r in rows if re.match(r"^\d+\t", r)]
    assert len(gutter) == evidence.BLOCK_LINES == 40, len(gutter)
    assert gutter[0] == f"98\t{source[97]}" and "8\tdef line_8(): return 8" not in rows, \
        "answer order: the first-named hit is excerpted first"
    assert got.excerpted == [(p, 98, 137)], got.excerpted
    assert any("offset=138" in r and "limit=25" in r for r in rows), rows[-4:]
    assert "── evidence: excerpt (verbatim, from the file) ──" in rows and \
        rows[-1] == evidence.CLOSE, rows[-3:]
    assert sig.answer_body(got.text) == got.text.split("\n\n── evidence")[0], \
        "the excerpt is a fenced block every answer signal strips"
    assert got.excerpt_chars == len(got.text) - len(sig.answer_body(got.text))
    assert got.read_chars == sum(len(source[n - 1]) + 1 for n in
                                 [*range(138, 163), *range(8, 17)]), got.read_chars
    wide = {p: (["w" * 200] * 50, 50)}
    got = locate.answer(f"{p}:5-30 long lines", wide, 8, excerpt=True)
    body = got.text.split(evidence.CLOSE)[0]
    verbatim = [r for r in body.split("\n") if re.match(r"^\d+\t", r)]
    assert sum(len(r) + 1 for r in verbatim) <= evidence.BLOCK_CHARS, "the char cap holds"
    assert verbatim and all(r.endswith("w" * 200) for r in verbatim), "never clipped"
    assert got.excerpted == [(p, 3, 2 + len(verbatim))], got.excerpted


def t_1_6c_excerpt_off_says_how_to_get_the_text():
    """FR-1.5: without excerpt the header names excerpt=True; nothing is appended and
    everything located is still to be read."""
    p = "/w/a.py"
    fed = {p: ([f"x{i}" for i in range(1, 101)], 100)}
    got = locate.answer(f"{p}:10-14 one", fed, 8)
    assert "or call again with excerpt=True for the text" in got.text.split("\n")[0], got.text
    assert "── evidence" not in got.text and got.excerpted == [] and got.excerpt_chars == 0
    assert got.read_chars == locate.range_chars(got.hits, fed)
    none = locate.answer("NONE", fed, 8, excerpt=True)
    assert none.hits == [] and none.excerpted == [] and "── evidence" not in none.text


def t_w1_a_range_names_the_fed_file_in_any_spelling_and_prints_one():
    """T-W1: on Windows the fed path is `C:\\dir\\app.py` and the printed one `C:/dir/app.py`;
    on Linux both are the path itself. The same assertions hold on both."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(os.path.realpath(d), "src", "app.py")
        shown = hostpaths.shown(path)
        fed = fed_of({path: source_lines(40)})
        text = (f"{path}:10-12 — as given\n{shown}:20-22 — as printed\n"
                "app.py:30-31 by name\nsrc/app.py:38 by its tail")
        got = locate.answer(text, fed, max_hits=8, excerpt=True)
        assert [h.path for h in got.hits] == [path] * 4, "a hit keeps the fed path"
        rows = got.text.split("\n")
        assert rows[1:5] == [f"{shown}:8-14  as given", f"{shown}:18-24  as printed",
                             f"{shown}:28-33  by name", f"{shown}:36-40  by its tail"], rows[:6]
        assert f"\n✓ {shown}:8-14\n8\tline 8 of the file\n" in got.text, got.text
        assert got.excerpted[0] == (path, 8, 14), got.excerpted
        kept, dropped = locate.verify(locate.parse("\n".join(rows[1:5])),
                                      evidence.MemoryLines(fed))
        assert dropped == 0 and [(k.path, k.start, k.end) for k in kept] == \
            [(path, 8, 14), (path, 18, 24), (path, 28, 33), (path, 36, 40)], kept
        capped = locate.excerpt_block(got.hits, fed, max_lines=3)[0]
        assert f"— Read {shown} offset=11 limit=4 for the rest of {shown}:8-14" in capped, capped


TESTS = [t_w1_a_range_names_the_fed_file_in_any_spelling_and_prints_one,
         t_a10_render_is_a_header_and_range_lines_only, t_a11_parse_labels_separators_and_code,
         t_1_4d_sparse_answer_verifies_each_span_and_pads_inside_its_window,
         t_1_6b_excerpt_is_verbatim_capped_and_names_the_read,
         t_1_6c_excerpt_off_says_how_to_get_the_text,
         t_a12_verify_drops_and_counts_what_the_model_was_not_fed,
         t_a12b_a_partial_input_verifies_only_the_shown_part,
         t_a13_shape_pads_merges_marks_wide_and_caps, ec_a18_none_renders_one_line_and_no_hits,
         t_a13b_honest_avoided_tokens, t_a10b_the_prompt_is_short_and_format_only]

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
