#!/usr/bin/env python3
"""Tests for igorlm/narrow.py — locate's pre-narrowing of a large input to keyword windows.

feature_offset_gaps_round2 Phase 1 (Task 1.1). Over 40,000 chars, locate feeds the fast model
the windows around the question's keywords instead of whole files. Pinned here:

  T-1.1  keywords: identifiers, quoted strings, CamelCase and snake_case parts, stop words
         dropped, at most 12, longest first,
  T-1.2  windows: ±30 lines around each hit line, merged when they overlap or touch, every
         line keeping its TRUE line number in the rendered feed,
  T-1.3  selection: the rendered feed fits the budget, windows with more (and rarer)
         distinct keywords first,
  EC-1.1 an empty question, a question of stop words only, or no hit: None (the caller
         feeds whole files),
  EC-1.2 a 4 MB input is scanned once, in seconds.

Real strings and real temp files as input data. Nothing is mocked.

Run: python3 tests/test_narrow.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import narrow  # noqa: E402


def filler(n, width=50):
    """`n` lines of text no question below names."""
    return [f"{i:06d} " + "z" * (width - 7) for i in range(1, n + 1)]


def t1_1_keywords_identifiers_quotes_parts_and_stop_words():
    """T-1.1 (FR-1.1)."""
    kws = narrow.keywords('where is run_and_digest defined in WindowLines, and what does '
                          '"pass-through size" mean?')
    assert "run_and_digest" in kws and "windowlines" in kws, kws
    assert "pass-through size" in kws, "a quoted string is one keyword"
    for part in ("digest", "window", "run"):
        assert part in kws, (part, kws)
    for stop in ("where", "defined", "and", "what", "does", "the", "is", "in"):
        assert stop not in kws, (stop, kws)
    assert kws == sorted(kws, key=len, reverse=True), "longest first"
    assert len(set(kws)) == len(kws), "no duplicate"
    assert narrow.keywords("`_verify` in HTTPServer")[:2] == ["httpserver", "_verify"], \
        narrow.keywords("`_verify` in HTTPServer")
    assert "verify" in narrow.keywords("`_verify`") and "server" in narrow.keywords("HTTPServer")
    many = narrow.keywords(" ".join(f"identifier_{i:02d}x" for i in range(20)))
    assert len(many) == narrow.MAX_KEYWORDS == 12, many
    assert "it" not in narrow.keywords("it ab xy") and narrow.keywords("it ab xy") == [], \
        "under 3 chars is not a keyword"


def ec1_1_no_keyword_or_no_hit_is_none():
    """EC-1.1: nothing to narrow on means None, so the caller feeds whole files."""
    files = [("/w/a.py", filler(2_000))]
    assert narrow.keywords("") == [] and narrow.keywords("where is the code?") == []
    assert narrow.plan(files, "", 40_000) is None
    assert narrow.plan(files, "where is the function defined?", 40_000) is None
    assert narrow.plan(files, "where is frobnicate_widget?", 40_000) is None, "no hit"
    lines = filler(2_000)
    lines[999] = "def frobnicate_widget():"
    assert narrow.plan([("/w/a.py", lines)], "frobnicate_widget", 0) is None, "no budget"


def t1_2_windows_merge_and_keep_true_line_numbers():
    """T-1.2 (FR-1.2): ±30 around each hit, overlapping or adjacent windows merged, the
    rendered feed numbered with the file's own line numbers and the gaps named."""
    lines = filler(3_000)
    for n in (100, 140, 2_900):                      # 100 and 140: windows 70-130, 110-170
        lines[n - 1] = f"call frobnicate_widget() at {n}"
    got = narrow.plan([("/w/big.py", lines)], "where is frobnicate_widget called?", 40_000)
    assert got is not None and got.windows == 2, got and got.windows
    assert got.content.split("\n")[0] == \
        "=== FILE: /w/big.py (lines shown: 70-170, 2870-2930 of 3000) ===", got.content[:120]
    assert "... lines 1-69 omitted ..." in got.content
    assert "... lines 171-2869 omitted ..." in got.content
    assert "... lines 2931-3000 omitted ..." in got.content
    assert f"2900\t{lines[2899]}" in got.content and f"70\t{lines[69]}" in got.content
    shown, total = got.fed["/w/big.py"]
    assert total == 3_000 and sorted(shown) == list(range(70, 171)) + list(range(2870, 2931))
    assert all(shown[n] == lines[n - 1] for n in shown), "the fed text is the file's own"
    touching = filler(400)
    touching[99], touching[160] = "frobnicate_widget", "frobnicate_widget"   # 70-130, 131-191
    got = narrow.plan([("/w/t.py", touching)], "frobnicate_widget", 40_000)
    assert got.windows == 1 and "lines shown: 70-191 of 400" in got.content, got.content[:90]
    edge = filler(50)
    edge[0] = "frobnicate_widget"
    got = narrow.plan([("/w/e.py", edge)], "frobnicate_widget", 40_000)
    assert "lines shown: 1-31 of 50" in got.content and "lines 32-50 omitted" in got.content


def t1_3_selection_fits_the_budget_and_ranks_by_distinct_keywords():
    """T-1.3 (FR-1.2): best-first by distinct keywords; the rendered feed never exceeds the
    budget; a file with no window shown is named, not fed."""
    lines = filler(6_000)
    for n in range(200, 6_000, 400):                 # 15 one-keyword windows
        lines[n - 1] = "alpha_token here"
    lines[3_101 - 1] = "alpha_token and beta_token and gamma_token"     # three distinct
    other = filler(500)
    budget = 9_000
    got = narrow.plan([("/w/a.py", lines), ("/w/none.py", other)],
                      "alpha_token beta_token gamma_token", budget)
    assert got is not None and len(got.content) <= budget, len(got.content)
    assert "3101\talpha_token and beta_token" in got.content, "the three-keyword window first"
    assert got.windows < 15, "the budget cut the one-keyword windows"
    assert got.missed == ["/w/none.py"] and "/w/none.py" not in got.fed, got.missed
    for b in (500, 2_000, 5_000, 20_000):
        small = narrow.plan([("/w/a.py", lines)], "alpha_token beta_token gamma_token", b)
        assert small is None or len(small.content) <= b, (b, small and len(small.content))
    rare = filler(4_000)
    for n in range(100, 4_000, 100):                 # `common` on 39 lines, `zebra` once,
        rare[n - 1] = "common"                       # each window holding one keyword
    rare[2_050 - 1] = "zebra"
    got = narrow.plan([("/w/r.py", rare)], "zebra common", 4_000)
    assert got.windows == 1 and "2050\tzebra" in got.content, \
        "on a tie in distinct keywords the rarer keyword ranks first"


def ec1_2_a_4mb_input_is_scanned_once_in_seconds():
    """EC-1.2: a 4 MB file is scanned once (the count is the input's own size) and fast."""
    lines = filler(80_000, width=52)                 # 80,000 x 53 chars = 4.24 MB
    lines[71_234] = "class NeedleInTheHaystack:"
    t0 = time.monotonic()
    got = narrow.plan([("/w/huge.log", lines)],
                      "where is NeedleInTheHaystack, near the haystack needle?", 40_000)
    took = time.monotonic() - t0
    assert got is not None and "71235\tclass NeedleInTheHaystack:" in got.content
    assert got.scanned_chars == sum(len(x) + 1 for x in lines), got.scanned_chars
    assert took < 10, f"{took:.1f} s for a 4 MB scan"


def t1_2b_render_is_pure_and_names_every_gap():
    """render: the header lists the shown spans and the total, gaps are named."""
    lines = [f"l{i}" for i in range(1, 11)]
    out = narrow.render("/p/x.c", 10, [(2, 3), (6, 6)], lines)
    assert out.split("\n") == ["=== FILE: /p/x.c (lines shown: 2-3, 6 of 10) ===",
                               "... line 1 omitted ...", "2\tl2", "3\tl3",
                               "... lines 4-5 omitted ...", "6\tl6",
                               "... lines 7-10 omitted ..."], out


TESTS = [t1_1_keywords_identifiers_quotes_parts_and_stop_words,
         ec1_1_no_keyword_or_no_hit_is_none,
         t1_2_windows_merge_and_keep_true_line_numbers,
         t1_3_selection_fits_the_budget_and_ranks_by_distinct_keywords,
         ec1_2_a_4mb_input_is_scanned_once_in_seconds,
         t1_2b_render_is_pure_and_names_every_gap]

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
