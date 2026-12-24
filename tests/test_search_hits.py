#!/usr/bin/env python3
"""Tests for search_hits: the grep-like hits block search returns (feature_search_output).

search used to answer in prose about a few hits the model chose, so Claude grepped again for
the counts and line lists grep would have given it. The server now builds that listing
itself, mechanically, from the FULL raw output: per-file counts, line numbers, verbatim hit
lines, `no hits:` for searched paths that matched nothing. Pinned here, phase 1 of the plan:

  * the parser on real ripgrep and GNU grep output, including file names that look like
    markers (`x-1-y.c`, `we:ird.txt`) and a file `x` that is a prefix of `x-1-y.c`
    (so_t01, so_t02), zero-hit targets and overlapping targets (so_t03),
  * the renderer's order, caps, clipping and the one loud capped line (so_t04), log files
    (so_t05), citation marks and the `unverified` lines (so_t06), the raw-verbatim fallback
    (so_t07), unparsed lines and the parse cap (so_t08), the fence the answer signals strip
    (so_t09), the edge cases EC-04, EC-11 and EC-15, and the env knobs,
  * paths as the system compares them (so_w01..so_w04): a citation names its file in every
    spelling the file system itself takes for that file (asked of real files: another letter
    case, the other separator) and in no other; a target given in two spellings counts each
    hit once; the top of a tree is listed as the top, never as the working directory; files
    that share no directory are listed whole.

No doubles: ripgrep (when installed) and GNU grep run on real temp trees; the renderer's
inputs are literal data. Stdlib only, so this runs on the system python3.

The same assertions hold on Linux and on Windows. The engines are found and given their
targets as search itself does it (hosttools.find and slashed: on Windows the grep Git for
Windows installs, and `C:/dir`), a raw output written by hand names its paths as an engine
prints them (`raw_name`), and a path the block prints is compared in the one spelling IgorLM
prints (hostpaths.shown). The fixture's `we:ird.txt` exists only where a file name may hold
a colon (COLON_NAMES: not on Windows), and the expected counts follow the fixture.

Run: python3 tests/test_search_hits.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench_fixture as fx  # noqa: E402
from igorlm import answer_signals as sig  # noqa: E402
from igorlm import search_hits as sh  # noqa: E402
from igorlm.hostos import paths as hostpaths  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402

GREP = hosttools.find("grep") or "/usr/bin/grep"
RG = shutil.which("rg")
raw_name = hosttools.slashed        # a path as an engine prints it in its raw output
shown = hostpaths.shown             # a path as the block prints it
TOP = os.path.abspath(os.sep)       # the root an absolute path starts at: `/`, or `C:\`


def _keeps_colon_names():
    """Whether a file may be named `we:ird.txt` here (on Windows the colon would open a
    stream of the file `we` instead)."""
    with tempfile.TemporaryDirectory() as d:
        try:
            with open(os.path.join(d, "we:ird.txt"), "w", encoding="utf-8"):
                pass
        except OSError:
            return False
        return os.listdir(d) == ["we:ird.txt"]


COLON_NAMES = _keeps_colon_names()
MODE = sh.describe_mode(regex=True, ignore_case=False, ignores_honoured=False)
MODE_TEXT = "regex · case-sensitive · hidden and .gitignored files searched"
CAPPED_TAIL = "; every hit is in the raw hits file"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(text)
    return path


def fixture(d):
    """The parser fixture under d/a; d/nohits and d/f.c have no hit."""
    a = os.path.join(d, "a")
    write(os.path.join(a, "x"), "needle\n")                    # a prefix of x-1-y.c
    write(os.path.join(a, "x-1-y.c"), "a\nneedle\nb\n")
    if COLON_NAMES:
        write(os.path.join(a, "we:ird.txt"), "needle\n")
    write(os.path.join(a, "g.c"), "l1\nneedle a\nl3\nl4\nl5\nl6\nneedle b\nl8\n")
    write(os.path.join(a, "sub", "dup.c"), "needle\nneedle\n")
    write(os.path.join(a, "crlf.txt"), "needle\r\n")
    write(os.path.join(d, "nohits", "q.txt"), "hay\n")
    write(os.path.join(d, "f.c"), "hay\n")
    return a


def expected_shape(a):
    j = lambda *p: os.path.normpath(os.path.join(a, *p))
    want = {j("x"): ({1: "needle"}, {}),
            j("x-1-y.c"): ({2: "needle"}, {1: "a", 3: "b"}),
            j("we:ird.txt"): ({1: "needle"}, {}),
            j("g.c"): ({2: "needle a", 7: "needle b"}, {1: "l1", 3: "l3", 6: "l6", 8: "l8"}),
            j("sub", "dup.c"): ({1: "needle", 2: "needle"}, {}),
            j("crlf.txt"): ({1: "needle"}, {})}
    if not COLON_NAMES:
        del want[j("we:ird.txt")]
    return want


# The fixture's hit files and hit lines: 6 and 8, one less of each without `we:ird.txt`.
N_FILES, N_HITS = (6, 8) if COLON_NAMES else (5, 7)


def shape(hits):
    return {key: (dict(fh.hits), dict(fh.context)) for key, fh in hits.files.items()}


def run_engine(cmd, raw):
    with open(raw, "wb") as sink:
        r = subprocess.run(cmd, stdout=sink, stderr=subprocess.PIPE, timeout=60,
                           env=hosttools.unix_env())
    assert r.returncode in (0, 1), (cmd, r.returncode, r.stderr)
    return raw


def grep_raw(targets, raw, context=1, pattern="needle"):
    return run_engine([GREP, "-rnH", f"-C{context}", "-E", "-e", pattern, "--",
                       *map(raw_name, targets)], raw)


def rg_raw(targets, raw, context=1, pattern="needle"):
    return run_engine([RG, "-n", "-H", "--no-heading", "--color", "never", f"-C{context}",
                       *hosttools.RIPGREP_ARGS,
                       "--no-ignore", "--hidden", "--glob", "!.git/", "-e", pattern, "--",
                       *map(raw_name, targets)], raw)


def read_text(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def hits_of(files, zero=(), n_targets=1, unparsed=0, raw_text=None):
    """A Hits value built by hand: {path: ({hit line: text}, {context line: text})}."""
    out = {}
    for path, (hit, ctx) in files.items():
        fh = sh.FileHits(path)
        fh.hits.update(hit)
        fh.context.update(ctx)
        out[os.path.normpath(path)] = fh
    return sh.Hits(out, list(zero), n_targets, unparsed, 0, 0, raw_text)


def spans(text):
    return sig.cited_spans(text)[0]


def block(*lines):
    return "\n\n" + "\n".join(lines)


# ---- the parser (Task 1.2) ----------------------------------------------------------------
def so_t01_ripgrep_output_parses_to_the_exact_structure():
    """T-01 (FR-2, EC-01): counts, hit vs context, `--` separators skipped, and the files
    `x-1-y.c` and `we:ird.txt` parse to their real paths (the longest existing prefix wins
    over the file `x`). A SKIP line, never a pass, on a machine without ripgrep."""
    if not RG:
        raise fx.Skip("no ripgrep (rg) on this machine, and this test parses its real "
                      "output; so_t02 proves the same structure from grep's")
    with tempfile.TemporaryDirectory() as d:
        a = fixture(d)
        hits = sh.parse(rg_raw([a], os.path.join(d, "raw.out")), [a])
        assert shape(hits) == expected_shape(a), shape(hits)
        assert hits.unparsed == 0 and hits.total == N_HITS, (hits.unparsed, hits.total)


def so_t02_grep_output_parses_to_the_same_structure():
    """T-02 (FR-2, NFR-6, EC-11, EC-13): the grep fallback gives the structure T-01 gives;
    a CRLF line's `\\r` is not part of its text."""
    with tempfile.TemporaryDirectory() as d:
        a = fixture(d)
        raw = grep_raw([a], os.path.join(d, "raw.out"))
        assert "\n--\n" in read_text(raw), "the fixture must exercise the -- separator"
        hits = sh.parse(raw, [a])
        assert shape(hits) == expected_shape(a), shape(hits)
        assert hits.unparsed == 0 and hits.total == N_HITS and len(hits.files) == N_FILES, hits
        assert hits.raw_bytes == os.path.getsize(raw) == hits.parsed_bytes


def so_t03_zero_hit_targets_and_overlapping_targets():
    """T-03 (FR-5, FR-2, EC-10): targets [d/a, d/nohits, d/f.c] with hits only under d/a
    give zero-hit [d/nohits, d/f.c] and a `no hits:` line; one target gives no such line; a
    directory and a file inside it, both as targets, count each hit once."""
    with tempfile.TemporaryDirectory() as d:
        a = fixture(d)
        nohits, fc = os.path.join(d, "nohits"), os.path.join(d, "f.c")
        targets = [a, nohits, fc]
        hits = sh.parse(grep_raw(targets, os.path.join(d, "raw.out")), targets)
        assert hits.zero_targets == [nohits, fc] and hits.n_targets == 3, hits.zero_targets
        text = sh.render(hits, mode=MODE).text
        assert f"\nno hits: {shown(nohits)}; {shown(fc)}\n" in text, text
        many = [os.path.join(d, "nohits", f"z{i}") for i in range(10)]
        wide = hits_of({os.path.join(a, "x"): ({1: "needle"}, {})}, zero=many, n_targets=11)
        text = sh.render(wide, mode=MODE).text
        assert "\nno hits: " + "; ".join(map(shown, many[:8])) + "; +2 more paths\n" in text, \
            text
        one = sh.parse(grep_raw([a], os.path.join(d, "one.out")), [a])
        assert one.zero_targets == [] and "no hits:" not in sh.render(one, mode=MODE).text
        g = os.path.join(a, "g.c")
        both = sh.parse(grep_raw([a, g], os.path.join(d, "both.out")), [a, g])
        assert shape(both) == expected_shape(a) and both.total == N_HITS, shape(both)
        assert both.zero_targets == []


# ---- the renderer (Task 1.3) -------------------------------------------------------------
def so_t04_order_caps_clipping_and_the_capped_line():
    """T-04 (FR-3, FR-4): cited files first, then by count, then by path; at most 5 lines a
    file, then `+N more`; 15 numbers, then `unlisted`; 20 files, then `+K more files`; the
    block within its chars; a 1,000-char line clipped at 160; and the capped line present
    exactly when something was left out."""
    h = hits_of({"b/big.c": ({1: "x1", 2: "x2", 3: "x3"}, {}), "a/small.c": ({9: "y"}, {}),
                 "c/mid.c": ({4: "z4", 5: "z5"}, {})})
    out = sh.render(h, spans("see small.c:9"), mode=MODE)
    assert out.text == block(f"── hits: 6 in 3 files · {MODE_TEXT} ──",
                             "a/small.c (1)", "* 9: y",
                             "b/big.c (3)", "  1: x1", "  2: x2", "  3: x3",
                             "c/mid.c (2)", "  4: z4", "  5: z5", sh.CLOSE), out.text
    assert out.stats == {"hits_total": 6, "hit_files": 3, "block_chars": len(out.text),
                         "hits_cited": 1, "hits_unverified": 0}, out.stats
    assert out.foreign == []
    eight = hits_of({"a.c": ({n: f"l{n}" for n in range(1, 9)}, {})})
    assert sh.render(eight, mode=MODE).text == block(
        f"── hits: 8 in 1 file · {MODE_TEXT} ──", "a.c (8)",
        *(f"  {n}: l{n}" for n in range(1, 6)), "  +3 more: 6 7 8",
        "⚠ hit listing capped: 5 of 8 hit lines shown" + CAPPED_TAIL, sh.CLOSE)
    thirty = hits_of({"a.c": ({n: f"l{n}" for n in range(1, 31)}, {})})
    assert sh.render(thirty, mode=MODE, verbatim=False).text == block(
        f"── hits: 30 in 1 file · {MODE_TEXT} ──", "a.c (30)",
        "  lines: " + " ".join(map(str, range(1, 16))) + " (+15 unlisted)",
        "⚠ hit listing capped: 15 of 30 line numbers listed" + CAPPED_TAIL, sh.CLOSE)
    none = sh.render(thirty, mode=MODE, verbatim=False, caps=sh.Caps(numbers=0)).text
    assert "\na.c (30)\n  lines (30 not listed)\n" in none, none
    text = sh.render(thirty, mode=MODE).text
    assert "\n  +25 more: " + " ".join(map(str, range(6, 21))) + " (+10 unlisted)\n" in text
    assert ("⚠ hit listing capped: 5 of 30 hit lines shown, 20 of 30 line numbers listed"
            + CAPPED_TAIL) in text, text
    many = hits_of({f"d/f{i:02d}.c": ({1: "t"}, {}) for i in reversed(range(25))})
    text = sh.render(many, mode=MODE).text
    assert text.count("\n  1: t") == 20 and "\nd/f19.c (1)\n" in text and "d/f20.c (1)\n" \
        not in text, text
    assert ("\n+5 more files (5 hits): d/f20.c (1), d/f21.c (1), d/f22.c (1), d/f23.c (1), "
            "d/f24.c (1)\n") in text, text
    assert "⚠ hit listing capped: 20 of 25 hit lines shown, 20 of 25 files listed" in text
    wide = hits_of({f"src/m{i:02d}.c": ({n: f"{n:03d}" + "w" * 150 for n in range(1, 6)}, {})
                    for i in range(20)})
    wide.files[os.path.normpath("src/m00.c")].hits[1] = "Q" * 1000
    out = sh.render(wide, spans("src/m00.c:1"), mode=MODE)
    assert len(out.text) <= sh.BLOCK_CHARS, len(out.text)
    assert "\n* 1: " + "Q" * 160 + "…\n" in out.text, "the cited line is kept, clipped at 160"
    assert all(f"\nsrc/m{i:02d}.c (5)\n" in out.text for i in range(20)), "every file listed"
    assert "⚠ hit listing capped: 1 of 100 hit lines shown" in out.text, out.text[-300:]
    assert out.stats["block_chars"] == len(out.text)


def so_t05_log_files_show_their_count_and_range_unless_cited():
    """T-05 (FR-4, EC-05): a `.log` file and a file under `logs/` are tagged [log] with
    their count and first-last hit line; a cited one shows its cited hit."""
    h = hits_of({"logs/run.txt": ({1: "a", 500: "b", 998: "c"}, {}),
                 "x/app.log": ({7: "e"}, {}), "src/m.c": ({3: "m"}, {})})
    assert sh.render(h, mode=MODE).text == block(
        f"── hits: 5 in 3 files · {MODE_TEXT} ──",
        "logs/run.txt (3) [log] lines 1-998", "src/m.c (1)", "  3: m",
        "x/app.log (1) [log] line 7",
        "⚠ hit listing capped: 1 of 5 hit lines shown" + CAPPED_TAIL, sh.CLOSE)
    text = sh.render(h, spans("run.txt:500 holds it"), mode=MODE).text
    assert "\nlogs/run.txt (3) [log] lines 1-998\n* 500: b\nsrc/m.c (1)\n" in text, text
    assert "2 of 5 hit lines shown" in text


def so_t06_citations_marks_context_and_unverified_lines():
    """T-06 (FR-8, EC-04, EC-15): a cited hit is marked `*` and shown with its context lines;
    a cited context line marks its nearest hit; a cited line that is neither, a file without
    hits and an ambiguous name each get one `unverified` line; verbatim=False keeps counts
    and numbers but no text; mark_foreign=False hands file-less citations back."""
    h = hits_of({"a.c": ({10: "h10", 20: "h20"}, {9: "c9", 11: "c11", 19: "c19", 21: "c21"})})
    cites = spans("a.c:10 sets it; a.c:300 and z.c:3 do not")
    out = sh.render(h, cites, mode=MODE, context=1)
    assert out.text == block(f"── hits: 2 in 1 file · {MODE_TEXT} ──", "a.c (2)",
                             "  9- c9", "* 10: h10", "  11- c11", "  20: h20",
                             "⚠ unverified a.c:300: not a hit or context line",
                             "⚠ unverified z.c:3: not among the files with hits",
                             sh.CLOSE), out.text
    assert (out.stats["hits_cited"], out.stats["hits_unverified"]) == (1, 2), out.stats
    ctx = sh.render(h, spans("see a.c:21"), mode=MODE, context=1).text
    assert "\n  19- c19\n* 20: h20\n  21- c21\n" in ctx and "unverified" not in ctx, ctx
    flat = sh.render(h, spans("a.c:10"), mode=MODE, context=0).text
    assert "\n* 10: h10\n  20: h20\n" in flat and "c9" not in flat, flat
    bare = sh.render(h, cites, mode=MODE, context=1, verbatim=False)
    assert bare.text == block(f"── hits: 2 in 1 file · {MODE_TEXT} ──", "a.c (2)",
                              "  lines: *10 20",
                              "⚠ unverified a.c:300: not a hit or context line",
                              "⚠ unverified z.c:3: not among the files with hits",
                              sh.CLOSE), bare.text
    kept = sh.render(h, cites, mode=MODE, context=1, mark_foreign=False)
    assert "z.c" not in kept.text and kept.foreign == [sig.Span("z.c", 3, 3)], kept.foreign
    assert kept.stats["hits_unverified"] == 1
    two = hits_of({"x/a.c": ({1: "p"}, {}), "y/a.c": ({1: "q"}, {})})
    text = sh.render(two, spans("a.c:1"), mode=MODE).text
    assert "⚠ unverified a.c:1: ambiguous (2 files with hits match)" in text, text


def so_t07_a_raw_output_smaller_than_its_listing_is_shown_verbatim():
    """T-07 (FR-9): a one-hit raw output, whose grouped form is longer, is the block itself;
    two hits in one file with a long path group shorter, so they are grouped."""
    with tempfile.TemporaryDirectory() as d:
        tree = os.path.join(d, "s")
        src = write(os.path.join(tree, "src.py"), "needle_x = 1\n")
        raw = grep_raw([tree], os.path.join(d, "raw.out"), context=0, pattern="needle_x")
        hits = sh.parse(raw, [tree])
        line = read_text(raw).rstrip("\n")
        assert line == f"{raw_name(src)}:1:needle_x = 1", line
        out = sh.render(hits, mode=MODE)
        assert out.text == block(f"── hits: 1 in 1 file · {MODE_TEXT} ──", line, sh.CLOSE)
        deep = write(os.path.join(d, "deep" * 50, "two.py"), "needle_y = 1\nneedle_y = 2\n")
        raw = grep_raw([deep], os.path.join(d, "two.out"), context=0, pattern="needle_y")
        grouped = sh.render(sh.parse(raw, [deep]), mode=MODE).text
        assert "\ntwo.py (2)\n  1: needle_y = 1\n  2: needle_y = 2\n" in grouped, grouped
        assert len(grouped) < os.path.getsize(raw), "grouping is the shorter form here"


def so_t08_unparsed_lines_and_the_parse_cap_never_raise():
    """T-08 (NFR-2, EC-02, EC-03, EC-14): a binary-match notice and a hit naming a deleted
    file are counted as unparsed, with a note; a parse cap lowered by env says the counts
    cover only the first part."""
    with tempfile.TemporaryDirectory() as d:
        a = write(os.path.join(d, "a.c"), "needle\n")
        first = f"{raw_name(a)}:1:needle\n"
        raw = write(os.path.join(d, "raw.out"), first
                    + f'{raw_name(d)}/bin.dat: binary file matches (found "\\0" byte around '
                    'offset 3)\n'
                    + f"{raw_name(d)}/gone.c:4:needle\n")
        hits = sh.parse(raw, [d], keep_raw=0)
        assert (hits.total, hits.unparsed) == (1, 2), (hits.total, hits.unparsed)
        text = sh.render(hits, mode=MODE).text
        assert ("\n⚠ 2 raw line(s) not parsed (a binary-file notice, or a file gone since "
                "the search)\n") in text, text
        saved = os.environ.get("IGORLM_SEARCH_PARSE_BYTES")
        os.environ["IGORLM_SEARCH_PARSE_BYTES"] = str(len(first) + 5)
        try:
            capped = sh.parse(raw, [d], keep_raw=0)
        finally:
            if saved is None:
                os.environ.pop("IGORLM_SEARCH_PARSE_BYTES", None)
            else:
                os.environ["IGORLM_SEARCH_PARSE_BYTES"] = saved
        assert (capped.total, capped.unparsed, capped.parsed_bytes) == (1, 0, len(first))
        text = sh.render(capped, mode=MODE).text
        size = os.path.getsize(raw)
        assert (f"\n⚠ hit counts cover only the first {len(first):,} of {size:,} bytes of "
                "raw output\n") in text, text


def so_t09_the_block_is_a_fence_the_answer_signals_strip():
    """T-09 (FR-13, RT-03): a hits block whose lines hold IGORLM ERROR, PARTIAL and a
    not-found phrase raises no flag, raw path or citation; a source line that looks like
    the close line is defused, so it cannot end the block early."""
    h = hits_of({"a.c": ({1: "IGORLM ERROR: x", 2: "results may be PARTIAL",
                          3: "the key is not present", 4: "see b.c:7"}, {}),
                 "── end hits ──": ({5: "z"}, {})})
    text = "foo is set at a.c:1." + sh.render(h, spans("a.c:1"), mode=MODE).text
    assert sig.flags(text) == [] and sig.raw_paths(text) == [], sig.flags(text)
    assert sig.citations(text) == [["a.c", 1]], sig.citations(text)
    assert sig.answer_body(text) == "foo is set at a.c:1.", sig.answer_body(text)
    raw = hits_of({"a.c": ({1: "x" * 50}, {})}, raw_text="a.c:1:x\n── end hits ──\n")
    text = "body" + sh.render(raw, mode=MODE).text
    assert "\n ── end hits ──\n" in text and sig.answer_body(text) == "body", text


def so_t18_mode_words_and_env_knobs():
    """The mode words (FR-6, EC-09); IGORLM_SEARCH_LISTING (FR-11),
    IGORLM_SEARCH_BLOCK_CHARS and IGORLM_SEARCH_PARSE_BYTES, a malformed value keeping
    its default."""
    assert MODE == ("regex", "case-sensitive", "hidden and .gitignored files searched")
    assert sh.describe_mode(regex=False, ignore_case=True, ignores_honoured=True) == \
        ("fixed string", "ignore-case", "ripgrep ignore rules honoured")
    for value, on in (("0", False), ("off", False), ("No", False), ("1", True), ("", True)):
        assert sh.listing_enabled({"IGORLM_SEARCH_LISTING": value}) is on, value
    assert sh.listing_enabled({}) is True
    assert sh.read_caps({}).chars == sh.BLOCK_CHARS == 2_500
    assert sh.read_caps({"IGORLM_SEARCH_BLOCK_CHARS": "1500"}).chars == 1_500
    assert sh.read_caps({"IGORLM_SEARCH_BLOCK_CHARS": "x"}).chars == 2_500
    assert sh.parse_cap({}) == 64 * 1024 * 1024
    assert sh.parse_cap({"IGORLM_SEARCH_PARSE_BYTES": "1000"}) == 1000
    caps = sh.read_caps({})
    assert (caps.lines, caps.per_file, caps.numbers, caps.files, caps.line_chars) == \
        (24, 5, 15, 20, 160), caps


def so_t19_absolute_paths_are_shown_under_their_common_directory():
    """Absolute paths, the usual case, are listed relative to the directory they share,
    which the open line names once; the zero-hit list keeps paths outside it whole."""
    top = lambda *parts: os.path.join(TOP, *parts)      # /w/p/src/a.c, or C:\w\p\src\a.c
    h = hits_of({top("w", "p", "src", "a.c"): ({1: "x"}, {}),
                 top("w", "p", "lib", "b.c"): ({2: "y"}, {})},
                zero=[top("w", "q")], n_targets=2)
    assert sh.render(h, mode=MODE).text == block(
        f"── hits: 2 in 2 files under {shown(top('w', 'p'))} · {MODE_TEXT} ──",
        "lib/b.c (1)", "  2: y", "src/a.c (1)", "  1: x", f"no hits: {shown(top('w', 'q'))}",
        sh.CLOSE)
    if TOP == "/":
        assert shown(top("w", "p")) == "/w/p" and shown(top("w", "q")) == "/w/q"


def so_t20_cited_hits_survive_the_size_ladder():
    """Quality gate H1: eight cited hits in four files, each with its -C2 context, do not fit
    2,500 chars. The ladder drops uncited lines, then line numbers, then the cited hits'
    context, but never a cited file: all eight stay starred and listed."""
    with tempfile.TemporaryDirectory() as d:
        tree = os.path.join(d, "t")
        for f in range(4):
            write(os.path.join(tree, f"f{f}.py"), "".join(
                (f"needle_k = {n}  # " if n % 10 == 5 else f"pad {n} # ") + "w" * 48 + "\n"
                for n in range(1, 31)))
        hits = sh.parse(grep_raw([tree], os.path.join(d, "raw.out"), context=2,
                                 pattern="needle_k"), [tree])
        assert hits.raw_text is None and hits.total == 12, hits.total
        cites = spans(" ".join(f"f{f}.py:{n}" for f in range(4) for n in (5, 15)))
        out = sh.render(hits, cites, context=2, mode=MODE)
    assert out.text.count("\n* ") == 8 and "more file" not in out.text, out.text
    assert all(f"\nf{f}.py (3)\n" in out.text for f in range(4)), out.text
    assert len(out.text) <= sh.BLOCK_CHARS and out.stats["hits_cited"] == 8, len(out.text)
    assert "\n  4- pad" not in out.text, "the cited hits' context went first"


def so_t21_one_verbatim_budget_for_the_block():
    """Quality gate M2 (FR-3): at most 24 verbatim hit lines in the block, cited ones
    included; cited hits are exempt only from the 5-per-file cap."""
    h = hits_of({f"d/f{i}.c": ({n: "t" for n in range(1, 8)}, {}) for i in range(10)})
    out = sh.render(h, spans(" ".join(f"f0.c:{n}" for n in range(1, 8))), mode=MODE)
    rows = [x for x in out.text.split("\n") if x[:2] in ("* ", "  ") and x[2:3].isdigit()]
    assert len(rows) == 24, len(rows)
    assert sum(x.startswith("* ") for x in rows) == 7, "every cited hit, past the 5 per file"


def so_t22_the_raw_fallback_respects_the_block_chars():
    """Quality gate M1 (FR-3, FR-9): the raw output replaces the listing only when it fits
    the block's chars too; IGORLM_SEARCH_BLOCK_CHARS=1500 bounds a 1.6 KB raw output."""
    files = {f"d{i:02d}.c": ({1: "x" * 70}, {}) for i in range(20)}
    raw = "".join(f"d{i:02d}.c:1:{'x' * 70}\n" for i in range(20))
    h = hits_of(files, raw_text=raw)
    full = sh.render(h, mode=MODE).text
    assert full == block(f"── hits: 20 in 20 files · {MODE_TEXT} ──", *raw.rstrip().split("\n"),
                         sh.CLOSE), full[:300]
    small = sh.render(h, mode=MODE, caps=sh.Caps(chars=1_500)).text
    assert len(small) <= 1_500 and "d00.c (1)" in small, (len(small), small[:300])


def so_t23_a_file_named_like_a_sibling_directory_loses_no_hit():
    """Quality gate R-H1 (EC-01): a file `src/x` beside a directory `src/x-1-y/`, the
    directory `src` already listed by an earlier line. The longest prefix that is a file is
    still `src/x-1-y/z.c`: no hit moves to a phantom `x`, and no target is falsely reported
    as having no hits."""
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src")
        a = write(os.path.join(src, "a.c"), "needle zero\n")
        write(os.path.join(src, "x"), "a script\n")
        z = write(os.path.join(src, "x-1-y", "z.c"), "pad\nneedle one\nneedle two\n")
        ra, rz = raw_name(a), raw_name(z)
        raw = write(os.path.join(d, "raw.out"), f"{ra}:1:needle zero\n--\n{rz}-1-pad\n"
                    f"{rz}:2:needle one\n{rz}:3:needle two\n")
        targets = [a, os.path.dirname(z)]
        hits = sh.parse(raw, targets, keep_raw=0)
        assert shape(hits) == {a: ({1: "needle zero"}, {}),
                               z: ({2: "needle one", 3: "needle two"}, {1: "pad"})}, shape(hits)
        assert hits.zero_targets == [] and hits.unparsed == 0, hits
        assert "no hits:" not in sh.render(hits, mode=MODE).text


def so_t24_a_file_with_only_context_lines_is_not_listed():
    """Quality gate R-M1: a parse cap that ends after `run.log-1-before` and before its hit
    leaves a file with context lines only. It is not listed and render does not fail; the
    cap note covers it. Without a cap such lines are counted as unparsed."""
    with tempfile.TemporaryDirectory() as d:
        log = write(os.path.join(d, "run.log"), "before\nneedle\n")
        first = f"{raw_name(log)}-1-before\n"
        raw = write(os.path.join(d, "raw.out"), first + f"{raw_name(log)}:2:needle\n")
        capped = sh.parse(raw, [d], cap=len(first) + 3, keep_raw=0)
        assert capped.files == {} and capped.unparsed == 0, shape(capped)
        text = sh.render(capped, mode=MODE).text
        assert "hit counts cover only the first" in text and "run.log" not in text, text
        lone = write(os.path.join(d, "lone.out"), first)
        hits = sh.parse(lone, [d], keep_raw=0)
        assert hits.files == {} and hits.unparsed == 1, (shape(hits), hits.unparsed)


def cited_and_bad(n, extra=0):
    """n files whose line 1 is cited, `extra` uncited files, every file 3 hits of 150-char
    lines; the spans also hold a non-hit line and a file without hits (2 unverified)."""
    files = {f"d/f{i:02d}.c": ({k: f"{k}" + "q" * 149 for k in (1, 2, 3)}, {})
             for i in range(n + extra)}
    text = " ".join(f"f{i:02d}.c:1" for i in range(n)) + " f00.c:999 zz.c:1"
    return hits_of(files), spans(text)


def starred_ones(text):
    """How many cited line-1 hits the block marks: as `* 1:` rows or `*1` numbers."""
    return text.count("\n* 1: ") + len(re.findall(r" \*1(?=[\s(]|$)", text))


def so_t25_the_cut_never_drops_a_cited_file_or_an_unverified_line():
    """Quality gate H-1 (final gate): with 12 and 14 cited lines of about 150 chars and 2 bad
    citations, every cited file is listed and starred and both `unverified` lines are shown,
    so the ledger's hits_cited and hits_unverified equal what Claude reads. A block forced
    to the hard cut keeps them too, and cuts the uncited files instead."""
    for n in (12, 14):
        h, cites = cited_and_bad(n)
        out = sh.render(h, cites, mode=MODE)
        assert all(f"\nd/f{i:02d}.c (3)\n" in out.text for i in range(n)), (n, out.text)
        assert starred_ones(out.text) == n == out.stats["hits_cited"], (n, out.text)
        assert out.text.count("\n⚠ unverified ") == 2 == out.stats["hits_unverified"], n
        assert len(out.text) <= sh.BLOCK_CHARS, (n, len(out.text))
    h, cites = cited_and_bad(12, extra=10)
    out = sh.render(h, cites, mode=MODE, caps=sh.Caps(chars=800))
    assert "cut at 800 chars" in out.text and len(out.text) <= 800, (len(out.text), out.text)
    assert all(f"\nd/f{i:02d}.c (3)\n" in out.text for i in range(12)), out.text
    assert starred_ones(out.text) == 12 and out.text.count("\n⚠ unverified ") == 2, out.text
    assert "d/f12.c" not in out.text, "an uncited file goes before any cited one"


def so_t26_cited_files_survive_the_file_steps():
    """Quality gate M-1 (final gate): twelve cited files that fit only once the ladder cuts
    files are all still listed, none in `+K more files` (the cited-file floor of the files
    cap, tested on its own)."""
    files = {f"d/c{i:02d}.c": ({k: f"{k}" + "w" * 149 for k in range(1, 6)}, {})
             for i in range(12)}
    files.update({f"d/u{i:02d}.c": ({k: "u" for k in range(1, 6)}, {}) for i in range(20)})
    out = sh.render(hits_of(files), spans(" ".join(f"c{i:02d}.c:1" for i in range(12))),
                    mode=MODE)
    assert all(f"\nd/c{i:02d}.c (5)\n" in out.text for i in range(12)), out.text
    more = [x for x in out.text.split("\n") if x.startswith("+")]
    assert more and not any("/c" in x for x in more), more
    assert len(out.text) <= sh.BLOCK_CHARS, len(out.text)


def so_t27_control_characters_are_escaped_on_both_paths():
    """Quality gate M-2 (final gate): an ESC sequence, a NUL or a DEL in a hit line reaches
    Claude escaped, in the grouped listing and in the raw-verbatim block alike; a tab stays."""
    with tempfile.TemporaryDirectory() as d:
        src = write(os.path.join(d, "s", "c.py"), "x = '\x1b[31mred\x1b[0m'\tneedle \x7f\n")
        raw = grep_raw([os.path.dirname(src)], os.path.join(d, "raw.out"), context=0)
        for keep in (0, 2_500):
            text = sh.render(sh.parse(raw, [os.path.dirname(src)], keep_raw=keep), mode=MODE).text
            assert "\x1b" not in text and "\x7f" not in text, (keep, text)
            assert "\\x1b[31mred\\x1b[0m'\tneedle \\x7f" in text, (keep, text)
    raw_only = hits_of({"a.c": ({1: "z" * 60}, {})}, raw_text="a.c:1:zz\x00\x1b[0m\n")
    text = sh.render(raw_only, mode=MODE).text
    assert "a.c:1:zz\\x00\\x1b[0m" in text and "\x00" not in text, text


def so_t28_a_capped_parse_claims_no_absence():
    """Quality gate R2-M1: when the parse cap stops before a target's hits, the block makes
    no `no hits:` claim: an absence it cannot have checked."""
    with tempfile.TemporaryDirectory() as d:
        a = write(os.path.join(d, "a", "x.c"), "needle\n" * 50)
        b = write(os.path.join(d, "b", "y.c"), "needle\n")
        targets = [os.path.dirname(a), os.path.dirname(b)]
        ra, rb = raw_name(a), raw_name(b)
        raw = write(os.path.join(d, "raw.out"),
                    "".join(f"{ra}:{n}:needle\n" for n in range(1, 51)) + f"{rb}:1:needle\n")
        capped = sh.parse(raw, targets, cap=10 * len(f"{ra}:10:needle\n"), keep_raw=0)
        assert capped.parsed_bytes < capped.raw_bytes and capped.zero_targets, capped
        text = sh.render(capped, mode=MODE).text
        assert "hit counts cover only" in text and "no hits:" not in text, text
        whole = sh.render(sh.parse(raw, targets, keep_raw=0), mode=MODE).text
        assert "no hits:" not in whole and "\nb/y.c (1)\n" in whole, whole


# ---- paths as the system compares them -----------------------------------------------------
def so_w01_a_citation_names_its_file_in_every_spelling_the_system_takes():
    """A cited path marks its hit when it is the file's path as the engine printed it, as
    IgorLM prints it, or its tail; and in another letter case or with the other separator
    exactly when the file system takes that spelling for the same file (it does on Windows,
    not on Linux). Any other citation is `unverified`."""
    with tempfile.TemporaryDirectory() as d:
        a = fixture(os.path.realpath(d))
        hits = sh.parse(grep_raw([a], os.path.join(d, "raw.out")), [a])
        dup = os.path.join(a, "sub", "dup.c")

        def cited(token):
            out = sh.render(hits, spans(f"see {token}:1 for it"), mode=MODE)
            marked = "\nsub/dup.c (2)\n* 1: needle\n" in out.text
            assert marked == (out.stats["hits_cited"] == 1), (token, out.text)
            assert out.stats["hits_cited"] + out.stats["hits_unverified"] == 1, (token, out.stats)
            return marked

        for token in (dup, raw_name(dup), shown(dup), "sub/dup.c", "dup.c", "a/sub/dup.c"):
            assert cited(token), token
        for token in (dup.swapcase(), dup.upper(), dup.replace(os.sep, "\\"),
                      dup.replace(os.sep, "\\\\")):
            assert cited(token) == os.path.exists(token), token
        for token in ("SUB/DUP.C", "sub\\dup.c", "Sub\\\\Dup.C"):
            assert cited(token) == os.path.exists(os.path.join(a, token)), token
        assert cited("A\\sub/dup.c") == os.path.exists(os.path.join(os.path.dirname(a),
                                                                    "A\\sub/dup.c"))
        for token in ("xsub/dup.c", "ub/dup.c", os.path.join(d, "dup.c"), "/sub/dup.c"):
            assert not cited(token), token


def so_w02_a_target_given_in_two_spellings_counts_each_hit_once():
    """FR-2 across spellings: the same directory given as two targets (and, on a file system
    that ignores letter case, a third time in another case) lists each file once, under
    the first spelling, and reports no target as having no hits."""
    with tempfile.TemporaryDirectory() as d:
        a = fixture(os.path.realpath(d))
        twice = [a, a] + [v for v in (a.swapcase(),) if os.path.exists(v)]
        hits = sh.parse(grep_raw(twice, os.path.join(d, "raw.out")), twice)
        assert shape(hits) == expected_shape(a) and hits.total == N_HITS, shape(hits)
        assert hits.zero_targets == [] and hits.unparsed == 0, hits.zero_targets
        text = sh.render(hits, mode=MODE).text
        assert f" in {N_FILES} files under {shown(a)} · " in text and "no hits:" not in text, text


def so_w03_the_top_of_a_tree_is_listed_as_the_top():
    """A raw line naming a file at the top of a tree (`/x`, `C:/x`) lists the top itself. On
    Windows the text before that `/` is `C:`, which alone names the drive's current
    directory: listing that would look for the file in the wrong place."""
    head = sh._cut(raw_name(os.path.join(TOP, "igorlm-no-such-file")))[0]
    with os.scandir(TOP) as it:
        real = frozenset(e.name for e in it if sh._is_kind(e, "dir"))
    listed = sh._listing(head)
    assert listed is not None and listed[1] == real, (head, sorted(listed[1])[:5])


def so_w04_files_that_share_no_directory_are_listed_whole():
    """Two files on two drives (on Linux: two odd names) share no directory. The block
    names no base, lists both whole, and never fails on them."""
    one, two = "C:\\w\\a.c", "D:\\w\\b.c"
    h = hits_of({one: ({1: "x"}, {}), two: ({2: "y"}, {})})
    text = sh.render(h, spans(f"{one}:1"), mode=MODE).text      # cited by its whole path
    assert f"── hits: 2 in 2 files · {MODE_TEXT} ──" in text, text
    assert "\n" + shown(os.path.normpath(one)) + " (1)\n* 1: x\n" in text, text
    assert "\n" + shown(os.path.normpath(two)) + " (1)\n  2: y\n" in text, text


TESTS = [so_t01_ripgrep_output_parses_to_the_exact_structure,
         so_t02_grep_output_parses_to_the_same_structure,
         so_t03_zero_hit_targets_and_overlapping_targets,
         so_t04_order_caps_clipping_and_the_capped_line,
         so_t05_log_files_show_their_count_and_range_unless_cited,
         so_t06_citations_marks_context_and_unverified_lines,
         so_t07_a_raw_output_smaller_than_its_listing_is_shown_verbatim,
         so_t08_unparsed_lines_and_the_parse_cap_never_raise,
         so_t09_the_block_is_a_fence_the_answer_signals_strip,
         so_t18_mode_words_and_env_knobs,
         so_t19_absolute_paths_are_shown_under_their_common_directory,
         so_t20_cited_hits_survive_the_size_ladder,
         so_t21_one_verbatim_budget_for_the_block,
         so_t22_the_raw_fallback_respects_the_block_chars,
         so_t23_a_file_named_like_a_sibling_directory_loses_no_hit,
         so_t24_a_file_with_only_context_lines_is_not_listed,
         so_t25_the_cut_never_drops_a_cited_file_or_an_unverified_line,
         so_t26_cited_files_survive_the_file_steps,
         so_t27_control_characters_are_escaped_on_both_paths,
         so_t28_a_capped_parse_claims_no_absence,
         so_w01_a_citation_names_its_file_in_every_spelling_the_system_takes,
         so_w02_a_target_given_in_two_spellings_counts_each_hit_once,
         so_w03_the_top_of_a_tree_is_listed_as_the_top,
         so_w04_files_that_share_no_directory_are_listed_whole]

if __name__ == "__main__":
    fx.run(TESTS)
