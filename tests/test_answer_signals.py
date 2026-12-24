#!/usr/bin/env python3
"""Tests for igorlm/answer_signals.py — the one reader of IgorLM's answer format.

server.py writes markers into every answer (IGORLM ERROR, ⚠ ANSWER CUT OFF, the raw-output
path, the hit-line count). The effectiveness analyzer reads them back out of transcripts to
decide whether a call failed, was cut short, or left a raw file Claude might read instead.
Until Phase 5 the writer and the reader are two separate sites, so T-07 parses every
igorlm/*.py (no import) and fails loudly when a marker is renamed, or when any `⚠` phrase
appears, in any case and in any module, that answer_signals does not list. The properties:

  * flags follow the oracle's patterns, `is_error` adds ERROR, and NO_REASONING alone still
    counts as "no flag" (T-01),
  * raw-output paths and the `~N result lines scanned` count parse from every phrasing
    server.py uses (T-02),
  * cited line numbers come from the WHOLE answer, not the oracle's first 1,500 chars (T-03),
  * the `[ms:<id>]` footer round-trips and is recognized only as the last line (T-04), and
    no signal sees it (T-04b); `path:N` citations list for the ledger row (T-04c),
  * the footer's optional capacity note, `[ms:<id> · k of n engines idle · w waiting]`
    (feature_offset_gaps_phase5 T-05): both forms parse to the id and strip, the note comes
    back from parse_footer_note, and a `]`, a newline or too long a note is refused (T-05b),
  * error signatures mask paths and digits so one cause pools into one signature (T-05),
  * the clew_explore wordings (budget exhausted, clew_state.py staleness notes) and the
    historical ones classify alike (T-07b),
  * ONE citation grammar on Linux and Windows (W-01..W-03): a path written the Windows way
    (a drive, either separator, a doubled backslash) parses whole, with the same result on
    both systems; text that holds no backslash and no drive root parses exactly as under
    the 0.10.0 grammar, checked against every source and document of this repository; an
    error signature masks a path at a drive like any absolute path.

Pure functions over strings; nothing is mocked.

Run: python3 tests/test_answer_signals.py
"""
import ast
import glob
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import answer_signals as sig

PACKAGE = os.path.join(ROOT, "igorlm")


def t01_flags_follow_the_oracle_patterns_and_is_error_adds_error():
    cases = {
        "⚠ INPUT TRUNCATED — 3 files": ["TRUNCATED"],
        "... ⚠ MIDDLE OMITTED (output exceeded ...)": ["TRUNCATED"],
        "⚠ engine wrote to stderr, results may be PARTIAL: x": ["PARTIAL"],
        "text\n⚠ ANSWER CUT OFF at max_answer_tokens": ["CUT_OFF"],
        "IGORLM ERROR: local stack HTTP 500": ["ERROR"],
        "IGORLM ERROR: withheld an UNGROUNDED answer": ["ERROR", "UNGROUNDED"],
        "⚠ clew index is stale (code); answered from the STALE index": ["STALE"],
        "⚠ answered WITHOUT reasoning — the reasoning budget ran out": ["NO_REASONING"],
        "The symbol is not present in the provided sources.": ["NOT_FOUND"],
        "No matches for that pattern.": ["NOT_FOUND"],
        "foo() is defined at a.c:12 and called from b.c:40.": [],
    }
    for text, want in cases.items():
        assert sig.flags(text) == want, (text, sig.flags(text))
    assert sig.flags("all good", is_error=True) == ["ERROR"]
    assert sig.flags("IGORLM ERROR: x", is_error=True) == ["ERROR"], "ERROR is listed once"
    assert not sig.is_flagged(["NO_REASONING"]), "NO_REASONING alone is 'no flag' (D11)"
    assert not sig.is_flagged([])
    assert sig.is_flagged(["NO_REASONING", "PARTIAL"])


def t02_raw_paths_and_nlines_parse_every_phrasing():
    text = ("exit code: 0\nfull raw output: /tmp/a.txt\n"
            "~1,234 result lines scanned; raw hits: /tmp/b.txt\n"
            "clew results: 9 chars kept at /tmp/c.json\n"
            "partial output (if any): /tmp/d.log\n"
            "raw output: /tmp/e.out")
    assert sig.raw_paths(text) == ["/tmp/a.txt", "/tmp/b.txt", "/tmp/c.json", "/tmp/d.log",
                                   "/tmp/e.out"], sig.raw_paths(text)
    assert sig.raw_paths("(kept at /tmp/f.json). Use clew") == ["/tmp/f.json"]
    assert sig.nlines(text) == 1234
    assert sig.raw_paths("nothing here") == []
    assert sig.nlines("nothing here") is None


def t03_cited_lines_read_the_whole_answer():
    text = ("See foo.c:120 and foo.c-88. The guard is on line 7; the loop spans lines 10-20 "
            "and the helper (30–40) does the rest.")
    assert sig.cited_lines(text, "/src/foo.c") == {120, 88, 7, 10, 30}, \
        sig.cited_lines(text, "/src/foo.c")
    late = "x" * 2500 + " foo.c:999 " + "y" * 480
    assert len(late) > 2900
    assert 999 in sig.cited_lines(late, "foo.c"), "no 1,500-char cap (deviation 3)"
    assert sig.cited_lines("no numbers here", "foo.c") == set()
    assert sig.cited_lines("bar.c:5", "foo.c") == set(), "another file's citation is not ours"


def t04_footer_round_trips_and_only_the_last_line_counts():
    cid = "a1b2c3d4e5f6"
    footer = sig.format_footer(cid)
    assert footer == "[ms:a1b2c3d4e5f6]"
    assert sig.parse_footer("answer text\n" + footer) == cid
    assert sig.parse_footer("answer text\n" + footer + "\n  \n") == cid, "trailing blank lines"
    assert sig.parse_footer(f"mid-text {footer} is not a footer\nlast line") is None
    assert sig.parse_footer(footer + "\nmore text after it") is None
    assert sig.parse_footer("no footer at all") is None
    assert sig.parse_footer("") is None
    for bad in ("short", "A1B2C3D4E5F6", "a1b2c3d4e5f6a"):
        try:
            sig.format_footer(bad)
        except ValueError:
            continue
        raise AssertionError(f"format_footer accepted {bad!r}; emit and parse would diverge")


NOTE = "1 of 2 engines idle \u00b7 0 waiting"


def t05b_the_footer_may_carry_a_capacity_note_and_both_forms_parse_and_strip():
    """T-05 (FR-4): `[ms:<id>]` and `[ms:<id> · <note>]` both parse to the id and are stripped
    from every signal; the note comes back from parse_footer_note (None for the plain tag);
    a note holding `]` or a newline, an empty or too long one, is refused by format_footer."""
    cid = "a1b2c3d4e5f6"
    plain, noted = sig.format_footer(cid), sig.format_footer(cid, NOTE)
    assert plain == "[ms:a1b2c3d4e5f6]" and noted == f"[ms:{cid} \u00b7 {NOTE}]", noted
    assert sig.format_footer(cid, None) == plain
    for footer, note in ((plain, None), (noted, NOTE)):
        text = "answer text\nfoo.c:12 sets it\n" + footer
        assert sig.parse_footer(text) == cid, footer
        assert sig.parse_footer(text + "\n  \n") == cid, "trailing blank lines"
        assert sig.parse_footer_note(text) == note, footer
        assert sig.strip_footer(text) == "answer text\nfoo.c:12 sets it", footer
        assert sig.citations(text) == sig.citations("answer text\nfoo.c:12 sets it"), footer
        assert sig.flags(text) == sig.flags("answer text\nfoo.c:12 sets it"), footer
    assert sig.parse_footer(f"mid {noted} text\nlast line") is None, "only the last line"
    assert sig.strip_footer(noted + "\nafter") == noted + "\nafter"
    assert sig.parse_footer_note("no footer") is None and sig.parse_footer_note("") is None
    assert sig.parse_footer_note(None) is None
    for bad in ("two]parts", "line\nbreak", "", " ", "x" * 63, "ends with ] "):
        try:
            sig.format_footer(cid, bad)
        except ValueError:
            continue
        raise AssertionError(f"format_footer accepted the note {bad!r}")
    longest = sig.format_footer(cid, "n" * sig.FOOTER_NOTE_MAX)
    assert len(longest) - 2 <= 80 and sig.parse_footer("x\n" + longest) == cid, longest
    for text in (f"[ms:{cid} \u00b7]", f"[ms:{cid} \u00b7 a]b]", f"[ms:{cid} {NOTE}]",
                 f"[ms:{cid}  \u00b7 {NOTE}]"):
        assert sig.parse_footer("x\n" + text) is None, text


def t04d_a_note_never_changes_the_signals_of_the_same_answer():
    """The note is bookkeeping like the id: every signal reads the answer without it."""
    body = "exit code: 0\nfull raw output: /tmp/run-1.out\n\nfoo.c:12 sets the flag"
    plain = body + "\n" + sig.format_footer("0a1b2c3d4e5f")
    noted = body + "\n" + sig.format_footer("0a1b2c3d4e5f", NOTE)
    assert sig.strip_footer(plain) == sig.strip_footer(noted) == body
    for fn in (sig.flags, sig.raw_paths, sig.nlines, sig.citations, sig.error_signature):
        assert fn(plain) == fn(noted), fn.__name__


def t05_error_signature_masks_paths_and_digits():
    assert sig.error_signature("IGORLM ERROR: no such file: /opt/x/y.png") == \
        "no such file: <path>"
    s = sig.error_signature("IGORLM ERROR: Failed to load model qwen3-vl-4b-instruct after "
                            "retry 2 of 3 " + "z" * 300)
    assert s.startswith("Failed to load model qwen#-vl-#b-instruct after retry # of #"), s
    assert len(s) <= 100, len(s)
    a = sig.error_signature("IGORLM ERROR: timed out after 120s reading /a/b/c.txt")
    b = sig.error_signature("IGORLM ERROR: timed out after 45s reading /d/e.txt")
    assert a == b == "timed out after #s reading <path>", (a, b)
    assert sig.error_signature("") is None
    deep = "/d" * 300 + ".png"                  # a 600-char path must not fill the signature
    assert sig.error_signature(f"IGORLM ERROR: no such file: {deep}: retry later") == \
        "no such file: <path>: retry later"
    assert sig.error_signature("MCP error -32001: Request timed out") == \
        "MCP error -#: Request timed out", "a harness error with no marker uses its head"


# --- T-07: source-marker parity with server.py, read as text ------------------------------
# Each marker server.py emits, with the recognizer that must fire on it.
MARKER_CHECKS = (
    ("IGORLM ERROR", "IGORLM ERROR: x", lambda t: "ERROR" in sig.flags(t)),
    ("ANSWER CUT OFF", "⚠ ANSWER CUT OFF at max", lambda t: "CUT_OFF" in sig.flags(t)),
    ("INPUT TRUNCATED", "⚠ INPUT TRUNCATED — x", lambda t: "TRUNCATED" in sig.flags(t)),
    ("results may be PARTIAL", "stderr, results may be PARTIAL",
     lambda t: "PARTIAL" in sig.flags(t)),
    ("full raw output:", "full raw output: /tmp/r", lambda t: sig.raw_paths(t) == ["/tmp/r"]),
    ("raw hits:", "raw hits: /tmp/r", lambda t: sig.raw_paths(t) == ["/tmp/r"]),
    ("partial output (if any):", "partial output (if any): /tmp/r",
     lambda t: sig.raw_paths(t) == ["/tmp/r"]),
    ("result lines scanned", "~12 result lines scanned", lambda t: sig.nlines(t) == 12),
    ("MIDDLE OMITTED", "... ⚠ MIDDLE OMITTED (x)", lambda t: "TRUNCATED" in sig.flags(t)),
    ("answered WITHOUT reasoning", "⚠ answered WITHOUT reasoning — x",
     lambda t: sig.flags(t) == ["NO_REASONING"] and not sig.is_flagged(sig.flags(t))),
    ("UNGROUNDED", "withheld an UNGROUNDED answer", lambda t: "UNGROUNDED" in sig.flags(t)),
    ("kept at", "chars kept at /tmp/r", lambda t: sig.raw_paths(t) == ["/tmp/r"]),
    ("raw output:", "raw output: /tmp/r", lambda t: sig.raw_paths(t) == ["/tmp/r"]),
    # feature_evidence_pack FR-12: the evidence fence; what it encloses is not answer text
    ("── evidence:", "x\n── evidence: y ──\n1\tIGORLM ERROR\n── end evidence ──",
     lambda t: sig.answer_body(t) == "x" and sig.flags(t) == []),
    ("── end evidence ──", "x\n── evidence: y ──\n1\tkept at /tmp/r\n── end evidence ──\nz",
     lambda t: sig.answer_body(t) == "x\nz" and sig.raw_paths(t) == []),
    # feature_search_output FR-13: the hits fence (search_hits.py); what it encloses is the
    # server's listing of raw grep lines, not answer text
    ("── hits:", "x\n\n── hits: 2 in 1 file ──\na.c (2)\n  1: IGORLM ERROR PARTIAL\n"
     "  2: not found in the search\n── end hits ──",
     lambda t: sig.answer_body(t) == "x" and sig.flags(t) == []),
    ("── end hits ──", "x\n── hits: y ──\n  1: kept at /tmp/r\n── end hits ──\nz",
     lambda t: sig.answer_body(t) == "x\nz" and sig.raw_paths(t) == []),
)


def literal_templates(path):
    """Every string literal of a module; an f-string is its template with "{}" per field."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    inside, out = set(), []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr) and id(node) not in inside:
            inside.update(id(n) for n in ast.walk(node))
            out.append("".join(v.value if isinstance(v, ast.Constant) else "{}"
                               for v in node.values))
    out += [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
            and isinstance(n.value, str) and id(n) not in inside]
    return out


READER = "answer_signals.py"     # the parser: its patterns hold markers but emit nothing
# The installer (it was install.sh and its shell libraries until it became Python, one program
# for Linux and Windows): it prints its steps to a terminal, warning signs among them, and
# builds no answer text, so its lines are not answer signals.
INSTALLER = ("installer.py", "legacy_tray.py")


def package_templates():
    """(module, template) for every literal in igorlm/*.py but the reader and the installer:
    any other module may build answer text (the clew staleness notes move to clew_state.py
    with clew_explore)."""
    paths = sorted(glob.glob(os.path.join(PACKAGE, "*.py")))
    return [(os.path.basename(p), t) for p in paths
            if os.path.basename(p) != READER and os.path.basename(p) not in INSTALLER
            for t in literal_templates(p)]


def emitted_exactly(marker, texts):
    """True when some literal holds the marker outside every longer marker containing it
    (`raw output:` must not be satisfied by `full raw output:`)."""
    longer = [m for m in sig.EMITTED_MARKERS if marker in m and m != marker]
    for text in texts:
        for m in longer:
            text = text.replace(m, "")
        if marker in text:
            return True
    return False


def t07_every_marker_and_warning_in_the_package_is_recognized():
    templates = package_templates()
    texts = [t for _, t in templates]
    checked = {marker for marker, _, _ in MARKER_CHECKS}
    assert checked == set(sig.EMITTED_MARKERS), \
        f"EMITTED_MARKERS and the checks diverge: {checked ^ set(sig.EMITTED_MARKERS)}"
    for marker, sample, recognized in MARKER_CHECKS:
        assert emitted_exactly(marker, texts), \
            f"no igorlm/*.py literal emits {marker!r} any more: update answer_signals"
        assert recognized(sample), f"answer_signals does not recognize {marker!r}"
    raw_phrases = []                # every phrase that introduces a raw-output path parses
    for path in glob.glob(os.path.join(PACKAGE, "*.py")):
        with open(path, encoding="utf-8") as f:
            raw_phrases += re.findall(r"([^\"{}\n]{0,40})\{raw\w*\}", f.read())
    assert len(raw_phrases) >= 4, raw_phrases
    for ph in raw_phrases:
        assert sig.raw_paths(ph + "/tmp/x.txt") == ["/tmp/x.txt"], f"unparsed: {ph!r}"
    phrases = [(mod, m.group(1)) for mod, t in templates for m in re.finditer(r"⚠ ?([^\n]*)", t)]
    assert len(phrases) >= 15, phrases
    for mod, phrase in phrases:
        if re.fullmatch(r"(\{\})?\s*", phrase):      # fully dynamic: "⚠ " + x, f"⚠ {x}"
            assert mod in sig.DYNAMIC_WARNING_MODULES, \
                f"{mod} builds a fully dynamic ⚠ line, which T-07 cannot check"
            continue
        entry = sig.warning_entry(phrase)
        assert entry is not None, f"{mod} emits '⚠ {phrase}', which WARNING_PHRASES does not list"
        got = sig.flags("⚠ " + phrase.replace("{}", "X"))
        want = entry[1]
        assert (want in got) if want else got == [], (mod, phrase, want, got)


WORDINGS = (   # (answer text, flags): the clew_explore wordings, and historical ones
    ("⚠ step budget exhausted — answering from the evidence so far", ["CUT_OFF"]),
    ("⚠ evidence budget exhausted", ["CUT_OFF"]),
    ("⚠ time budget exhausted", ["CUT_OFF"]),
    ("⚠ PARTIAL — clew session died mid-exploration", ["PARTIAL"]),
    ("⚠ 3 clew result(s) cut to the per-result cap (4,000 chars)", ["TRUNCATED"]),
    ("... ⚠ RESULT TRUNCATED: 51234 chars, kept 4000", ["TRUNCATED"]),
    ("⚠ ANSWER CUT OFF at max_answer_tokens — it may be incomplete.", ["CUT_OFF"]),
    ("⚠ clew index is stale (code) and the refresh failed (timeout).", ["STALE"]),
    ("⚠ clew index is stale (data); a refresh is running in the background", ["STALE"]),
    ("⚠ clew index is outdated (data) — answered from the STALE index.", ["STALE"]),
    ("⚠ clew index is NEWER than the clew server reading it", ["STALE"]),
    ("⚠ clew index is NOT BUILT (no db). IgorLM never builds an index", ["STALE"]),
    ("⚠ schema axis; a refresh cannot fix that — restart the clew client.", ["STALE"]),
    ("⚠ clew index freshness unknown (status failed)", ["STALE"]),
    ("⚠ clew index is stale (code) and a refresh cannot fix it (schema/code mismatch)",
     ["STALE"]),
    ("⚠ clew refresh failed (x); answered from the stale index.", ["STALE"]),
    ("(clew index was stale — data — refreshed before answering) foo is at a.c:3", []),
)


def t07b_new_and_historical_wordings_classify():
    for text, want in WORDINGS:
        assert sig.flags(text) == want, (text, sig.flags(text))
    assert set(sig.INCOMPLETE_FLAGS) == {"TRUNCATED", "PARTIAL", "CUT_OFF"}
    for pattern, flag in sig.WARNING_PHRASES:
        assert flag is None or flag in sig.FLAG_PATTERNS, (pattern, flag)
    for phrase in ("step budget exhausted", "{} clew result(s) cut to the per-result cap",
                   "clew index is {} ({}) and the refresh failed",
                   "{}; a refresh cannot fix that — restart the clew client.",
                   "clew index freshness unknown", "PARTIAL — clew session died"):
        assert sig.warning_entry(phrase) is not None, f"clew_explore phrase unlisted: {phrase}"
    assert sig.warning_entry("brand new warning nobody listed") is None


def t04b_every_signal_ignores_the_footer():
    """Phase 5: every answer ends with `[ms:<id>]`. The footer is bookkeeping, not answer
    text, so no signal may see it. The id is random, so an error signature that kept it
    would split one cause into one signature per call; a file named like `ms` would gain a
    cited line."""
    footer = sig.format_footer("0a1b2c3d4e5f")
    bodies = ("IGORLM ERROR: no such file: /opt/x/y.png — do the work yourself instead.",
              "exit code: 0\nfull raw output: /tmp/run-1.out\n\nfoo.c:12 sets the flag",
              "~1,234 result lines scanned; raw hits: /tmp/search-a.out\n\nPARTIAL answer",
              "")
    for body in bodies:
        text = body + "\n" + footer
        assert sig.strip_footer(text) == body, (body, sig.strip_footer(text))
        assert sig.flags(text) == sig.flags(body), body
        assert sig.error_signature(text) == sig.error_signature(body), body
        assert sig.raw_paths(text) == sig.raw_paths(body), body
        assert sig.nlines(text) == sig.nlines(body), body
        assert sig.citations(text) == sig.citations(body), body
        assert sig.cited_lines(text, "ms") == sig.cited_lines(body, "ms"), body
    assert sig.strip_footer("answer\n" + footer + "\n \n") == "answer", "trailing blanks"
    assert sig.strip_footer(footer) == "", "a bare footer leaves nothing"
    mid = f"quoting {footer} mid-text\nlast line"
    assert sig.strip_footer(mid) == mid, "only a last-line footer is stripped"
    assert sig.strip_footer(None) == ""


def t04c_citations_list_distinct_path_line_pairs_in_order():
    """FR-20 `cited`: the `path:N` citations an answer makes, distinct and in order, at most
    `limit`, each path cut to its tail so one ledger row stays small."""
    text = ("igorlm/server.py:1493 defines digest; see also /abs/dir/a.c:7-9, "
            "(server.py:12) and igorlm/server.py:1493 again. Not a cite: 12:30, "
            "http://example.com:8080/x, v1.2:3")
    got = sig.citations(text)
    assert got == [["igorlm/server.py", 1493], ["/abs/dir/a.c", 7], ["server.py", 12]], got
    many = " ".join(f"f{i}.c:{i}" for i in range(30))
    assert len(sig.citations(many)) == 20 and sig.citations(many, limit=3)[-1] == ["f2.c", 2]
    long_path = "/" + "d" * 300 + "/deep.py"
    (path, line), = sig.citations(f"{long_path}:5")
    assert line == 5 and len(path) <= sig.CITED_PATH_CHARS and path.endswith("/deep.py"), path
    assert sig.citations("") == [] and sig.citations(None) == []
    assert sig.citations("a.c:1 b.c:2", limit=0) == [], "limit 0 means none"
    giant = "x.c:" + "9" * 5000 + " line " + "8" * 5000 + " (1-" + "7" * 5000 + ")"
    assert sig.citations(giant) == [] and sig.cited_lines(giant, "x.c") == set(), \
        "a digit run over 9 digits is not a line number (and int() of 5,000 digits raises)"
    assert sig.nlines("~" + "6" * 5000 + " result lines scanned") is None
    assert sig.nlines("~, result lines scanned") is None, "a count needs a digit"
    assert sig.nlines("~,,, result lines scanned") is None
    assert sig.nlines("~1,234 result lines scanned") == 1234
    assert sig.clip_path("abcdef", 1) == "…" and sig.clip_path("abcdef", 0) == ""
    assert sig.clip_path("abcdef", 4) == "…def" and sig.clip_path("abc", 4) == "abc"


# --- feature_evidence_pack (ep_*): the evidence fence, the stripped body, cited spans ------
# The server appends the lines an answer cites, read verbatim from the source, inside a
# fence. Source text can hold any marker (this repo's own server.py holds IGORLM ERROR and
# TRUNCATED), so every signal reads the answer with its fenced blocks removed.
OPEN = "── evidence: cited lines, verbatim (read by the server, not the model) ──"
CLOSE = "── end evidence ──"
FOOTER = "[ms:0a1b2c3d4e5f]"


def fenced(*lines):
    return "\n".join((OPEN,) + lines + (CLOSE,))


def ep_t01_answer_body_strips_fenced_blocks_and_keeps_the_footer():
    """T-01 (FR-6): the block and the blank lines that set it apart go; the text before it
    and the footer after it stay. A source line holding the close marker sits behind its
    `N<TAB>` gutter, so it cannot close the block. Fence-free text is returned unchanged."""
    assert sig.FENCE_NAMES == ("evidence", "hits"), "feature_search_output adds hits"
    block = fenced("✓ a.c:8-9", "8\tint x;", "9\t── end evidence ──", "⚠ unverified b.c:3: x")
    text = f"answer a.c:8\n\n{block}\n{FOOTER}"
    assert sig.answer_body(text) == f"answer a.c:8\n{FOOTER}", sig.answer_body(text)
    assert sig.strip_footer(sig.answer_body(text)) == "answer a.c:8"
    assert sig.answer_body(f"a\n{block}\nb") == "a\nb", "text after the block survives"
    assert sig.answer_body(f"a\n\n{block}") == "a"
    assert sig.answer_body("a\n── evidence ──\n1\tx\n── end evidence ──") == "a", "no label"
    cut = f"answer\n\n{OPEN}\n✓ a.c:1-2\n1\tIGORLM ERROR\n{FOOTER}"
    assert sig.answer_body(cut) == f"answer\n{FOOTER}", "unterminated: stripped to the footer"
    assert sig.answer_body(f"answer\n\n{OPEN}\n1\tx") == "answer"
    for plain in ("no fence here", "", "── not a fence ──\nx", "a ── evidence: x ── b",
                  "a\n\nb\n" + FOOTER):
        assert sig.answer_body(plain) == plain, plain
    assert sig.answer_body(None) == ""


def ep_t02_no_signal_reads_source_text_inside_the_block():
    """T-02 (FR-6): markers inside the block raise no flag, raw path, line count or error
    signature; the same strings outside it still parse."""
    inside = ("IGORLM ERROR: x", "⚠ INPUT TRUNCATED — y", "the key is not present",
              "chars kept at /tmp/x", "~9 result lines scanned", "src/z.c:4 b.c:5")
    block = fenced("✓ b.c:1-6", *(f"{i}\t{s}" for i, s in enumerate(inside, 1)))
    body = "foo is set at a.c:3."
    text = f"{body}\n\n{block}\n{FOOTER}"
    assert sig.flags(text) == [] and sig.raw_paths(text) == [], (sig.flags(text), text)
    assert sig.nlines(text) is None
    assert sig.error_signature(text) == sig.error_signature(body)
    assert sig.citations(text) == [["a.c", 3]], sig.citations(text)
    assert sig.cited_spans(text) == sig.cited_spans(body)
    outside = "\n".join(inside)
    assert {"ERROR", "TRUNCATED", "NOT_FOUND"} <= set(sig.flags(outside)), sig.flags(outside)
    assert sig.raw_paths(outside) == ["/tmp/x"] and sig.nlines(outside) == 9
    # M2 reads the full text: the block is part of what Claude received
    assert sig.cited_lines(text, "b.c") == {1, 5} and sig.cited_lines(text, "z.c") == {4}


def ep_t03_cited_spans_parse_the_citation_forms():
    """T-03 (FR-1): `path:N`, `path:N-M` (also `–` and `..`), `path:N:`, `path#LN[-LM]` and
    a path followed in the same clause by `line(s) N[-M]`; never times, abbreviations,
    URLs, versions or a bare `line N`. A reversed range or line 0 is kept, marked invalid.
    Distinct spans in answer order, at most 20, the rest counted."""
    cases = {
        "see a.c:12 now": [("a.c", 12, 12)],
        "src/a.c:12-20": [("src/a.c", 12, 20)],
        "a.c:12–20": [("a.c", 12, 20)],
        "a.c:12..20": [("a.c", 12, 20)],
        "`a.c:12`": [("a.c", 12, 12)],
        "**a.c:12**": [("a.c", 12, 12)],
        "(`motion.c`:5-11, **b.h**:3)": [("motion.c", 5, 11), ("b.h", 3, 3)],   # live form
        "a.c#L12-L20": [("a.c", 12, 20)],
        "a.c#L12": [("a.c", 12, 12)],
        "a.c lines 12-20": [("a.c", 12, 20)],
        "a.c (line 12)": [("a.c", 12, 12)],
        "`a.c`, line 7": [("a.c", 7, 7)],
        "/abs/x.py:7: def f()": [("/abs/x.py", 7, 7)],
        "~/w/x.py:7": [("~/w/x.py", 7, 7)],
        "src/Makefile:3": [("src/Makefile", 3, 3)],
        "lib/x.c++:4": [("lib/x.c++", 4, 4)],
        "a.c:3 then b.h:9-10": [("a.c", 3, 3), ("b.h", 9, 10)],
    }
    for text, want in cases.items():
        spans, over = sig.cited_spans(text)
        assert [(s.path, s.start, s.end) for s in spans] == want and over == 0, (text, spans)
    for text in ("12:30", "e.g.:3", "http://h:80/x", "https://example.com/a.py:12", "v1.2:3",
                 "see line 12", "lines 3-4", "", None, "x.c:" + "9" * 5000):
        assert sig.cited_spans(text) == ([], 0), (text, sig.cited_spans(text))
    (rev,), _ = sig.cited_spans("a.c:20-12")
    assert (rev.start, rev.end, rev.valid) == (20, 12, False), rev
    (zero,), _ = sig.cited_spans("a.c:0")
    assert not zero.valid and sig.cited_spans("a.c:3")[0][0].valid
    spans, _ = sig.cited_spans("a.c:3 and again a.c:3, then a.c:3-4 and a.c#L3")
    assert [s.label for s in spans] == ["a.c:3", "a.c:3-4"], spans
    spans, over = sig.cited_spans(" ".join(f"f{i}.c:{i + 1}" for i in range(25)))
    assert len(spans) == 20 and over == 5 and spans[-1].label == "f19.c:20", (len(spans), over)
    assert sig.citations("a.c#L5 and b.c lines 3-4, c.c:7-9") == \
        [["a.c", 5], ["b.c", 3], ["c.c", 7]], "FR-20 `cited` reads the same grammar"


def ep_t01b_a_fence_line_the_model_wrote_hides_no_answer_text():
    """Quality gate L1: a model digesting this repo may write an open fence line itself and
    never close it. The server's own block still closes, so only that block is stripped;
    the cut-off marker and citations between the two stay answer text."""
    server_block = fenced("✓ a.c:1-5", "3\tx = 1")
    text = (f"the README shows:\n{OPEN}\nand x is set at a.c:3\n"
            f"⚠ ANSWER CUT OFF at max_answer_tokens\n\n{server_block}\n{FOOTER}")
    assert sig.flags(text) == ["CUT_OFF"], sig.flags(text)
    assert sig.citations(text) == [["a.c", 3]], sig.citations(text)
    assert sig.answer_body(text) == (f"the README shows:\n{OPEN}\nand x is set at a.c:3\n"
                                     f"⚠ ANSWER CUT OFF at max_answer_tokens\n{FOOTER}")


def ep_t01c_a_bare_open_line_left_open_is_answer_text():
    """Second gate N2: with no server block after it (evidence off, held out, or no
    citation), a bare `── evidence ──` line the model wrote hides nothing. A block left open
    runs to the end only when its open line has the server's labelled form."""
    text = ("x a.c:3\n── evidence ──\nmore b.c:9\n"
            "⚠ ANSWER CUT OFF at max_answer_tokens — it may be incomplete.")
    assert sig.flags(text) == ["CUT_OFF"], sig.flags(text)
    assert sig.citations(text) == [["a.c", 3], ["b.c", 9]], sig.citations(text)
    assert sig.answer_body(text) == text
    assert sig.answer_body(f"answer\n\n{OPEN}\n1\tx") == "answer", "the server's, cut short"


def ep_t03b_the_citation_grammar_stays_linear():
    """Quality gate M2: a path followed by a long run of whitespace (or a long word) must
    not make the grammar backtrack quadratically; every tracked answer is parsed. The same
    for a long run of backslash-separated parts (escaped newlines in a quoted string, a
    path written the Windows way)."""
    for text in ("a.c" + " " * 20_000, "a.c" + " " * 20_000 + "line 5",
                 "x" * 50_000 + ".c:1", ("a.c " * 10_000) + "lines",
                 "a\\" * 20_000, "C:\\" + "x\\" * 20_000, "x\\ny" * 20_000,
                 "a\\\\" * 20_000 + "b.py", "\\" * 50_000 + "a.py:3", "C:/" * 20_000,
                 ("C:\\a.c " * 10_000) + "lines"):
        t0 = time.monotonic()
        sig.cited_spans(text)
        sig.citations(text)
        assert time.monotonic() - t0 < 0.5, (text[:12], time.monotonic() - t0)


def ep_t04_evidence_phrases_and_fences_are_registered():
    """T-04 (FR-12): each new warning phrase is listed with no flag and raises none
    standalone; the fence markers are listed as emitted (T-07 checks they are)."""
    phrases = ("unverified a.c:3: no such file",
               "evidence capped: 1 of 2 citations excerpted (40 lines / 2,400 chars); "
               "not excerpted: a.c:9",
               "lines may have moved: the clew index was not current when this was answered")
    for phrase in phrases:
        entry = sig.warning_entry(phrase)
        assert entry is not None and entry[1] is None, (phrase, entry)
        assert sig.flags("⚠ " + phrase) == [], (phrase, sig.flags("⚠ " + phrase))
    assert {"── evidence:", "── end evidence ──"} <= set(sig.EMITTED_MARKERS)


def so_t09_hits_phrases_and_fences_are_registered():
    """feature_search_output T-09 (FR-13): the hits block's warning phrases are listed with
    no flag and raise none standalone; its fence is stripped by every signal, so a hit line
    holding IGORLM ERROR, PARTIAL or a not-found phrase flags nothing; the fence markers
    are listed as emitted. (FR-13's `partial — pattern … failed` phrase belonged to Phase 3,
    `more_patterns`, which the user cut on 2026-10-12, so no module emits it.)"""
    phrases = ("hit listing capped: 6 of 47 hit lines shown, 3 of 9 files listed; every hit "
               "is in the raw hits file",
               "hit counts cover only the first 1,000 of 9,000 bytes of raw output",
               "3 raw line(s) not parsed (a binary-file notice, or a file gone since the search)",
               "unverified a.c:300: not a hit or context line",
               "unverified z.c:3: not among the files with hits")
    for phrase in phrases:
        entry = sig.warning_entry(phrase)
        assert entry is not None and entry[1] is None, (phrase, entry)
        assert sig.flags("⚠ " + phrase) == [], (phrase, sig.flags("⚠ " + phrase))
    assert {"── hits:", "── end hits ──"} <= set(sig.EMITTED_MARKERS)
    body = "foo is set at a.c:3."
    hits = ("── hits: 3 in 1 file · regex ──", "a.c (3)", "* 3: IGORLM ERROR: x",
            "  4: results may be PARTIAL", "  5: not found in the search; see b.c:9",
            "⚠ hit listing capped: 3 of 9 hit lines shown", "── end hits ──")
    text = body + "\n\n" + "\n".join(hits) + "\n\n" + fenced("✓ z.c:1", "1\tTRUNCATED")
    text += "\n" + FOOTER
    assert sig.flags(text) == [] and sig.raw_paths(text) == [], sig.flags(text)
    assert sig.citations(text) == [["a.c", 3]] and sig.cited_spans(text) == \
        sig.cited_spans(body), sig.citations(text)
    assert sig.answer_body(text) == f"{body}\n{FOOTER}", sig.answer_body(text)


def ab01_bare_line_refs_count_lines_named_without_a_file():
    """feature_evidence_pack, deferred decision: a single-file digest often cites "line 521"
    without naming the file, and gets no evidence for it. bare_line_refs counts such
    mentions (a diagnostic the A/B report shows); a line attributed to a path is not bare,
    and the evidence block is not read."""
    assert sig.bare_line_refs("set at line 521 and read at lines 334-339.") == 2
    assert sig.bare_line_refs("a.c line 3, see a.c (lines 4-5), and b.c:9") == 0
    assert sig.bare_line_refs("a.c line 3 then line 7") == 1
    assert sig.bare_line_refs("no numbers, no lines") == 0 and sig.bare_line_refs(None) == 0
    assert sig.bare_line_refs("x at line 4\n\n" + fenced("✓ a.c:1-3", "2\t# line 9")) == 1
    t0 = time.monotonic()                     # A/B gate H1: ~100 KB of alternating forms
    assert sig.bare_line_refs("a.c:1 line 2 " * 8_000) == 8_000
    assert time.monotonic() - t0 < 0.5, time.monotonic() - t0


# ---- one grammar on Linux and Windows ------------------------------------------------------
# The citation grammar as 0.10.0 shipped it (igorlm/answer_signals.py at tag 0.10.0), kept
# here as the reference W-02 compares with: POSIX paths only.
_PATH_0_10 = (r"(?:~?/)?(?:[\w.~-]+/)*[\w.-]*\w\.[A-Za-z][\w+-]{0,9}"
              r"|(?:~?/)?(?:[\w.~-]+/)+(?:[A-Za-z_.][\w.-]*)?")
_N = r"(\d{1,9})(?!\d)"
_SEP_0_10 = r"(?:[-–]|\.\.)"
SPAN_RE_0_10 = re.compile(
    rf"(?<![\w/.~-])({_PATH_0_10})(?:"
    rf"[`*]{{0,2}}:{_N}(?:{_SEP_0_10}{_N})?"
    rf"|#L{_N}(?:-L?{_N})?"
    rf"|[`*'\")\]]*[^\S\n]*(?:[(,:][^\S\n]*)?(?:(?:at|on|in)[^\S\n]+)?[Ll]ines?[^\S\n]+"
    rf"{_N}(?:[^\S\n]*{_SEP_0_10}[^\S\n]*{_N})?)")
_WINDOWS_WAY = re.compile(r"\\|[A-Za-z]:/")      # a backslash, or a drive root


def win_t01_a_path_written_the_windows_way_parses_whole():
    r"""W-01: a drive (`C:\`, `C:/`), a backslash between the parts (single or doubled), `~\`
    and a share parse to the whole path with its lines, in every citation form, and to the
    same result on both systems: the drive's colon is never the one before the line."""
    cases = {
        r"see C:\dir\a.py:4 now": [(r"C:\dir\a.py", 4, 4)],
        r"C:/dir/a.py:4-9": [("C:/dir/a.py", 4, 9)],
        r"c:\work\me\src\x.c:12–20": [(r"c:\work\me\src\x.c", 12, 20)],
        r"`C:\dir\a.py`:5-11": [(r"C:\dir\a.py", 5, 11)],
        r"**D:/w/b.h**:3": [("D:/w/b.h", 3, 3)],
        r"C:\dir\a.py#L12-L20": [(r"C:\dir\a.py", 12, 20)],
        r"C:\dir\a.py lines 12-20": [(r"C:\dir\a.py", 12, 20)],
        r"in `C:/dir/a.py`, line 7": [("C:/dir/a.py", 7, 7)],
        r"C:\dir\a.py:7: def f()": [(r"C:\dir\a.py", 7, 7)],
        r"C:\src\Makefile:3": [(r"C:\src\Makefile", 3, 3)],
        r"sub\a.py:4 and src\Makefile:9": [(r"sub\a.py", 4, 4), (r"src\Makefile", 9, 9)],
        r"C:\\dir\\a.py:2": [(r"C:\\dir\\a.py", 2, 2)],                # doubled, as in code
        r"C:\dir/sub\a.py:2": [(r"C:\dir/sub\a.py", 2, 2)],            # mixed
        r"~\w\x.py:7": [(r"~\w\x.py", 7, 7)],
        r"\\srv\share\a.py:3": [(r"\\srv\share\a.py", 3, 3)],
        r"C:\dir\a.py:3 then /abs/b.h:9-10": [(r"C:\dir\a.py", 3, 3), ("/abs/b.h", 9, 10)],
    }
    for text, want in cases.items():
        spans, over = sig.cited_spans(text)
        assert [(s.path, s.start, s.end) for s in spans] == want and over == 0, (text, spans)
    # Not a drive: a letter inside a word, a URL scheme, a time.
    for text in ("http://h:80/x", "https://example.com/a.py:12", "abc:/x", "12:30"):
        assert sig.cited_spans(text) == ([], 0), (text, sig.cited_spans(text))
    assert sig.citations(r"C:\dir\a.py:4 and C:/dir/a.py:9") == \
        [[r"C:\dir\a.py", 4], ["C:/dir/a.py", 9]], "FR-20 `cited` keeps the path as written"
    assert sig.Span(r"C:\dir\a.py", 4, 9).label == r"C:\dir\a.py:4-9"
    (again,), _ = sig.cited_spans(sig.Span("C:/dir/a.py", 4, 9).label)
    assert again == sig.Span("C:/dir/a.py", 4, 9), "a printed label parses back to itself"
    assert sig.bare_line_refs(r"C:\dir\a.py line 5 and then line 9") == 1


def _corpus():
    """Every source and document of this repository, as text: thousands of real citations,
    paths, URLs and near-misses."""
    for pattern in ("igorlm/**/*.py", "tests/**/*.py", "tools/**/*.py", "**/*.md", "bin/*",
                    "*.sh"):
        for path in sorted(glob.glob(os.path.join(ROOT, pattern), recursive=True)):
            if os.path.isfile(path) and f"{os.sep}.venv{os.sep}" not in path:
                with open(path, encoding="utf-8", errors="replace") as f:
                    yield path, f.read()


def _matches(rx, text):
    return [(m.span(), m.groups()) for m in rx.finditer(text)]


def win_t02_text_without_a_windows_path_parses_as_under_0_10_0():
    """W-02: the Windows additions change nothing for POSIX text. Every line of this
    repository's sources and documents that holds no backslash and no drive root gives the
    same matches, at the same offsets, under the grammar 0.10.0 shipped and under today's
    (a citation never spans lines, so lines can be compared one set at a time). So does the
    whole text of each file once its backslashes are spaces and its drive roots lose their
    colon, which keeps the many citations that sit in a line beside an escape."""
    files = spans = 0
    for path, text in _corpus():
        plain = "\n".join(line for line in text.split("\n") if not _WINDOWS_WAY.search(line))
        defused = re.sub(r"([A-Za-z]):/", r"\1 /", text.replace("\\", " "))
        for posix in (plain, defused):
            assert not _WINDOWS_WAY.search(posix), path
            old = _matches(SPAN_RE_0_10, posix)
            assert _matches(sig._SPAN_RE, posix) == old, path
            spans += len(old)
        files += 1
    assert files > 200 and spans > 500, (files, spans)


def win_t03_an_error_signature_masks_a_path_at_a_drive():
    """W-03: one cause, one signature, whatever temp directory the path names: a path at a
    drive is masked like any absolute path; a backslash alone starts none."""
    a = sig.error_signature(r"IGORLM ERROR: cannot read C:\work\tmp1x2\f.py: gone")
    b = sig.error_signature("IGORLM ERROR: cannot read D:/work/other.py: gone")
    assert a == b == "cannot read <path>: gone", (a, b)
    assert sig.error_signature("IGORLM ERROR: cannot read /tmp/x1/f.py: gone") == a
    assert sig.error_signature(r"IGORLM ERROR: bad text 'a\nb' at byte 12") == \
        r"bad text 'a\nb' at byte #"
    assert sig.raw_paths(r"raw hits: C:\work\tmp\search-1.out") == \
        [r"C:\work\tmp\search-1.out"]


TESTS = [t01_flags_follow_the_oracle_patterns_and_is_error_adds_error,
         t05b_the_footer_may_carry_a_capacity_note_and_both_forms_parse_and_strip,
         t04d_a_note_never_changes_the_signals_of_the_same_answer,
         t02_raw_paths_and_nlines_parse_every_phrasing,
         t03_cited_lines_read_the_whole_answer,
         t04_footer_round_trips_and_only_the_last_line_counts,
         t04b_every_signal_ignores_the_footer,
         t04c_citations_list_distinct_path_line_pairs_in_order,
         t05_error_signature_masks_paths_and_digits,
         t07_every_marker_and_warning_in_the_package_is_recognized,
         t07b_new_and_historical_wordings_classify,
         ep_t01_answer_body_strips_fenced_blocks_and_keeps_the_footer,
         ep_t01b_a_fence_line_the_model_wrote_hides_no_answer_text,
         ep_t01c_a_bare_open_line_left_open_is_answer_text,
         ep_t03b_the_citation_grammar_stays_linear,
         ep_t02_no_signal_reads_source_text_inside_the_block,
         ep_t03_cited_spans_parse_the_citation_forms,
         ep_t04_evidence_phrases_and_fences_are_registered,
         so_t09_hits_phrases_and_fences_are_registered,
         ab01_bare_line_refs_count_lines_named_without_a_file,
         win_t01_a_path_written_the_windows_way_parses_whole,
         win_t02_text_without_a_windows_path_parses_as_under_0_10_0,
         win_t03_an_error_signature_masks_a_path_at_a_drive]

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
