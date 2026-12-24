"""What an IgorLM answer says about itself: flags, raw-output paths, citations, the footer.

WHY THIS EXISTS. server.py (and, after the clew_explore merge, clew_state.py) writes markers
into its answers: `IGORLM ERROR`, the ANSWER CUT OFF warning, the path of the full raw
output, the number of hit lines a search scanned. The effectiveness analyzer reads them back
out of Claude Code transcripts to decide whether a call failed, was cut short, or left a raw
file Claude may read instead of the answer. This module is the reader. Since Phase 5 of
feature_igorlm_effectiveness server.py imports it too: it appends the `[ms:<call_id>]`
footer with format_footer and fills its ledger rows' outcome fields (flags, citations, raw
path, hit lines) with the same functions the analyzer uses. The markers themselves are still
literal text in the package, so tests/test_answer_signals.py T-07 parses every igorlm/*.py
to make any drift fail loudly. The footer is bookkeeping: every signal ignores it.

The patterns are ported from the 2026-10-09 investigation's oracle
(`.claude/plans/assets/feature_igorlm_effectiveness/oracle/ms_effect.py` FLAG_PATTERNS,
RAW_RE, NLINES_RE; `case_signals.py` cited_lines), not re-derived, so the live metrics stay
comparable with that baseline. Wordings added since (the clew_explore budget and staleness
notes) only extend them: an answer the oracle flagged is flagged the same way.

Since feature_evidence_pack an answer may end with a FENCED block of source lines the server
read verbatim (`── evidence: … ──` … `── end evidence ──`, written by evidence.py), and since
feature_search_output a search answer carries its grep-like listing in one more
(`── hits: … ──` … `── end hits ──`, written by search_hits.py). Source text can hold any
marker (server.py's own does), so every signal reads answer_body(): the answer with its
fenced blocks removed. Only cited_lines (M2) and the footer read the full
text, since Claude received the block too. cited_spans() is the one citation grammar for
both the evidence block and the ledger's `cited` list.

Pure functions, stdlib only: `igorlmctl` runs it on the system python3.
"""
import bisect
import os
import re
from typing import NamedTuple

FLAG_PATTERNS = {
    "TRUNCATED": re.compile(r"TRUNCATED|MIDDLE OMITTED|clew result\(s\) cut to the per-result cap"),
    "PARTIAL": re.compile(r"PARTIAL"),
    "CUT_OFF": re.compile(r"ANSWER CUT OFF|⚠ (?:step|evidence|time) budget exhausted"),
    "ERROR": re.compile(r"IGORLM ERROR"),
    "UNGROUNDED": re.compile(r"UNGROUNDED|ungrounded"),
    "STALE": re.compile(r"clew index is stale|STALE index|stale index|⚠ clew index is |"
                        r"⚠ clew index freshness unknown|⚠ clew refresh failed|"
                        r"⚠ [^\n]*a refresh cannot fix"),
    "NO_REASONING": re.compile(r"answered WITHOUT reasoning"),
    "NOT_FOUND": re.compile(r"(?i)\b(not present in the provided|is not present|not found in the "
                            r"(provided|given|search|content)|no relevant (matches|results|hits)|"
                            r"does not contain|do not contain|no matches|nothing relevant|"
                            r"cannot be determined|not mentioned|no information)"),
}
# D11: "no flag" means no flag other than these (reasoning fallback is not an answer defect).
NEUTRAL_FLAGS = frozenset({"NO_REASONING"})
# The "incomplete answer" category: the input or the answer was cut short.
INCOMPLETE_FLAGS = frozenset({"TRUNCATED", "PARTIAL", "CUT_OFF"})
ERROR_MARK = "IGORLM ERROR"

# Markers the package emits today and this module parses; T-07 checks each is still emitted,
# exactly (not as part of a longer marker). The old "clew index is stale ... cannot fix it"
# wording is gone after the clew_explore merge, so it is recognized but not required here.
EMITTED_MARKERS = (
    "IGORLM ERROR", "ANSWER CUT OFF", "INPUT TRUNCATED", "MIDDLE OMITTED",
    "results may be PARTIAL", "answered WITHOUT reasoning", "UNGROUNDED",
    "full raw output:", "raw hits:", "kept at", "raw output:", "partial output (if any):",
    "result lines scanned", "── evidence:", "── end evidence ──", "── hits:", "── end hits ──",
)
# T-07 contract: every "⚠ ..." phrase in an igorlm/*.py literal or f-string template (each
# field read as "{}") must match one of these regexes at its start, case-insensitively. The
# flag is what flags() raises on that phrase; None means it deliberately raises none.
WARNING_PHRASES = (
    # incomplete answers (INCOMPLETE_FLAGS)
    (r"answer cut off", "CUT_OFF"),
    (r"(step|evidence|time) budget exhausted", "CUT_OFF"),      # clew_explore forced answer
    (r"partial — clew session died", "PARTIAL"),
    (r"engine wrote to stderr", "PARTIAL"),
    (r"not searched \(no such path\)", "PARTIAL"),               # search: a given path missing
    (r"\S+ clew result\(s\) cut to the per-result cap", "TRUNCATED"),
    (r"(input|output|result) truncated", "TRUNCATED"),
    (r"middle omitted", "TRUNCATED"),
    # other answer signals
    (r"answered without reasoning", "NO_REASONING"),
    (r"clew index (is |freshness unknown)", "STALE"),             # clew_state.freshness_note
    (r"clew refresh failed", "STALE"),
    (r"\S+; a refresh cannot fix", "STALE"),                     # code-axis staleness
    # deliberately unflagged: not an answer defect, or not answer text at all
    (r"empty files", None),                                      # input still being written
    (r"engine \S+ reasoned despite", None),     # FR-9 retry: the answer stands; the row counts it
    (r"balancer lacks policy|unavailable without more config", None),          # doctor
    (r"not retried without reasoning", None),   # FR-18 fast retry: the retry kept its policy
    (r"the running balancer is older|the balancer runs selection version", None),  # doctor
    (r"the balancer's last reload was partial|file contents of calls routed", None),  # doctor
    (r"\S+ does not suppress reasoning|\S+ orphaned engine", None),            # doctor
    (r"clew upgrade: ", None),          # doctor, clew_build: an older clew-trace still runs
    (r"no claude transcripts found", None),                      # cost report
    (r"digest\+search re-read above", None),                     # effectiveness report
    (r"mode file |unknown mode |unknown igorlm_mode ", None),    # routing status
    (r"no usable install pointer|install pointer \S+ points at|(no|last) plugin heartbeat|"
     r"could not check settings\.json|this checkout's hooks are still in", None),  # doctor wiring
    # inside the evidence block (evidence.py): marks on server-read lines, not answer defects
    (r"unverified ", None),
    (r"evidence capped", None),
    (r"lines may have moved", None),
    # inside search's hits block (search_hits.py): notes on the server's own listing
    (r"hit listing capped", None),
    (r"hit counts cover only", None),
    (r"\S+ raw line\(s\) not parsed", None),
)
# Modules allowed a fully dynamic warning ("⚠ " + text, f"⚠ {text}"), which T-07 cannot
# check: the cost and effectiveness reports, the routing status, and the control command
# (igorlm/ctl.py: `igorlmctl`'s own lines on a terminal, which are never answer text).
# Nowhere else, so answer text stays checked.
DYNAMIC_WARNING_MODULES = frozenset({"cost.py", "effectiveness.py", "routing_mode.py",
                                     "setting.py", "ctl.py"})
_WARNING_RES = tuple((re.compile(p, re.I), flag) for p, flag in WARNING_PHRASES)

# An absolute path: `/...` on Linux, `C:\...` (or `C:/...`) on Windows.
RAW_RE = re.compile(r"(?:full raw output|raw hits|kept at|raw output|partial output \(if any\)):?"
                    r"\s*((?:/|[A-Za-z]:[\\/])[^\s)]+)")
NLINES_RE = re.compile(r"~(\d[\d,]{0,19}) result lines scanned")

# A line number has at most 9 digits. A longer run is not one, and int() of a run over 4,300
# digits raises, which would lose the reader's whole result.
_LINE_NO = r"(\d{1,9})(?!\d)"
_LINE_PATTERNS = (
    re.compile(rf"(?:file|line|lines|L)[:\s]+{_LINE_NO}(?:\s*[-–]\s*{_LINE_NO})?"),
    re.compile(rf"\((?:lines?\s+)?{_LINE_NO}\s*[-–]\s*{_LINE_NO}\)"),
)

FOOTER_ID_RE = re.compile(r"[0-9a-f]{12}")
# The footer: `[ms:<id>]`, or `[ms:<id> · <note>]` when the capacity footer has something to
# say (feature_offset_gaps_phase5): the ONE grammar, so every reader (strip, parse, the
# analyzer, older transcripts with the plain tag) agrees. The text inside the brackets is at
# most FOOTER_MAX characters, so the note is at most FOOTER_NOTE_MAX; it holds no `]` or newline.
FOOTER_SEP = " \u00b7 "
FOOTER_MAX = 80
FOOTER_NOTE_MAX = FOOTER_MAX - len("ms:") - 12 - len(FOOTER_SEP)
_FOOTER_RE = re.compile(
    rf"\[ms:([0-9a-f]{{12}})(?:{FOOTER_SEP}([^\]\n]{{1,{FOOTER_NOTE_MAX}}}))?\]")

# Fenced blocks the server appends after the answer (evidence.py writes them). The open line
# is `── <name> ──` or `── <name>: <label> ──`, the close line `── end <name> ──`, each a
# whole line. Every source line inside carries a gutter (`N<TAB>` in evidence, `  N: ` in
# hits), and search_hits defuses any other line starting with `──`, so quoted source can
# never forge the close line. "hits" is search's listing (feature_search_output).
FENCE_NAMES = ("evidence", "hits")
_FENCE_OPEN_RE = re.compile(rf"── ({'|'.join(FENCE_NAMES)})(:[^\n]*)? ──")

# The citation grammar (feature_evidence_pack FR-1, and FR-20 `cited`). A path is an
# optional root, directories, and a file name whose extension starts with a letter
# (`a.c`, `x.c++`), or, after at least one directory, any name (`src/Makefile`). So `12:30`,
# `e.g.:3` and `v1.2:3` are not paths. A path may not start inside a longer word or path
# (`example.com:8080` in a URL). It is followed by `:N[-M]` (`–` and `..` too; a closing
# backtick or bold mark may sit before the colon, as in "`a.c`:5-11", seen live), `#LN[-LM]`,
# or, in the same clause, `line(s) N[-M]`.
#
# ONE grammar on Linux and Windows, so an answer parses to the same (path, start, end)
# wherever it is read. It is the POSIX grammar (root `/` or `~/`, separator `/`) with two
# additions for a path written the Windows way: a backslash separates like `/` (a model may
# double it, as code does), and the root may be a drive, `C:\` or `C:/`, whose colon is
# therefore never taken for the one before the line number. A path may not start right after
# a backslash either, as it may not after a `/` (which also keeps a long `a\b\c\...` run
# linear). Text that holds no backslash and no drive root parses exactly as it did before the
# additions (tests/test_answer_signals.py compares the two grammars), so every POSIX citation
# in a ledger or a transcript reads as it always did. The path is kept as the answer wrote
# it; whether it names a known file is the system's question (igorlm.hostos.paths.names:
# separators, and letter case on Windows).
_LINE_NUM = r"(\d{1,9})(?!\d)"
_SEP = r"(?:/|\\{1,2})"
_ROOT = rf"(?:[A-Za-z]:{_SEP}|~?{_SEP})"
_DIR = rf"(?:[\w.~-]+{_SEP})"
_PATH = (rf"{_ROOT}?{_DIR}*[\w.-]*\w\.[A-Za-z][\w+-]{{0,9}}"
         rf"|{_ROOT}?{_DIR}+(?:[A-Za-z_.][\w.-]*)?")
_RANGE_SEP = r"(?:[-–]|\.\.)"
_SPAN_RE = re.compile(
    rf"(?<![\w/.~\\-])({_PATH})(?:"
    rf"[`*]{{0,2}}:{_LINE_NUM}(?:{_RANGE_SEP}{_LINE_NUM})?"
    rf"|#L{_LINE_NUM}(?:-L?{_LINE_NUM})?"
    rf"|[`*'\")\]]*[^\S\n]*(?:[(,:][^\S\n]*)?(?:(?:at|on|in)[^\S\n]+)?[Ll]ines?[^\S\n]+"
    rf"{_LINE_NUM}(?:[^\S\n]*{_RANGE_SEP}[^\S\n]*{_LINE_NUM})?)")
CITED_LIMIT = 20
CITED_PATH_CHARS = 120        # a longer path keeps its tail, so `cited` stays compact


class Span(NamedTuple):
    """One cited range: the path as the answer wrote it, and lines start..end (inclusive).
    A reversed range or line 0 is kept, with valid False, so it can be reported."""
    path: str
    start: int
    end: int

    @property
    def valid(self):
        """True for a range that can exist: 1 <= start <= end."""
        return 1 <= self.start <= self.end

    @property
    def label(self):
        """`path:N` or `path:N-M`, the citation as the evidence block names it."""
        lines = str(self.start) if self.start == self.end else f"{self.start}-{self.end}"
        return f"{self.path}:{lines}"

ERRSIG_CHARS = 100
_ERRSIG_WINDOW = 4_000        # chars masked before the cut, so a long path cannot fill it
# An absolute path, `/...` or one at a drive (`C:\...`, `C:/...`); a trailing ':' or '.' is
# punctuation after it, not part of it. A lone backslash starts none: `\n` in a quoted
# string is no path.
_ABS_PATH_RE = re.compile(r"(?<![\w~.])(?:[A-Za-z]:[\\/]|/)"
                          r"[^\s'\"`<>|;,()\[\]{}]*[^\s'\"`<>|;,()\[\]{}:.]")
_DIGITS_RE = re.compile(r"\d+")


def strip_footer(text):
    """The answer without its `[ms:<call_id>]` footer line. Every signal below reads this:
    the footer is bookkeeping, and its random id would otherwise split one error cause into
    one signature per call. Text without a last-line footer comes back unchanged."""
    text = text or ""
    body, _, last = text.rstrip().rpartition("\n")
    return body if _FOOTER_RE.fullmatch(last.strip()) else text


def fence_open(line):
    """The fence name (FENCE_NAMES) when `line` is the SERVER's open line of a fenced block,
    its labelled form `── <name>: <label> ──` (evidence.OPEN, search_hits' hits line), else
    None. Its close line is `── end <name> ──`. A bare `── <name> ──` is a line a model can
    write: _strip_fences strips it only when it is closed, and a reader that trusts the
    block's content (the bench grader's citation check) never takes it for the server's."""
    opened = _FENCE_OPEN_RE.fullmatch((line or "").rstrip())
    return opened.group(1) if opened and opened.group(2) else None


def _drop_blank_tail(lines):
    while lines and not lines[-1].strip():
        lines.pop()


def _end_open_block(kept, pending, labelled):
    """A block still open at the end of the text: the server's (labelled) was cut short and
    is dropped; a bare open line the model wrote is answer text and is kept."""
    if not pending:
        return
    if labelled:
        _drop_blank_tail(kept)
    else:
        kept += pending


def _strip_fences(text):
    """`text` without its fenced blocks (FENCE_NAMES) or the blank lines setting them apart.
    An open line followed by another open line before any close was answer text (a model
    can write one), so it stays. A block left open at the end (cut short) runs to the end
    only when its open line has the server's labelled form, `── <name>: <label> ──`."""
    if "── " not in text:
        return text
    kept, pending, inside, labelled = [], [], None, False
    for line in text.split("\n"):
        bare = line.rstrip()
        opened = _FENCE_OPEN_RE.fullmatch(bare)
        if opened:
            kept += pending                       # an earlier open line never closed
            pending, inside, labelled = [line], opened.group(1), bool(opened.group(2))
        elif inside is None:
            kept.append(line)
        elif bare == f"── end {inside} ──":
            pending, inside = [], None
            _drop_blank_tail(kept)
        else:
            pending.append(line)
    _end_open_block(kept, pending, labelled)
    return "\n".join(kept)


def answer_body(text):
    """The answer without its fenced blocks (the server-read evidence), footer kept: what the
    answer itself says. A server block (labelled open line) left open, an answer cut
    short, is stripped up to the footer. Text without a fence comes back unchanged."""
    text = text or ""
    body = strip_footer(text)
    return _strip_fences(body) + text[len(body):]


def _signal_text(text):
    """What every signal reads: the answer body, without the footer."""
    return _strip_fences(strip_footer(text))


def flags(text, is_error=False):
    """Flags (D11) raised by an answer, in FLAG_PATTERNS order. is_error adds ERROR."""
    text = _signal_text(text)
    out = [name for name, rx in FLAG_PATTERNS.items() if rx.search(text)]
    if is_error and "ERROR" not in out:
        out.append("ERROR")
    return out


def warning_entry(phrase):
    """The WARNING_PHRASES entry (pattern, flag) that a warning phrase (the text after the
    warning sign) falls under, or None when it is unlisted."""
    for (pattern, flag), (rx, _) in zip(WARNING_PHRASES, _WARNING_RES):
        if rx.match(phrase):
            return pattern, flag
    return None


def is_flagged(flag_list):
    """True when the answer carries a flag other than the neutral ones (D11 "no flag")."""
    return any(f not in NEUTRAL_FLAGS for f in flag_list)


def raw_paths(text):
    """Absolute raw-output paths the answer points at (D12), in order."""
    return RAW_RE.findall(_signal_text(text))


def nlines(text):
    """The `~N result lines scanned` count a search reports, or None."""
    m = NLINES_RE.search(_signal_text(text))
    return int(m.group(1).replace(",", "")) if m else None


def clip_path(path, limit):
    """`path` cut to at most `limit` chars, keeping its tail (the file name) behind a `…`."""
    if len(path) <= limit:
        return path
    return "…"[:max(0, limit)] + (path[-(limit - 1):] if limit > 1 else "")


def _iter_spans(text):
    """(Span, end offset) for every citation in `text`, in order, repeats included."""
    for m in _SPAN_RE.finditer(text):
        nums = m.groups()[1:]
        at = next(i for i in (0, 2, 4) if nums[i] is not None)
        start = int(nums[at])
        end = int(nums[at + 1]) if nums[at + 1] is not None else start
        yield Span(m.group(1), start, end), m.end()


def cited_spans(text, limit=CITED_LIMIT, drop_tail=0):
    """(spans, overflow): the distinct Spans the answer body cites, in order of first
    appearance, at most `limit`; overflow counts the distinct ones past it. A citation
    ending in the last `drop_tail` chars is skipped (an answer cut off mid-number)."""
    text = _signal_text(text)
    spans, seen, overflow = [], set(), 0
    for span, end in _iter_spans(text):
        if span in seen or end > len(text) - drop_tail:
            continue
        seen.add(span)
        if len(spans) < limit:
            spans.append(span)
        else:
            overflow += 1
    return spans, overflow


_BARE_LINE_RE = re.compile(r"\b[Ll]ines?[^\S\n]+\d{1,9}(?!\d)")


def bare_line_refs(text):
    """How many `line(s) N` mentions in the answer body name no file: cited_spans does not
    attribute them, so they get no evidence (a diagnostic for the deferred single-file
    decision, feature_evidence_pack)."""
    text = _signal_text(text)
    spans = [(m.start(), m.end()) for m in _SPAN_RE.finditer(text)]   # ordered, disjoint
    starts = [lo for lo, _ in spans]

    def attributed(pos):
        i = bisect.bisect_right(starts, pos) - 1
        return i >= 0 and pos < spans[i][1]
    return sum(1 for m in _BARE_LINE_RE.finditer(text) if not attributed(m.start()))


def citations(text, limit=CITED_LIMIT):
    """The citations an answer makes (FR-20 `cited`): distinct [path, first line] pairs in
    order of first appearance, at most `limit`, each path cut to its last CITED_PATH_CHARS.
    Read with cited_spans' grammar, from the answer body."""
    out, seen = [], set()
    if limit <= 0:
        return out
    for span, _ in _iter_spans(_signal_text(text)):
        pair = (clip_path(span.path, CITED_PATH_CHARS), span.start)
        if pair not in seen:
            seen.add(pair)
            out.append(list(pair))
            if len(out) >= limit:
                break
    return out


def cited_lines(text, path, name_flags=0):
    """Line numbers the answer cites for the file `path` (M2), from the whole answer.

    `<basename>:N` / `<basename>-N` cite that file directly; `line N`, `lines N-M`, `file: N`
    and `(N-M)` cite whichever file is under discussion (the first number of a range).
    `name_flags` are the `re` flags the basename is matched under: the caller's rule for how
    this system compares file names (igorlm.hostos.spelling.NAME_FLAGS)."""
    text = strip_footer(text)
    base = re.escape(os.path.basename(path or ""))
    nums = ({int(m.group(1))
             for m in re.finditer(rf"{base}[:\-]{_LINE_NO}", text, name_flags)}
            if base else set())
    for rx in _LINE_PATTERNS:
        nums.update(int(m.group(1)) for m in rx.finditer(text))
    return nums


def format_footer(call_id, note=None):
    """The `[ms:<call_id>]` last line that ties an answer to its ledger row (Phase 5;
    server._tracked appends it to every tool answer), or `[ms:<call_id> · <note>]` with the
    capacity footer's note. ValueError for a bad id, or a note that is empty, has outer
    spaces, holds `]` or a newline, or is over FOOTER_NOTE_MAX characters: emit and parse
    could not agree."""
    if not isinstance(call_id, str) or not FOOTER_ID_RE.fullmatch(call_id):
        raise ValueError(f"call_id must be 12 lowercase hex chars, got {call_id!r}")
    if note is None:
        return f"[ms:{call_id}]"
    text = f"[ms:{call_id}{FOOTER_SEP}{note}]" if isinstance(note, str) else ""
    if not _FOOTER_RE.fullmatch(text) or note != note.strip():
        raise ValueError(f"footer note must be 1-{FOOTER_NOTE_MAX} chars with no `]`, newline "
                         f"or outer space, got {note!r}")
    return text


def _last_footer(text):
    """The match of the footer on the answer's last non-blank line, else None."""
    lines = (text or "").rstrip().rsplit("\n", 1)
    return _FOOTER_RE.fullmatch(lines[-1].strip())


def parse_footer(text):
    """The call_id from an answer whose last non-blank line is the footer, else None."""
    m = _last_footer(text)
    return m.group(1) if m else None


def parse_footer_note(text):
    """The capacity note on the answer's footer line, None for the plain tag or no footer."""
    m = _last_footer(text)
    return m.group(2) if m else None


def error_signature(text):
    """A normalized failure signature (M14): what follows `IGORLM ERROR:` (or the text
    head, for a harness error with no marker), with absolute paths masked as `<path>` and
    digit runs as `#`, cut to 100 chars. None for an empty text."""
    text = _signal_text(text)
    at = text.find(ERROR_MARK)
    if at >= 0:
        text = text[at + len(ERROR_MARK):].lstrip(": ")
    head = text.strip()[:_ERRSIG_WINDOW]
    if not head:
        return None
    masked = _DIGITS_RE.sub("#", _ABS_PATH_RE.sub("<path>", head))
    return masked[:ERRSIG_CHARS].strip()
