"""locate — the pure half of the `locate` tool: prompt, parse, verify, shape, render.

WHY (feature_igorlm_share_boost A.3, 2026-10-19). Claude often reads 300-800 lines to
find the 30-80 it needs. locate asks the fast local model WHERE, and hands back only
`path:START-END  label` lines that the server checked against the exact lines the model was
fed, so Claude reads a few verified ranges instead of a whole region:

  * parse: one range per line through answer_signals.cited_spans (the one citation grammar),
    its label the words after it, at most 10, code punctuation dropped; NONE means nothing;
  * verify: evidence.verify_spans, the evidence pack's own judge, against MemoryLines (what
    the model saw); a range in a file not fed, past the lines shown, reversed or naming an
    ambiguous basename is dropped and counted, never repaired;
  * shape: padded by 2 lines and clamped to the file, overlapping or adjacent ranges of a
    file merged, `wide` past 80 lines, capped at max_hits after merging;
  * render: a one-line header saying how to Read them, the ranges, one line for the dropped.

feature_offset_gaps_round2 Phase 1 (2026-11-06): the fed lines may be SPARSE, the keyword
windows narrow.plan chose from a large input ({path: ({line: text}, total)}); they are
verified against evidence.WindowLines, one span per verdict so a hole before one span
cannot drop another, and padding never reaches an unshown line. With excerpt=True the hits'
own lines, verbatim from the fed lines, follow in an evidence-fenced block (at most
evidence.BLOCK_LINES lines / BLOCK_CHARS chars; the hit the caps cut names the Read that
finishes it), so a "show me the lines" question needs no follow-up Read.

The server (server.locate) is the thin wire: gather or narrow, the model call, the ledger
row, the journal's cite records. A hit keeps the fed file's path as its key; what is printed
is that path in the one spelling IgorLM prints (hostos.paths.shown). Stdlib only.
"""
import re
from typing import NamedTuple

from igorlm import answer_signals as sig
from igorlm import evidence
from igorlm.hostos import paths as hostpaths

PAD = 2
WIDE_LINES = 80
LABEL_WORDS = 10
_NONE_RE = re.compile(r"^\W*none\W*$", re.I)
_WORD_RE = re.compile(r"[A-Za-z0-9_][\w.\-/']*")
# The excerpt is fenced with the evidence block's own grammar (answer_signals.FENCE_NAMES),
# so the row's citations and flags, and the analyzer, read the answer without it.
EXCERPT_OPEN = "── evidence: excerpt (verbatim, from the file) ──"
_SYSTEM = (
    "You locate code and text for a reader who will open only the lines you name.\n"
    "Output ONLY lines of the form `path:START-END — up to 8 words`, best first, at most "
    "{n} lines.\n"
    "Copy the path exactly from its === FILE: header. Use the line numbers before each TAB.\n"
    "Cover the whole relevant block, function or section, but no more than 60 lines; use "
    "several lines for several places.\n"
    "If nothing is relevant, output exactly NONE.\n"
    "Example:\n"
    "/src/app/config.py:40-72 — load_config reads and validates the file\n"
    "/src/app/main.py:12-18 — main calls load_config at startup")


class Kept(NamedTuple):
    """A verified range: the fed file's path, its first and last line, the label."""
    path: str
    start: int
    end: int
    label: str


class Hit(NamedTuple):
    """A range as rendered: shaped, and `wide` when it spans more than WIDE_LINES."""
    path: str
    start: int
    end: int
    label: str
    wide: bool


class Located(NamedTuple):
    """locate's answer for one pass: `text` (header, ranges, the excerpt when asked), the
    `hits`, the lines `excerpted` ([(path, first, last)], verbatim in the text), the chars
    the excerpt added, and `read_chars`, the chars of the hit lines NOT excerpted: what
    Claude reads next (FR-1.6)."""
    text: str
    hits: list
    excerpted: list
    excerpt_chars: int
    read_chars: int


def system_prompt(max_hits):
    """The format-only system prompt, asking for at most `max_hits` ranges."""
    return _SYSTEM.format(n=max_hits)


def _label(line, span):
    """The words after the span on its line, at most LABEL_WORDS, code punctuation dropped."""
    rng = (str(span.start) if span.start == span.end
           else rf"{span.start}\s*(?:[-–]|\.\.)\s*L?{span.end}")
    m = re.search(re.escape(span.path) + rf".*?(?<!\d){rng}(?!\d)", line)
    words = _WORD_RE.findall((line[m.end():] if m else "").replace("`", " "))
    return " ".join(w.rstrip(".-/'") for w in words[:LABEL_WORDS])


def parse(text):
    """[(Span, label)] for each line of the model's answer that names a range; [] for NONE."""
    if _NONE_RE.match(text.strip()):
        return []
    out = []
    for line in text.splitlines():
        spans, _ = sig.cited_spans(line, limit=1)
        if spans:
            out.append((spans[0], _label(line, spans[0])))
    return out


def verify(parsed, source):
    """([Kept] in answer order, how many were dropped): only what `source` verifies. One
    span per verdict: a sparse source counts its lines once per fetch, so in a batch a hole
    before one span would drop another; for MemoryLines the verdicts are the same."""
    verdicts = [evidence.verify_spans([span], source)[0] for span, _ in parsed]
    kept = [Kept(key, span.start, span.end, label)
            for (span, label), (key, _) in zip(parsed, verdicts) if key is not None]
    return kept, len(parsed) - len(kept)


def _merge(padded):
    """Overlapping or adjacent ranges of one file merged, kept in first-mention order with
    the first-mentioned label."""
    merged = []                                  # [order, Kept]
    for order, k in sorted(enumerate(padded), key=lambda t: (t[1].path, t[1].start)):
        last = merged[-1] if merged else None
        if last and last[1].path == k.path and k.start <= last[1].end + 1:
            label = last[1].label if last[0] <= order else k.label
            last[1] = last[1]._replace(end=max(last[1].end, k.end), label=label)
            last[0] = min(last[0], order)
        else:
            merged.append([order, k])
    return [k for _, k in sorted(merged, key=lambda t: t[0])]


def _pad(k, shown):
    """`k` widened by up to PAD lines each side, over shown lines only."""
    start, end = k.start, k.end
    while start > k.start - PAD and start - 1 in shown:
        start -= 1
    while end < k.end + PAD and end + 1 in shown:
        end += 1
    return k._replace(start=start, end=end)


def shape(kept, totals, max_hits, shown=None):
    """[Hit]: each range padded by PAD and clamped to its file ({path: lines}), or with
    `shown` ({path: the line numbers fed}) to the window it lies in, merged, marked wide past
    WIDE_LINES, at most `max_hits`."""
    padded = [_pad(k, shown[k.path] if shown is not None
                   else range(1, totals.get(k.path, k.end) + 1)) for k in kept]
    return [Hit(k.path, k.start, k.end, k.label, k.end - k.start + 1 > WIDE_LINES)
            for k in _merge(padded)[:max_hits]]


def _n(count, noun):
    return f"{count} {noun}" + ("" if count == 1 else "s")


def _dropped(count):
    return f"{_n(count, 'cited range')} dropped: not in the lines read"


def render(hits, dropped, n_files, excerpt=False):
    """The answer: a header and one `path:START-END  label` line per hit, then one line for
    the dropped; with no hit, one "nothing located" line (not an error, FR-5). The header
    names excerpt=True when it is off, and the excerpt below when it is on (FR-1.5)."""
    if not hits:
        tail = f"; {_dropped(dropped)}" if dropped else ""
        return (f"nothing located in {_n(n_files, 'file')} for this question — use "
                f"mcp__igorlm__digest for an overview{tail}.")
    files = len({h.path for h in hits})
    how = (", their text in the excerpt below: Read with offset=START, limit=END-START+1 "
           "only what it leaves out" if excerpt else
           ": Read each with offset=START, limit=END-START+1, or call again with "
           "excerpt=True for the text")
    rows = [f"{_n(len(hits), 'range')} in {_n(files, 'file')}{how}"]
    rows += [f"{hostpaths.shown(h.path)}:{h.start}-{h.end}  {h.label or '(no label)'}"
             + (" (wide)" if h.wide else "") for h in hits]
    return "\n".join(rows + ([f"({_dropped(dropped)})"] if dropped else []))


def _sparse(fed):
    """True when `fed` holds keyword windows ({line: text}), not whole lists of lines."""
    return any(isinstance(lines, dict) for lines, _ in fed.values())


def _lines(fed, path, start, end):
    """[(n, text)] of the fed lines start..end of `path` that were shown."""
    lines, _ = fed[path]
    if isinstance(lines, dict):
        return [(n, lines[n]) for n in range(start, end + 1) if n in lines]
    return [(n, lines[n - 1]) for n in range(max(1, start), min(end, len(lines)) + 1)]


def _fit(rows, max_rows, room):
    """How many leading `rows` fit in `max_rows` rows and `room` chars (newlines counted)."""
    n = 0
    for row in rows[:max_rows]:
        room -= len(row) + 1
        if room < 0:
            break
        n += 1
    return n


def _capped(cut, hits, max_lines, max_chars):
    """The excerpt's one loud line when the caps cut it at hit index `cut` (whose first
    unshown line is the second item), else None."""
    if cut is None:
        return None
    i, nxt = cut
    h, rest = hits[i], len(hits) - i - 1
    path = hostpaths.shown(h.path)
    more = f"; {_n(rest, 'more range')} not excerpted" if rest else ""
    return (f"⚠ evidence capped: the excerpt stops at {max_lines} lines / {max_chars:,} chars"
            f" — Read {path} offset={nxt} limit={h.end - nxt + 1} for the rest of "
            f"{path}:{h.start}-{h.end}{more}")


def excerpt_block(hits, fed, max_lines=evidence.BLOCK_LINES, max_chars=evidence.BLOCK_CHARS):
    """(text to append, [(path, first, last)] shown) for `hits` in answer order: a blank line,
    then the fenced block, each hit as `✓ path:a-b` and its fed lines verbatim behind an
    `N<TAB>` gutter, until max_lines lines or max_chars chars; the hit the caps cut names
    the Read that finishes it. ("", []) without hits (FR-1.5)."""
    if not hits:
        return "", []
    rows, shown, cut = [], [], None
    lines_left, chars_left = max_lines, max_chars
    for i, h in enumerate(hits):
        body = [f"{n}\t{text}" for n, text in _lines(fed, h.path, h.start, h.end)]
        head = f"✓ {hostpaths.shown(h.path)}:{h.start}-{h.end}"
        n = _fit(body, lines_left, chars_left - len(head) - 1)
        if n:
            last = h.start + n - 1
            rows += [f"✓ {sig.Span(hostpaths.shown(h.path), h.start, last).label}"] + body[:n]
            shown.append((h.path, h.start, last))
            lines_left -= n
            chars_left -= len(head) + 1 + sum(len(r) + 1 for r in body[:n])
        if n < len(body):
            cut = (i, h.start + n)
            break
    capped = _capped(cut, hits, max_lines, max_chars)
    block = [EXCERPT_OPEN] + rows + ([capped] if capped else []) + [evidence.CLOSE]
    return "\n\n" + "\n".join(block), shown


def _unexcerpted(h, shown):
    """Hit `h`'s first line not in the excerpt (the excerpt shows a prefix of a hit)."""
    return next((last + 1 for p, a, last in shown if (p, a) == (h.path, h.start)), h.start)


def answer(text, fed, max_hits, excerpt=False):
    """Located for the model's `text` over `fed`, exactly what the model saw: _gather's
    {path: (lines, total)}, or the narrowed {path: ({line: text}, total)} (WindowLines)."""
    sparse = _sparse(fed)
    source = evidence.WindowLines(fed) if sparse else evidence.MemoryLines(fed)
    kept, dropped = verify(parse(text), source)
    hits = shape(kept, {path: len(lines) for path, (lines, _) in fed.items()}, max_hits,
                 {path: lines for path, (lines, _) in fed.items()} if sparse else None)
    head = render(hits, dropped, len(fed), excerpt)
    block, shown = excerpt_block(hits, fed) if excerpt else ("", [])
    read = [h._replace(start=_unexcerpted(h, shown)) for h in hits]
    return Located(head + block, hits, shown, len(block),
                   range_chars([h for h in read if h.start <= h.end], fed))


def range_chars(hits, fed):
    """The chars of the located lines that were fed (newlines included): what Claude
    reads next."""
    return sum(len(line) + 1 for h in hits for _, line in _lines(fed, h.path, h.start, h.end))


def avoided(fed_chars, ranges_chars, out_chars):
    """FR-6's honest avoided tokens: (fed - located ranges - returned) / 4, signed."""
    return (fed_chars - ranges_chars - out_chars) // 4
