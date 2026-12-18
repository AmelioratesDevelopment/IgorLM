"""narrow — locate's pre-narrowing: the keyword windows of an input too large to feed whole.

WHY (feature_offset_gaps_round2 Phase 1, 2026-11-06). locate was fed whole files: median
66 KB, 40% over 100 KB at a 35 s median, 165 blown budgets and 467 truncated inputs in 30
days. Over the threshold (IGORLM_LOCATE_NARROW_CHARS, 40,000 chars; the server decides)
the fast model is fed only the lines around the question's keywords instead:

  * keywords: identifiers, quoted strings and the CamelCase / snake_case parts of each
    identifier, at least 3 chars, stop words dropped, at most 12, longest first;
  * one pass over each file's lines finds the lines holding any keyword (EC-1.2);
  * a candidate window of ±30 lines around each hit line, scored by the distinct keywords
    inside it, each weighted by its rarity in the input (log(1 + lines / lines holding
    it)), then by its hit lines: when two windows hold as many keywords, the rarer ones
    win, so a named identifier outranks a common English word;
  * best-first, windows are added (merged with what they overlap or touch) while the
    rendered feed fits the budget; a window that does not fit is skipped, a smaller one
    may still fit;
  * every line keeps its TRUE line number: `=== FILE: path (lines shown: a-b, c-d of N) ===`
    and `... lines X-Y omitted ...` for each gap, so the model cites real lines and
    evidence.WindowLines verifies them against exactly what was shown.

No keyword, no hit, or no window that fits: plan() returns None and the caller feeds whole
files as before (FR-1.3). Pure: no I/O, stdlib only.
"""
import math
import re
from collections import Counter
from typing import NamedTuple

BUDGET = 40_000                 # IGORLM_LOCATE_NARROW_CHARS, read by the server
PAD = 30                        # lines each side of a hit line
MAX_KEYWORDS = 12
MIN_CHARS = 3
QUOTED_CHARS = 80               # a quoted string longer than this is prose, not a name
SCAN_CHARS = 8 * 1024 * 1024    # chars the server reads for one call's scan
MAX_CANDIDATES = 5_000          # windows considered per call, best first

# English function words, question words, and the words every locate question carries
# (the plan's list: function file line lines code where defined called).
STOP_WORDS = frozenset("""
a about above after again against all also am an and any are as at be because been before
being below between both but by can could did do does doing done down during each either
else even ever every few for from further get gets got had has have having he her here hers
herself him himself his how however i if in into is it its itself just let like may me
might more most must my myself near need no nor not now of off on once only or other ought
our ours ourselves out over own per please same shall she should show shows so some such
than that the their theirs them themselves then there these they this those through thus to
too under until up upon us use used uses using very via was way we were what whatever when
whenever where wherever whether which while who whom whose why will with within without
would yes yet you your yours yourself yourselves
function functions file files line lines code where defined define defines definition
called call calls caller callers find found locate located look
""".split())

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_QUOTED_RE = re.compile(rf'"([^"\n]{{{MIN_CHARS},{QUOTED_CHARS}}})"'
                        rf"|`([^`\n]{{{MIN_CHARS},{QUOTED_CHARS}}})`"
                        rf"|(?<![\w'])'([^'\n]{{{MIN_CHARS},{QUOTED_CHARS}}})'(?![\w'])")
_PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


class Window(NamedTuple):
    """One candidate window: lines lo..hi (true numbers), its rarity-weighted count of
    distinct keywords, and how many hit lines it holds."""
    lo: int
    hi: int
    score: float
    hits: int


class Narrowed(NamedTuple):
    """What the model is fed instead of whole files.

    content: the rendered windows of every file shown, joined as _gather joins files;
    fed: {path: ({line number: text}, total lines)}, exactly the lines shown (WindowLines);
    windows: how many merged windows; missed: the paths given but not shown (no keyword
    hit, or no window of theirs fit); scanned_chars: the chars the keyword pass read."""
    content: str
    fed: dict
    windows: int
    missed: list
    scanned_chars: int


def _parts(ident):
    """The snake_case and CamelCase parts of `ident` (`run_and_digest` -> run, and, digest;
    `HTTPServer` -> HTTP, Server), or [] when it has only one."""
    parts = [p for piece in ident.split("_") for p in _PART_RE.findall(piece)]
    return parts if len(parts) > 1 or (parts and parts[0] != ident) else []


def keywords(question):
    """The question's keywords, lower-cased: quoted strings, identifiers and their parts,
    each at least MIN_CHARS and not a stop word, at most MAX_KEYWORDS, longest first (ties
    in first-seen order). [] for a question with none (FR-1.1)."""
    words = [next(g for g in m.groups() if g) for m in _QUOTED_RE.finditer(question or "")]
    for ident in _IDENT_RE.findall(question or ""):
        words += [ident, *_parts(ident)]
    seen = []
    for word in words:
        key = word.strip().lower()
        if len(key) >= MIN_CHARS and key not in STOP_WORDS and key not in seen:
            seen.append(key)
    return sorted(seen, key=len, reverse=True)[:MAX_KEYWORDS]


def hit_lines(lines, kws):
    """{line number: frozenset of the keywords on it}: one pass over `lines` (EC-1.2),
    matching case-insensitively."""
    if not kws:
        return {}
    pattern = re.compile("|".join(map(re.escape, kws)), re.I)
    hits = {}
    for n, line in enumerate(lines, 1):
        if pattern.search(line):
            low = line.lower()
            hits[n] = frozenset(k for k in kws if k in low)
    return hits


def windows(hits, n_lines, weights, pad=PAD):
    """[Window], one per hit line: lines n-pad..n+pad clamped to the file, scored by the
    weights of the distinct keywords in it (1.0 for an unweighted one). A sliding count, so
    each hit line enters and leaves once."""
    order = sorted(hits)
    out, counts, first, nxt = [], Counter(), 0, 0
    for n in order:
        lo, hi = max(1, n - pad), min(n_lines, n + pad)
        while nxt < len(order) and order[nxt] <= hi:
            counts.update(hits[order[nxt]])
            nxt += 1
        while order[first] < lo:
            counts.subtract(hits[order[first]])
            first += 1
        score = sum(weights.get(k, 1.0) for k, c in counts.items() if c > 0)
        out.append(Window(lo, hi, score, nxt - first))
    return out


def _digits(n):
    return len(str(n))


def _file_overhead(path, total):
    """An upper bound on one file's rendered chars beyond its lines and per-window marks:
    the header's fixed text, one extra gap line and the blank line joining files."""
    return len(path) + 3 * _digits(total) + 64


def _window_overhead(total):
    """An upper bound on what one more window adds: its `a-b, ` in the header and the
    `... lines X-Y omitted ...` line before it."""
    return 4 * _digits(total) + 32


def _runs(numbers):
    """[(lo, hi)]: the sorted line numbers as maximal runs of consecutive lines."""
    runs = []
    for n in numbers:
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return [tuple(r) for r in runs]


def _cost(window, chosen, lines):
    """(the lines `window` adds to `chosen`, their rendered chars) for one file."""
    new = [n for n in range(window.lo, window.hi + 1) if n not in chosen]
    return new, sum(_digits(n) + len(lines[n - 1]) + 2 for n in new)


def select(files, budget):
    """{path: [(lo, hi)]}: candidate windows of every file ([(path, lines, [Window])]),
    best first (score, then hit lines, then input order), each added with what it overlaps
    or touches while the rendered feed stays within `budget` chars; {} when none fits."""
    ranked = sorted(((w, i) for i, (_, _, ws) in enumerate(files) for w in ws),
                    key=lambda t: (-t[0].score, -t[0].hits, t[1], t[0].lo))[:MAX_CANDIDATES]
    chosen, used = [set() for _ in files], 0
    for w, i in ranked:
        path, lines, _ = files[i]
        new, cost = _cost(w, chosen[i], lines)
        if not new:
            continue
        if not chosen[i]:
            cost += _file_overhead(path, len(lines))
        if len(new) == w.hi - w.lo + 1 and w.lo - 1 not in chosen[i] \
                and w.hi + 1 not in chosen[i]:
            cost += _window_overhead(len(lines))          # a window of its own
        if used + cost <= budget:
            chosen[i].update(new)
            used += cost
    return {files[i][0]: _runs(sorted(c)) for i, c in enumerate(chosen) if c}


def _span(lo, hi):
    return str(lo) if lo == hi else f"{lo}-{hi}"


def _gap(lo, hi):
    return f"... line {lo} omitted ..." if lo == hi else f"... lines {lo}-{hi} omitted ..."


def render(path, total, spans, lines):
    """One file as the model sees it: the header naming the spans shown, each line behind
    its TRUE `N<TAB>` number, every gap (before, between, after) named."""
    rows = [f"=== FILE: {path} (lines shown: {', '.join(_span(a, b) for a, b in spans)} "
            f"of {total}) ==="]
    prev = 0
    for lo, hi in spans:
        if lo > prev + 1:
            rows.append(_gap(prev + 1, lo - 1))
        rows += [f"{n}\t{lines[n - 1]}" for n in range(lo, hi + 1)]
        prev = hi
    if prev < total:
        rows.append(_gap(prev + 1, total))
    return "\n".join(rows)


def _weights(scanned):
    """{keyword: log(1 + lines scanned / lines holding it)}: the rarer, the heavier."""
    n_lines = sum(len(lines) for _, lines, _ in scanned) or 1
    df = Counter(k for _, _, hits in scanned for found in hits.values() for k in found)
    return {k: math.log(1 + n_lines / c) for k, c in df.items()}


def plan(files, question, budget=BUDGET):
    """Narrowed, or None when nothing narrows (no keyword, no hit, no window that fits
    `budget`): the caller then feeds whole files (FR-1.3). `files` is [(path, lines)], each
    file's complete lines without their newlines, in input order."""
    kws = keywords(question)
    if not kws or budget <= 0:
        return None
    scanned = [(path, lines, hit_lines(lines, kws)) for path, lines in files]
    weights = _weights(scanned)
    if not weights:
        return None
    picked = select([(p, lines, windows(hits, len(lines), weights))
                     for p, lines, hits in scanned], budget)
    if not picked:
        return None
    parts, fed = [], {}
    for path, lines, _ in scanned:
        spans = picked.get(path)
        if spans and path not in fed:
            parts.append(render(path, len(lines), spans, lines))
            fed[path] = ({n: lines[n - 1] for lo, hi in spans for n in range(lo, hi + 1)},
                         len(lines))
    return Narrowed("\n\n".join(parts), fed, sum(len(picked[p]) for p in fed),
                    [p for p, _, _ in scanned if p not in fed],
                    sum(sum(map(len, lines)) + len(lines) for _, lines, _ in scanned))

