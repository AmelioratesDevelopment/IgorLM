"""The evidence pack: the lines an answer cites, read verbatim by the server, not the model.

WHY THIS EXISTS. After 34.3% of IgorLM answers Claude read the cited file anyway, and 83% of
those reads landed on the cited lines (feature_evidence_pack, 2026-10-12 baseline): the
answers found the right lines but did not hand over text Claude could rely on. So after the
model answers (and after any grounding gate passed), digest, search, clew_digest and
clew_explore append the cited lines themselves, read mechanically from the source:

  * citations are parsed by answer_signals.cited_spans, the one citation grammar;
  * each resolves through a line source: MemoryLines (digest: exactly the text the model was
    fed, so nothing else can be read) or DiskLines (search and clew: realpath containment
    under the call's roots, `.git/` refused, a per-call byte budget);
  * a verified citation is marked ✓ and excerpted with its context, overlapping excerpts
    merged; every other one gets an `unverified` line naming its reason;
  * caps per citation, per block and per line, and one loud line naming whatever was left
    out.

pick_arm() decides per call whether evidence is on, off, or held out for the A/B the user
decided on 2026-10-12. Nothing is kept between calls apart from that A/B's window (NFR-6).
Stdlib only, and no server import: the suite runs on the system python3.

PATHS ON THE TWO SYSTEMS. A citation is matched to a file as the system compares paths
(igorlm.hostos.paths: either separator and any letter case on Windows, where a path may also
start at a drive), and every path a block prints is spelled by hostos.paths.shown: the same
relative name on both systems, an absolute one that can be pasted into a Read call.
"""
import os
from typing import NamedTuple

from igorlm import answer_signals as sig
from igorlm import holdout
from igorlm.hostos import paths as hostpaths

# The fence. answer_signals.FENCE_NAMES holds its grammar, and every signal strips it; these
# literals are what tests/test_answer_signals.py T-07 finds emitted.
OPEN = "── evidence: cited lines, verbatim (read by the server, not the model) ──"
CLOSE = "── end evidence ──"
STALE_NOTE = ("⚠ lines may have moved: the clew index was behind the files when this was "
              "answered; the lines below are read from the files as they are now")

# Caps (FR-3), each env-tunable but the per-citation and per-line ones. The block's lines
# and chars count the ✓ excerpts (headers included); marks and fences come on top.
ENV_ON = "IGORLM_EVIDENCE"                     # 0/false/off/no: the server-wide kill switch
CONTEXT = 2                                    # IGORLM_EVIDENCE_CONTEXT
PER_CITE_LINES = 10
BLOCK_LINES = 40                               # IGORLM_EVIDENCE_LINES
BLOCK_CHARS = 2_400                            # IGORLM_EVIDENCE_CHARS
LINE_CHARS = 200
SCAN_BYTES = 32 * 1024 * 1024                  # IGORLM_EVIDENCE_SCAN_BYTES, per call
CUT_TAIL = 24          # a cut-off answer's citation this close to its end may have lost digits

# The holdout A/B (user decision 2026-10-12): this share of eligible calls gets no evidence
# (and no evidence prompt sentence) until the window closes, HOLDOUT_DAYS after the first
# eligible call, which writes HOLDOUT_FILE in the state directory.
ARM_ON, ARM_HOLDOUT, ARM_OFF = holdout.ARM_ON, holdout.ARM_HOLDOUT, "off"
HOLDOUT_FRACTION = 0.0                         # IGORLM_EVIDENCE_HOLDOUT; 0.20 until 2026-11-06
HOLDOUT_DAYS = 14                              # IGORLM_EVIDENCE_HOLDOUT_DAYS
HOLDOUT_END_ENV = "IGORLM_EVIDENCE_HOLDOUT_END"   # an ISO date: an explicit end
HOLDOUT_FILE = "evidence-holdout.json"

HOLDOUT_MAX_DAYS = holdout.MAX_DAYS            # an absurd window length is clamped to this

NOT_FED = "not among the digested files"
NOT_SHOWN = "not among the files the model was shown"
NOT_IN_SCOPE = "not in scope"
NO_FILE = "no such file"
INVALID_RANGE = "invalid range"
_REASON_RANK = {NO_FILE: 0, NOT_SHOWN: 1, NOT_IN_SCOPE: 2}      # the reason a refusal gives
_LIMIT_REASONS = {"scan": "file too large to scan", "binary": "binary file",
                  "budget": "the scan budget for this call was used up",
                  "unreadable": "file cannot be read"}
_CHUNK = 64 * 1024                             # disk reads, counted in C between cited lines


class Caps(NamedTuple):
    """One call's limits, read once from the environment (read_caps)."""
    on: bool
    context: int
    per_cite: int
    lines: int
    chars: int
    line_chars: int
    scan_bytes: int


_env_num = holdout.env_num


_FALSE_WORDS = frozenset({"0", "false", "off", "no"})


def _killed(env):
    """True when the server-wide kill switch is set: 0, false, off or no, in any case."""
    return str(env.get(ENV_ON, "1")).strip().lower() in _FALSE_WORDS


def read_caps(env=None):
    """The caps for one call, from `env` (default os.environ); a malformed knob keeps its
    default."""
    env = os.environ if env is None else env

    def num(name, default):
        value = _env_num(env, name, default)
        return default if value is None else value
    return Caps(not _killed(env), num("IGORLM_EVIDENCE_CONTEXT", CONTEXT),
                PER_CITE_LINES, num("IGORLM_EVIDENCE_LINES", BLOCK_LINES),
                num("IGORLM_EVIDENCE_CHARS", BLOCK_CHARS), LINE_CHARS,
                num("IGORLM_EVIDENCE_SCAN_BYTES", SCAN_BYTES))


# ---- line sources ----------------------------------------------------------------------
# Both answer resolve(token) -> (key, None) | (None, reason); fetch(key, ranges) -> (got,
# count, limit): got {line number: text} for the lines `ranges` ([(lo, hi)], 1-based,
# inclusive) ask for, count the lines that exist up to the last one asked, limit None or
# (kind, n) when fewer exist; and display(key) -> the excerpt label.
def _verdict(found, reason):
    """(key, None) for exactly one match, else (None, the reason)."""
    if len(found) == 1:
        return next(iter(found)), None
    if found:
        return None, f"ambiguous ({len(found)} files match)"
    return None, reason


def _wanted(ranges, n):
    return any(lo <= n <= hi for lo, hi in ranges)


def _next_wanted(ranges, n):
    """The first line at or after `n` that `ranges` ask for, or None."""
    return min((max(lo, n) for lo, hi in ranges if hi >= n), default=None)


def _names(path, token):
    """True when the normalized `token` names `path`: the same path, or its tail at a
    separator, as the system compares paths (hostpaths.names)."""
    return (hostpaths.names(path, token)
            or (hostpaths.absolute(token) and hostpaths.same(os.path.abspath(path), token)))


def _naming(paths, token):
    """The `paths` the normalized `token` names (_names). A token that starts at a root
    (`/quarry/orders.py`; on Windows also `C:\\quarry\\orders.py`) and names none of them is
    tried once more without its root, as a tail at a component boundary
    (bug_bench_unverified_citations Defect A: a model wrote `/quarry/orders.py` for
    `<corpus>/sources/quarry/orders.py`); a relative path counts as rooted, so
    `/relay/store.py` names the known path `relay/store.py`. The caller still needs exactly
    one match (_verdict), so a shared tail stays ambiguous."""
    found = [p for p in paths if _names(p, token)]
    tail = None if found else hostpaths.unrooted(token)
    if not tail:
        return found
    return [p for p in paths if hostpaths.names(p, tail)]


class MemoryLines:
    """The lines the model was fed (digest): {path: (lines, total)}, `lines` the complete
    lines it saw, `total` the file's line count when it saw the whole file, else None.
    Nothing is read from disk, so nothing outside the fed files can be."""

    def __init__(self, files):
        self.files = dict(files)

    def resolve(self, token):
        """(path, None) for the one fed file `token` names, else (None, the reason)."""
        want = os.path.normpath(os.path.expanduser(token))
        return _verdict(set(_naming(self.files, want)), NOT_FED)

    def fetch(self, key, ranges):
        """The fed lines `ranges` ask for (see the line-source contract above)."""
        lines, total = self.files[key]
        stop = max(hi for _, hi in ranges)
        got = {n: lines[n - 1] for lo, hi in ranges for n in range(lo, min(hi, len(lines)) + 1)}
        if stop <= len(lines):
            return got, stop, None
        return got, len(lines), ("eof", total) if total is not None else ("shown", len(lines))

    def display(self, key):
        """The excerpt label: the path as the caller gave it, in the one spelling IgorLM
        prints (hostpaths.shown)."""
        return hostpaths.shown(key)


def _first_unshown(shown, lo, hi):
    """The first line in lo..hi that `shown` lacks, or None; walks one shown run at most."""
    n = lo
    while n <= hi and n in shown:
        n += 1
    return n if n <= hi else None


class WindowLines(MemoryLines):
    """The keyword windows the model was fed (locate over a narrowed input,
    feature_offset_gaps_round2 Task 1.2): {path: ({line number: text}, total)}, only the
    lines shown, each under its TRUE number, and `total` the file's line count. Resolves
    and labels like MemoryLines; only fetch differs.

    A hole is reported as the end of the lines shown: the count stops before the first line
    asked that was not shown, with ("shown", that count), or ("eof", total) when the hole is
    past the file's end. _verify keeps a span only when its last line is within the count,
    so a span with an unshown line is never kept (NFR-1.2). The count is one per fetch, so
    in a batch a hole before a span drops that span too (safe, not exact): locate asks for
    one span per verdict."""

    def fetch(self, key, ranges):
        """The shown lines `ranges` ask for, up to the first hole (see the contract above)."""
        shown, total = self.files[key]
        holes = [n for n in (_first_unshown(shown, lo, hi) for lo, hi in ranges)
                 if n is not None]
        last = min(holes) - 1 if holes else max(hi for _, hi in ranges)
        got = {n: shown[n] for lo, hi in ranges for n in range(lo, min(hi, last) + 1)}
        if not holes:
            return got, last, None
        if total is not None and last >= total:
            return got, total, ("eof", total)
        return got, last, ("shown", last)


class _LineCounter:
    """Counts the lines of a byte stream fed chunk by chunk, keeping only those `ranges` ask
    for: a run of other lines is passed over with bytes.count/split, never decoded."""

    def __init__(self, ranges):
        self.ranges, self.got, self.seen, self.part, self.last = ranges, {}, 0, [], b""

    def feed(self, chunk):
        """Count `chunk`'s lines, keeping the wanted ones (a line may span chunks)."""
        if chunk:
            self.last = chunk[-1:]
        start = 0
        while start < len(chunk):
            nxt = _next_wanted(self.ranges, self.seen + 1)
            if nxt is None:
                return
            if nxt > self.seen + 1:
                start = self._skip(chunk, start, nxt - self.seen - 1)
            else:
                start = self._take(chunk, start)

    def _skip(self, chunk, start, lines):
        """Count up to `lines` unwanted lines from `start`; where the next line starts."""
        n = chunk.count(b"\n", start)
        if n < lines:
            self.seen += n
            return len(chunk)
        rest = chunk[start:].split(b"\n", lines)[-1]
        self.seen += lines
        return len(chunk) - len(rest)

    def _take(self, chunk, start):
        """Collect the wanted line starting at `start`; it may go on in the next chunk."""
        end = chunk.find(b"\n", start)
        self.part.append(chunk[start:] if end < 0 else chunk[start:end])
        if end < 0:
            return len(chunk)
        self._keep()
        return end + 1

    def _keep(self):
        self.seen += 1
        self.got[self.seen] = b"".join(self.part).decode("utf-8", "replace").rstrip("\r")
        self.part = []

    def finish(self):
        """At the end of the file: a last line without a newline still counts."""
        if self.last not in (b"", b"\n"):
            if _wanted(self.ranges, self.seen + 1):
                self._keep()
            else:
                self.seen += 1


def _scan(f, ranges, budget):
    """Stream binary `f` up to the last line `ranges` ask for, reading at most `budget`
    bytes: (got, count, limit, bytes read), as the line-source contract describes. A NUL
    byte in any chunk read marks the file binary, as grep's heuristic does, so a NUL up to
    one chunk past the last cited line counts too."""
    stop = max(hi for _, hi in ranges)
    lines, used = _LineCounter(ranges), 0
    while lines.seen < stop:
        chunk = f.read(min(_CHUNK, budget - used + 1))       # one byte past the budget, at most
        if not chunk:
            lines.finish()
            break
        used += len(chunk)
        over = used > budget
        chunk = chunk[:len(chunk) - max(0, used - budget)]
        if b"\0" in chunk:
            return {}, 0, ("binary", 0), used
        lines.feed(chunk)
        if over:
            return lines.got, min(lines.seen, stop), ("scan", 0), used
    count = min(lines.seen, stop)
    return lines.got, count, None if count >= stop else ("eof", count), used


def _escape(c):
    return f"\\x{ord(c):02x}" if ord(c) <= 0xFF else f"\\u{ord(c):04x}"


def _printable(text):
    """`text` with control and other unprintable characters escaped, so a label stays on
    its one line."""
    return "".join(c if c.isprintable() else _escape(c) for c in text)


class DiskLines:
    """Lines read from disk inside a call's scope: search's targets, or a clew repo root.
    Every candidate is realpath'd (symlinks resolved) and must lie under a root, outside any
    `.git/`, before it is even stat'ed as a file. Reads go up to the last line needed, within
    one byte budget for the whole call. `known_paths`, when given, are the files whose
    content the model was shown (search's hit files, the clew results' files): only those
    may be quoted, and a bare file name resolves by a unique tail among them. Excerpts are
    labelled relative to `display_base` when given."""

    def __init__(self, roots, known_paths=None, scan_bytes=None, display_base=None):
        absolute = [os.path.abspath(os.path.expanduser(r)) for r in roots]
        self.roots = [os.path.realpath(r) for r in absolute]
        self.bases = [r if os.path.isdir(r) else os.path.dirname(r) for r in absolute]
        self.known = None if known_paths is None else list(dict.fromkeys(known_paths))
        self.cap = read_caps().scan_bytes if scan_bytes is None else scan_bytes
        self.budget = self.cap
        self.display_base = display_base
        self.shown_as, self._known_reals = {}, None

    def _in_scope(self, real):
        for root in self.roots:
            rel = hostpaths.below(real, root)
            if rel is not None:
                return ".git" not in hostpaths.key(rel).split(os.sep)
        return False

    def _candidates(self, name):
        """The paths `name` may mean: itself when it names one place (hostpaths.absolute),
        else joined to each root. On Windows a path that starts at a separator but at no
        drive (`\\x`, `/x`) is joined too, which puts it on the root's drive: never on
        whatever drive the daemon happens to stand on."""
        path = os.path.expanduser(name)
        if hostpaths.absolute(path):
            return [os.path.normpath(path)]
        return [os.path.normpath(os.path.join(base, path)) for base in self.bases]

    def _shown(self, real):
        """True when the model was shown file `real`, or no known paths restrict the call."""
        if self.known is None:
            return True
        if self._known_reals is None:
            self._known_reals = {hostpaths.key(os.path.realpath(c)) for k in self.known
                                 for c in self._candidates(k)}
        return hostpaths.key(real) in self._known_reals

    def _refusal(self, real):
        """None when `real` may be quoted, else why not. Scope comes first, so a path
        outside it is never stat'ed."""
        if not self._in_scope(real):
            return NOT_IN_SCOPE
        if not os.path.isfile(real):
            return NO_FILE
        return None if self._shown(real) else NOT_SHOWN

    def _classify(self, candidates):
        """({realpath: candidate} of quotable files, the reason when there are none)."""
        found, reason = {}, NO_FILE
        for cand in candidates:
            real = os.path.realpath(cand)
            why = self._refusal(real)
            if why is None:
                found.setdefault(real, cand)
            else:
                reason = max(reason, why, key=_REASON_RANK.get)
        return found, reason

    def resolve(self, token):
        """(realpath, None) for the one quotable file `token` names: as given, joined to a
        root, then by a unique tail among the known paths; else (None, the reason)."""
        found, reason = self._classify(self._candidates(token))
        if not found and self.known:
            want = os.path.normpath(token)
            tails = _naming(self.known, want)
            found, more = self._classify(c for k in tails for c in self._candidates(k))
            reason = max(reason, more, key=_REASON_RANK.get)
        for real, cand in found.items():
            self.shown_as.setdefault(real, cand)
        return _verdict(found, reason)

    def fetch(self, key, ranges):
        """The lines `ranges` ask for (see the line-source contract above), within the
        call's byte budget. A file that meets a budget others already spent says so
        (`budget`); one too large for the whole budget says that (`scan`)."""
        whole = self.budget >= self.cap
        if self.budget <= 0 and not whole:
            return {}, 0, ("budget", 0)           # spent by earlier files: nothing to read
        try:
            with open(key, "rb") as f:
                got, count, limit, used = _scan(f, ranges, self.budget)
        except OSError:
            return {}, 0, ("unreadable", 0)
        self.budget = max(0, self.budget - used)  # _scan reads one byte past to detect it
        if limit == ("scan", 0) and not whole:
            limit = ("budget", 0)
        return got, count, limit

    def display(self, key):
        """The excerpt label: the path as resolved, relative to display_base if under it,
        in the one spelling IgorLM prints (hostpaths.shown)."""
        shown = self.shown_as.get(key, key)
        if self.display_base:
            rel = hostpaths.below(shown, self.display_base)
            if rel is not None:
                return hostpaths.shown(rel)
        return hostpaths.shown(shown)


# ---- the block ---------------------------------------------------------------------------
def _stats(chars=0, cited=0, ok=0, unverified=0, capped=0):
    return {"evidence_chars": chars, "ev_cited": cited, "ev_ok": ok,
            "ev_unverified": unverified, "ev_capped": capped}


def _lines_word(n):
    return f"{n:,} line" + ("" if n == 1 else "s")


def _limit_reason(limit, line):
    """Why cited `line` is not among the lines a source gave."""
    kind, n = limit
    if kind == "eof":
        return f"line {line} is past the end of the file ({_lines_word(n)})"
    if kind == "shown":
        return f"line {line} is beyond the part shown to the model (first {_lines_word(n)})"
    return _LIMIT_REASONS[kind]


def _resolve(span, source):
    """(key, None) for a citation that names one in-scope file, else (None, the reason)."""
    return source.resolve(span.path) if span.valid else (None, INVALID_RANGE)


def _fetch_all(resolved, source, context):
    """{key: (got, count, limit)}: each file read once, for the lines its citations need
    (±context), the file with the nearest last line first, so one far citation cannot spend
    the call's scan budget before nearer ones are read."""
    ranges = {}
    for span, key, _ in resolved:
        if key is not None:
            ranges.setdefault(key, []).append((max(1, span.start - context),
                                               span.end + context))
    nearest = sorted(ranges, key=lambda k: max(hi for _, hi in ranges[k]))
    return {key: source.fetch(key, ranges[key]) for key in nearest}


def _verify(spans, source, context):
    """([(order, span, key, line count)] verified, [(span, reason)] not, {key: lines}),
    in citation order."""
    resolved = [(span, *_resolve(span, source)) for span in spans]
    fetched = _fetch_all(resolved, source, context)
    ok, bad = [], []
    for order, (span, key, reason) in enumerate(resolved):
        if reason is None:
            _, count, limit = fetched[key]
            if span.end <= count:
                ok.append((order, span, key, count))
                continue
            reason = _limit_reason(limit, span.end)
        bad.append((span, reason))
    return ok, bad, {key: got for key, (got, _, _) in fetched.items()}


def verify_spans(spans, source):
    """[(key, None) | (None, reason)], one per span in order: the evidence pack's own verdict
    (_verify) for a tool that needs only that, not a block (locate, FR-2). A key is the file
    `source` resolved the citation to."""
    ok, bad, _ = _verify(spans, source, 0)
    keys = {order: key for order, _, key, _ in ok}
    reasons = iter(reason for _, reason in bad)
    return [(keys[i], None) if i in keys else (None, next(reasons)) for i in range(len(spans))]


def _window(span, available, caps):
    """The lines one verified citation shows: ±context within the file, then at most
    per_cite lines, keeping the whole cited range when it fits."""
    lo, hi = max(1, span.start - caps.context), min(available, span.end + caps.context)
    if hi - lo + 1 > caps.per_cite:
        cited = span.end - span.start + 1
        lo = span.start if cited >= caps.per_cite else max(lo, span.end - caps.per_cite + 1)
        hi = lo + caps.per_cite - 1
    return lo, hi


def _merge(windows):
    """[(order, key, lo, hi)] with each file's overlapping or adjacent windows merged, in
    first-citation order."""
    merged = []
    for order, key, lo, hi in sorted(windows, key=lambda w: (w[1], w[2])):
        if merged and merged[-1][1] == key and lo <= merged[-1][3] + 1:
            first, _, mlo, mhi = merged[-1]
            merged[-1] = (min(first, order), key, mlo, max(mhi, hi))
        else:
            merged.append((order, key, lo, hi))
    return sorted(merged)


def _gutter(n, line, limit):
    """One source line behind its `N<TAB>` gutter, clipped loudly at `limit` chars."""
    if len(line) > limit:
        line = line[:limit] + f"…(+{len(line) - limit} chars)"
    return f"{n}\t{line}"


def _header(source, key, lo, hi):
    return "✓ " + _printable(sig.Span(source.display(key), lo, hi).label)


def _fit(rows, max_rows, room):
    """How many leading rows fit in `max_rows` rows and `room` chars (newlines counted)."""
    n = 0
    while n < min(max_rows, len(rows)) and len(rows[n]) + 1 <= room:
        room -= len(rows[n]) + 1
        n += 1
    return n


def _take(merged, texts, source, caps):
    """Excerpts in order until the block's line or char budget runs out; the last one may
    be cut short. Returns (block rows, {key: [(lo, last shown line)]})."""
    out, shown, left_lines, left_chars = [], {}, caps.lines, caps.chars
    for _, key, lo, hi in merged:
        rows = [_gutter(n, texts[key][n], caps.line_chars) for n in range(lo, hi + 1)]
        n = _fit(rows, left_lines, left_chars - len(_header(source, key, lo, hi)) - 1)
        if n == 0:
            break
        part = [_header(source, key, lo, lo + n - 1)] + rows[:n]
        out += part
        shown.setdefault(key, []).append((lo, lo + n - 1))
        left_lines -= n
        left_chars -= sum(len(r) + 1 for r in part)
        if n < len(rows):
            break
    return out, shown


def _missed(ok, shown):
    """Labels of the verified citations whose lines did not all make it into the block,
    each naming the lines left out."""
    missed = []
    for _, span, key, _ in ok:
        first = span.start
        for lo, hi in shown.get(key, ()):
            if lo <= first <= hi:
                first = hi + 1
        if first <= span.end:
            missed.append(sig.Span(span.path, first, span.end).label)
    return missed


def _capped_line(n_ok, missed, overflow, caps):
    """The one loud line naming whatever the caps left out, or None."""
    if not (missed or overflow):
        return None
    parts = (["not excerpted: " + ", ".join(missed)] if missed else []) + (
        [f"{overflow} more citations past the first {sig.CITED_LIMIT} not checked"]
        if overflow else [])
    return (f"⚠ evidence capped: {n_ok - len(missed)} of {n_ok} citations excerpted "
            f"({caps.lines} lines / {caps.chars:,} chars); " + "; ".join(parts))


def _excerpts(ok, texts, source, caps):
    """(block rows, labels left out) for the verified citations: windows, merged, capped."""
    windows = [(order, key, *_window(span, count, caps)) for order, span, key, count in ok]
    rows, shown = _take(_merge(windows), texts, source, caps)
    return rows, _missed(ok, shown)


def _render(rows, bad, capped, stale):
    """The appended text: a blank line, then the fenced block."""
    lines = [OPEN] + ([STALE_NOTE] if stale else []) + rows
    lines += [f"⚠ unverified {span.label}: {reason}" for span, reason in bad]
    lines += ([capped] if capped else []) + [CLOSE]
    return "\n\n" + "\n".join(lines)


def _owned(spans, overflow, only):
    """(spans, overflow) this block owns: all of them, or just `only` when another block
    owns the rest (search's hits block, feature_search_output)."""
    if only is None:
        return spans, overflow
    return [s for s in spans if s in only], 0


def build(answer, source, *, enabled=True, finish="", stale=False, caps=None, only=None,
          keep=None):
    """(text to append, stats) for the model's `answer` text (before any marker is added).

    The text is "" (evidence off, no citation) or a blank line and the fenced block: the
    stale-index note when `stale`, the ✓ excerpts, an `unverified` line per citation that
    did not verify, and the capped line. stats = {evidence_chars (the appended text's
    length), ev_cited, ev_ok, ev_unverified, ev_capped}. With finish == "length" a citation
    in the last CUT_TAIL chars is dropped. `caps` defaults to read_caps(). `only`, when
    given, keeps just those citations: another block owns the rest (search's hits block,
    feature_search_output), so no line is quoted twice. `keep`, a list, receives each ✓
    citation as (file key, start, end), for the gate journal (feature_igorlm_share_boost
    FR-7); the text and stats are the same with or without it."""
    caps = read_caps() if caps is None else caps
    if not (enabled and caps.on):
        return "", _stats()
    tail = CUT_TAIL if finish == "length" else 0
    spans, overflow = _owned(*sig.cited_spans(answer, drop_tail=tail), only)
    if not spans:
        return "", _stats()
    ok, bad, texts = _verify(spans, source, caps.context)
    if keep is not None:
        keep.extend((key, span.start, span.end) for _, span, key, _ in ok)
    rows, missed = _excerpts(ok, texts, source, caps)
    text = _render(rows, bad, _capped_line(len(ok), missed, overflow, caps), stale)
    return text, _stats(len(text), len(spans), len(ok), len(bad), len(missed))


# ---- the holdout A/B ---------------------------------------------------------------------
# The window logic is the generic holdout.Experiment (also the capacity footer's A/B,
# feature_offset_gaps_phase5); these are the evidence pack's instance and its wrappers, whose
# names and behaviour are unchanged: pick_arm, holdout_window, read_window and the helpers the
# suites reach (_holdout_fraction, _iso).
EXPERIMENT = holdout.Experiment(HOLDOUT_FILE, "IGORLM_EVIDENCE", HOLDOUT_FRACTION,
                                HOLDOUT_DAYS, HOLDOUT_MAX_DAYS)
_iso = holdout.iso


def read_window(state_dir):
    """(start, end) of the holdout window stamped in `state_dir`, as the daemon last wrote
    it. It never stamps one and never reads the environment, so the effectiveness report
    always sees the daemon's effective window. None when there is no readable stamp."""
    return EXPERIMENT.read_window(state_dir)


def holdout_window(state_dir, now=None, env=None):
    """(start, end) of the holdout window in epoch seconds, the daemon's side. The first
    call that asks stamps `state_dir`/HOLDOUT_FILE (start = `now`, stamped_end = start +
    HOLDOUT_DAYS), so the holdout ends by itself with no code change. Every call then writes
    the effective window (the env's explicit end, the fraction in effect) back into the
    stamp whenever it differs, so read_window agrees with what the daemon does. None when
    the stamp cannot be written or read: then no call is held out."""
    return EXPERIMENT.window(state_dir, now, env)


def _holdout_fraction(env):
    """The share of eligible calls held out, clamped to [0, 1]; 0 when malformed."""
    return EXPERIMENT.fraction(env)


def pick_arm(wanted, state_dir, now=None, env=None):
    """This call's evidence arm: ARM_OFF when the caller or the kill switch turned evidence
    off; ARM_HOLDOUT for a random HOLDOUT_FRACTION of the rest while the holdout window is
    open; ARM_ON otherwise. A malformed fraction, or a window that cannot be kept, holds
    nothing out."""
    env = os.environ if env is None else env
    if not wanted or _killed(env):
        return ARM_OFF
    return EXPERIMENT.arm(state_dir, now, env)
