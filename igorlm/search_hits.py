"""search's grep-like hits block: what grep would have shown, listed by the server, not the model.

WHY THIS EXISTS. After an IgorLM search Claude read a file the answer named 42.4% of the
time, about as often as after its own directory grep (40.6%), and its commonest fallback was
grepping inside a file the answer named (515 of 1,880 ok searches; feature_search_output,
2026-10-12 baseline). The answer was prose about a few hits the model picked, so the counts
and line lists grep gives were missing. search now lists every hit mechanically, from the
FULL raw output (not the model's capped window), under a short model synthesis:

  * parse() reads the raw `rg`/`grep -n -H -C` output. `<path>:<N>:<text>` is a hit,
    `<path>-<N>-<text>` a context line, `--` a separator. The path is the LONGEST prefix
    before such a marker that names an existing file, so `x-1-y.c` and `we:ird.txt` parse to
    themselves even beside a file `x`. A line that does not parse is counted, never raised.
  * render() groups the hits by file: counts, line numbers and verbatim hit lines; the
    cited hits marked `*` with their context lines; an `unverified` line for each citation
    that is not among the hits; `no hits:` for searched paths that matched nothing; caps
    applied in a fixed order; and one loud `hit listing capped` line naming what was left
    out. The block is fenced (`── hits: … ──` … `── end hits ──`), so every answer signal
    reads the synthesis without it (answer_signals.FENCE_NAMES).

render() is a pure function of its arguments when given `caps` (else it reads
IGORLM_SEARCH_BLOCK_CHARS); a cited path is resolved like any path, against HOME and the
working directory. Stdlib only, and no server import: the suite runs on the system python3.

PATHS ON THE TWO SYSTEMS. The raw output names every path with `/` as its separator on both
(on Windows search hands the engine `C:/dir`, and the engine joins what it walks with `/`:
igorlm.hostos.tools.slashed), and parse() reads it that way. A file is one entry however its
path is spelled, and a cited path is matched to a file as the system compares paths
(igorlm.hostos.paths.key and names: either separator and any letter case on Windows). Every
path the block prints is spelled by hostos.paths.shown, so a relative name reads the same on
both systems (`src/a.py`) and an absolute one can be pasted into a Read call (`C:/repo/a.py`).
"""
import os
import re
from typing import NamedTuple

from igorlm.hostos import paths as hostpaths

CLOSE = "── end hits ──"
LISTING_ENV = "IGORLM_SEARCH_LISTING"          # 0/false/off/no: search answers as before (FR-11)
BLOCK_CHARS = 2_500                            # IGORLM_SEARCH_BLOCK_CHARS (FR-3)
BLOCK_LINES = 24                               # verbatim hit lines in one block
FILE_LINES = 5                                 # verbatim hit lines per file
FILE_NUMBERS = 15                              # line numbers listed per file
FILES = 20                                     # files listed
LINE_CHARS = 160                               # a longer line is clipped, with a `…`
PARSE_BYTES = 64 * 1024 * 1024                 # IGORLM_SEARCH_PARSE_BYTES (NFR-2)
NAME_CHARS = 120                               # a longer path keeps its tail
LIST_NAMES = 8                                 # names in the `+K more files` and `no hits:` lines
UNVERIFIED_LINES = 8
LOG_SUFFIXES = (".log", ".out", ".jsonl", ".ndjson", ".csv", ".tsv")
LOG_DIRS = frozenset({"log", "logs"})
NOT_HIT = "not a hit or context line"
NOT_HIT_FILE = "not among the files with hits"
_FALSE_WORDS = frozenset({"0", "false", "off", "no"})
_PATH_SCAN = 4_200          # a path is at most PATH_MAX (4,096) long: a later marker is in text
_MARK_RE = re.compile(r"(?=([:-])(\d{1,9})\1)")      # `:N:` (hit) or `-N-` (context), zero-width
# The size ladder (FR-3): when a block is over its chars, each step keeps fewer uncited
# verbatim lines, then fewer line numbers, then drops the cited hits' context lines, then
# lists fewer files, and last shows the cited hits as starred numbers instead of lines.
# (uncited lines, numbers per file, files, cited context, cited lines); None keeps the
# configured cap. A cited file is always listed and every cited hit starred (quality gates
# H1, H-1); not even _hard_cut, the last resort, drops one or an `unverified` line.
_LADDER = ((None, None, None, True, None), (12, None, None, True, None),
           (0, None, None, True, None), (0, 5, None, True, None), (0, 5, None, False, None),
           (0, 5, 10, False, None), (0, 5, 5, False, None), (0, 0, 1, False, None),
           (0, 0, 1, False, 0))
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")    # C0 controls but TAB and LF, and DEL


class Caps(NamedTuple):
    """One block's limits (read_caps); only `chars` is tunable from the environment."""
    chars: int = BLOCK_CHARS
    lines: int = BLOCK_LINES
    per_file: int = FILE_LINES
    numbers: int = FILE_NUMBERS
    files: int = FILES
    line_chars: int = LINE_CHARS


class FileHits:
    """One file's lines in the raw output: {line number: text} for hits and for context."""
    __slots__ = ("path", "hits", "context")

    def __init__(self, path):
        self.path, self.hits, self.context = path, {}, {}

    def add(self, is_hit, n, text):
        """Record line `n`. A line seen as a hit stays one: overlapping targets repeat lines,
        and one target's context line can be another's hit."""
        if is_hit:
            self.hits[n] = text
            self.context.pop(n, None)
        elif n not in self.hits:
            self.context[n] = text


class Hits(NamedTuple):
    """What parse() found in one raw output."""
    files: dict             # normalized path -> FileHits, in order of first appearance
    zero_targets: list      # the targets with no hit file at or under them, as given
    n_targets: int
    unparsed: int           # lines that are not a hit, a context line or a separator
    parsed_bytes: int       # raw bytes read (the parse cap may stop short of raw_bytes)
    raw_bytes: int
    raw_text: "str | None"  # the whole raw output, kept when it is small (FR-9)
    raw_truncated: bool = False     # the engine was stopped at search's raw cap: the raw
                                    # output is itself only its first part

    @property
    def total(self):
        """Hit lines in all files, each (path, line) once."""
        return sum(len(f.hits) for f in self.files.values())

    @property
    def partial(self):
        """True when the counts cover only part of the engine's output: the parse cap stopped
        short of the raw file, or the raw file is itself cut (bug_search_context_overflow)."""
        return self.parsed_bytes < self.raw_bytes or self.raw_truncated


class Listing(NamedTuple):
    """render()'s result."""
    text: str               # a blank line, then the fenced block
    stats: dict             # ledger facts: hits_total, hit_files, block_chars, hits_cited, ...
    foreign: list           # citations of files without hits, left to the caller's other block


# ---- the environment ---------------------------------------------------------------------
def _env_int(env, name, default):
    """`env[name]` as a non-negative int; `default` when unset or malformed."""
    try:
        return max(0, int(env.get(name) or default))
    except ValueError:
        return default


def listing_enabled(env=None):
    """False when IGORLM_SEARCH_LISTING is 0, false, off or no (any case): the kill switch
    that gives search its prose answer back (FR-11). `env` defaults to os.environ."""
    env = os.environ if env is None else env
    return str(env.get(LISTING_ENV, "1")).strip().lower() not in _FALSE_WORDS


def read_caps(env=None):
    """The block caps; IGORLM_SEARCH_BLOCK_CHARS sets `chars` (a malformed value keeps it)."""
    env = os.environ if env is None else env
    return Caps(chars=_env_int(env, "IGORLM_SEARCH_BLOCK_CHARS", BLOCK_CHARS))


def parse_cap(env=None):
    """The raw bytes parse() reads at most: IGORLM_SEARCH_PARSE_BYTES, else 64 MiB."""
    env = os.environ if env is None else env
    return _env_int(env, "IGORLM_SEARCH_PARSE_BYTES", PARSE_BYTES)


def describe_mode(regex, ignore_case, ignores_honoured):
    """The three words that say how a search ran (FR-6, EC-09): the pattern kind, the case
    rule, and which files were searched. The grep fallback never honours ignore rules."""
    return ("regex" if regex else "fixed string",
            "ignore-case" if ignore_case else "case-sensitive",
            "ripgrep ignore rules honoured" if ignores_honoured
            else "hidden and .gitignored files searched")


# ---- the parser (Task 1.2) ---------------------------------------------------------------
def _is_kind(entry, kind):
    """entry.is_file() or entry.is_dir() (symlinks followed); False when it cannot be told."""
    try:
        return entry.is_file() if kind == "file" else entry.is_dir()
    except OSError:
        return False


def _listing(head):
    """(file names, subdirectory names) of directory `head`, from one scandir; None when it
    cannot be read. `head` is what stands before a `/` in a raw line, so it is listed as
    `head/`: before the first `/` of `C:/x` stands `C:`, which alone would name that drive's
    current directory, not its top."""
    try:
        with os.scandir((head if head.endswith("/") else head + "/") if head else ".") as it:
            entries = list(it)
    except OSError:
        return None
    return (frozenset(e.name for e in entries if _is_kind(e, "file")),
            frozenset(e.name for e in entries if _is_kind(e, "dir")))


def _cut(path):
    """(directory, name) of a path; os.path.split is half the parse time."""
    cut = path.rfind("/")
    return (path[:cut] or "/", path[cut + 1:]) if cut >= 0 else ("", path)


class _Files:
    """Which paths are existing files, from one listing per directory: a raw line may need
    several prefixes tried, and a stat per prefix per line would not scale (NFR-2). A failed
    listing is not kept: the prefixes that run into a line's text are unique to it."""

    def __init__(self):
        self._dirs = {}

    def has(self, path):
        """True when `path` is an existing file, its directory listed (once) if need be."""
        head, name = _cut(path)
        listed = self._dirs.get(head)
        if listed is None:
            listed = _listing(head)
            if listed is None:
                return False
            self._dirs[head] = listed
        return bool(name) and name in listed[0]

    def deepest(self, line, end):
        """(listing, offset) of the deepest listed directory D that the line's first `end`
        chars (its longest candidate path) start with as `D/`, offset = len(D) + 1; (None, 0)
        when none is. Every longer candidate lies under D, and its first component below D,
        if a subdirectory, is not listed (else D would not be the deepest)."""
        i = line.rfind("/", 0, end)
        while i >= 0:
            listed = self._dirs.get(line[:i] or "/")
            if listed is not None:
                return listed, i + 1
            i = line.rfind("/", 0, i)
        listed = self._dirs.get("")
        return (listed, 0) if listed is not None else (None, 0)

    def known(self, path, deepest=(None, 0)):
        """Whether `path` is a file, from the directories listed so far, with no system call:
        True or False when they settle it, None when a directory not yet listed must be read
        (quality gate R-H1). `deepest` is deepest() of a line `path` is a prefix of."""
        listed, at = deepest
        if listed is not None and len(path) >= at:
            return _below(path[at:], listed)
        head, name = _cut(path)
        listed = self._dirs.get(head)
        if listed is not None:
            return bool(name) and name in listed[0]
        return None if self._may_be_dir(head) else False

    def _may_be_dir(self, head):
        """False when a listed ancestor shows `head` is not a directory; True otherwise."""
        child = head
        while True:
            parent, part = _cut(child)
            listed = self._dirs.get(parent)
            if listed is not None:
                return part in listed[1]
            if parent == child:
                return True
            child = parent


def _below(rest, listed):
    """known() for a path `rest` below the deepest listed directory of its line: a file when
    `rest` is one of its files; unknown (None) when its first component is a subdirectory,
    which is not listed; else no file."""
    slash = rest.find("/")
    if slash < 0:
        return bool(rest) and rest in listed[0]
    return None if rest[:slash] in listed[1] else False


def _settled(line, marks, files):
    """(the longest mark whose prefix is a file, settled) from the listed directories alone;
    settled is False when a longer prefix needs a directory not yet listed."""
    if not marks:
        return None, True
    deepest = files.deepest(line, marks[0].start())      # no slash past it is in a path
    for m in marks:
        known = files.known(line[:m.start()], deepest)
        if known is None:
            return None, False
        if known:
            return m, True
    return None, True


def _split(line, files):
    """(path, is_hit, line number, text) of one raw line, or None when no prefix before a
    `:N:` or `-N-` marker names an existing file. The longest such prefix wins (EC-01). The
    directories already listed settle almost every line with no system call, including the
    prefixes that run into its text (dates, times, `a/b:3:`), so they cost nothing (NFR-2);
    a line they cannot settle lists the directories it needs."""
    marks = list(_MARK_RE.finditer(line, 0, _PATH_SCAN))[::-1]
    m, settled = _settled(line, marks, files)
    if not settled:
        m = next((m for m in marks if files.has(line[:m.start()])), None)
    if m is None:
        return None
    at, num = m.start(), m.group(2)
    return line[:at], m.group(1) == ":", int(num), line[at + len(num) + 2:]


def _escaped(text):
    """`text` with its control characters (all C0 but TAB, and DEL) written as `\\xNN`, so
    an ESC sequence or a NUL in a source line reaches Claude as text (quality gate M-2)."""
    return _CONTROL_RE.sub(lambda m: f"\\x{ord(m.group()):02x}", text)


def _clean(text):
    """A line's text as shown: a CRLF line's CR dropped (EC-11), bytes that are not UTF-8
    shown as U+FFFD, control characters escaped, and at most LINE_CHARS + 1 chars kept
    (enough to know it was cut)."""
    text = text[:LINE_CHARS + 2]
    if text.endswith("\r"):
        text = text[:-1]
    if not text.isascii():
        text = text.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
    return _escaped(text)[:LINE_CHARS + 1]


class _Reader:
    """The files and unparsed count of one raw output, line by line."""

    def __init__(self):
        self.files, self.unparsed, self._names = {}, 0, _Files()
        self._keys, self._same = {}, {}     # a raw path's file key; one key per file

    def read(self, f, cap):
        """Parse the whole lines of binary file `f` within `cap` bytes; the bytes read."""
        used = 0
        for raw in f:
            if used + len(raw) > cap:
                break
            used += len(raw)
            self.line(raw.rstrip(b"\n").decode("utf-8", "surrogateescape"))
        return used

    def line(self, line):
        if line == "--":
            return
        got = _split(line, self._names)
        if got is None:
            self.unparsed += 1
            return
        path, is_hit, n, text = got
        key = self._keys.get(path)
        if key is None:
            key = self._keys[path] = self._key(path)
        fh = self.files.get(key)
        if fh is None:
            fh = self.files[key] = FileHits(path)
        fh.add(is_hit, n, _clean(text))

    def _key(self, path):
        """The key of the file a raw line names: its normalized path, and for a file already
        seen under another spelling the system takes for the same path (overlapping targets
        that differ in letter case on Windows), that first one."""
        key = os.path.normpath(path)
        return self._same.setdefault(hostpaths.key(key), key)


def _zero_targets(targets, files):
    """The targets with no hit file equal to or under them, in the order given (FR-5)."""
    covered = set()
    for key in files:
        path = hostpaths.key(os.path.abspath(key))
        while path not in covered:
            covered.add(path)
            path, last = os.path.dirname(path), path
            if path == last:
                break
    return [t for t in targets if hostpaths.key(os.path.abspath(t)) not in covered]


def parse(raw_path, targets=(), cap=None, keep_raw=BLOCK_CHARS, raw_truncated=False):
    """The hits in a raw rg/grep output file, read up to `cap` bytes (default
    IGORLM_SEARCH_PARSE_BYTES). `targets` are the paths searched: those without a hit are
    listed (FR-5). The raw text is kept when the file is at most `keep_raw` bytes (FR-9).
    Lines are deduplicated by (path, line) (FR-2). `raw_truncated`: the engine was stopped
    before it finished, so no absence may be claimed. Raises only when the file cannot be
    read."""
    cap = parse_cap() if cap is None else cap
    size = os.path.getsize(raw_path)
    reader = _Reader()
    with open(raw_path, "rb") as f:
        used = reader.read(f, cap)
        raw_text = None
        if size <= min(keep_raw, cap):
            f.seek(0)
            raw_text = f.read().decode("utf-8", "replace")
    files, orphans = _with_hits(reader.files)
    unparsed = reader.unparsed + (orphans if used == size else 0)
    return Hits(files, _zero_targets(targets, files), len(targets), unparsed, used, size,
                raw_text, raw_truncated)


def _with_hits(files):
    """(the files that have hits, the context lines of those that have none). A file with
    context lines only is not listed (quality gate R-M1): its hit fell past the parse cap
    (whose note covers it), or the line was not what it seemed (counted as unparsed)."""
    kept = {k: fh for k, fh in files.items() if fh.hits}
    return kept, sum(len(fh.context) for k, fh in files.items() if k not in kept)


# ---- citations -----------------------------------------------------------------------------
class _Cites(NamedTuple):
    hits: dict              # key -> {cited hit lines}, keys in citation order
    bad: list               # [(span, reason)], in citation order
    foreign: list           # spans naming no file with hits, left to the caller
    ok: int                 # citations that named a hit or a context line


class _Index:
    """The files with hits as the system compares paths (hostpaths.key: either separator
    and any letter case on Windows), made once for all the citations of a block."""

    def __init__(self, files):
        self.keys = [(k, hostpaths.key(k)) for k in files]     # [(file key, compared path)]
        self._full = None

    def full(self):
        """[(file key, its absolute path as compared)], for a citation of an absolute path."""
        if self._full is None:
            self._full = [(k, path if hostpaths.absolute(k)
                           else hostpaths.key(os.path.abspath(k))) for k, path in self.keys]
        return self._full


def _matching(index, token):
    """The keys of the files with hits that a cited path names: the same path, else the
    files whose path ends with it at a separator."""
    want = hostpaths.key(os.path.expanduser(token))
    same = [k for k, path in (index.full() if hostpaths.absolute(want) else index.keys)
            if path == want]
    return same or [k for k, path in index.keys if path.endswith(os.sep + want)]


def _nearest(hits, n, context):
    """The hit nearest context line `n`, within `context` lines (EC-15), or None."""
    near = [h for h in range(n - context, n + context + 1) if h in hits]
    return min(near, key=lambda h: (abs(h - n), h), default=None)


def _cited_hits(fh, span, context):
    """The hit lines a citation names: the hits in its range, and for each context line in
    it, the hit nearest that line."""
    got = {n for n in fh.hits if span.start <= n <= span.end}
    for n in fh.context:
        if span.start <= n <= span.end:
            near = _nearest(fh.hits, n, context)
            if near is not None:
                got.add(near)
    return got


def _judge(files, index, span, context):
    """(file key, cited hit lines, why not) for one citation: the lines when the hits
    confirm it, else the reason; the reason is None when it names no file with hits."""
    keys = _matching(index, span.path)
    if len(keys) > 1:
        return None, set(), f"ambiguous ({len(keys)} files with hits match)"
    if not keys:
        return None, set(), None
    got = _cited_hits(files[keys[0]], span, context)
    return keys[0], got, None if got else NOT_HIT


def _cite(files, spans, context, mark_foreign):
    """The citations checked against the hit set (FR-8): membership, not existence."""
    cited, bad, foreign, ok = {}, [], [], 0
    index = _Index(files if spans else ())
    for span in spans:
        key, got, why = _judge(files, index, span, context)
        if got:
            cited.setdefault(key, set()).update(got)
            ok += 1
        elif why is not None or mark_foreign:
            bad.append((span, why or NOT_HIT_FILE))
        else:
            foreign.append(span)
    return _Cites(cited, bad, foreign, ok)


# ---- the renderer (Task 1.3) ---------------------------------------------------------------
class _Limits(NamedTuple):
    """One ladder step. The block's verbatim hit lines are `cited` at most, cited hits first;
    the uncited ones take what is left, `uncited` at most and `per_file` a file counting the
    file's cited hits. Cited hits are exempt from `per_file` only (quality gate M2)."""
    cited: int              # verbatim hit lines in the block (caps.lines)
    uncited: int            # of which uncited, at most
    per_file: int
    numbers: int
    files: int              # files listed, at least every cited file
    context: bool           # a cited hit shows its context lines


class _View(NamedTuple):
    base: str               # the directory every path shares ("" for none), named once
    context: int
    caps: Caps
    verbatim: bool
    mode: tuple
    lim: "_Limits | None"


class _Tally(NamedTuple):
    total: int
    shown: int              # hit lines shown verbatim
    listed: int             # hit lines whose number is in the block (verbatim or listed)
    files: int
    all_files: int


def _printable(text):
    """`text` on one line: bytes that are not UTF-8 as U+FFFD, control characters escaped."""
    if not text.isascii():
        text = text.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
    return "".join(c if c.isprintable() else
                   (f"\\x{ord(c):02x}" if ord(c) <= 0xFF else f"\\u{ord(c):04x}") for c in text)


def _clip_left(text, limit):
    return text if len(text) <= limit else "…" + text[-(limit - 1):]


def _name(path, base):
    """A path as listed: relative to `base` when under it, in the one spelling IgorLM prints
    (hostpaths.shown: `/` between its parts on both systems), printable, its tail kept."""
    if base and path.startswith(base + os.sep):
        path = path[len(base) + 1:]
    elif base and hostpaths.absolute(path):       # under it in another spelling (Windows)
        rel = hostpaths.below(path, base)
        path = rel if rel and rel != os.curdir else path
    return _clip_left(_printable(hostpaths.shown(path)), NAME_CHARS)


def _base(keys):
    """The directory all the paths share, when they are all absolute (the usual case: Claude
    passes absolute paths) and share more than a root; else "", and the paths are shown
    whole (also for files on two drives, which share no directory)."""
    if not keys or not all(hostpaths.absolute(k) for k in keys):
        return ""
    try:
        base = os.path.commonpath([os.path.dirname(k) for k in keys])
    except ValueError:
        return ""
    return "" if os.path.dirname(base) == base else base


def _is_log(name):
    """A log-like file (FR-4), judged on its listed name (_name: `/` between its parts), so
    a search inside a `logs/` directory still lists its files' lines."""
    return (name.lower().endswith(LOG_SUFFIXES)
            or not LOG_DIRS.isdisjoint(name.split("/")[:-1]))


def _order(files, cited):
    """FR-4: the cited files in citation order, then by hit count (most first), then path."""
    rest = sorted((k for k in files if k not in cited), key=lambda k: (-len(files[k].hits), k))
    return list(cited) + rest


def _step(cap, step):
    return cap if step is None else min(cap, step)


def _ladder(caps):
    """The limits to try, in order, until a block fits its chars."""
    for uncited, numbers, files, context, cited in _LADDER:
        yield _Limits(_step(caps.lines, cited), _step(caps.lines, uncited), caps.per_file,
                      _step(caps.numbers, numbers), _step(caps.files, files), context)


def _plan(listed, nums, cites, view):
    """{key: hit lines shown verbatim}: the cited hits first, in citation order, then each
    listed file's first hits (logs excepted), within the block's and each file's caps."""
    if not view.verbatim:
        return {key: set() for key in listed}
    shown, left = {}, view.lim.cited
    for key in listed:
        take = sorted(cites.hits.get(key, ()))[:max(0, left)]
        shown[key], left = set(take), left - len(take)
    _fill(shown, listed, nums, view, min(view.lim.uncited, left))
    return shown


def _fill(shown, listed, nums, view, left):
    """Add to `shown` each listed file's first uncited hits (log files excepted): `left` in
    all, and at most per_file a file, counting its cited ones."""
    for key in listed:
        if left <= 0:
            break
        if _is_log(_name(key, view.base)):
            continue
        room = max(0, min(left, view.lim.per_file - len(shown[key])))
        extra = [n for n in nums[key][:room + len(shown[key])] if n not in shown[key]][:room]
        shown[key].update(extra)
        left -= len(extra)


def _row(fh, n, starred, limit):
    """One verbatim line, grep style: `N:` a hit, `N-` a context line; `* ` a cited hit."""
    is_hit = n in fh.hits
    text = fh.hits[n] if is_hit else fh.context[n]
    if len(text) > limit:
        text = text[:limit] + "…"
    mark = "* " if starred and is_hit else "  "
    return f"{mark}{n}{':' if is_hit else '-'}" + (f" {text}" if text else "")


def _rows(fh, shown, cited, view):
    """The verbatim lines of one file: each shown hit, and a cited hit's context lines."""
    want, context = set(shown), view.context if view.lim.context else 0
    for h in cited & shown:
        want.update(n for n in range(h - context, h + context + 1) if n in fh.context)
    return [_row(fh, n, n in cited, view.caps.line_chars) for n in sorted(want)]


def _listed(rest, cited, limit):
    """Which of the hits not shown verbatim get their number listed: the cited ones always,
    then the others in line order, `limit` in all; returned in line order."""
    first = [n for n in rest if n in cited]
    return sorted((first + [n for n in rest if n not in cited])[:max(limit, len(first))])


def _number_words(listed, cited, n_rest):
    """`: 4 *9 12 (+3 unlisted)`, the cited lines starred; ` (N not listed)` for none."""
    if not listed:
        return f" ({n_rest:,} not listed)"
    words = " ".join(("*" if n in cited else "") + str(n) for n in listed)
    more = f" (+{n_rest - len(listed):,} unlisted)" if len(listed) < n_rest else ""
    return f": {words}{more}"


def _numbers_line(nums, shown, cited, limit):
    """(the line listing the hits not shown verbatim, cited ones first, or None; how many
    of them it lists)."""
    rest = [n for n in nums if n not in shown]
    if not rest:
        return None, 0
    listed = _listed(rest, cited, limit)
    head = f"  +{len(rest):,} more" if shown else "  lines"
    return head + _number_words(listed, cited, len(rest)), len(listed)


def _section(fh, name, nums, marks, view):
    """One listed file: (its lines, hits shown verbatim, hits listed by number or text).
    marks = (the hits shown verbatim, the cited hits)."""
    shown, cited = marks
    head = f"{name} ({len(fh.hits):,})"
    rows = _rows(fh, shown, cited, view) if view.verbatim else []
    if _is_log(name):
        span = f"line {nums[0]}" if nums[0] == nums[-1] else f"lines {nums[0]}-{nums[-1]}"
        return [f"{head} [log] {span}"] + rows, len(shown), len(shown)
    line, n_listed = _numbers_line(nums, shown, cited, view.lim.numbers)
    return [head] + rows + ([line] if line else []), len(shown), len(shown) + n_listed


def _open(hits, base, mode):
    n = len(hits.files)
    where = f" under {_printable(hostpaths.shown(base))}" if base else ""
    words = "".join(f" · {w}" for w in mode)
    return f"── hits: {hits.total:,} in {n:,} file{'' if n == 1 else 's'}{where}{words} ──"


def _notes(hits):
    """The parse's own warnings: a parse cap that cut the counts, lines it could not read."""
    out = []
    if hits.parsed_bytes < hits.raw_bytes:
        out.append(f"⚠ hit counts cover only the first {hits.parsed_bytes:,} of "
                   f"{hits.raw_bytes:,} bytes of raw output")
    elif hits.raw_truncated:
        out.append(f"⚠ hit counts cover only the first {hits.raw_bytes:,} bytes of raw output: "
                   "the search engine was stopped there")
    if hits.unparsed:
        out.append(f"⚠ {hits.unparsed:,} raw line(s) not parsed (a binary-file notice, or a "
                   "file gone since the search)")
    return out


def _more_files(hits, rest, base):
    """`+K more files (M hits): name (n), …` for the files past the listed ones."""
    if not rest:
        return []
    counts = [len(hits.files[k].hits) for k in rest]
    names = ", ".join(f"{_name(k, base)} ({n:,})" for k, n in zip(rest[:LIST_NAMES], counts))
    more = ", …" if len(rest) > LIST_NAMES else ""
    return [f"+{len(rest):,} more file{'' if len(rest) == 1 else 's'} "
            f"({sum(counts):,} hits): {names}{more}"]


def _no_hits(hits, base):
    """FR-5: with two or more targets, the ones that matched nothing. A capped parse, or a raw
    output the engine was stopped in, claims no absence: a target's hits may lie past the cap
    (quality gate R2-M1)."""
    if hits.n_targets < 2 or not hits.zero_targets or hits.partial:
        return []
    names = [_name(os.path.normpath(t), base) for t in hits.zero_targets]
    extra = len(names) - LIST_NAMES
    return ["no hits: " + "; ".join(names[:LIST_NAMES])
            + (f"; +{extra:,} more paths" if extra > 0 else "")]


def _unverified(bad):
    lines = [f"⚠ unverified {_clip_left(_printable(span.label), NAME_CHARS)}: {why}"
             for span, why in bad[:UNVERIFIED_LINES]]
    if len(bad) > UNVERIFIED_LINES:
        lines.append(f"⚠ unverified {len(bad) - UNVERIFIED_LINES:,} more citations, "
                     "not listed")
    return lines


def _capped(tally, verbatim):
    """The one loud line naming what the caps left out, or none."""
    parts = []
    if verbatim and tally.shown < tally.total:
        parts.append(f"{tally.shown:,} of {tally.total:,} hit lines shown")
    if tally.listed < tally.total and (tally.listed > tally.shown or not verbatim):
        parts.append(f"{tally.listed:,} of {tally.total:,} line numbers listed")
    if tally.files < tally.all_files:
        parts.append(f"{tally.files:,} of {tally.all_files:,} files listed")
    if not parts:
        return []
    return [f"⚠ hit listing capped: {', '.join(parts)}; every hit is in the raw hits file"]


class _Parts(NamedTuple):
    """One rendering, in the parts _hard_cut tells apart; _lines() joins them in order."""
    head: list              # the open line and the parse's notes
    sections: list          # [(cited, lines)] per listed file, the cited files first
    tail: list              # `+K more files`, `no hits:`
    marks: list             # the `unverified` lines
    capped: list            # the capped line, if any


def _lines(parts):
    body = [x for _, section in parts.sections for x in section]
    return parts.head + body + parts.tail + parts.marks + parts.capped + [CLOSE]


def _grouped(hits, order, nums, cites, view):
    """The block's _Parts for one set of limits."""
    listed = order[:max(view.lim.files, len(cites.hits))]     # cited files come first
    shown = _plan(listed, nums, cites, view)
    sections, n_shown, n_listed = [], 0, 0
    for key in listed:
        part, s, n = _section(hits.files[key], _name(key, view.base), nums[key],
                              (shown[key], cites.hits.get(key, set())), view)
        sections.append((key in cites.hits, part))
        n_shown, n_listed = n_shown + s, n_listed + n
    tally = _Tally(hits.total, n_shown, n_listed, len(listed), len(order))
    tail = _more_files(hits, order[len(listed):], view.base) + _no_hits(hits, view.base)
    return _Parts([_open(hits, view.base, view.mode)] + _notes(hits), sections, tail,
                  _unverified(cites.bad), _capped(tally, view.verbatim))


def _size(lines):
    return 2 + sum(len(x) + 1 for x in lines) - 1


def _hard_cut(parts, chars):
    """The last resort when no ladder step fits: the open line, every cited file and every
    `unverified` line are kept whatever they cost (quality gate H-1), so the ledger's
    citation counts stay what Claude reads; the uncited files, then the tail lines, fill
    what room is left, in order; one loud note says so."""
    note = [f"⚠ hit listing capped: cut at {chars:,} chars; every hit is in the raw hits file"]
    kept = parts.head + [x for cited, section in parts.sections if cited for x in section]
    room = chars - _size(kept + parts.marks + note + [CLOSE])
    extra = [section for cited, section in parts.sections if not cited] + \
        [[x] for x in parts.tail]
    for group in extra:
        need = sum(len(x) + 1 for x in group)
        if need > room:
            break
        kept, room = kept + group, room - need
    return kept + parts.marks + note + [CLOSE]


def _raw_block(hits, cites, mode):
    """FR-9: the raw output itself, fenced, with the lines only the listing adds."""
    rows = [_escaped(x.rstrip("\r")) for x in hits.raw_text.rstrip("\n").split("\n")]
    return ([_open(hits, "", mode)] + rows + _no_hits(hits, "") + _unverified(cites.bad)
            + [CLOSE])


def _layout(hits, cites, view):
    """The block's lines: the raw output when it is no longer than the full listing and fits
    the block's chars (FR-9), else the first ladder step that fits, else a hard cut."""
    order = _order(hits.files, cites.hits)
    nums = {k: sorted(fh.hits) for k, fh in hits.files.items()}
    steps = list(_ladder(view.caps))
    full = _lines(_grouped(hits, order, nums, cites, view._replace(lim=steps[0])))
    if view.verbatim and hits.raw_text is not None:
        raw = _raw_block(hits, cites, view.mode)
        if _size(raw) <= min(_size(full), view.caps.chars):
            return raw
    if _size(full) <= view.caps.chars:
        return full
    for lim in steps[1:]:
        parts = _grouped(hits, order, nums, cites, view._replace(lim=lim))
        if _size(_lines(parts)) <= view.caps.chars:
            return _lines(parts)
    return _hard_cut(parts, view.caps.chars)


def _defuse(line):
    """A body line that starts like a fence line gets a leading space: the source text in a
    block can never open or close one (answer_signals reads whole lines only)."""
    return " " + line if line.startswith("──") else line


def render(hits, spans=(), *, verbatim=True, context=0, mode=(), caps=None,
           mark_foreign=True):
    """The hits block for `hits` (parse) and the synthesis' cited `spans`
    (answer_signals.cited_spans): a Listing of the text to append (a blank line, then the
    fenced block), its ledger stats and the foreign citations.

    verbatim=False keeps counts and line numbers but shows no text line (evidence off).
    `context` is the search's -C, so a cited hit shows its context lines. `mode` is
    describe_mode()'s words. A citation of a file without hits is marked `unverified`, or,
    with mark_foreign=False, left out and returned in `foreign` for another block."""
    caps = read_caps() if caps is None else caps
    cites = _cite(hits.files, spans, max(0, context), mark_foreign)
    view = _View(_base(list(hits.files)), max(0, context), caps, verbatim, tuple(mode), None)
    lines = _layout(hits, cites, view)
    text = "\n\n" + "\n".join([lines[0]] + [_defuse(x) for x in lines[1:-1]] + [lines[-1]])
    stats = {"hits_total": hits.total, "hit_files": len(hits.files), "block_chars": len(text),
             "hits_cited": cites.ok, "hits_unverified": len(cites.bad)}
    return Listing(text, stats, cites.foreign)
