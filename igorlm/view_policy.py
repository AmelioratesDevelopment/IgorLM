"""view_policy — the ONE rule for "is this view of a file too big to read raw".

WHY (feature_igorlm_share_boost A.2, 2026-10-19). Over 30 days, viewing files to
understand them was about 54% of what entered Claude's context: large ranged Reads, and
`sed -n` / `head` / `cat` views in Bash. Both view gates send those to `locate`, which
returns the few verified lines worth reading. They share this module, so their scope, span
arithmetic, thresholds and exemptions cannot drift:

  * scope: images, PDFs, notebooks, binaries, instruction paths (`/.claude/`, CLAUDE.md,
    AGENTS.md, SKILL.md), Claude's temp root ($TMPDIR/claude-* on Linux, %TEMP%\\claude on
    Windows) and the IgorLM state dir are exempt (D-3); the Bash rule covers source files
    only (D-4);
  * span: the lines a Read's offset/limit, or a Bash command's sed/head/tail/cat/nl/awk
    producer and its narrowing pipes, would show; a view is a candidate only when it is
    over LINES_MAX lines AND over BYTES_MAX bytes (D-2). The defaults are 120 lines and 6 KB;
    the knob (feature_offset_gaps_phase5) is <state>/view-lines and view-bytes, then
    IGORLM_VIEW_MAX_LINES / IGORLM_VIEW_MAX_BYTES, read on every decision (lines_max,
    bytes_max; a bad value is the default, with a note);
  * exemptions, cheapest first: the kill switch (<state>/gates.off), scope, a missing file,
    a file over locate's input cap, a binary, a small span, a file modified in the last 20
    minutes (being edited), then the gate journal: an IgorLM cite of the range (±20
    lines, 30 minutes), a grant after an IgorLM failure (10 minutes), and for the Read
    gate the insist escape (the identical Read denied in the last 120 s).

decide() stops there: the gates add the last condition themselves, "the daemon and the
balancer are up" (Health), so this module never touches the network and its tests need no
stand-in. Stdlib only: the gates import it on the system python3. The knob's command line
(`igorlmctl gates`) runs as a module from the repo root, `python3 -m igorlm.view_policy`:
the gates put the repo root AFTER the stdlib on sys.path, so this file never adds it itself.

PATHS, on Linux and on Windows. A Read's file_path arrives as the system spells it
(`C:\\dir\\f.py` on Windows); a Bash command names files the shell's way, which on Windows
(Git Bash) may also be `C:/dir/f.py` or `/c/dir/f.py`. resolve() is the one place a command's
path becomes a file name (the host layer's shell.native_path knows the shell's spelling), and
every comparison of two paths goes through gate_journal.same_path / under or _folded(): exact
on Linux, blind to case and to the separator on Windows.

SPEED. Every Read and every Bash call pays this module's import, so what only some decisions
need is imported where it is needed: the knob (igorlm.setting) when a span is measured, the
port probe and the HTTP client when a gate is about to deny.
"""
import collections
import itertools
import json
import os
import re
import shlex
import stat
import sys
import time

from igorlm import briefing_log
from igorlm import gate_journal
from igorlm.hostos import shell

LINES_MAX = 120                      # the DEFAULT threshold; lines_max() is the one in force
BYTES_MAX = 6 * 1024                 # likewise: bytes_max()
LINES_KNOB_MAX, BYTES_KNOB_MAX = 100_000, 10 * 1024 * 1024    # a larger knob is garbage
LINES_ENV, BYTES_ENV = "IGORLM_VIEW_MAX_LINES", "IGORLM_VIEW_MAX_BYTES"
LINES_FILE, BYTES_FILE = "view-lines", "view-bytes"
EDITED_WINDOW_S = 20 * 60
LOCATE_MAX_INPUT = 200 * 1024        # IGORLM_LOCATE_MAX_INPUT; the locate tool's own cap
KILL_SWITCH = "gates.off"
BINARY_PROBE = 8192
READ, BASH = "read", "bash"
EXEMPT, SOURCE, TEXT = "exempt", "source", "text"
INSTRUCTION_NAMES = frozenset({"CLAUDE.md", "AGENTS.md", "SKILL.md"})
EXEMPT_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg", ".pdf",
                         ".ipynb"})
SOURCE_EXTS = frozenset(
    ".c .h .cc .cpp .cxx .hh .hpp .hxx .ino .s .asm .py .pyi .js .mjs .cjs .jsx .ts .tsx .vue "
    ".svelte .go .rs .java .kt .kts .scala .groovy .swift .m .mm .cs .fs .rb .php .pl .pm .lua "
    ".sh .bash .zsh .fish .ps1 .sql .dart .ex .exs .erl .hs .ml .clj .r .jl .zig .nim .dts "
    ".dtsi .overlay .proto .css .scss .html".split())


# collections.namedtuple, not typing.NamedTuple: `typing` alone costs every hook 1 to 3 ms.
Span = collections.namedtuple("Span", "lines nbytes first last")
Span.__doc__ = "What a view shows: its line count, its bytes, and the first and last file lines."
View = collections.namedtuple("View", "path steps text")
View.__doc__ = ("One view in a shell command: the file, its selection steps (select_ranges), "
                "the command text.")
# What else a shell command line can hold that the shell gate judges. A parser per shell
# (this module's bash_views and the Bash gate's segments; igorlm/gates/pwsh_grammar.py for
# PowerShell) turns a command line into these facts, and ONE set of rules judges them
# (igorlm/gates/bash_gate.py), so the two shells cannot have two policies. A parser states
# only what the text says: whether a path is a file, how big it is and whether IgorLM is up
# are the rules' questions. Paths are absolute, as this system spells them.
Dump = collections.namedtuple("Dump", "path text")
Dump.__doc__ = "A whole file written to the output with nothing bounding it: the file, the command."
Sweep = collections.namedtuple("Sweep", "pattern targets text")
Sweep.__doc__ = ("A recursive search that prints its hits: the pattern, the paths it was "
                 "given (its working directory when none), the command.")
Noisy = collections.namedtuple("Noisy", "kind text script")
Noisy.__doc__ = ("A command whose output is large by nature, with nothing bounding it: its "
                 "gate_kinds kind (bash:journalctl, bash:gitlog, bash:build), the command as "
                 "typed, and the bash script that runs it (run_and_digest runs bash).")
Verdict = collections.namedtuple("Verdict", "deny why span", defaults=(None,))
Verdict.__doc__ = ("deny: a candidate the gate redirects once IgorLM is up; why: the exemption "
                   "that allowed it, or \"deny\"; span: the view's Span once measured.")


def locate_max_input(env=None):
    """locate's input cap in bytes (IGORLM_LOCATE_MAX_INPUT, default 200 KB)."""
    raw = (os.environ if env is None else env).get("IGORLM_LOCATE_MAX_INPUT", "")
    try:
        return max(1, int(raw)) if raw else LOCATE_MAX_INPUT
    except ValueError:
        return LOCATE_MAX_INPUT


def lines_setting(state=None):
    """The view gates' line threshold as a Setting: <state>/view-lines, then
    IGORLM_VIEW_MAX_LINES, then LINES_MAX."""
    from igorlm import setting
    return setting.Setting("view lines", LINES_MAX, LINES_ENV,
                           os.path.join(state or briefing_log.state_dir(), LINES_FILE),
                           parse=setting.int_between(1, LINES_KNOB_MAX))


def bytes_setting(state=None):
    """The byte floor as a Setting: <state>/view-bytes, then IGORLM_VIEW_MAX_BYTES, then
    BYTES_MAX."""
    from igorlm import setting
    return setting.Setting("view bytes", BYTES_MAX, BYTES_ENV,
                           os.path.join(state or briefing_log.state_dir(), BYTES_FILE),
                           parse=setting.int_between(1, BYTES_KNOB_MAX))


def lines_max(state=None, env=None):
    """The line threshold in force: a view over this many lines AND over bytes_max() bytes is
    a candidate for the gate. Never raises: a bad knob is LINES_MAX (lines_setting().read()
    says why)."""
    return lines_setting(state).read(env)[0]


def bytes_max(state=None, env=None):
    """The byte floor in force (see lines_max)."""
    return bytes_setting(state).read(env)[0]


def killed(state=None):
    """True when the kill switch file exists: every gate allows."""
    return os.path.exists(os.path.join(state or briefing_log.state_dir(), KILL_SWITCH))


# ---- scope --------------------------------------------------------------------------------
CLAUDE_DIR = ".claude"
CLAUDE_TEMP = "claude"               # Claude Code's own directory under the temp dir, see below


def _folded(path):
    """`path` as two spellings of one path compare equal on this system (os.path.normcase:
    itself on Linux; lower case with one separator on Windows)."""
    return os.path.normcase(path)


_INSTRUCTION_KEYS = frozenset(_folded(name) for name in INSTRUCTION_NAMES)


_TEMP_PREFIXES = {}                  # temp dir -> its folded `<temp>/claude` prefixes


def _claude_temp_prefixes():
    """`<temp dir>/claude`, folded, by the temp dir's name and by what it resolves to (a
    Windows %TEMP% may hold a short 8.3 spelling of the folder Claude Code names in full).
    Resolved once per temp dir: scope() asks for every path it judges."""
    temp = shell.temp_dir()
    if temp not in _TEMP_PREFIXES:
        _TEMP_PREFIXES[temp] = tuple({_folded(os.path.join(root, CLAUDE_TEMP))
                                      for root in (temp, os.path.realpath(temp))})
    return _TEMP_PREFIXES[temp]


def _in_claude_temp(path):
    """True for a folded path under Claude Code's own temp root: `claude-<uid>` under the
    temp dir on Linux, `claude` under it on Windows (measured: %TEMP%\\claude\\...). One rule
    for both: a directory there named `claude`, or whose name starts with `claude-`."""
    return any(path.startswith(prefix) and path[len(prefix):len(prefix) + 1] in ("-", os.sep)
               for prefix in _claude_temp_prefixes())


def _exempt_path(path, state):
    """True for an instruction path, a path under Claude Code's temp root or one in the
    IgorLM state dir. `path` is absolute."""
    path = _folded(path)
    if (os.sep + CLAUDE_DIR + os.sep) in path or os.path.basename(path) in _INSTRUCTION_KEYS:
        return True
    home = os.path.realpath(state or briefing_log.state_dir())
    return _in_claude_temp(path) or gate_journal.under(path, home)


def scope(path, state=None):
    """EXEMPT, SOURCE or TEXT for `path` (by its name, as given and resolved)."""
    p = os.path.abspath(path)
    if any(_exempt_path(q, state) for q in {p, os.path.realpath(p)}):
        return EXEMPT
    ext = os.path.splitext(p)[1].lower()
    if ext in EXEMPT_EXTS:
        return EXEMPT
    return SOURCE if ext in SOURCE_EXTS else TEXT


def is_source(path, state=None):
    """True when the Bash view rule (D-4) covers `path`."""
    return scope(path, state) == SOURCE


# ---- spans: selections over a stream of file lines -----------------------------------------
# A step is a list of selections over the stream the previous step left (the file's own
# lines first): (a, b) keeps stream positions a..b (b None: to the end), ("last", n) the
# last n. A pipe into head/tail/sed -n is one more step.
def _as_int(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return int(value) if isinstance(value, str) and value.strip().isdigit() else None


def read_steps(offset, limit):
    """A Read's steps: first = max(1, offset), last = first + (limit or 2000) - 1. None when
    offset or limit is not a number (the gate then allows, EC-A1)."""
    first = 1 if offset is None else _as_int(offset)
    count = 2000 if limit is None else _as_int(limit)
    if first is None or count is None or count < 1:
        return None
    first = max(1, first)
    return [[(first, first + count - 1)]]


def _slice(stream, a, b):
    out, pos = [], 0
    for lo, hi in stream:
        s, e = max(a, pos + 1), min(b, pos + hi - lo + 1)
        if s <= e:
            out.append((lo + s - pos - 1, lo + e - pos - 1))
        pos += hi - lo + 1
    return out


def _select(stream, selections):
    n = sum(hi - lo + 1 for lo, hi in stream)
    out = []
    for sel in selections:
        a, b = (n - sel[1] + 1, n) if sel[0] == "last" else (sel[0], n if sel[1] is None
                                                            else sel[1])
        out += _slice(stream, max(1, a), min(n, b))
    return out


def select_ranges(steps, total):
    """The file line ranges [(lo, hi)] `steps` select from a file of `total` lines."""
    stream = [(1, total)] if total > 0 else []
    for selections in steps:
        stream = _select(stream, selections)
    return stream


def _line_ends(data):
    """The byte offset just past each line (a final line without a newline counts)."""
    parts = data.split(b"\n")
    tail = parts.pop()
    return list(itertools.accumulate([len(p) + 1 for p in parts] + ([len(tail)] if tail else [])))


def _span(ranges, ends):
    if not ranges:
        return Span(0, 0, 0, 0)
    nbytes = sum(ends[hi - 1] - (ends[lo - 2] if lo > 1 else 0) for lo, hi in ranges)
    return Span(sum(hi - lo + 1 for lo, hi in ranges), nbytes, min(lo for lo, _ in ranges),
                max(hi for _, hi in ranges))


def measure(path, steps):
    """The Span `steps` select from the file at `path`. Raises OSError."""
    with open(path, "rb") as f:
        ends = _line_ends(f.read())
    return _span(select_ranges(steps, len(ends)), ends)


# ---- Bash: the views a command line holds --------------------------------------------------
_SEPARATORS = frozenset(";&|\n")
_REDIRECT_CHARS = frozenset("<>&")
_PREFIXES = frozenset({"sudo", "env", "command", "time"})
_SED_ADDR = re.compile(r"(\d+|\$)(?:,(\d+|\$))?p")
_PRINT = r"\s*(?:\{\s*print(?:\s+\$0)?\s*;?\s*\})?\s*"
_AWK_AND = re.compile(r"\s*NR\s*(>=?)\s*(\d+)\s*&&\s*NR\s*(<=?)\s*(\d+)" + _PRINT)
_AWK_FLIP = re.compile(r"\s*NR\s*==\s*(\d+)\s*,\s*NR\s*==\s*(\d+)" + _PRINT)
_NL_VALUE_OPTS = frozenset({"-b", "-d", "-f", "-h", "-i", "-l", "-n", "-s", "-v", "-w"})
_QUIET_OPTS = frozenset({"-q", "-v", "--quiet", "--silent", "--verbose"})
_SED_QUIET = frozenset({"-n", "--quiet", "--silent"})
_COUNT_FORMS = re.compile(r"--lines=(.*)|-n(.+)|-(\d+)|(\+\d+)")


def _tokens(cmd):
    """Shell words and operators, quotes honoured; raises ValueError on unbalanced quotes."""
    lex = shlex.shlex(cmd, posix=True, punctuation_chars=";&|<>\n")
    lex.whitespace_split = True
    lex.whitespace = " \t\r"
    return list(lex)


def _segments(tokens):
    """Commands, each a list of pipeline stages (token lists), split at ; && || & and
    newlines (a `|` or `|&` joins stages)."""
    segs, stages, cur = [], [], []
    for tok in tokens:
        if tok in ("|", "|&"):
            stages, cur = stages + [cur], []
        elif set(tok) <= _SEPARATORS:
            segs, stages, cur = segs + [stages + [cur]], [], []
        else:
            cur.append(tok)
    return [s for s in segs + [stages + [cur]] if s[0]]


def _argv(stage):
    """The stage's words without stderr redirections; None when its stdout goes elsewhere
    (nothing lands in context) or its input is redirected."""
    out, it = [], iter(stage)
    for tok in it:
        if not set(tok) <= _REDIRECT_CHARS:      # a word, quoted operators included
            out.append(tok)
            continue
        if "<" in tok:
            return None
        if not out or out[-1] != "2":
            return None
        out.pop()
        next(it, None)                         # the redirection's target
    return out


def _count_arg(a, it):
    """The line count option `a` sets (taking its value from `it` when separate): digits,
    "+K", or junk the caller rejects; "" when `a` is not a line-count option."""
    if a in ("-n", "--lines"):
        return next(it, None) or "?"
    m = _COUNT_FORMS.fullmatch(a)
    return next(g for g in m.groups() if g is not None) if m else ""


def _lines_opt(args):
    """(files, count) for head/tail line options; count is digits, or "+K" (tail's from-line
    form). None for a byte count, follow mode or any other option."""
    files, count, it = [], "10", iter(args)
    for a in it:
        got = _count_arg(a, it)
        if got:
            count = got
        elif a.startswith("-") and a != "-" and a not in _QUIET_OPTS:
            return None
        elif a not in _QUIET_OPTS:
            files.append(a)
    return (files, count) if re.fullmatch(r"\+?\d+", count) else None


def _head(args):
    got = _lines_opt(args)
    if got is None or got[1].startswith("+"):
        return None
    return got[0], [(1, int(got[1]))]


def _tail(args):
    got = _lines_opt(args)
    if got is None:
        return None
    files, count = got
    return files, [(int(count[1:]), None) if count.startswith("+") else ("last", int(count))]


def _sed_sel(a, b):
    if a == "$":
        return ("last", 1)
    return (int(a), int(a)) if b is None else (int(a), None if b == "$" else int(b))


def _sed_program(args):
    """(program, files) of `sed -n PROGRAM FILE...`; None without -n or with another option."""
    words = [a for a in args if a not in _SED_QUIET]
    quiet_only = len(words) < len(args) and not any(a.startswith("-") for a in words)
    return (words[0], words[1:]) if quiet_only and words else None


def _sed_selections(program):
    """The selections of a program made only of `A[,B]p` commands, else None."""
    pieces = [p.strip() for p in re.split(r"[;\n]", program) if p.strip()]
    matches = [_SED_ADDR.fullmatch(p) for p in pieces]
    if not matches or not all(matches):
        return None
    return [_sed_sel(m.group(1), m.group(2)) for m in matches]


def _sed(args):
    """`sed -n 'A,Bp[;C,Dp]' FILE`: only print commands, so the output is the selection."""
    got = _sed_program(args)
    sels = _sed_selections(got[0]) if got else None
    return (got[1], sels) if sels else None


def _cat(args):
    return [a for a in args if not (a.startswith("-") and a != "-")], [(1, None)]


def _nl(args):
    files, it = [], iter(args)
    for a in it:
        if a in _NL_VALUE_OPTS:
            next(it, None)
        elif not (a.startswith("-") and a != "-"):
            files.append(a)
    return files, [(1, None)]


def _awk_selection(prog):
    m = _AWK_AND.fullmatch(prog)
    if m:
        return [(int(m.group(2)) + (m.group(1) == ">"), int(m.group(4)) - (m.group(3) == "<"))]
    m = _AWK_FLIP.fullmatch(prog)
    return [(int(m.group(1)), int(m.group(2)))] if m else None


def _awk(args):
    words = [a for a in args if not a.startswith("-")]
    if len(words) != len(args) or not words:
        return None
    sels = _awk_selection(words[0])
    return (words[1:], sels) if sels else None


_PRODUCERS = {"sed": _sed, "head": _head, "tail": _tail, "cat": _cat, "nl": _nl, "awk": _awk}
_CONSUMERS = {"sed": _sed, "head": _head, "tail": _tail}


def _one_file(got):
    """The one file a parse names; None for none, several, stdin or a shell expansion."""
    name = got[0][0] if got is not None and len(got[0]) == 1 else "-"
    return None if name == "-" or "$" in name or "`" in name else name


def resolve(cwd, name):
    """The file a Bash command means by `name` while its working directory is `cwd` (the
    hook's own, or what an earlier resolve() made of a `cd`): `~` expanded, the shell's own
    spelling of a path turned into this system's (shell.native_path: `/c/dir/f.py` on
    Windows), a relative name taken from `cwd`. The ONE place a command's path becomes a file
    name, for the view rule and for the Bash gate."""
    return os.path.join(cwd, shell.native_path(os.path.expanduser(name)))


def producer(argv, cwd, resolver=resolve):
    """(absolute path, selections) when the program `argv` (sed -n, head, tail, cat, nl, awk
    NR) views exactly one resolvable file, else None. `resolver` is the shell's rule for the
    file a name means (resolve for bash; PowerShell has its own)."""
    if argv[0] in _PREFIXES and len(argv) > 1:
        argv = argv[1:]
    parse = _PRODUCERS.get(argv[0])
    got = parse(argv[1:]) if parse else None
    name = _one_file(got)
    path = resolver(cwd, name) if name else None
    return (os.path.normpath(path), got[1]) if path else None


def consumer(argv):
    """The selections of a pipe stage (head, tail, sed -n) that only narrows its input, else
    None."""
    parse = _CONSUMERS.get(argv[0])
    got = parse(argv[1:]) if parse else None
    return got[1] if got is not None and not got[0] else None


def _narrow(steps, argvs):
    """`steps` plus one step per pipe stage; None when a stage does more than narrow."""
    for argv in argvs:
        sels = consumer(argv)
        if not sels:
            return None
        steps = steps + [sels]
    return steps


def _view(stages, cwd):
    """The View of one pipeline, or None when it is not a single-file view."""
    argvs = [_argv(s) for s in stages]
    produced = producer(argvs[0], cwd) if all(argvs) else None
    steps = _narrow([produced[1]], argvs[1:]) if produced else None
    return View(produced[0], steps, " | ".join(shlex.join(a) for a in argvs)) if steps \
        else None


def bash_views(cmd, cwd):
    """Every single-file view in a Bash command line, `cd` followed like the shell would.
    [] when the line cannot be tokenized."""
    try:
        segments = _segments(_tokens(cmd))
    except ValueError:
        return []
    views = []
    for stages in segments:
        first = stages[0]
        if len(stages) == 1 and first[0] == "cd" and len(first) > 1:
            cwd = resolve(cwd, first[1])
            continue
        view = _view(stages, cwd)
        if view:
            views.append(view)
    return views


# ---- the decision ---------------------------------------------------------------------------
def _out_of_scope(path, kind, state):
    """True when the rule does not cover `path` (the Bash rule: source files only, D-4)."""
    s = scope(path, state)
    return s != SOURCE if kind == BASH else s == EXEMPT


def _regular(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st if stat.S_ISREG(st.st_mode) else None


def _pre_exemption(path, kind, state):
    """(why, stat): "killed", "scope" or "missing" when the path alone settles it, else
    (None, the file's stat)."""
    if killed(state):
        return "killed", None
    if _out_of_scope(path, kind, state):
        return "scope", None
    st = _regular(path)
    return (None, st) if st else ("missing", None)


def _journal_exemption(path, span, kind, state, now, insist_key):
    records = gate_journal.tail_records(state)
    if records is None:
        return "journal"
    if gate_journal.cited_covers(records, path, span.first, span.last, now):
        return "cited"
    if gate_journal.has_grant(records, path, now):
        return "granted"
    if kind == READ and insist_key:
        key = insist_key() if callable(insist_key) else insist_key
        if gate_journal.denied_recently(records, key, now):
            return "insist"
    return None


def _file_exemption(path, steps, st, now, state):
    """(why, span) from the file itself: over the cap, binary, a small span (not over the
    knob's lines AND bytes), being edited."""
    if st.st_size > locate_max_input():
        return "cap", None
    with open(path, "rb") as f:
        data = f.read()
    if b"\0" in data[:BINARY_PROBE]:
        return "binary", None
    ends = _line_ends(data)
    span = _span(select_ranges(steps, len(ends)), ends)
    if span.lines <= lines_max(state) or span.nbytes <= bytes_max(state):
        return "small", span
    return ("edited" if now - st.st_mtime < EDITED_WINDOW_S else None), span


def decide(path, steps, kind, state=None, now=None, insist_key=None):
    """The Verdict for a view of `path` by a Read (kind READ) or a Bash command (BASH), up to
    the gate's own health check. `insist_key` (Read only) is gate_journal.input_key of the
    call, or a function that returns it (asked only when the journal is consulted, so a view
    an earlier exemption allows never pays for the hash); the journal and kill switch are
    read from `state` (default: the state dir)."""
    state = state or briefing_log.state_dir()
    now = time.time() if now is None else now
    why, st = _pre_exemption(path, kind, state)
    if why:
        return Verdict(False, why)
    try:
        why, span = _file_exemption(path, steps, st, now, state)
    except OSError:
        return Verdict(False, "missing")
    why = why or _journal_exemption(path, span, kind, state, now, insist_key)
    return Verdict(why is None, why or "deny", span)


# ---- health: the gates' last condition ------------------------------------------------------
STATUS_TIMEOUT_S = 1


def _balancer_status(port):
    """The balancer's GET /status as an object, asked of this machine directly. Raises
    OSError, ValueError or http.client.HTTPException when it does not answer with one.

    http.client, not urllib.request: a status call to 127.0.0.1 must never go through a proxy
    (urllib takes one from the environment, and on Windows from the system's Internet
    settings; the call would fail and every gate would read IgorLM as down), and urllib's
    opener builds a TLS context this call has no use for (28 ms on Windows, measured)."""
    import http.client
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=STATUS_TIMEOUT_S)
    try:
        conn.request("GET", "/status")
        response = conn.getresponse()
        if not 200 <= response.status < 300:
            raise ValueError(f"status {response.status}")
        return json.load(response)
    finally:
        conn.close()


class Health:
    """Is IgorLM there to take the work? The daemon's port (the host layer's bounded probe,
    hostos.ports.port_open: about a millisecond open or closed, on Linux and on Windows),
    its server's registration with Claude Code (gates/client.py) and the balancer's /status
    (1 s, asked only when its port is open), each asked at most once and only when a gate is
    about to deny.
    Ports from IGORLM_DAEMON_PORT / IGORLM_BALANCER_PORT, the gates' own variables (the
    daemon routes through IGORLM_BALANCER instead; model_select.balancer_base() falls back
    to IGORLM_BALANCER_PORT when that is unset)."""

    def __init__(self, env=None):
        env = os.environ if env is None else env
        self.daemon_port = int(env.get("IGORLM_DAEMON_PORT") or 1236)
        self.balancer_port = int(env.get("IGORLM_BALANCER_PORT") or 1235)
        self._daemon = self._tokens = None
        self._asked = False

    def daemon_up(self):
        """True when something accepts a TCP connection on the daemon port and Claude Code
        has IgorLM's server (gates/client.py: a session without the `mcp__igorlm__*` tools
        cannot follow a redirect to them, so for a gate that is IgorLM being down)."""
        if self._daemon is None:
            from igorlm.gates import client          # deny paths only, like the HTTP client
            from igorlm.hostos import ports
            self._daemon = (ports.port_open(self.daemon_port)
                            and client.has_server(self.daemon_port))
        return self._daemon

    def budget_tokens(self):
        """The balancer's published input budget for fast work (its /status `input_budget`,
        feature_lmstudio_multi_engine D6), or None when it cannot be learned (the gates then
        cannot judge fit, so they allow)."""
        if not self._asked:
            self._asked, self._tokens = True, self._fetch_budget()
        return self._tokens

    def _fetch_budget(self):
        from igorlm.hostos import ports
        if not ports.port_open(self.balancer_port):   # a closed port costs Windows 1 s to ask
            return None
        import http.client                      # deny paths only: keeps the allow path fast
        try:
            status = _balancer_status(self.balancer_port)
            published = status.get("input_budget")
            if isinstance(published, dict):
                return published["fast"]
            # An older balancer or a stub: the one rule's migrated branch over the rows,
            # d665c05's minimum. Neither branch reads the saved selection or the engine config
            # (H2-6).
            from igorlm import backends
            budget = backends.input_budget(None, "fast", status["backends"])
            if budget is None:
                raise ValueError("no live backend")       # d665c05: min() of nothing
            return budget
        except (OSError, ValueError, KeyError, TypeError, AttributeError,
                http.client.HTTPException):
            return None

    def up(self):
        """True when both the daemon and the balancer answer."""
        return self.daemon_up() and self.budget_tokens() is not None


# ---- the knob's command line: `igorlmctl gates` --------------------------------------------
USAGE = "usage: gates [show | lines N|default | bytes N|default | reset]"


def _show(state):
    for label, knob in (("view lines", lines_setting(state)), ("view bytes", bytes_setting(state))):
        value, note, source = knob.resolve()
        print(f"{label}: {value} ({source})" + (f"  {note}" if note else ""))
    return 0


def _set(knob, value):
    """Write or (`default`) clear one knob; 2 for a value the gate would refuse."""
    if value == "default":
        knob.clear()
        return 0
    try:
        knob.write(value)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


def main(argv, state=None):
    """The `igorlmctl gates` command: show the thresholds in force, set one, or reset both.
    Takes effect on the next Read or Bash command, no restart. Exit 0, or 2 for bad usage."""
    cmd = argv[0] if argv else "show"
    knobs = {"lines": lines_setting(state), "bytes": bytes_setting(state)}
    if cmd == "show" and len(argv) <= 1:
        return _show(state)
    if cmd == "reset" and len(argv) == 1:
        for knob in knobs.values():
            knob.clear()
        return _show(state)
    if cmd in knobs and len(argv) == 2:
        code = _set(knobs[cmd], argv[1])
        return code or _show(state)
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
