"""Transcript row -> compact summary of what one tool call did, for the effectiveness analyzer.

WHY THIS EXISTS. To judge an IgorLM call, the classifier (eff_classify.py) has to know what
Claude did next: which files it read, edited, grepped or globbed, and how big each result
was. Transcript rows are large and mostly irrelevant, and the analyzer keeps a file's calls
until the file settles (hours later), so each tool_use block is reduced here, once, at
ingest, to a small dict. Paths are resolved against the row's cwd like the shell would, and
`isfile`/`isdir` are decided now, close to call time. The Bash tokenizer (`bash_segments`,
`bash_paths`, `PATHTOK`) is ported from the 2026-10-09 investigation's oracle
(`.claude/plans/assets/feature_igorlm_effectiveness/oracle/ms_effect.py`), not
re-derived, so live numbers stay comparable with that baseline.

Summary keys (absent when empty, false or None):
  use:    id, nm (tool name), mid (message id), mdl (Claude model), ts, day, cat (intake
          category); rd / br: Read-tool / Bash reads as [path, ranged]; lr: line ranges of
          those reads as [first, last]; ed: edited paths; gr: greps as [targets, pattern,
          has_dir_target] (a sweep also needs an ok result, D9); gl: globbed paths;
          Bash and PowerShell (the shell tools, SHELL_TOOLS, one channel): cmd, dr
          (`# direct`), rs (with a reason), rt (the reason, paths redacted,
          capped), rc (its gate_kinds category), gd (git diff/show), bw (rewrite
          shape); IgorLM: ms (tool), sc (scope), ex
          (explicit files), q, qn (question chars), pat, scr, msm, nk (ledger note key),
          qx / qc / qp (asks exact text / asks cites / numbered parts).
  result: err, ch (chars, 6,400 per image), img, ts; gk / gt (gate denial kind, the
          bare-direct fix-it included / target);
          IgorLM: ans (capped), fl, raw, nl, esig, code, mse (IGORLM ERROR), ft (footer
          call_id); greps: tok (basename token set of the output).

THE SHELL TOOLS. Claude Code has two: Bash, and PowerShell (on Windows, where it is
offered, most commands go through it). Every figure the report gives for "Bash" is about the
shell channel: how many commands Claude ran, how many carried `# direct` and why, what a
gate redirect was answered with, how much raw output came back. A PowerShell call is that
same thing in another syntax, judged by the same gate, so it is counted WITH the Bash calls
(intake category Bash / Bash_direct, the same summary keys), not as a row of its own: a row
of its own would split one rate into two that mean nothing apart (R2 is `# direct` per shell
command) and every reader of the buckets would have to add them back up. `nm` stays the
tool's real name, so the per-tool dimension of the gate records still tells the two apart.
A PowerShell command is read by the gate's own parser (igorlm/gates/pwsh_grammar.py), so the
report and the gate agree on what a command was: its views are the reads, its recursive
searches the greps. That parser states only what is certain, so reads it does not recognise
(a variable path, a script block) are not itemised; the call is counted all the same.
An index built before this (schema unchanged, no new key) holds such a call as `other`;
igorlm/effectiveness.py's code fingerprint covers this file and the parser, so the next
performance run rebuilds the index from the transcripts still on disk.

PATHS, on Linux and on Windows. A summary keeps every path as ONE text, whatever spelled it
(igorlm/hostos/spelling.py, `recorded`): the path as it is on Linux; on Windows the system's
comparison key written with `/` (`c:/dir/f.py`), so `C:\\dir\\f.py`, `C:/dir/f.py`, another
letter case and Git Bash's `/c/dir/f.py` are one file to the classifier, whose rules ("lies
under", "the answer cites this basename") stay plain text rules. What is compared with those
texts is read the same way: the basenames kept from a grep's output are folded (`folded`), a
word of a shell command is read in this system's spelling (`shell_word`), and a `file:line:`
line of tool output by `listed_file`. A transcript is read on the kind of system that
recorded it: a Linux transcript on Linux gives exactly the summaries it always gave.

Pure functions apart from `isfile`/`isdir` (and, on Windows, shell_word's look for a
relative backslash name); stdlib only (`igorlmctl` runs it on the system python3).
"""
import datetime as dt
import itertools
import json
import os
import posixpath
import re
import shlex

from igorlm import answer_signals as sig
from igorlm import gate_kinds
from igorlm.hostos import spelling

MS_PREFIX = "mcp__igorlm__"
BASH, POWERSHELL = "Bash", "PowerShell"
SHELL_TOOLS = frozenset({BASH, POWERSHELL})        # the tools that run a shell command
CLEW_PREFIXES = ("mcp__plugin_clew", "mcp__clew")
# D2: IgorLM tools that are housekeeping, not calls to be judged.
NON_CALL_TOOLS = frozenset({"doctor", "savings_report", "cost_report"})
EDIT_TOOLS = frozenset({"Edit", "MultiEdit", "Write", "NotebookEdit"})
BASH_READERS = frozenset({"cat", "sed", "head", "tail", "awk", "nl", "less", "more", "bat", "jq",
                          "xxd", "od", "strings"})
RANGED_READERS = frozenset({"sed", "head", "tail", "awk"})
GREPPERS = frozenset({"grep", "rg", "egrep", "fgrep", "ag", "ack", "git"})
RECURSIVE_GREPPERS = frozenset({"rg", "ag", "ack", "git"})
GLOBBERS = frozenset({"find", "ls", "tree", "fd"})
PREFIX_PROGRAMS = frozenset({"sudo", "env", "command", "time", "nice"})
GENERIC_SCOPE_KEYS = ("paths", "path", "target", "context_paths", "repo_path")
_SCOPE_KEYS = {"digest": ("paths",), "locate": ("paths",), "search": ("paths",),
               "describe_image": ("path",),
               "draft": ("context_paths",), "clew_digest": ("target",),
               "clew_explore": ("target",)}
_NOTE_KEYS = {"search": ("pattern",), "run_and_digest": ("script",),
              "clew_digest": ("subject", "search"), "clew_explore": ("subject", "search"),
              "commit_message": ("repo_path",)}
_INTAKE_FIXED = {"Read": "Read", "Grep": "Grep", "Glob": "Glob", "Task": "Task",
                 "Agent": "Task", "WebFetch": "Web", "WebSearch": "Web"}

# Task 1.3 size caps: what a summary keeps until its segment settles.
ANSWER_CAP = 20_000
COMMAND_CAP = 1_000
QUESTION_CAP = 600
SCRIPT_CAP = 200
PATTERN_CAP = 200
NOTE_KEY_CAP = 50
GREP_TOKEN_CAP = 200
GREP_TEXT_SCAN = 30_000      # basename-like words are looked for in this much grep output
DENIAL_SCAN = 3_000          # D10: a denial's marker must sit in its first 3,000 chars
IMG_CHARS = 1_600 * 4        # D3: an image block counts as 1,600 tokens
MIN_CITED_BASENAME = 4       # D5: a shorter basename is never "cited"
BIG_LINE = 10 ** 9           # the end of a whole-file read range
GATE_MARK = gate_kinds.GATE_MARK

PATHTOK = re.compile(r"^[\w.~/+\-@:,=]*[/][\w.~/+\-@*?\[\]]*$|^[\w.+\-]+\.[A-Za-z0-9]{1,6}$")
_SEG_SPLIT = re.compile(r"\s*(?:&&|\|\||;|\n)\s*")
_REDIRECT_RE = re.compile(r"(?:>>?|\btee\s+(?:-a\s+)?)\s*([^\s|;&<>]+)")
_RANGED_PIPE_RE = re.compile(r"\|\s*(head|tail|grep|sed|awk|wc|cut)\b")
_BOUNDED_PIPE_RE = re.compile(r"\|\s*(head|tail|wc|sort|uniq|cut|awk|jq)\b")
_COUNT_LIST_RE = re.compile(r"grep\s+(-\w*[lc]\w*\s)")
_GITDIFF_RE = re.compile(r"git (diff|show)")
_PATHISH_RE = re.compile(spelling.PATH_WORD)   # a reason's path-like words never reach the index
REASON_CAP = 80
_SED_RANGE_RE = re.compile(r"sed -n\s+['\"]?(\d+),(\d+)p")
_HEAD_RE = re.compile(r"head -n?\s*(\d+)|head -(\d+)")
_CAT_RE = re.compile(r"(^|[;&|]\s*)cat\s")
_Q_EXACT = re.compile(r"(?i)\b(exact|exactly|verbatim|quote|quoted|quoting)\b")
_Q_CITE = re.compile(r"(?i)(line numbers|line citations?|line cites?|file:line|\bcite\b|"
                     r"citations?)")
_Q_PARTS = re.compile(r"(?:^|\s|\()\(?([1-9a-h])\)")
_BASENAME_WORD = re.compile(r"[\w.+\-]+\.[A-Za-z0-9]{1,6}\b")
# The path a denial names: quoted in the call it suggests (JSON), or bare at the text's start.
_GATE_QUOTED = re.compile(r'paths: \["([^"]+)"')
_GATE_BARE = re.compile(rf"^({spelling.ABS_START}\S+) is \d+ lines")
_DEVICES = "/dev/"            # the shell's own devices (`/dev/null`), on both systems
# The gates' kinds and their needles: gate_kinds, the one vocabulary the gates print from
# (feature_igorlm_share_boost A.8); every pre-2026-10-19 phrase is still in it.
_GATE_KINDS = gate_kinds.KINDS


# --- time and paths -------------------------------------------------------------------------
def parse_ts(value):
    """Epoch seconds from a transcript ISO timestamp, or None."""
    try:
        return dt.datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def local_day(ts):
    """Local calendar date of an epoch timestamp, or "unknown" (D2)."""
    try:
        return dt.datetime.fromtimestamp(ts).date().isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return "unknown"


def is_globlike(path):
    """True when the path holds glob characters."""
    return any(ch in path for ch in "*?[")


def absp(path, cwd):
    """The one text a summary keeps for `path` (spelling.recorded: module docstring): taken
    from `cwd` when relative, normalized, `~` expanded. Globs are normalized too (`*?[` are
    left alone), so `./src/*.c` covers `src/x.c` (deviation 13)."""
    if not isinstance(path, str) or not path:
        return None
    return spelling.recorded(os.path.expanduser(path.strip()), cwd or "/")


# --- Bash -----------------------------------------------------------------------------------
def _pipeline(segment):
    """argv lists of one segment, split on BARE `|` tokens after shlex (so "a|b" stays)."""
    try:
        words = shlex.split(segment, comments=True)
    except ValueError:
        words = segment.split()
    cmds, cur = [], []
    for w in words:
        if w == "|":
            cmds.append(cur)
            cur = []
        else:
            cur.append(w)
    cmds.append(cur)
    return cmds


def _segments(cmd):
    for segment in _SEG_SPLIT.split(cmd):
        segment = segment.strip()
        if segment and not segment.startswith("#"):
            yield segment


def _strip_prefix(argv):
    return argv[1:] if len(argv) > 1 and argv[0] in PREFIX_PROGRAMS else argv


def _simple_commands(cmd, cwd):
    """Yield (segment number, segment text, (program, argv, cwd, piped_in)) per simple
    command, following `cd` like the shell would."""
    for n, segment in enumerate(_segments(cmd)):
        for k, argv in enumerate(_pipeline(segment)):
            argv = _strip_prefix(argv)
            if not argv:
                continue
            if argv[0] == "cd" and len(argv) > 1:
                cwd = absp(argv[1], cwd) or cwd
                continue
            yield n, segment, (argv[0], argv, cwd, k > 0)


def bash_segments(cmd, cwd):
    """Yield (program, argv, cwd, piped_in) per simple command, following `cd` like the shell.

    Splits on && || ; and newline first, then on bare pipes. piped_in means stdin comes from
    a pipe, so a grep there filters a stream instead of searching files."""
    for _, _, simple in _simple_commands(cmd, cwd):
        yield simple


def _arg_path(arg, cwd):
    if arg.startswith("-") and "=" not in arg:
        return None
    if "=" in arg and arg.startswith("--"):
        arg = arg.split("=", 1)[1]
    arg = spelling.shell_word(arg, cwd)
    if PATHTOK.match(arg) and not arg.startswith("http"):
        return absp(arg, cwd)
    return None


def bash_paths(argv, cwd):
    """The path-like arguments of one simple command (the oracle's PATHTOK), resolved."""
    return [p for p in (_arg_path(a, cwd) for a in argv[1:]) if p]


def _in_place(argv):
    return any(a.startswith("-i") or a.startswith("-pi") for a in argv[1:])


def _recursive(program, argv):
    if program in RECURSIVE_GREPPERS or "--recursive" in argv:
        return True
    return any(o.startswith("-") and not o.startswith("--") and ("r" in o or "R" in o)
               for o in argv[1:])


def _grep_pattern(program, argv):
    """The pattern: the argument after -e, else the first non-option argument (D9)."""
    if "-e" in argv:
        i = argv.index("-e")
        return argv[i + 1] if i + 1 < len(argv) else None
    rest = [a for a in argv[1:] if not a.startswith("-")]
    rest = rest[1:] if program == "git" else rest      # `git grep PATTERN`
    return rest[0] if rest else None


def _cwd_target(here):
    """The target of a command given no path: its cwd, as a one-item list, when the row
    recorded one. A row with no cwd (the `api-request-blob` rows Claude Code writes since
    2026-10-16) has no knowable target, so the command has none, never [None]."""
    return [absp(here, None)] if here else []


def _grep_targets(simple, pattern):
    """Path arguments other than one ending in /<pattern>; a recursive grep with none that
    does not read a pipe searches its cwd (when the row has one)."""
    program, argv, here, piped = simple
    tail = "/" + spelling.folded(pattern) if pattern else None
    targets = [p for p in bash_paths(argv, here) if not (tail and p.endswith(tail))]
    if targets or piped or not _recursive(program, argv):
        return targets
    return _cwd_target(here)


def _grep_event(simple):
    """[targets, pattern, has_dir_target] for one grep-like command, or None (D9)."""
    pattern = _grep_pattern(simple[0], simple[1])
    targets = _grep_targets(simple, pattern)
    if not targets:
        return None
    return [targets, (pattern or "")[:PATTERN_CAP], any(os.path.isdir(t) for t in targets)]


def _device(name, path):
    """True when a redirect's target is one of the shell's devices: `/dev/...` as the command
    names it (Git Bash has them on Windows too, where the recorded path is another text)."""
    return path.startswith(_DEVICES) or (
        name.startswith("/") and posixpath.normpath(name).startswith(_DEVICES))


def _redirect_targets(segment, cwd):
    out = []
    for m in _REDIRECT_RE.finditer(segment):
        name = m.group(1).strip("'\"")
        p = absp(name, cwd)
        if p and not _device(name, p):
            out.append(p)
    return out


_PROGRAM_KIND = {p: "grep" for p in GREPPERS - {"git"}}
_PROGRAM_KIND.update({p: "read" for p in BASH_READERS})
_PROGRAM_KIND.update({p: "glob" for p in GLOBBERS})


def _command_kind(program, argv):
    if program in ("sed", "perl") and _in_place(argv):
        return "edit"
    if program == "git":
        return "grep" if argv[1:2] == ["grep"] else None
    return _PROGRAM_KIND.get(program)


def _command_items(kind, simple, ranged_pipe):
    """What one simple command contributes to its kind's list."""
    program, argv, here, _ = simple
    if kind == "grep":
        event = _grep_event(simple)
        return [event] if event else []
    paths = bash_paths(argv, here)
    if kind == "read":
        return [[p, program in RANGED_READERS or ranged_pipe] for p in paths]
    return paths if kind == "edit" else paths or _cwd_target(here)


def bash_events(cmd, cwd):
    """(reads, edits, greps, globs) of one Bash command (D7–D9).

    reads are [path, ranged]. Redirect targets resolve against each segment's cd-tracked
    cwd, and a path the same command also writes is not a read."""
    found = {"read": [], "edit": [], "grep": [], "glob": []}
    ranged_pipe = bool(_RANGED_PIPE_RE.search(cmd))
    redirected = set()
    for n, segment, simple in _simple_commands(cmd, cwd):
        kind = _command_kind(simple[0], simple[1])
        if kind:
            found[kind].extend(_command_items(kind, simple, ranged_pipe))
        if n not in redirected:
            redirected.add(n)
            found["edit"].extend(_redirect_targets(segment, simple[2]))
    written = set(found["edit"])
    reads = [r for r in found["read"] if r[0] not in written]
    return reads, found["edit"], found["grep"], found["glob"]


def bash_ranges(cmd):
    """Line ranges a Bash read covers (M2): `sed -n 'a,bp'`, `head -n N`, a bare `cat`."""
    ranges = [[int(a), int(b)] for a, b in _SED_RANGE_RE.findall(cmd)]
    m = _HEAD_RE.search(cmd)
    if m:
        ranges.append([1, int(m.group(1) or m.group(2))])
    if not ranges and _CAT_RE.search(cmd):
        return [[1, BIG_LINE]]
    return ranges or None


def _rewrite_shape(cmd):
    if _BOUNDED_PIPE_RE.search(cmd):
        return "bounded_pipe"
    return "count_or_list" if _COUNT_LIST_RE.search(cmd) else None


# --- per-tool use fields --------------------------------------------------------------------
def _as_int(value, default):
    try:
        return int(value or default)
    except (TypeError, ValueError):
        return default


def _text(value):
    return value if isinstance(value, str) else ""


def _read_fields(inp, cwd):
    """A Read is ranged when offset or limit is set (the oracle's truthiness rule); its
    line range (M2) is [offset or 1, + (limit or 2000)], or the whole file when not ranged."""
    p = absp(inp.get("file_path"), cwd)
    if not p:
        return {}
    ranged = bool(inp.get("offset") or inp.get("limit"))
    first = _as_int(inp.get("offset"), 1)
    span = [first, first + _as_int(inp.get("limit"), 2000)] if ranged else [1, BIG_LINE]
    return {"rd": [[p, ranged]], "lr": [span]}


def _edit_fields(inp, cwd):
    p = absp(inp.get("file_path") or inp.get("notebook_path") or inp.get("out_path"), cwd)
    return {"ed": [p]} if p else {}


def _tool_dir(inp, cwd):
    return absp(_text(inp.get("path")) or ".", cwd)


def _grep_tool_fields(inp, cwd):
    p = _tool_dir(inp, cwd)
    return {"gr": [[[p], _text(inp.get("pattern"))[:PATTERN_CAP], os.path.isdir(p)]]}


def _glob_fields(inp, cwd):
    return {"gl": [_tool_dir(inp, cwd)]}


def reason_text(reason):
    """A `# direct` reason as the effectiveness index may keep it (D-10): path-like words
    replaced by <path>, whitespace collapsed, at most REASON_CAP characters."""
    return " ".join(_PATHISH_RE.sub("<path>", reason).split())[:REASON_CAP]


def _shell_fields(cmd, events, ranges, shape):
    """The summary fields of one shell command, whichever shell: what it read, edited,
    grepped and globbed, and its `# direct` marker (the gate's own grammar, C.5: `#` starts a
    comment in Bash and in PowerShell)."""
    reads, edits, greps, globs = events
    direct, reason = gate_kinds.direct_marker(cmd)
    return {"cmd": cmd[:COMMAND_CAP], "br": reads, "ed": edits, "gr": greps, "gl": globs,
            "lr": ranges if reads else None, "dr": direct, "rs": bool(reason),
            "rt": reason_text(reason) if reason else None,
            "rc": gate_kinds.reason_category(reason) if direct else None,
            "gd": bool(_GITDIFF_RE.search(cmd)), "bw": shape}


def _bash_fields(inp, cwd):
    cmd = _text(inp.get("command"))
    return _shell_fields(cmd, bash_events(cmd, cwd), bash_ranges(cmd), _rewrite_shape(cmd))


# --- PowerShell: the same events, read by the gate's parser ---------------------------------
def _program_event(argv, _typed, _script, cwd, _bounded, piped):
    """A program run from PowerShell (grep, rg, git grep, find, sed -i, ...), read as the
    same program is in a Bash command: (kind, items), or None. Its file reads are not taken
    from here: the parser states those itself, as views."""
    simple = (argv[0], argv, cwd, piped)
    kind = _command_kind(argv[0], argv)
    return (kind, _command_items(kind, simple, False)) if kind in ("grep", "glob", "edit") \
        else None


def _view_range(steps):
    """[first, last] of a view's selection steps when they are plain line ranges, else None
    (a view of the file's LAST lines has no numbers without the file)."""
    if any(sel[0] == "last" for step in steps for sel in step):
        return None
    from igorlm import view_policy
    ranges = view_policy.select_ranges(steps, BIG_LINE)
    return [min(lo for lo, _ in ranges), max(hi for _, hi in ranges)] if ranges else None


def powershell_events(cmd, cwd):
    """((reads, edits, greps, globs), line ranges, bounded) of one PowerShell command, the
    shapes bash_events and bash_ranges give: the parser's views are reads ([path, ranged]),
    a whole file piped on is a ranged read, its recursive searches are greps ([targets,
    pattern, has_dir_target]), and a program is read as Bash's is. A row with no cwd judges
    absolute paths only."""
    from igorlm.gates import pwsh_grammar        # here: a history with no PowerShell call
    found = {"read": [], "edit": [], "grep": [], "glob": []}     # never loads the parser
    ranges = []
    for fact in pwsh_grammar.facts(cmd, cwd, _program_event):
        kind = type(fact).__name__
        if kind == "View":
            whole = fact.steps == [[(1, None)]]
            found["read"].append([spelling.recorded(fact.path), not whole])
            span = [1, BIG_LINE] if whole else _view_range(fact.steps)
            ranges += [span] if span else []
        elif kind == "Dump" and spelling.recorded(fact.path) not in [r[0] for r in found["read"]]:
            found["read"].append([spelling.recorded(fact.path), True])
        elif kind == "Sweep":
            targets = [spelling.recorded(t) for t in fact.targets]
            found["grep"].append([targets, fact.pattern[:PATTERN_CAP],
                                  any(os.path.isdir(t) for t in targets)])
        elif kind == "tuple":
            found[fact[0]].extend(fact[1])
    events = (found["read"], found["edit"], found["grep"], found["glob"])
    return events, ranges or None, pwsh_grammar.is_bounded(cmd)


def _powershell_fields(inp, cwd):
    cmd = _text(inp.get("command"))
    events, ranges, is_bounded = powershell_events(cmd, cwd)
    return _shell_fields(cmd, events, ranges, "bounded_pipe" if is_bounded else None)


_TOOL_FIELDS = {"Read": _read_fields, "Grep": _grep_tool_fields, "Glob": _glob_fields,
                BASH: _bash_fields, POWERSHELL: _powershell_fields,
                MS_PREFIX + "draft": _edit_fields}
_TOOL_FIELDS.update({name: _edit_fields for name in EDIT_TOOLS})


# --- IgorLM calls -------------------------------------------------------------------------
def _strings(inp, keys):
    out = []
    for k in keys:
        v = inp.get(k)
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, list):
            out.extend(x for x in v if isinstance(x, str))
    return out


def _is_explicit(path):
    if is_globlike(path) or os.path.isdir(path):
        return False
    return bool(os.path.splitext(path)[1]) or os.path.isfile(path)


def _script_scope(script, cwd):
    return [p for _, argv, here, _ in bash_segments(script, cwd) for p in bash_paths(argv, here)]


def _scope_inputs(tool, inp):
    if tool == "commit_message":
        return [inp.get("repo_path") or "."]
    return _strings(inp, _SCOPE_KEYS.get(tool, GENERIC_SCOPE_KEYS))


def ms_scope(tool, inp, cwd):
    """(explicit files X(c), scope P(c)) of an IgorLM call (D4), resolved at ingest.

    A tool this module does not know is scoped by the generic keys (FR-15)."""
    if tool == "run_and_digest":
        scope = _script_scope(_text(inp.get("script")), cwd)
    else:
        scope = [p for p in (absp(x, cwd) for x in _scope_inputs(tool, inp)) if p]
    return [p for p in scope if _is_explicit(p)], scope


def note_key(tool, inp):
    """The input the server writes as the ledger row's `note` (D13), or ""."""
    if tool == "describe_image":
        return os.path.basename(_text(inp.get("path")))
    for k in _NOTE_KEYS.get(tool, ()):
        if _text(inp.get(k)):
            return inp[k]
    return ""


def _ms_fields(tool, inp, cwd):
    explicit, scope = ms_scope(tool, inp, cwd)
    question = _text(inp.get("question") or inp.get("instruction") or inp.get("hint"))
    pattern = _text(inp.get("pattern") or inp.get("subject") or inp.get("search"))
    return {"ms": tool, "sc": scope, "ex": explicit, "q": question[:QUESTION_CAP],
            "qn": len(question), "pat": pattern[:PATTERN_CAP],
            "scr": _text(inp.get("script"))[:SCRIPT_CAP], "msm": str(inp.get("model") or "fast"),
            "nk": note_key(tool, inp)[:NOTE_KEY_CAP], "qx": bool(_Q_EXACT.search(question)),
            "qc": bool(_Q_CITE.search(question)), "qp": len(set(_Q_PARTS.findall(question)))}


def intake_category(name, direct=False):
    """M15 category of a tool's result: Read, Bash, Bash_direct, Grep, Glob, IgorLM, clew,
    Task, Web, other_mcp or other. Bash is the shell channel: both shell tools (see the
    module docstring)."""
    if name in SHELL_TOOLS:
        return "Bash_direct" if direct else "Bash"
    if name in _INTAKE_FIXED:
        return _INTAKE_FIXED[name]
    if name.startswith(MS_PREFIX):
        return "IgorLM"
    if name.startswith(CLEW_PREFIXES):
        return "clew"
    return "other_mcp" if name.startswith("mcp__") else "other"


def _sparse(d):
    return {k: v for k, v in d.items()
            if v is not None and v is not False and v != "" and v != []}


def _field(obj, key, kind, default):
    value = obj.get(key)
    return value if isinstance(value, kind) else default


def use_summary(block, row):
    """Compact summary of one tool_use block and its assistant row (see module docstring).
    Malformed fields degrade to empty values. A row shape it does not expect can still
    raise; the scan wraps every call in effectiveness._Store.isolated (skip and count, D-3)."""
    inp, msg = _field(block, "input", dict, {}), _field(row, "message", dict, {})
    name, cwd = _field(block, "name", str, ""), _field(row, "cwd", str, None)
    ts = parse_ts(row.get("timestamp"))
    mid = _field(msg, "id", str, "") or _field(row, "uuid", str, "") or None
    u = {"id": _field(block, "id", str, None), "nm": name, "mid": mid,
         "mdl": _field(msg, "model", str, "") or "unknown", "ts": ts, "day": local_day(ts)}
    handler = _TOOL_FIELDS.get(name)
    u.update(handler(inp, cwd) if handler else {})
    if name.startswith(MS_PREFIX):
        u.update(_ms_fields(name[len(MS_PREFIX):], inp, cwd))
    u["cat"] = intake_category(name, u.get("dr"))
    return _sparse(u)


# --- results --------------------------------------------------------------------------------
def _unwrap(text):
    if not text.startswith('{"result"'):
        return text
    try:
        obj = json.loads(text)
    except ValueError:
        return text
    val = obj.get("result", text) if isinstance(obj, dict) else text
    return val if isinstance(val, str) else json.dumps(val)


def _block_text(block):
    if isinstance(block, str):
        return block
    if isinstance(block, dict) and block.get("type") == "text":
        return _text(block.get("text"))
    return None


def _list_content(blocks):
    """(text blocks joined with newlines, image block count) of list content."""
    parts = [t for t in map(_block_text, blocks) if t is not None]
    imgs = sum(1 for b in blocks if isinstance(b, dict) and b.get("type") == "image")
    return "\n".join(parts), imgs


def norm_result(content):
    """(answer text, chars, image blocks) of a tool_result's content (D3)."""
    if content is None:
        return "", 0, 0
    if isinstance(content, str):
        return _unwrap(content), len(content), 0
    if not isinstance(content, list):
        text = json.dumps(content)
        return text, len(text), 0
    text, imgs = _list_content(content)
    text = _unwrap(text)
    return text, len(text) + imgs * IMG_CHARS, imgs


def gate_kind(text):
    """The gate rule a denial text came from (D10), or "other"."""
    return gate_kinds.gate_kind(text)


def _unquoted(text):
    """A path as the gate wrote it between double quotes (JSON: a backslash and a character
    outside ASCII are escaped there), read back; the text itself when it is no JSON string."""
    if "\\" not in text:
        return text
    try:
        value = json.loads(f'"{text}"')
    except ValueError:
        return text
    return value if isinstance(value, str) else text


def gate_target(text):
    """The path a denial names, as a summary keeps paths (absp), or None."""
    m = _GATE_QUOTED.search(text)
    if m:
        return spelling.recorded(_unquoted(m.group(1)))
    m = _GATE_BARE.search(text)
    return spelling.recorded(m.group(1)) if m else None


def _line_heads(text):
    for line in text.splitlines():
        head = spelling.listed_file(line)
        if head and PATHTOK.match(head):
            yield head


def grep_tokens(text):
    """Basenames a grep output names (M10), first seen first, at most GREP_TOKEN_CAP: the
    file part of each `path:line:text` line, then basename-like words in the text. Kept as
    the classifier compares them with a recorded path's basename (spelling.folded)."""
    found = {}
    words = _BASENAME_WORD.findall(text[:GREP_TEXT_SCAN])
    for cand in itertools.chain(_line_heads(text), words):
        base = spelling.folded(os.path.basename(cand.rstrip("/")))
        if len(base) >= MIN_CITED_BASENAME and base not in found:
            found[base] = None
            if len(found) >= GREP_TOKEN_CAP:
                break
    return list(found)


def _answer_fields(text, err, tool=""):
    """The answer's signals, read from its body: the `[ms:<id>]` footer (Phase 5) is kept
    only as `ft`, the call_id the ledger join matches exactly, and the server's fenced blocks
    (feature_evidence_pack's evidence, feature_search_output's hits listing) are quoted
    source, not answer text, so only the cover text `ans` keeps them: Claude received them."""
    full = sig.strip_footer(text)
    body = sig.answer_body(full)
    failed = err or sig.ERROR_MARK in body
    return {"ans": full[:ANSWER_CAP], "fl": sig.flags(body, err), "raw": sig.raw_paths(body),
            "nl": sig.nlines(body), "esig": sig.error_signature(body) if failed else None,
            "code": "```" in body, "mse": sig.ERROR_MARK in body, "ft": sig.parse_footer(text),
            "blr": (sig.bare_line_refs(body) or None) if tool == "digest" else None}


def result_summary(block, row, use):
    """Compact summary of one tool_result block, given its use's summary (D3, D10)."""
    text, chars, imgs = norm_result(block.get("content"))
    err = bool(block.get("is_error"))
    r = {"err": err, "ch": chars, "img": imgs or None, "ts": parse_ts(row.get("timestamp"))}
    head = text[:DENIAL_SCAN]
    kind = gate_kinds.denial_kind(head) if err else None    # a redirect or the fix-it (C.5)
    if kind:
        r.update(gk=kind, gt=gate_target(head))
    use = use or {}
    if use.get("ms") and use["ms"] not in NON_CALL_TOOLS:
        r.update(_answer_fields(text, err, use["ms"]))
    elif use.get("gr"):
        r["tok"] = grep_tokens(text)
    return _sparse(r)
