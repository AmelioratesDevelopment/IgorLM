"""pwsh_grammar — what a PowerShell command line holds, as the facts the shell gate judges.

WHY THIS EXISTS. Claude Code has two shell tools: Bash, and PowerShell (tool name
`PowerShell`, the command in `tool_input.command`; on by default on Windows, opt-in elsewhere
with CLAUDE_CODE_USE_POWERSHELL_TOOL=1 and `pwsh`). Where the PowerShell tool is offered,
`Get-Content big.py`, a `Get-ChildItem -Recurse | Select-String` sweep or a test run goes
through it, and a gate that reads only Bash syntax never sees the expensive call it exists to
redirect. The policy must not exist twice, so this module is a parser and nothing else: it
turns a PowerShell command line into the SAME facts the Bash parser produces
(igorlm/view_policy.py: View, Dump, Sweep, Noisy), and the one set of rules in
igorlm/gates/bash_gate.py judges them. The effectiveness analyzer (igorlm/eff_events.py)
reads PowerShell calls with this parser too, so the gate and the report agree on what a
command was.

THE RULE OF THIS PARSER: state a fact only when the text makes it certain. A denial of a
command that was not an expensive view costs Claude a turn and its trust in the gate; a
missed one costs some tokens, as before the gate existed. So everything this module does not
recognise for certain yields no fact, and the command runs.

What it recognises (command and parameter names in any letter case; a parameter by its name,
an alias, or any unambiguous prefix, as PowerShell binds them; `-Name value` and
`-Name:value`; the call operator `& name`; a program named with `.exe`, `.cmd`, `.bat`):

  View    Get-Content | gc | cat | type  FILE  [-Path|-LiteralPath] [-TotalCount|-First|-Head N]
              [-Tail|-Last N] [-Raw] [-Encoding X] [-ReadCount N] [-Force]
          more FILE
          sed -n / head / tail / nl / awk NR  (the programs, read by view_policy.producer)
          narrowed by any number of
              | Select-Object | select  -First N [-Skip K] | -Skip K | -Last N | -Index I,J..
              | head / tail / sed -n     (the programs)
              | Out-String | Out-Host | oh | Write-Output     (with no arguments: all lines)
          and  (Get-Content FILE ...)[A..B]  /  [N]  /  [-N..-1]  (a parenthesised view, indexed)
  Dump    the same whole-file Get-Content / more as the first command of a pipeline that
          nothing bounds (below) and that does not end in a file or nowhere (Out-File,
          Set-Content, Add-Content, Out-Null, Export-Csv, Set-Clipboard, clip: PowerShell's
          `> file`)
  Sweep   Get-ChildItem | gci | ls | dir  -Recurse|-r|-s|-Depth N  [PATH..] [-Filter|-Include..]
              [| Where-Object ..]  | Select-String | sls  [-Pattern] P ..   (not -Quiet, and
              not counted with | Measure-Object)
          findstr /s .. PATTERN|/c:PATTERN FILES..
          grep -r / rg / egrep         (the programs, read by the Bash gate's own rule)
  Noisy   git log, journalctl, pytest, python -m pytest, make, ninja, idf.py build, invoke
          build: the Bash gate's own table, asked with the program's arguments (its
          redirections left out, as that table judges `pytest > log` like `pytest`)

"Bounded" is the Bash gate's notion in PowerShell's words: a pipe into Select-Object,
Measure-Object, Sort-Object, Get-Unique, Group-Object, ForEach-Object or ConvertFrom-Json
(their aliases too), or into head/tail/wc/sort/uniq/cut/awk/jq, `grep -c`, `sed -n`, bounds
what lands in context, so no Dump and no Noisy fact is stated for that line.

`cd` is followed like the shell would: Set-Location | sl | cd | chdir, Push-Location | pushd
and Pop-Location | popd. Where the directory cannot be known (a variable, `cd -`, a pop with
nothing pushed here) only absolute paths are judged from there on.

What it deliberately leaves alone (no fact, the command runs): anything holding a variable,
a subexpression or a splat where a name or a number is needed (`gc $f`, `"$env:X\\f.py"`);
script blocks and control flow (`foreach`, `if`, `ForEach-Object { .. }`: the commands inside
are not read); an assignment (`$x = gc f`) or a view sent to a file (`>`, `>>`, `*>`); .NET
calls (`[IO.File]::ReadAllText(..)`); several files or a wildcard path in one Get-Content;
`-Wait`, `-Stream`, `-AsByteStream`, `-Delimiter`, `-Filter`; `Select-Object -SkipLast`,
`-Skip` with `-Last`, `-First` with `-Last`, `-Unique` or a property; a non-recursive
Select-String; `--%`; here-strings; a line whose quotes or brackets do not balance.

Syntax read: single quotes (literal, `''` is a quote), double quotes (`""` and backtick
escapes; a `$name`, `${name}` or `$(..)` inside makes the word unknown; a `$` before anything
else is a dollar sign, as in the regex "x$"), the backtick outside quotes (the next character
literally; before a line end, the line continues), `#` comments and `<# #>`, pipelines, `;`
`&&` `||` and line ends, a trailing `&`, `( )` `{ }` `[ ]` nesting (separators inside are
not separators), redirections (`2>`, `2>&1` are dropped; any other sends the output away),
and comma lists (`0,1,2` and `0, 1, 2` are one argument).

Paths. PowerShell takes `\\` and `/` on every system, `~` is the home directory, and a
relative name is taken from the working directory. Git Bash's `/c/dir` spelling is NOT a
PowerShell path (it means `\\c\\dir` on the current drive), so the Bash rule's translation
is not applied here: resolve() is this shell's rule.

Stdlib only; no file is opened and nothing is probed: pure text, the same on Linux and
Windows. Imported only when a PowerShell command is judged, so a Bash call never pays for it.
"""
import collections
import os
import re
import shlex

from igorlm import view_policy

WORD, QUOTED, DYNAMIC, OTHER = "word", "quoted", "dynamic", "other"     # words, by what is known
GROUP, INDEX, REDIRECT = "group", "index", "redirect"
_RANK = {WORD: 0, QUOTED: 1, DYNAMIC: 2, OTHER: 3}

# kind: one of the above. text: a word's value (its items joined by ","), a group's or an
# index's inner source, a redirection's operator. items: a word's comma-separated elements.
Tok = collections.namedtuple("Tok", "kind text items", defaults=((),))
# One command of a pipeline: its tokens, whether it follows the call operator, its source.
Stage = collections.namedtuple("Stage", "toks call text")

_SPACE = " \t\r"
_STREAMS = frozenset("123456*")
_VARIABLE_START = re.compile(r"[A-Za-z0-9_?$^{(]")
_VARIABLE = re.compile(r"\$[A-Za-z0-9_?$^:]*")
_SPLAT = re.compile(r"@[A-Za-z_]\w*")
_CLOSERS = {"(": ")", "{": "}", "[": "]"}
_STOP_PARSING = "--%"


def _skip_double(cmd, i):
    """The index just past the double-quoted string that opens at `i`."""
    i += 1
    while i < len(cmd):
        c = cmd[i]
        if c == "`":
            i += 2
        elif c == '"':
            if cmd[i + 1:i + 2] != '"':
                return i + 1
            i += 2
        elif c == "$" and cmd[i + 1:i + 2] == "(":
            i = _match(cmd, i + 1) + 1
        else:
            i += 1
    raise ValueError("unterminated string")


def _skip_single(cmd, i):
    """The index just past the single-quoted string that opens at `i`."""
    i += 1
    while True:
        end = cmd.find("'", i)
        if end < 0:
            raise ValueError("unterminated string")
        if cmd[end + 1:end + 2] != "'":
            return end + 1
        i = end + 2


def _match(cmd, i):
    """The index of the bracket that closes the `(`, `{` or `[` at `i`; quotes, escapes and
    comments inside are skipped. ValueError when it never closes."""
    stack, n = [_CLOSERS[cmd[i]]], len(cmd)
    i += 1
    while i < n:
        c = cmd[i]
        if c == "`":
            i += 2
            continue
        if c == "'":
            i = _skip_single(cmd, i)
            continue
        if c == '"':
            i = _skip_double(cmd, i)
            continue
        if c == "#" and cmd[i - 1] in _SPACE + "\n;({":
            end = cmd.find("\n", i)
            i = n if end < 0 else end
            continue
        if c in _CLOSERS:
            stack.append(_CLOSERS[c])
        elif c in ")}]":
            if c != stack.pop():
                raise ValueError("unbalanced brackets")
            if not stack:
                return i
        i += 1
    raise ValueError("unbalanced brackets")


class _Lexer:
    """One pass over a command line: statements of pipelines of Stages."""

    def __init__(self, cmd):
        self.cmd, self.i = cmd, 0
        self.lines, self.stages, self.toks = [], [], []
        self.call, self.start, self.end = False, None, 0
        self.kind, self.buf, self.items = None, [], []     # the word being read, if any

    # -- words --------------------------------------------------------------------------
    def _open(self, kind=WORD):
        """Start a word here unless one is open; a word is as unknown as its worst part."""
        if self.kind is None:
            self.kind = kind
            self._began()
        elif _RANK[kind] > _RANK[self.kind]:
            self.kind = kind

    def _began(self):
        if self.start is None:
            self.start = self.i

    def _add(self, text, kind=WORD):
        self._open(kind)
        self.buf.append(text)

    def _end_word(self):
        if self.kind is None:
            return
        items = tuple(self.items + ["".join(self.buf)])
        self.toks.append(Tok(self.kind, ",".join(items), items))
        self.kind, self.buf, self.items, self.end = None, [], [], self.i

    def _emit(self, kind, text):
        self._began()
        self.toks.append(Tok(kind, text))

    # -- structure ----------------------------------------------------------------------
    def _end_stage(self):
        self._end_word()
        if self.start is not None:
            self.stages.append(Stage(self.toks, self.call,
                                     self.cmd[self.start:self.end].strip()))
        self.toks, self.call, self.start = [], False, None

    def _end_line(self):
        self._end_stage()
        if self.stages:
            self.lines.append(self.stages)
        self.stages = []

    # -- the pieces a word is made of ---------------------------------------------------
    def _single(self):
        end = _skip_single(self.cmd, self.i)
        self._add(self.cmd[self.i + 1:end - 1].replace("''", "'"), QUOTED)
        self.i = end

    def _double(self):
        cmd, i = self.cmd, self.i + 1
        self._open(QUOTED)
        while i < len(cmd):
            c = cmd[i]
            if c == '"' and cmd[i + 1:i + 2] != '"':
                self.i = i + 1
                return
            if c == "`" and i + 1 < len(cmd):            # `n and its kind are not a path's
                self._add(cmd[i + 1], DYNAMIC if cmd[i + 1].isalnum() else QUOTED)
                i += 2
            elif c == "$" and _VARIABLE_START.match(cmd[i + 1:i + 2]):
                self._open(DYNAMIC)
                i = _match(cmd, i + 1) + 1 if cmd[i + 1] == "(" else i + 1
            else:
                self.buf.append(c)
                i += 2 if c == '"' else 1
        raise ValueError("unterminated string")

    def _dollar(self):
        cmd, i = self.cmd, self.i
        nxt = cmd[i + 1:i + 2]
        if nxt in ("(", "{"):
            self._open(DYNAMIC)
            self.i = _match(cmd, i + 1) + 1
        elif _VARIABLE_START.match(nxt):
            self._open(DYNAMIC)
            self.i = _VARIABLE.match(cmd, i).end()
        else:                                            # a lone dollar: "x$" as a bare word
            self._add("$")
            self.i = i + 1

    def _at(self):
        cmd, i = self.cmd, self.i
        nxt = cmd[i + 1:i + 2]
        if nxt in ("'", '"') and self.kind is None:      # a here-string: not read
            end = cmd.find("\n" + nxt + "@", i)
            if end < 0:
                raise ValueError("unterminated here-string")
            self._open(OTHER)
            self.i = end + 3
        elif nxt in ("(", "{"):
            self._open(DYNAMIC)
            self.i = _match(cmd, i + 1) + 1
        elif self.kind is None and _SPLAT.match(cmd, i):
            self._open(DYNAMIC)
            self.i = _SPLAT.match(cmd, i).end()
        else:
            self._add("@")
            self.i = i + 1

    def _bracket(self):
        """`(..)` or `{..}`: a group token when it starts a word (an index may follow a
        parenthesis), an unknown part of the word otherwise."""
        cmd, i = self.cmd, self.i
        end = _match(cmd, i)
        if self.kind is not None or cmd[i] == "{":
            self._open(OTHER)
            self.i = end + 1
            return
        self._emit(GROUP, cmd[i + 1:end])
        self.i = end + 1
        while cmd[self.i:self.i + 1] == "[":
            end = _match(cmd, self.i)
            self._emit(INDEX, cmd[self.i + 1:end])
            self.i = end + 1
        self.end = self.i
        if cmd[self.i:self.i + 1] not in ("", "\n", ";", "|", "&", ")", ">") + tuple(_SPACE):
            self._open(OTHER)                            # a member access: (..).Count

    def _redirect(self):
        cmd = self.cmd
        op = ""
        if self.kind == WORD and not self.items and "".join(self.buf) in _STREAMS:
            op, self.kind, self.buf = "".join(self.buf), None, []
        self._end_word()
        self._began()
        op += ">"
        self.i += 1
        if cmd[self.i:self.i + 1] == ">":
            op, self.i = op + ">", self.i + 1
        if cmd[self.i:self.i + 1] == "&" and cmd[self.i + 1:self.i + 2].isdigit():
            op, self.i = op + cmd[self.i:self.i + 2], self.i + 2
        self.toks.append(Tok(REDIRECT, op))
        self.end = self.i

    def _space(self):
        """Blanks end a word, unless a comma list goes on across them (`0, 1` and `0 ,1`)."""
        cmd, j = self.cmd, self.i
        while cmd[j:j + 1] and cmd[j] in _SPACE:
            j += 1
        listing = self.kind is not None and ((self.items and not self.buf)
                                             or cmd[j:j + 1] == ",")
        if not listing:
            self._end_word()
        self.i = j

    def _comment(self):
        """Skip a `#` comment (to the line's end) or a `<# .. #>` block."""
        cmd = self.cmd
        if cmd[self.i] == "<":
            end = cmd.find("#>", self.i + 2)
            self.i = len(cmd) if end < 0 else end + 2
        else:
            end = cmd.find("\n", self.i)
            self.i = len(cmd) if end < 0 else end

    def _stop_parsing(self):
        """`--%`: the rest of the line goes to the program as it stands; not read."""
        end = self.cmd.find("\n", self.i)
        self.kind, self.buf = OTHER, [_STOP_PARSING]
        self.i = len(self.cmd) if end < 0 else end

    def _ampersand(self):
        if self.cmd[self.i + 1:self.i + 2] == "&":
            self._end_line()
            self.i += 2
        elif self.kind is None and not self.toks and not self.call:
            self._began()
            self.call = True                             # the call operator: & name args
            self.i += 1
        else:                                            # a background job ends the statement
            self._end_line()
            self.i += 1

    def _pipe(self):
        if self.cmd[self.i + 1:self.i + 2] == "|":
            self._end_line()
            self.i += 2
        else:
            self._end_stage()
            self.i += 1

    def _newline(self):
        self._end_word()
        if self.toks or self.call or not self.stages:    # not a line that ended with a pipe
            self._end_line()
        self.i += 1

    def _comma(self):
        if self.kind is None:                            # a unary comma: an array, not a name
            self._open(OTHER)
        else:
            self.items.append("".join(self.buf))
            self.buf = []
        self.i += 1

    def _backtick(self):
        cmd, i = self.cmd, self.i
        if cmd[i + 1:i + 2] == "\n" or cmd[i + 1:i + 3] == "\r\n":
            self.i = cmd.index("\n", i) + 1              # the line continues
        elif i + 1 < len(cmd):
            self._add(cmd[i + 1], QUOTED)
            self.i = i + 2
        else:
            self.i = i + 1

    def _plain(self):
        c = self.cmd[self.i]
        self._add(c, OTHER if c == "[" and self.kind is None else WORD)   # [type]::Member
        self.i += 1
        if c == "%" and self.kind == WORD and "".join(self.buf) == _STOP_PARSING:
            self._stop_parsing()

    _HANDLERS = {"`": _backtick, "\n": _newline, "|": _pipe, "&": _ampersand,
                 "'": _single, '"': _double, "$": _dollar, "@": _at, "(": _bracket,
                 "{": _bracket, ">": _redirect, ",": _comma}

    def run(self):
        cmd, handlers = self.cmd, self._HANDLERS
        while self.i < len(cmd):
            c = cmd[self.i]
            if c in _SPACE:
                self._space()
            elif self.kind is None and (c == "#" or cmd[self.i:self.i + 2] == "<#"):
                self._comment()
            elif c == ";":
                self._end_line()
                self.i += 1
            elif c in ")}":
                raise ValueError("unbalanced brackets")
            elif c == "<":
                self._end_word()
                self._emit(REDIRECT, "<")
                self.i += 1
                self.end = self.i
            elif c in handlers:
                handlers[c](self)
            else:
                self._plain()
        self._end_line()
        return self.lines


def statements(cmd):
    """The statements of a PowerShell command line, each a pipeline: a list of Stages.
    ValueError when its quotes or brackets do not balance."""
    return _Lexer(cmd).run()


# ---- what a stage is ---------------------------------------------------------------------------
_PROGRAM_EXTS = frozenset({".exe", ".cmd", ".bat", ".com"})
_WILD = re.compile(r"[*?\[]")


def _name(stage):
    """The command a stage runs, in lower case and without a program's extension; None when
    it does not start with a plain command name (a quoted name needs the call operator)."""
    tok = stage.toks[0] if stage.toks else None
    if tok is None or tok.kind not in (WORD, QUOTED) or len(tok.items) != 1:
        return None
    if tok.kind == QUOTED and not stage.call:
        return None
    name = tok.text.lower()
    root, ext = os.path.splitext(name)
    return root if ext in _PROGRAM_EXTS and root else name


def _plain(stage):
    """The stage's tokens without its stderr redirections; None when its output goes
    elsewhere (nothing lands in context) or its input is redirected."""
    out, it = [], iter(stage.toks)
    for tok in it:
        if tok.kind != REDIRECT:
            out.append(tok)
        elif not tok.text.startswith("2"):
            return None
        elif "&" not in tok.text:
            next(it, None)                               # the redirection's target
    return out


def _unredirected(stage):
    """The stage's tokens without any redirection or its target."""
    out, it = [], iter(stage.toks)
    for tok in it:
        if tok.kind != REDIRECT:
            out.append(tok)
        elif "&" not in tok.text:
            next(it, None)
    return out


def _text(tok):
    """The value of a token that is one known word, else None."""
    known = isinstance(tok, Tok) and tok.kind in (WORD, QUOTED) and len(tok.items) == 1
    return tok.text if known else None


def _words(toks):
    """The tokens as plain argument strings (a comma list as the program receives it), or
    None when any of them is not a known word."""
    if not toks or any(tok.kind not in (WORD, QUOTED) for tok in toks):
        return None
    return [tok.text for tok in toks]


def _count(tok):
    """The non-negative whole number a token spells, else None."""
    text = _text(tok)
    return int(text) if text and tok.kind == WORD and text.isdigit() else None


def resolve(cwd, name):
    """The file a PowerShell command means by `name` while its working directory is `cwd`:
    both separators taken, `~` expanded, a relative name taken from `cwd`. None for a
    relative name when the directory is not known (`cwd` None)."""
    name = os.path.expanduser(name.replace("\\", os.sep))
    if cwd is None and not os.path.isabs(name):
        return None
    return os.path.join(cwd or "", name)


# ---- parameter binding -------------------------------------------------------------------------
_COMMON = {"erroraction": 1, "warningaction": 1, "informationaction": 1, "progressaction": 1,
           "verbose": 0, "debug": 0, "errorvariable": 1, "warningvariable": 1,
           "informationvariable": 1, "outvariable": 1, "outbuffer": 1, "pipelinevariable": 1}
_COMMON_ALIASES = {"ea": "erroraction", "wa": "warningaction", "infa": "informationaction",
                   "proga": "progressaction", "vb": "verbose", "db": "debug",
                   "ev": "errorvariable", "wv": "warningvariable", "iv": "informationvariable",
                   "ov": "outvariable", "ob": "outbuffer", "pv": "pipelinevariable"}
_PARAMETER = re.compile(r"-([A-Za-z][A-Za-z0-9]*)(?::(.+))?", re.DOTALL)
# names: every parameter the cmdlet has -> 1 when it takes a value, 0 for a switch (all of
# them, so that a prefix is unambiguous exactly when PowerShell finds it so); aliases: alias
# -> name; positional: the names bare arguments bind to, in order.
Cmdlet = collections.namedtuple("Cmdlet", "names aliases positional")


def _cmdlet(names, aliases=None, positional=()):
    return Cmdlet(dict(_COMMON, **names), dict(_COMMON_ALIASES, **(aliases or {})), positional)


def _parameter(cmdlet, given):
    """The parameter `-given` names: exactly, by alias, or as the only one it begins."""
    if given in cmdlet.names:
        return given
    if given in cmdlet.aliases:
        return cmdlet.aliases[given]
    found = [name for name in cmdlet.names if name.startswith(given)]
    return found[0] if len(found) == 1 else None


def _named(tok):
    return _PARAMETER.fullmatch(tok.text) if tok.kind == WORD else None


def _bind_one(cmdlet, match, it, bound):
    """Bind the parameter `match` names into `bound`; False when PowerShell would not."""
    name = _parameter(cmdlet, match.group(1).lower())
    if name is None or name in bound:
        return False
    attached = match.group(2)
    if not cmdlet.names[name]:
        bound[name] = True
        return attached is None                          # -Switch:$false is not read
    if attached is not None:
        bound[name] = Tok(WORD, attached, tuple(attached.split(",")))
        return True
    value = next(it, None)
    if value is None or value.kind == REDIRECT or _named(value):
        return False
    bound[name] = value
    return True


def bind(toks, cmdlet):
    """{parameter name: its value token, or True for a switch} for a cmdlet's argument tokens,
    as PowerShell binds them; None when it cannot be told (an unknown or ambiguous parameter,
    one given twice, a value missing, more bare arguments than positions)."""
    bound, loose, it = {}, [], iter(toks)
    for tok in it:
        match = _named(tok)
        if not match:
            loose.append(tok)
        elif not _bind_one(cmdlet, match, it, bound):
            return None
    free = [name for name in cmdlet.positional if name not in bound]
    if len(loose) > len(free):
        return None
    bound.update(zip(free, loose))
    return bound


def _only(bound, allowed):
    """True when every bound parameter is in `allowed` or is a common one (which never
    changes what a command writes to its output)."""
    return all(name in allowed or name in _COMMON for name in bound)


# ---- views -------------------------------------------------------------------------------------
_CONTENT = _cmdlet({"path": 1, "literalpath": 1, "readcount": 1, "totalcount": 1, "tail": 1,
                    "filter": 1, "include": 1, "exclude": 1, "force": 0, "credential": 1,
                    "delimiter": 1, "wait": 0, "raw": 0, "encoding": 1, "stream": 1,
                    "asbytestream": 0},
                   {"pspath": "literalpath", "lp": "literalpath", "first": "totalcount",
                    "head": "totalcount", "last": "tail"}, ("path",))
_CONTENT_VIEW = frozenset({"path", "literalpath", "readcount", "totalcount", "tail", "force",
                           "raw", "encoding"})
_SELECT = _cmdlet({"property": 1, "excludeproperty": 1, "expandproperty": 1, "unique": 0,
                   "caseinsensitive": 0, "last": 1, "first": 1, "skip": 1, "skiplast": 1,
                   "wait": 0, "index": 1, "skipindex": 1, "inputobject": 1}, None,
                  ("property",))
CONTENT_NAMES = frozenset({"get-content", "gc", "cat", "type"})
PAGER_NAMES = frozenset({"more"})
SELECT_NAMES = frozenset({"select-object", "select"})
_PASS_NAMES = frozenset({"out-string", "out-host", "oh", "write-output"})
_PROGRAM_PRODUCERS = frozenset({"sed", "head", "tail", "nl", "awk"})
_PROGRAM_CONSUMERS = frozenset({"sed", "head", "tail"})
_PAGER_OPTION = re.compile(r"\+.*|/[A-Za-z]\d*")
_INDEX = re.compile(r"(-?\d+)(?:\.\.(-?\d+))?")
_WHOLE = [(1, None)]


def _content_selection(bound):
    """The selections of a bound Get-Content: its first N lines, its last N, or all."""
    total, tail = bound.get("totalcount"), bound.get("tail")
    if total and tail:
        return None
    if total and _text(total) == "-1":                   # -TotalCount -1 is every line
        total = None
    if not (total or tail):
        return _WHOLE
    n = _count(total or tail)
    if n is None or "raw" in bound:
        return None
    return [(1, n)] if total else [("last", n)]


def _one_path(bound, cwd):
    """The one file a bound -Path or -LiteralPath names, else None (several, a wildcard, a
    variable, or both parameters)."""
    if ("path" in bound) == ("literalpath" in bound):
        return None
    name = _text(bound.get("path") or bound.get("literalpath"))
    if not name or ("path" in bound and _WILD.search(name)):
        return None
    return resolve(cwd, name)


def _content(toks, cwd):
    """(absolute path, selections) of a Get-Content that views exactly one file."""
    bound = bind(toks[1:], _CONTENT)
    if bound is None or not _only(bound, _CONTENT_VIEW):
        return None
    path, sels = _one_path(bound, cwd), _content_selection(bound)
    return (os.path.normpath(path), sels) if path and sels else None


def _pager(toks, cwd):
    """(absolute path, the whole file) of `more FILE`."""
    words = _words(toks)
    if not words or len(words) != 2 or _PAGER_OPTION.fullmatch(words[1]):
        return None
    path = resolve(cwd, words[1])
    return (os.path.normpath(path), _WHOLE) if path else None


def _program(name, toks):
    """The argument vector of a program stage, its name as `name`; None when an argument is
    not a known word."""
    words = _words(toks)
    return [name] + words[1:] if words else None


def _index_range(a, b):
    """The selections of the array index `a..b` (zero-based; negative counts from the end)."""
    if a >= 0 and b >= 0:
        return [(min(a, b) + 1, max(a, b) + 1)]
    if a < 0 and b < 0 and -1 in (a, b):
        return [("last", max(-a, -b))]
    return None


def _index(text):
    """The selections of an index expression: `N`, `A..B`, `-N..-1` or `I,J,K`."""
    text = "".join(text.split())
    match = _INDEX.fullmatch(text)
    if match:
        a = int(match.group(1))
        return _index_range(a, a if match.group(2) is None else int(match.group(2)))
    if all(part.isdigit() for part in text.split(",")):
        return [(int(part) + 1, int(part) + 1) for part in text.split(",")]
    return None


def _grouped(toks, cwd):
    """(path, steps) of `(a view)` and `(a view)[index]`."""
    inner = statements(toks[0].text)
    got = _pipeline_view(inner[0], cwd) if len(inner) == 1 else None
    if not got:
        return None
    path, steps = got
    for tok in toks[1:]:
        sels = _index(tok.text) if tok.kind == INDEX else None
        if not sels:
            return None
        steps = steps + [sels]
    return path, steps


def _producer(stage, toks, cwd):
    """(absolute path, steps) when the first stage of a pipeline views exactly one file."""
    if toks[0].kind == GROUP:
        return None if stage.call else _grouped(toks, cwd)
    name, got = _name(stage), None
    if name in CONTENT_NAMES:
        got = _content(toks, cwd)
    elif name in PAGER_NAMES:
        got = _pager(toks, cwd)
    elif name in _PROGRAM_PRODUCERS:
        argv = _program(name, toks)
        got = view_policy.producer(argv, cwd, resolve) if argv else None
    return (got[0], [got[1]]) if got else None


def _select_index(tok):
    """The selections of Select-Object -Index: a list of numbers or a (range)."""
    if tok.kind == GROUP:
        return _index(tok.text)
    if tok.kind == WORD and all(item.isdigit() for item in tok.items):
        return [(int(item) + 1, int(item) + 1) for item in tok.items]
    return None


def _select(toks):
    """The selections of a Select-Object that only narrows its input, else None."""
    bound = bind(toks[1:], _SELECT)
    keys = set() if bound is None else {name for name in bound if name not in _COMMON}
    if keys == {"index"}:
        return _select_index(bound["index"])
    if not keys or not keys <= {"first", "last", "skip"}:
        return None
    counts = {name: _count(bound[name]) for name in keys}
    if None in counts.values():
        return None
    if "last" in counts:                                 # with -Skip it counts from the end
        return [("last", counts["last"])] if keys == {"last"} else None
    skip = counts.get("skip", 0)
    return [(skip + 1, skip + counts["first"] if "first" in counts else None)]


def _consumer(stage, toks):
    """The selections of a pipe stage that only narrows (or passes) its input, else None."""
    name = _name(stage)
    if name in SELECT_NAMES:
        return _select(toks)
    if name in _PASS_NAMES:
        return _WHOLE if len(toks) == 1 else None
    if name in _PROGRAM_CONSUMERS:
        argv = _program(name, toks)
        return view_policy.consumer(argv) if argv else None
    return None


def _pipeline_view(stages, cwd):
    """(absolute path, steps) of a pipeline that is a view of one file, else None."""
    plains = [_plain(stage) for stage in stages]
    produced = _producer(stages[0], plains[0], cwd) if all(plains) else None
    if not produced:
        return None
    path, steps = produced
    for stage, toks in zip(stages[1:], plains[1:]):
        sels = _consumer(stage, toks)
        if not sels:
            return None
        steps = steps + [sels]
    return path, steps


# ---- sweeps ------------------------------------------------------------------------------------
_CHILDITEM = _cmdlet({"path": 1, "literalpath": 1, "filter": 1, "include": 1, "exclude": 1,
                      "recurse": 0, "depth": 1, "force": 0, "name": 0, "attributes": 1,
                      "followsymlink": 0, "directory": 0, "file": 0, "hidden": 0,
                      "readonly": 0, "system": 0},
                     {"pspath": "literalpath", "lp": "literalpath", "s": "recurse",
                      "r": "recurse", "ad": "directory", "af": "file", "ah": "hidden",
                      "h": "hidden", "ar": "readonly", "as": "system"}, ("path", "filter"))
_CHILDITEM_FILES = frozenset({"path", "literalpath", "filter", "include", "exclude", "recurse",
                              "depth", "force", "attributes", "followsymlink", "file",
                              "hidden", "readonly", "system"})
_SELECT_STRING = _cmdlet({"pattern": 1, "path": 1, "literalpath": 1, "simplematch": 0,
                          "casesensitive": 0, "quiet": 0, "list": 0, "noemphasis": 0,
                          "include": 1, "exclude": 1, "notmatch": 0, "allmatches": 0,
                          "encoding": 1, "context": 1, "raw": 0, "culture": 1,
                          "inputobject": 1},
                         {"pspath": "literalpath", "lp": "literalpath"}, ("pattern", "path"))
_STRING_SOURCES = frozenset({"path", "literalpath", "inputobject", "quiet"})
CHILDITEM_NAMES = frozenset({"get-childitem", "gci", "ls", "dir"})
STRING_NAMES = frozenset({"select-string", "sls"})
_WHERE_NAMES = frozenset({"where-object", "where", "?"})
_MEASURE_NAMES = frozenset({"measure-object", "measure"})
FINDSTR_NAMES = frozenset({"findstr"})
_FINDSTR_FLAGS = re.compile(r"/([A-Za-z]+)")
_FINDSTR_VALUE = re.compile(r"/([A-Za-z]):(.*)", re.DOTALL)


def _tree(tok, cwd, literal):
    """The directories a Get-ChildItem path token names (the folder of a wildcard leaf);
    None when one of them is not known."""
    if tok.kind not in (WORD, QUOTED):
        return None
    out = []
    for item in tok.items:
        path = resolve(cwd, item) if item else None
        if path is None:
            return None
        wild = not literal and _WILD.search(os.path.basename(path))
        out.append(os.path.dirname(path) if wild else path)
    return out


def _listed_trees(stage, cwd):
    """The directories a recursive Get-ChildItem lists the files of, else None."""
    bound = bind(_unredirected(stage)[1:], _CHILDITEM)
    if bound is None or not _only(bound, _CHILDITEM_FILES):
        return None
    if not ("recurse" in bound or "depth" in bound) or ("path" in bound and
                                                        "literalpath" in bound):
        return None
    tok = bound.get("path") or bound.get("literalpath")
    if tok is None:
        return [cwd] if cwd else None
    return _tree(tok, cwd, "literalpath" in bound)


def _searched_pattern(stage):
    """The pattern of a Select-String that searches what is piped to it and prints the hits."""
    bound = bind(_unredirected(stage)[1:], _SELECT_STRING)
    if bound is None or any(name in bound for name in _STRING_SOURCES):
        return None
    return _text(bound.get("pattern"))


def _listing_sweep(stages, cwd, text):
    """Get-ChildItem -Recurse .. [| Where-Object ..] | Select-String PATTERN .."""
    trees = _listed_trees(stages[0], cwd)
    k = 1
    while k < len(stages) and _name(stages[k]) in _WHERE_NAMES:
        k += 1
    if not trees or k >= len(stages) or _name(stages[k]) not in STRING_NAMES:
        return None
    pattern = _searched_pattern(stages[k])
    if not pattern or any(_name(stage) in _MEASURE_NAMES for stage in stages[k + 1:]):
        return None                                      # a tally is not a sweep's dump
    return view_policy.Sweep(pattern, trees, text)


def _findstr_words(words):
    """(recursive, pattern, file specs) of findstr's arguments; None for a form not read
    (/f: /g: /d:)."""
    recursive, pattern, specs = False, None, []
    for word in words:
        value, flags = _FINDSTR_VALUE.fullmatch(word), _FINDSTR_FLAGS.fullmatch(word)
        if value:
            if value.group(1).lower() != "c":
                if value.group(1).lower() != "a":
                    return None
            elif pattern is None:
                pattern = value.group(2)
        elif flags:
            recursive = recursive or "s" in flags.group(1).lower()
        elif pattern is None:
            pattern = word
        else:
            specs.append(word)
    return recursive, pattern, specs


def _findstr(stage, cwd, text):
    """findstr /s PATTERN FILES..: every FILES name is looked for below its folder."""
    words = _words(_unredirected(stage))
    got = _findstr_words(words[1:]) if words else None
    if not got or not (got[0] and got[1] and got[2]):
        return None
    trees = [resolve(cwd, spec) for spec in got[2]]
    if None in trees:
        return None
    return view_policy.Sweep(got[1], [os.path.dirname(tree) for tree in trees], text)


def _sweep(stages, cwd, text):
    name = _name(stages[0])
    if name in FINDSTR_NAMES:
        return _findstr(stages[0], cwd, text)
    if name in CHILDITEM_NAMES and len(stages) > 1:
        return _listing_sweep(stages, cwd, text)
    return None


# ---- the working directory ---------------------------------------------------------------------
_LOCATION = _cmdlet({"path": 1, "literalpath": 1, "passthru": 0, "stackname": 1},
                    {"pspath": "literalpath", "lp": "literalpath"}, ("path",))
_CD_NAMES = frozenset({"set-location", "sl", "cd", "chdir"})
_PUSH_NAMES = frozenset({"push-location", "pushd"})
_POP_NAMES = frozenset({"pop-location", "popd"})
_HISTORY = frozenset({"-", "+"})


def _destination(stage, cwd):
    """The directory a Set-Location or Push-Location goes to; None when it is not known."""
    bound = bind(stage.toks[1:], _LOCATION)
    if bound is None or "stackname" in bound or ("path" in bound) == ("literalpath" in bound):
        return None
    name = _text(bound.get("path") or bound.get("literalpath"))
    if not name or name in _HISTORY or ("path" in bound and _WILD.search(name)):
        return None
    return resolve(cwd, name)


def _located(lines, cwd):
    """(pipeline, its working directory) for every statement that is not a change of
    directory, the changes followed. The directory is None once it cannot be known."""
    stack = []
    for stages in lines:
        name = _name(stages[0]) if len(stages) == 1 else None
        if name in _CD_NAMES:
            cwd = _destination(stages[0], cwd)
        elif name in _PUSH_NAMES:
            stack.append(cwd)
            cwd = _destination(stages[0], cwd) if len(stages[0].toks) > 1 else cwd
        elif name in _POP_NAMES:
            cwd = stack.pop() if stack else None
        else:
            yield stages, cwd


# ---- bounded -----------------------------------------------------------------------------------
BOUNDING_NAMES = frozenset({
    "select-object", "select", "measure-object", "measure", "sort-object", "sort",
    "get-unique", "gu", "group-object", "group", "foreach-object", "foreach", "%",
    "convertfrom-json", "head", "tail", "wc", "uniq", "cut", "awk", "jq"})
_BOUNDING_FIRST_ARG = {"grep": "-c", "sed": "-n"}


def _bounding(stage):
    name = _name(stage)
    if name in BOUNDING_NAMES:
        return True
    want = _BOUNDING_FIRST_ARG.get(name)
    arg = _text(stage.toks[1]) if want and len(stage.toks) > 1 else None
    return bool(arg) and (arg == want or (want == "-c" and arg.startswith(want)))


def bounded(lines):
    """True when the line pipes into something that bounds what lands in context: the Bash
    gate's notion (its BOUNDED_RE), in PowerShell's words."""
    return any(_bounding(stage) for stages in lines for stage in stages[1:])


def is_bounded(cmd):
    """bounded() of a command line; False for one that cannot be read."""
    try:
        return bounded(statements(cmd))
    except ValueError:
        return False


# ---- facts -------------------------------------------------------------------------------------
_SINK_NAMES = frozenset({"out-file", "set-content", "add-content", "out-null", "export-csv",
                         "export-clixml", "set-clipboard", "scb", "clip"})
_OWN_NAMES = (CONTENT_NAMES | PAGER_NAMES | SELECT_NAMES | CHILDITEM_NAMES | STRING_NAMES
              | FINDSTR_NAMES | _CD_NAMES | _PUSH_NAMES | _POP_NAMES | _PASS_NAMES
              | _WHERE_NAMES | _MEASURE_NAMES)


def _source(stages):
    return " | ".join(stage.text for stage in stages)


def _dump(stages, cwd):
    """The Dump of a pipeline whose first command writes one whole file to the output, else
    None."""
    plains = [_plain(stage) for stage in stages]
    if not all(plains) or _name(stages[0]) not in CONTENT_NAMES | PAGER_NAMES:
        return None
    if len(stages) > 1 and _name(stages[-1]) in _SINK_NAMES:
        return None                                      # it lands in a file, not in context
    produced = _producer(stages[0], plains[0], cwd)
    whole = produced and produced[1] == [_WHOLE]
    return view_policy.Dump(produced[0], _source(stages)) if whole else None


def _programs(stages, cwd, is_bounded, native):
    """What `native` makes of every stage that runs a program this module has no form for."""
    for k, stage in enumerate(stages):
        name = _name(stage)
        toks = _unredirected(stage) if name and name not in _OWN_NAMES else None
        argv = _program(name, toks) if toks else None
        if argv:
            fact = native(argv, stage.text, shlex.join(_words(toks)), cwd, is_bounded, k > 0)
            if fact:
                yield fact


def _other_facts(stages, cwd, is_bounded, native):
    dump = None if is_bounded else _dump(stages, cwd)
    sweep = _sweep(stages, cwd, _source(stages))
    yield from (fact for fact in (dump, sweep) if fact)
    if native and cwd is not None:
        yield from _programs(stages, cwd, is_bounded, native)


def facts(cmd, cwd, native=None):
    """The facts a PowerShell command line holds, in the order the gate judges them: every
    View of the line first, then each pipeline's Dump, Sweep and program facts. Nothing for a
    line that cannot be read.

    `native(argv, text, script, cwd, bounded, piped)` is asked about every stage that runs a
    program this module has no form of its own for (grep, git, pytest, ...): `argv` with the
    program's name in lower case and no `.exe`, `text` as typed, `script` the same command in
    bash's quoting, `piped` when its input is a pipe. What it returns, if anything, is
    yielded as it is: the gate passes its Bash rule, the analyzer its own reading."""
    try:
        lines = statements(cmd)
        located = list(_located(lines, cwd))
    except ValueError:
        return
    for stages, here in located:
        try:
            view = _pipeline_view(stages, here)
        except (ValueError, RecursionError):             # a (group) that does not balance,
            view = None                                  # or hundreds of them nested
        if view:
            yield view_policy.View(view[0], view[1], _source(stages))
    is_bounded = bounded(lines)
    for stages, here in located:
        yield from _other_facts(stages, here, is_bounded, native)
