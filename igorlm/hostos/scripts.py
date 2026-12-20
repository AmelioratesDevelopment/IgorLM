r"""The command line by which another program starts one of IgorLM's Python scripts.

  command(program, launcher=None)   the command line that runs the Python script `program`
  same(a, b)                        whether two such command lines start the same thing

The other program is Claude Code: a hook in its settings.json is a `command` string that it
hands to a shell, `sh -c` on Linux, and on Windows Git for Windows' bash, or PowerShell
where that is not installed (https://code.claude.com/docs/en/hooks, "shell form"). IgorLM
registers its hooks by that string and finds them again by it, so the string for one script
is produced here and nowhere else.

Linux. A script starts by its path: the execute bit and its `#!/usr/bin/env python3` line
pick the system Python at the moment the hook runs. `launcher` names another file to start
instead (the Read gate's read_gate.sh, the path registered since 2026-08-20). The path is
handed over bare, exactly as install.sh has always registered it, so a host that is already
wired is recognised byte for byte. A checkout whose path holds a space or a shell character
has therefore never worked as a hook there; that is unchanged.

Windows. No file starts by a `#!` line, so the command names the interpreter and gives it
the script: `python '<program>'`. `python` is found on PATH when the hook runs, as `env
python3` is on Linux (Windows has no `python3`); no interpreter path is written down, so the
command stays the same after a Python upgrade and whichever interpreter registers it. The
script path is in single quotes, which both of Claude Code's shells there read literally:
backslashes, spaces, `$`, `&` and parentheses all arrive as written (measured under Git
Bash, Windows PowerShell 5 and PowerShell 7). A path that itself holds a `'` cannot be
quoted one way for both shells: without `$` or a backtick it goes in double quotes with
forward slashes, which both read alike; with them it is quoted for Git Bash, the shell
Claude Code prefers. `launcher` is not used: a shell script that only starts the Python
program has nothing to add where the command already does that.

Two command lines that differ only in letter case start the same file on Windows, whose
file names are case-insensitive, and different files on Linux: same() is how "is this hook
ours" compares them, so a checkout reached as `c:\igorlm` finds the hook it registered as
`C:\IgorLM` instead of adding a second one.

Stdlib only; importing it runs nothing and reads nothing.
"""
import os

from igorlm.hostos import WINDOWS

if WINDOWS:
    _PYTHON = "python"       # the system Python, found on PATH when the hook runs

    def _quoted(path):
        """`path` as one word for Git Bash and for PowerShell (see the module docstring)."""
        if "'" not in path:
            return "'" + path + "'"
        if "$" not in path and "`" not in path:
            return '"' + path.replace("\\", "/") + '"'
        return "'" + path.replace("'", "'\\''") + "'"

    def command(program, launcher=None):
        """The command line that runs the Python script `program`: `python '<program>'`,
        the path normalised to one spelling of its separators."""
        return _PYTHON + " " + _quoted(os.path.normpath(program))

    def same(a, b):
        """Whether the command lines `a` and `b` start the same thing: equal, letter case
        aside."""
        return a == b or a.casefold() == b.casefold()
else:
    def command(program, launcher=None):
        """The command line that runs the Python script `program`: the path of `launcher`
        when one is given, else of `program` itself, bare."""
        return launcher or program

    def same(a, b):
        """Whether the command lines `a` and `b` start the same thing: equal."""
        return a == b
