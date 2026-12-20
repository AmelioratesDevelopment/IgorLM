r"""What a Claude Code hook has to know about this system's shell: how a script is started
without one, and which file a path in a shell command names.

  PYTHON               the name the system's Python has on PATH ("python3" | "python")
  script_argv(script)  the argument vector that starts the Python script file `script`
                       from a program that is no Unix shell (Claude Code starting a hook, a
                       test starting one the same way)
  native_path(path)    the path this system's file functions take for `path` as a command
                       in Claude Code's Bash tool spells it
  temp_dir()           the directory this system gives programs for temporary files (Claude
                       Code keeps its own under it); nothing is created or probed

Starting a script. Linux starts a file by its `#!` line, so the script's own path is the
whole command, and `python3` is the interpreter that line names. Windows starts no file by a
`#!` line ("WinError 193"), and its Python is `python`: python.org's installer puts no
`python3` on PATH, and where a `python3.exe` exists it is often the Store's "install Python"
stub. So there the interpreter is named and the script is its argument.

Paths in a command. On Linux the Bash tool's shell and Python agree about every path. On
Windows the Bash tool is Git for Windows' bash, where Claude writes a file any of three ways:
`C:\dir\f.py` or `C:/dir/f.py` (Windows takes both as they are), and bash's own spelling
`/c/dir/f.py`, which Windows would read as `\c\dir\f.py` on the current drive. native_path
turns the third into the first, by the rules bash itself applies (`cygpath -w`, measured with
Git for Windows 2.x): `/<letter>` and `/<letter>/...` are that drive's root, and `/tmp` is the
temporary directory. Bash's remaining names (`/usr`, `/etc`, `/dev/null`: its own
installation) are left as they are: no file IgorLM's gates judge lives there, and a path that
names no file lets the command through.

The temporary directory is $TMPDIR, else /tmp, on Linux (what the gates have always read) and
%TMPDIR%, %TEMP% or %TMP% on Windows (Git Bash sets the first for the programs it starts; the
other two are Windows' own).

Stdlib only, and importing it loads nothing but `os`: every hook imports it.
"""
import os

from igorlm.hostos import WINDOWS

_DRIVE_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_BASH_TMP = "/tmp"

if WINDOWS:
    PYTHON = "python"

    def script_argv(script):
        """The argument vector that starts the Python script `script`: the interpreter by
        its name on PATH, then the script."""
        return [PYTHON, script]

    def temp_dir(env=None):
        """The directory for temporary files: %TMPDIR%, %TEMP% or %TMP%, else the profile's
        own (`AppData\\Local\\Temp`). Not created and not probed."""
        env = os.environ if env is None else env
        return (env.get("TMPDIR") or env.get("TEMP") or env.get("TMP")
                or os.path.join(os.path.expanduser("~"), "AppData", "Local", "Temp"))

    def native_path(path, env=None):
        """`path` as Windows takes it, when it is spelled bash's way: `/c/dir/f` is
        `C:/dir/f`, `/tmp/f` is under temp_dir(). Any other path comes back unchanged."""
        if path[:1] != "/" or path[1:2] == "/":            # relative, C:..., or //server/share
            return path
        head, _sep, rest = path[1:].partition("/")
        if len(head) == 1 and head in _DRIVE_LETTERS:
            return f"{head.upper()}:/{rest}"
        if "/" + head == _BASH_TMP:
            return os.path.join(temp_dir(env), rest) if rest else temp_dir(env)
        return path
else:
    PYTHON = "python3"

    def script_argv(script):
        """The argument vector that starts the Python script `script`: the script itself,
        which its `#!` line and its execute bit start."""
        return [script]

    def temp_dir(env=None):
        """The directory for temporary files: $TMPDIR, else /tmp. Not created, not probed."""
        return (os.environ if env is None else env).get("TMPDIR") or _BASH_TMP

    def native_path(path, env=None):
        """`path` as this system takes it: unchanged (the shell and Python agree)."""
        return path
