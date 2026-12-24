r"""External programs IgorLM starts: what they are called on this system, where they are, and
where they find their libraries.

  exe_name(name)             the file name of the program `name` ("lms" | "lms.exe")
  is_program(path)           whether the file `path` is a program this system can start: THE
                             answer, wherever a program is checked by its path
  program(directory, name)   the program `name` inside `directory` as this system would start
                             it, or None when there is none this user can start
  on_path(name)              the program `name` in the first folder of PATH that holds one
                             (a path instead of a name: that file, when it is a program);
                             None when there is none
  find(name)                 a Unix tool (grep, rg, ...) by name: on PATH, and on Windows also
                             among the tools Git for Windows installs; None when absent
  bash()                     the bash that runs IgorLM's shell scripts, or None
  BASH_FIX                   one sentence naming what to install or set when bash() is None
  library_env(env, dir)      `env` with `dir` where the loader looks first for a program's
                             shared libraries
  LIBRARY_VAR                the variable library_env() sets (LD_LIBRARY_PATH | PATH)
  library_stem(filename)     "ggml-cuda" for libggml-cuda.so.1 and for ggml-cuda.dll: a shared
                             library's name without what either system adds, or None
  slashed(path)              a path as a Unix tool is given it (forward slashes on Windows)
  RIPGREP_ARGS               what ripgrep is given besides, so it prints paths that way too
  unix_env(env)              `env` with a UTF-8 locale for a Unix tool that has none
  command(argv)              what subprocess is given so that the program argv[0] receives
                             exactly the arguments argv[1:]

Programs. Linux starts a file with the execute bit, under its bare name. Windows starts a file
by its extension, whatever its letter case, and has no execute bit: `name.exe` and `name.com`
run as they are, a `name.cmd` / `name.bat` script runs in the command interpreter, and no
other file starts at all, so "can be started" is "is a file with one of these extensions".
That is the rule here on every Python, and it is deliberately not Python's own:
  * os.access(path, X_OK) is True for every existing file on Windows, a text file included;
  * shutil.which answers differently by version: given a path, Python 3.11 takes any existing
    file and 3.12+ only one with an extension from %PATHEXT%; given a name, 3.11 looks in the
    current directory first and 3.13 (on Windows 11) does not;
  * %PATHEXT% lists what the shell opens, not what a process start runs: a `.vbs`, `.js` or
    `.py` file is "found" by shutil.which on both versions and then refused by the system
    ("%1 is not a valid Win32 application", measured 2026-12-20 on Python 3.11.9 and 3.13.3).
on_path() looks in the folders PATH names. On Windows that is all it looks in: an empty entry
and the current directory never count, so a `git.cmd` lying in a project IgorLM was started in
is never run for git. On Linux it is shutil.which, as before: the exec bit decides there on
every version.

bash. On Linux, `bash` on PATH. On Windows a bare `bash` is the WSL launcher in System32:
another machine's shell and file system. IgorLM's scripts run in Git for Windows' bash
(the owner's decision; Claude Code uses the same one), so one script means the same on both
systems. It is looked for in this order: $IGORLM_BASH (taken as given), the Git installation
that `git` on PATH belongs to, the one the registry names, the standard install folders, and
last a `bash` on PATH that is not the System32 launcher or a Store alias.

Libraries. A Linux program finds the shared libraries beside it through LD_LIBRARY_PATH; a
Windows program looks in its own folder first and then along PATH, so there the folder is
put in front of PATH (which also serves a `.cmd` script that starts the real program).

Unix tools on Windows (grep, and ripgrep when installed). They take a Windows path with
either separator, but join what they walk with `/`, so `C:\dir` comes back as
`C:\dir/sub/file`: slashed() gives them `C:/dir`, and every path they print has one
separator (ripgrep joins with `\` instead, hence RIPGREP_ARGS: `--path-separator /`). Git for Windows' tools started outside its bash have no locale and fall back to a
non-UTF-8 one, in which `grep -P` refuses to run: unix_env() names C.UTF-8 when the caller's
environment names none. On Linux both leave their argument as it is.

Arguments. A Linux program receives the argument list it was started with. A Windows program
receives one command line and splits it itself, and Git for Windows' Unix tools (its bash, its
grep: built on the MSYS2 runtime) split it by rules of their own when a Windows program started
them. A word outside double quotes that holds any of ? * [ " ' ( ) { } is expanded as a file
pattern, with braces, and loses the backslash before a character; a word inside double quotes
is kept, and there `\\` is one backslash. Python's own quoting (the C runtime's rules) quotes
only a word with a space and leaves `\\` as it is. Measured 2026-12-20 with Git for Windows'
grep and bash started from Python: the search pattern `log\.error\(` arrived as `log.error(`
("Unmatched ( or \("), `test_*` as the names of the files it matched in the current
directory, `{a,b}` as two arguments, and a script given to `bash -c` with every `\\` halved.
command() writes the command line those rules read back as the arguments given: every
argument inside double quotes, `\` and `"` escaped. A word that begins with a drive letter is
read by a third set of rules (a backslash escapes nothing there), so the letter is left
outside the quotes. One case is out of reach: with MSYS=noglob (or CYGWIN=noglob) in the
environment the runtime reads no escape at all, so a `"` inside an argument cannot be given.
A program that is not built on that runtime (ripgrep, git, Python) is given its list, as
before, and so is every program on Linux.

Stdlib only; importing it runs nothing and reads nothing.
"""
import os
import re
import shutil
import subprocess

from igorlm.hostos import WINDOWS

BASH_ENV = "IGORLM_BASH"
# What Windows starts as a program, in the order a name is tried in one folder.
_PROGRAM_EXTS = (".exe", ".cmd", ".bat", ".com")
_DRIVE_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_LIBRARY = re.compile(r"(?:lib)?(?P<stem>[\w.+-]+?)(?:\.so(?:\.[\d.]+)?|\.dll)", re.I)


def library_stem(filename):
    """A shared library's name without what either system adds to it: "ggml-cuda" for
    `libggml-cuda.so`, `libggml-cuda.so.1.2` and `ggml-cuda.dll`. None for a file name that
    is no shared library. Pure, and the same answer on both systems: a directory listing
    means the same wherever it is read."""
    m = _LIBRARY.fullmatch(filename or "")
    return m.group("stem").lower() if m else None


def _git_bash(root):
    """Git for Windows' bash under its install folder `root`, or None. `bin\\bash.exe` is
    the one that puts Git's Unix tools on the script's PATH; `usr\\bin\\bash.exe` does not."""
    path = os.path.join(root, "bin", "bash.exe") if root else ""
    return path if path and os.path.isfile(path) else None


def _git_roots(env):
    """Folders that may hold Git for Windows, most trusted first (duplicates are harmless)."""
    git = on_path("git", env)
    if git:                                    # <root>\cmd\git.exe, or <root>\mingw64\bin\git.exe
        folder = os.path.dirname(os.path.realpath(git))
        for _ in range(3):
            folder = os.path.dirname(folder)
            yield folder
    yield from _registry_git_roots()
    for var in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        if env.get(var):
            yield os.path.join(env[var], "Git")
    if env.get("LOCALAPPDATA"):
        yield os.path.join(env["LOCALAPPDATA"], "Programs", "Git")


def _registry_git_roots():
    """Git for Windows' InstallPath, as its installer records it (machine, then user)."""
    try:
        import winreg
    except ImportError:
        return
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            with winreg.OpenKey(hive, r"SOFTWARE\GitForWindows") as key:
                value, _kind = winreg.QueryValueEx(key, "InstallPath")
        except OSError:
            continue
        if isinstance(value, str) and value:
            yield value


def _is_launcher(path, env):
    """Whether a `bash` found on PATH is no shell of this machine: the WSL launcher under
    the Windows folder, or a Store alias under WindowsApps."""
    real = os.path.normcase(os.path.realpath(path))
    windows = os.path.normcase(env.get("SystemRoot") or env.get("WINDIR") or r"C:\Windows")
    return real.startswith(windows + os.sep) or (os.sep + "windowsapps" + os.sep) in real


_LOCALE_VARS = ("LC_ALL", "LC_CTYPE", "LANG")


if WINDOWS:
    LIBRARY_VAR = "PATH"
    RIPGREP_ARGS = ("--path-separator", "/")

    def slashed(path):
        """`path` as a Unix tool is given it: with forward slashes."""
        return path.replace("\\", "/")

    def unix_env(env=None):
        """A copy of `env` (default: this process's) for a Unix tool that reads text, with
        LANG=C.UTF-8 when it names no locale."""
        out = dict(os.environ if env is None else env)
        if not any(out.get(var) for var in _LOCALE_VARS):
            out["LANG"] = "C.UTF-8"
        return out
    BASH_FIX = ("install Git for Windows (https://git-scm.com/download/win), or set "
                f"{BASH_ENV} to the full path of its bin\\bash.exe")

    _UNIX_RUNTIMES = ("msys-2.0.dll", "cygwin1.dll")
    _UNIX_LAUNCHERS = ("bash.exe", "sh.exe")   # <root>\\bin\\bash.exe starts <root>\\usr\\bin's

    def _splits_like_unix(program):
        """Whether `program` reads its command line by the MSYS2 or Cygwin runtime's rules:
        the runtime's library is beside it, or it is Git for Windows' launcher of a shell
        (which hands its command line on, unread, to the shell beside the library)."""
        folder, name = os.path.split(os.path.abspath(program))
        folders = [folder]
        if name.lower() in _UNIX_LAUNCHERS:
            folders.append(os.path.join(os.path.dirname(folder), "usr", "bin"))
        return any(os.path.isfile(os.path.join(f, lib))
                   for f in folders for lib in _UNIX_RUNTIMES)

    def _unix_quoted(arg):
        """`arg` as one word of a command line the MSYS2 runtime splits (module docstring)."""
        letter = ""
        if len(arg) > 1 and arg[1] == ":" and arg[0] in _DRIVE_LETTERS:
            letter, arg = arg[0], arg[1:]
        return letter + '"' + arg.replace("\\", "\\\\").replace('"', '\\"') + '"'

    def command(argv):
        """What subprocess is given so that the program argv[0] receives exactly argv[1:]:
        for a Unix tool of Git for Windows, one command line written for the rules that
        tool splits it by; for any other program, the list."""
        argv = [os.fspath(a) for a in argv]
        if not _splits_like_unix(argv[0]):
            return argv
        return " ".join([subprocess.list2cmdline(argv[:1]), *map(_unix_quoted, argv[1:])])

    def exe_name(name):
        """The file name of the program `name`: `name.exe` (a name that already has a
        program extension is left alone)."""
        return name if name.lower().endswith(_PROGRAM_EXTS) else name + ".exe"

    def is_program(path):
        """Whether `path` is a file Windows starts as a program: an existing file whose
        extension, in any letter case, is `.exe`, `.com`, `.cmd` or `.bat`."""
        return os.path.splitext(path)[1].lower() in _PROGRAM_EXTS and os.path.isfile(path)

    def program(directory, name):
        """The program `name` inside `directory` as Windows would start it (`name.exe`,
        else a `name.cmd` or `name.bat` script, else `name.com`), or None when there is
        none. A name given with its program extension (`doxygen.exe`) is that file."""
        if os.path.splitext(name)[1].lower() in _PROGRAM_EXTS:
            path = os.path.join(directory, name)
            return path if os.path.isfile(path) else None
        for ext in _PROGRAM_EXTS:
            path = os.path.join(directory, name + ext)
            if os.path.isfile(path):
                return path
        return None

    def on_path(name, env=None):
        """The program `name` in the first folder of `env`'s PATH that holds one (this
        process's PATH when `env` names none), or None. Only the folders PATH names: an
        empty entry, a `.` entry and the current directory never count. A path instead of a name is
        that file, when it is a program."""
        env = os.environ if env is None else env
        if os.path.dirname(name):
            return name if is_program(name) else None
        path = env.get("PATH")
        if path is None:
            path = os.environ.get("PATH", "")
        for folder in path.split(os.pathsep):
            found = program(folder, name) if folder not in ("", os.curdir) else None
            if found:
                return found
        return None

    def bash(env=None):
        """The bash that runs IgorLM's shell scripts (Git for Windows'), or None when there
        is none: BASH_FIX says what to do. Never the System32 WSL launcher."""
        env = os.environ if env is None else env
        if env.get(BASH_ENV):
            return env[BASH_ENV] if os.path.isfile(env[BASH_ENV]) else None
        for root in _git_roots(env):
            found = _git_bash(root)
            if found:
                return found
        found = on_path("bash", env)
        return found if found and not _is_launcher(found, env) else None

    def find(name, env=None):
        """The Unix tool `name` (grep, rg, ...): on PATH, else among the tools Git for
        Windows installs (`usr\\bin`, which it leaves off PATH), else None. `bash` is
        bash()."""
        env = os.environ if env is None else env
        if name == "bash":
            return bash(env)
        found = on_path(name, env)
        if found:
            return found
        shell = bash(env)
        if shell:                              # <root>\bin\bash.exe -> <root>\usr\bin\<name>.exe
            root = os.path.dirname(os.path.dirname(shell))
            for folder in (os.path.join(root, "usr", "bin"), os.path.dirname(shell)):
                found = program(folder, name)
                if found:
                    return found
        return None

    def library_env(env, directory):
        """A copy of `env` with `directory` in front of PATH, where Windows looks for a
        program's libraries after the program's own folder."""
        out = dict(env)
        rest = next((v for k, v in env.items() if k.upper() == "PATH"), "")
        for key in [k for k in out if k.upper() == "PATH"]:
            del out[key]
        out[LIBRARY_VAR] = directory + (os.pathsep + rest if rest else "")
        return out
else:
    LIBRARY_VAR = "LD_LIBRARY_PATH"
    RIPGREP_ARGS = ()

    def slashed(path):
        """`path` as a Unix tool is given it: as it is."""
        return path

    def unix_env(env=None):
        """A copy of `env` (default: this process's) for a Unix tool: nothing is added."""
        return dict(os.environ if env is None else env)
    BASH_FIX = f"install bash, or set {BASH_ENV} to its full path"

    def command(argv):
        """What subprocess is given so that the program argv[0] receives exactly argv[1:]:
        the list, as a Linux program receives it."""
        return [os.fspath(a) for a in argv]

    def exe_name(name):
        """The file name of the program `name`: the name itself."""
        return name

    def is_program(path):
        """Whether `path` is a file this user may execute (the exec bit)."""
        return os.path.isfile(path) and os.access(path, os.X_OK)

    def program(directory, name):
        """The program `name` inside `directory` (a file this user may execute), or None."""
        path = os.path.join(directory, name)
        return path if is_program(path) else None

    def on_path(name, env=None):
        """The program `name` on `env`'s PATH (this process's when `env` names none), or
        None: shutil.which, whose answer on Linux is the exec bit on every Python. A path
        instead of a name is that file, when this user may execute it."""
        env = os.environ if env is None else env
        return shutil.which(name, path=env.get("PATH"))

    def bash(env=None):
        """The bash that runs IgorLM's shell scripts: $IGORLM_BASH when set, else `bash` on
        PATH; None when there is none (BASH_FIX says what to do)."""
        env = os.environ if env is None else env
        if env.get(BASH_ENV):
            return env[BASH_ENV] if os.path.isfile(env[BASH_ENV]) else None
        return on_path("bash", env)

    def find(name, env=None):
        """The Unix tool `name` (grep, rg, ...) on PATH, or None. `bash` is bash()."""
        env = os.environ if env is None else env
        if name == "bash":
            return bash(env)
        return on_path(name, env)

    def library_env(env, directory):
        """A copy of `env` with LD_LIBRARY_PATH = `directory`, where the loader looks for a
        program's libraries."""
        out = dict(env)
        out[LIBRARY_VAR] = directory
        return out
