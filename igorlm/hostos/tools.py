r"""External programs IgorLM starts: what they are called on this system, where they are, and
where they find their libraries.

  exe_name(name)             the file name of the program `name` ("lms" | "lms.exe")
  program(directory, name)   the program `name` inside `directory` as this system would start
                             it, or None when there is none this user can start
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

Programs. Linux starts a file with the execute bit, under its bare name. Windows starts a file
by its extension: `name.exe`, or a `name.cmd` / `name.bat` script (the order Windows itself
tries), and has no execute bit, so "can be started" is "is such a file".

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

Stdlib only; importing it runs nothing and reads nothing.
"""
import os
import re
import shutil

from igorlm.hostos import WINDOWS

BASH_ENV = "IGORLM_BASH"
_PROGRAM_EXTS = (".exe", ".cmd", ".bat")       # what Windows starts, in the order it tries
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
    git = shutil.which("git", path=env.get("PATH"))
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

    def exe_name(name):
        """The file name of the program `name`: `name.exe` (a name that already has a
        program extension is left alone)."""
        return name if name.lower().endswith(_PROGRAM_EXTS) else name + ".exe"

    def program(directory, name):
        """The program `name` inside `directory` as Windows would start it (`name.exe`,
        else a `name.cmd` or `name.bat` script), or None when there is none."""
        for ext in _PROGRAM_EXTS:
            path = os.path.join(directory, name + ext)
            if os.path.isfile(path):
                return path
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
        on_path = shutil.which("bash", path=env.get("PATH"))
        return on_path if on_path and not _is_launcher(on_path, env) else None

    def find(name, env=None):
        """The Unix tool `name` (grep, rg, ...): on PATH, else among the tools Git for
        Windows installs (`usr\\bin`, which it leaves off PATH), else None. `bash` is
        bash()."""
        env = os.environ if env is None else env
        if name == "bash":
            return bash(env)
        on_path = shutil.which(name, path=env.get("PATH"))
        if on_path:
            return on_path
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

    def exe_name(name):
        """The file name of the program `name`: the name itself."""
        return name

    def program(directory, name):
        """The program `name` inside `directory` (a file this user may execute), or None."""
        path = os.path.join(directory, name)
        return path if os.path.isfile(path) and os.access(path, os.X_OK) else None

    def bash(env=None):
        """The bash that runs IgorLM's shell scripts: $IGORLM_BASH when set, else `bash` on
        PATH; None when there is none (BASH_FIX says what to do)."""
        env = os.environ if env is None else env
        if env.get(BASH_ENV):
            return env[BASH_ENV] if os.path.isfile(env[BASH_ENV]) else None
        return shutil.which("bash", path=env.get("PATH"))

    def find(name, env=None):
        """The Unix tool `name` (grep, rg, ...) on PATH, or None. `bash` is bash()."""
        env = os.environ if env is None else env
        if name == "bash":
            return bash(env)
        return shutil.which(name, path=env.get("PATH"))

    def library_env(env, directory):
        """A copy of `env` with LD_LIBRARY_PATH = `directory`, where the loader looks for a
        program's libraries."""
        out = dict(env)
        out[LIBRARY_VAR] = directory
        return out
