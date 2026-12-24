r"""What starts IgorLM from outside its own tree, as the control command needs it: the
launchers in the tree, the `igorlmctl` entry on the user's PATH, and the entry in the
desktop's list of applications.

  command(name)            the file name of the launcher of the command `name` in a tree's
                           bin/ ("igorlmctl" | "igorlmctl.cmd")
  script(path)             the file that starts the tree's shell script `path` on this system
                           (`install.sh` | `install.cmd` beside it)
  script_argv(path)        the argument vector that starts that script, or None when this
                           system cannot start it
  typed(path, *args)       the command line a person types (or pastes) on this system to
                           start that script with the option words `args`
  python_utf8(env)         make the Python programs started with `env` read and write UTF-8
  CTL_NAME                 the name of the `igorlmctl` entry in ~/.local/bin
  NOT_A_LINK               the words for a file there that is no entry of IgorLM's
  link_text(path)          what the entry `path` stands for (its text), or None when `path`
                           is no entry (absent, a regular file, somebody's own script)
  link_write(path, target) make `path` the entry for `target` (a tree's bin/igorlmctl)
  link_twins(path)         the other files link_write() puts beside the entry
  claims(tree, home)       the installed unit that still runs the tree `tree`, or None
  entry_path(home, env)    where this user's app entry is kept
  write_entry(path, template, repo)
                           write the app entry of the tree `repo` from the desktop-entry
                           template
  read_entry(path)         what the app entry at `path` starts, as a dict (None when there
                           is none this system reads)
  refresh_entries(path)    tell the desktop its list of entries changed, where it has to be
                           told

The names CTL_NAME, NOT_A_LINK, TARGET_MARK, LAUNCHER_NOTE, home(), link_text(), link_write()
and claims() have their one home here: the installer's host module (igorlm/hostos/install.py)
imports them, so igorlm/ctl_link.py reads an entry exactly as the installer wrote it.

Launchers in the tree. A tree ships each launcher twice, with one body of code behind both:
a `#!` script (bin/igorlmctl, install.sh, run-tests.sh) that Linux starts by its path and
its execute bit, and a `.cmd` file of the same stem beside it that Windows starts by its
extension. script_argv() is how a program starts one without a shell: the script itself on
Linux, when this user may execute it; on Windows the `.cmd` beside it, and for a script that
has none (a test's stand-in, an older tree) Git for Windows' bash with the script, which is
the bash IgorLM's scripts run in there (hostos.tools.bash()). None when neither is there.

A launcher as a person types it (typed(): the advice "run: <installer> --refresh --force").
Linux: the script's path and the arguments as shell words (shlex.join: a word is left as it
is when it holds nothing a shell reads, and put in single quotes otherwise). Windows has two
shells a person pastes into, cmd and PowerShell, and they agree only about a plain path
(letters, digits, `\ / : . _ - ~ +`): that one is typed as it is, arguments after it. Any
other path (a space in the user's name is the common one) has to be quoted, and a quoted
program is a command in cmd but a string in PowerShell (measured: `"C:\a b\install.cmd"
--refresh` is a parse error there; PowerShell's own `& "..."` is an error in cmd; and
`cmd /c "..."` loses its quotes when the path holds `&` or a bracket). The one spelling all
of them run, measured with a space, an apostrophe, `&` and brackets in the path, in cmd, in
Windows PowerShell and in PowerShell 7, is `powershell -c "& '<path>' <arguments>"`, so that
is what a path that is not plain gets. The arguments are option words (`--refresh`); one
that is not plain is refused there (ValueError) rather than written wrongly. A `%` in a path
cannot be protected from cmd, nor a `$` or a backtick from PowerShell; no install folder
IgorLM makes has one.

UTF-8 for the programs a command starts. IgorLM's programs print "—" and "⚠" and read each
other's output as UTF-8. A Linux Python writes UTF-8 in every locale this project supports
(a C locale is coerced to it). A Windows Python writes a pipe or a file in the legacy code
page unless it is told otherwise, and fails on a character that page lacks, so there
python_utf8() sets PYTHONUTF8=1 for the children (the user's own setting of it stands).

`igorlmctl` on PATH. Linux: the symbolic link ~/.local/bin/igorlmctl, whose text is
<tree>/bin/igorlmctl. An ordinary Windows account may not create symbolic links, so there
it is a small launcher script, ~/.local/bin/igorlmctl.cmd, with a `sh` twin
(~/.local/bin/igorlmctl) for Git Bash, which runs no .cmd by its bare name. A launcher
states the file it stands for on a line of its own (TARGET_MARK), which is what a link's
text is: <tree>\bin\igorlmctl, the same path on both systems. A file without that line is
not an entry of IgorLM's, and is never taken for one. The `.cmd` written here starts the
tree's own bin\igorlmctl.cmd, which needs no bash.

Which tree a unit runs. Linux: the ExecStart= and WorkingDirectory= lines of the daemon's
and the balancer's unit files and drop-ins under <home>/.config/systemd/user (read as files:
no manager is asked). Windows: the command, arguments and working directory of the two
scheduled tasks, read from Task Scheduler's own store.

The app entry. Linux desktops list ~/.local/share/applications/*.desktop; the entry is the
template's text with the tree filled in (mode 0644, written beside the target and moved over
it, so a failed write never leaves a truncated entry), and `update-desktop-database` is run
when the desktop has it. Windows lists the shortcuts under the Start Menu's Programs folder
(%APPDATA%\Microsoft\Windows\Start Menu\Programs): the entry is IgorLM.lnk there, which runs
what `igorlmctl open` runs (python -m igorlm.launch in the tree) on the interpreter that
opens no console window, so nothing flashes; its description is the template's Comment. It
is written through the shell's own IShellLink object (igorlm/hostos/_shortcut.py: ctypes, no
extra package). Nothing has to be refreshed there.

Stdlib only (ctypes on Windows); importing it runs nothing and reads nothing.
"""
import os
import re
import shlex
import subprocess
import sys
import tempfile

from igorlm.hostos import WINDOWS
from igorlm.hostos import tools as hosttools

CMD_EXT = ".cmd"
COMMAND = "igorlmctl"
TEMPLATE_ROOT = "__REPO__"                  # the app entry template's placeholder
TARGET_MARK = "igorlmctl-target: "
LAUNCHER_NOTE = ("IgorLM: `igorlmctl` on PATH. The installer wrote this file; run the "
                 "installer again instead of editing it.")
UNIT_DIR = (".config", "systemd", "user")
DESKTOP_ENTRY = "igorlm.desktop"
SHORTCUT = "IgorLM.lnk"
OPEN_ARGUMENTS = "-X utf8 -m igorlm.launch"     # what `igorlmctl open` runs, for a shortcut
ENTRY_MODE = 0o644
REFRESH_TOOL = "update-desktop-database"
REFRESH_TIMEOUT_S = 30.0
_EXEC_PREFIXES = "-@+!"                     # systemd's ExecStart= prefixes
_CLAIM_KEYS = ("ExecStart=", "WorkingDirectory=")
# A Windows path cmd and PowerShell both take as one word, unquoted (typed()).
_PLAIN_PATH = re.compile(r"[\w\\/:.~+-]+")
_PLAIN_WORD = re.compile(r"[\w./:=+-]+")


def home():
    """The user's home directory (HOME; on Windows the profile, USERPROFILE)."""
    return os.path.expanduser("~")


def _read(path):
    """The text of `path`, "" when it cannot be read."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _replace_with(path, text, newline, mode=None):
    """Make `text` the content of `path`: written beside it, then moved over it. OSError
    when it could not be written (nothing is left behind)."""
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as f:
            f.write(text)
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def points_into(text, root):
    """Whether `text` names something inside the tree `root`: the root and a separator, as
    this system compares paths (a sibling whose name starts with the root's is another
    tree)."""
    return os.path.normcase(root + os.sep) in os.path.normcase(text)


def entry_fields(template, repo=""):
    """The Name, Comment, Exec and Icon values of the desktop-entry `template`, as {"name",
    "comment", "exec", "icon"}, with the tree `repo` in place of TEMPLATE_ROOT. Exec is
    split into its words first and filled in afterwards, so a tree under a path with a space
    in it stays inside its word. A key the text lacks is "" (an empty list for Exec). Pure."""
    found = {}
    for line in template.splitlines():
        key, sep, value = line.partition("=")
        if sep and key in ("Name", "Comment", "Exec", "Icon") and key not in found:
            found[key] = value.strip()
    try:
        words = shlex.split(found.get("Exec", ""))
    except ValueError:
        words = found.get("Exec", "").split()

    def filled(text):
        return text.replace(TEMPLATE_ROOT, repo) if repo else text
    return {"name": filled(found.get("Name", "")), "comment": filled(found.get("Comment", "")),
            "exec": [filled(word) for word in words], "icon": filled(found.get("Icon", ""))}


def marked_target(text):
    """What a launcher script with the content `text` states it stands for: the rest of its
    TARGET_MARK line, looked for in its first four lines. None when there is none. Pure."""
    for line in text.splitlines()[:4]:
        mark = line.find(TARGET_MARK)
        if mark >= 0:
            return line[mark + len(TARGET_MARK):].strip() or None
    return None


if WINDOWS:
    CTL_NAME = COMMAND + CMD_EXT
    NOT_A_LINK = "it is not an IgorLM launcher"

    def command(name):
        """The launcher file of the command `name` in a tree's bin/: `name.cmd`."""
        return name if name.lower().endswith(CMD_EXT) else name + CMD_EXT

    def script(path):
        """The file that starts the tree's shell script `path` here: the `.cmd` of the same
        stem beside it (`install.sh` -> `install.cmd`, `bin\\igorlmctl` -> `igorlmctl.cmd`)."""
        stem, ext = os.path.splitext(path)
        return path if ext.lower() == CMD_EXT else stem + CMD_EXT

    def script_argv(path):
        """The argument vector that starts the tree's shell script `path`: its `.cmd`, else
        Git for Windows' bash with the script itself; None when there is neither."""
        launcher = script(path)
        if os.path.isfile(launcher):
            return [launcher]
        shell = hosttools.bash()
        if shell and os.path.isfile(path):
            return [shell, hosttools.slashed(path)]
        return None

    def typed(path, *args):
        """The command line a person types in cmd or in PowerShell to start the tree's
        shell script `path` with the option words `args`: its launcher's path and the
        words when the path is a plain one, else `powershell -c "& '<launcher>' <words>"`
        (module docstring). ValueError for an argument that is not a plain word."""
        launcher = script(path)
        odd = [a for a in args if not _PLAIN_WORD.fullmatch(a)]
        if odd:
            raise ValueError(f"not a plain option word: {odd[0]!r}")
        if _PLAIN_PATH.fullmatch(launcher):
            return " ".join([launcher, *args])
        quoted = launcher.replace("'", "''")
        return "powershell -c \"& '" + " ".join([quoted + "'", *args]) + '"'

    def python_utf8(env=None):
        """Make the Python programs started with `env` (default: this process's own
        environment, changed in place) use UTF-8 for their text: PYTHONUTF8=1, unless the
        variable is already set. Returns `env`."""
        env = os.environ if env is None else env
        env.setdefault("PYTHONUTF8", "1")
        return env

    def link_text(path):
        """What the launcher `path` stands for (its TARGET_MARK line), or None when `path`
        is no launcher of IgorLM's: missing, or any other file."""
        return marked_target(_read(path)) if os.path.isfile(path) else None

    def link_twins(path):
        """The `sh` twin link_write() puts beside the launcher `path`: the same name
        without .cmd."""
        stem, ext = os.path.splitext(path)
        return [stem] if ext.lower() == CMD_EXT else []

    def link_write(path, target):
        """Write the launcher `path` for `target` (a tree's bin\\igorlmctl), and its `sh`
        twin unless a file that is not IgorLM's stands there. OSError."""
        _replace_with(path, f"@rem {LAUNCHER_NOTE}\n@rem {TARGET_MARK}{target}\n"
                            f'@"{script(target)}" %*\n', "\r\n")
        for twin in link_twins(path):
            if not os.path.lexists(twin) or link_text(twin) is not None:
                _replace_with(twin, f"#!/bin/sh\n# {LAUNCHER_NOTE}\n# {TARGET_MARK}{target}\n"
                                    f'exec "{hosttools.slashed(target)}" "$@"\n', "\n")

    def claims(tree, home=None):
        """The unit whose installed definition (its scheduled task) still runs the tree
        `tree`, or None. Tasks are this user's whatever `home` is; a task that cannot be
        read claims nothing."""
        from igorlm import service_control
        from igorlm.hostos import services as hostservices
        for unit in (service_control.daemon_unit(), service_control.balancer_unit()):
            try:
                text, _error = hostservices.definition(unit)
                task = hostservices.parse_task(text) if text is not None else None
            except ValueError:
                task = None
            if task is not None and points_into(
                    " ".join((task.command or "", task.arguments or "", task.cwd or "")), tree):
                return unit
        return None

    def system_python():
        """The interpreter IgorLM's programs outside the venv run on: the one this process
        runs on, or the one its virtual environment was made from."""
        return getattr(sys, "_base_executable", None) or sys.executable

    def entry_path(home=None, env=None):
        """This user's Start Menu shortcut for IgorLM: under %APPDATA% (the roaming profile
        of `home` when the environment names none)."""
        env = os.environ if env is None else env
        roaming = env.get("APPDATA") or os.path.join(
            home or os.path.expanduser("~"), "AppData", "Roaming")
        return os.path.join(roaming, "Microsoft", "Windows", "Start Menu", "Programs", SHORTCUT)

    def refresh_entries(path):
        """Nothing to do: the Start Menu watches its folders itself."""
        return False

    def write_entry(path, template, repo):
        """Write the shortcut `path` for the tree `repo` (module docstring); `template`
        gives its description. OSError when it could not be written."""
        from igorlm.hostos import _shortcut
        from igorlm.hostos import supervise
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _shortcut.write(path, supervise.windowless(system_python()), OPEN_ARGUMENTS,
                        description=entry_fields(template, repo)["comment"], cwd=repo,
                        icon=os.path.join(repo, "assets", "igorlm.ico"),
                        show=_shortcut.SHOW_NORMAL)

    def read_entry(path):
        """{"name", "comment", "exec", "cwd", "icon"} of the shortcut at `path`, or None
        when it cannot be read as one."""
        from igorlm.hostos import _shortcut
        from igorlm.hostos import services as hostservices
        try:
            found = _shortcut.read(path)
        except OSError:
            return None
        arguments = hostservices.split_command_line(found["arguments"])
        return {"name": os.path.splitext(os.path.basename(path))[0],
                "comment": found["description"], "exec": [found["path"], *arguments],
                "cwd": found["cwd"], "icon": found["icon"]}
else:
    CTL_NAME = COMMAND
    NOT_A_LINK = "it is not a symlink"

    def command(name):
        """The launcher file of the command `name` in a tree's bin/: the name itself."""
        return name

    def script(path):
        """The file that starts the tree's shell script `path` here: the script itself."""
        return path

    def script_argv(path):
        """The argument vector that starts the tree's shell script `path`: the script, when
        this user may execute it; else None."""
        return [path] if hosttools.is_program(path) else None

    def typed(path, *args):
        """The command line a person types in a shell to start the tree's shell script
        `path` with the arguments `args`: each as one shell word."""
        return shlex.join([path, *args])

    def python_utf8(env=None):
        """Nothing to set: a Python here writes UTF-8 already (module docstring). Returns
        `env` (default: this process's own environment)."""
        return os.environ if env is None else env

    def link_text(path):
        """What the symbolic link `path` names (its own text), or None when `path` is no
        symbolic link."""
        try:
            return os.readlink(path)
        except OSError:
            return None

    def link_twins(path):
        """No other file belongs to a symbolic link."""
        return []

    def link_write(path, target):
        """Point the link `path` at `target`, replacing a link or a file of that name
        (`ln -sfn`). OSError."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.lexists(path):
            os.unlink(path)
        os.symlink(target, path)

    def _unit_names_tree(path, tree):
        """Whether an absolute word of the unit file's ExecStart= or WorkingDirectory= lines
        resolves into `tree` (canonical). Both sides resolved, with a separator boundary, so
        a sibling such as <tree>2 never counts and a symlinked spelling does."""
        for line in _read(path).splitlines():
            line = line.lstrip()
            if not line.startswith(_CLAIM_KEYS):
                continue
            for word in line.partition("=")[2].split():
                if word[:1] in _EXEC_PREFIXES:
                    word = word[1:]
                if not word.startswith("/"):
                    continue
                # An interpreter link such as .venv/bin/python resolves out of the tree; its
                # parent directory still says where it lives.
                for spelling in (word, os.path.dirname(word)):
                    if (os.path.realpath(spelling) + "/").startswith(tree + "/"):
                        return True
        return False

    def claims(tree, home=None):
        """The unit file (or drop-in) under `home` (default: this user's), named relative to
        the unit directory, that still runs the tree `tree`; None when none does."""
        from igorlm import service_control
        folder = os.path.join(home or os.path.expanduser("~"), *UNIT_DIR)
        for unit in (service_control.daemon_unit(), service_control.balancer_unit()):
            try:
                extra = sorted(n for n in os.listdir(os.path.join(folder, unit + ".d"))
                               if n.endswith(".conf"))
            except OSError:
                extra = []
            for rel in [unit] + [os.path.join(unit + ".d", n) for n in extra]:
                path = os.path.join(folder, rel)
                if os.path.isfile(path) and _unit_names_tree(path, tree):
                    return rel
        return None

    def entry_path(home=None, env=None):
        """This user's app-grid entry: ~/.local/share/applications/igorlm.desktop."""
        return os.path.join(home or os.path.expanduser("~"), ".local", "share",
                            "applications", DESKTOP_ENTRY)

    def refresh_entries(path):
        """Run `update-desktop-database` on the folder of the entry `path`, when the desktop
        has that tool. Whether it ran; its outcome is not this caller's concern."""
        tool = hosttools.on_path(REFRESH_TOOL)
        if not tool:
            return False
        try:
            subprocess.run([tool, os.path.dirname(path)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=REFRESH_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return True

    def write_entry(path, template, repo):
        """Write the desktop entry `path`: the template with the tree `repo` filled in,
        written beside it with mode 0644 and then moved over it. OSError when it could not
        be written (nothing is left behind)."""
        _replace_with(path, template.replace(TEMPLATE_ROOT, repo), "", ENTRY_MODE)

    def read_entry(path):
        """{"name", "comment", "exec", "icon"} of the desktop entry at `path`, or None when
        it cannot be read."""
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return entry_fields(f.read())
        except OSError:
            return None
