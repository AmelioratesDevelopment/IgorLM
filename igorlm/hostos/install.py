r"""What an install of IgorLM puts on this system, and how: the installer's host half.

igorlm/installer.py is ONE installer for Linux and Windows. Every step that differs between
the two asks this module, and each name below has one contract and two mechanisms.

  LAUNCHER            the file in a tree that starts its installer (install.sh | install.cmd)
  launcher_argv(root) the argument vector that runs that file
  system_python()     the interpreter IgorLM's programs outside the venv run on: the
                      balancer's service, and `igorlmctl open`
  SESSION_*           how the step-1 lines name the service manager's user session
  daemon(repo), balancer(repo), report(repo)
                      the installed definition of each service, as a list of Unit objects
                      (the report refresh is two unit files on Linux, one task on Windows)
  report_enable(units)   switch the report refresh on; the lines to print
  CTL_NAME, LINK_WORD, link_text(), link_points_at(), link_write(), claims(), path_advice()
                      `igorlmctl` on PATH: the entry in ~/.local/bin
  ctl_argv(repo)      the argument vector that runs the tree's igorlmctl
  app_launcher(repo)  the entry that opens IgorLM from the desktop (an AppEntry)
  LEGACY_TRAY         whether this system ever had the legacy tray (step 8a)
  desktop_session()   True / False when the system itself knows whether this process is on
                      a desktop, None when only the environment can tell
  PORT_HINT           the command that shows who listens on a port
  enable_ansi()       make this console draw the installer's colours

Services. A unit is a file in ~/.config/systemd/user on Linux and a per-user scheduled task
on Windows (igorlm/hostos/services.py). Both are made from the same systemd/*.service text,
so a change of a unit file changes both. A Unit answers the installer's questions the same
way on each: is it installed, does it point into this tree, is it exactly what this tree
would write, what does it run (for a collision message), and write it. "Points into this
tree" is the root followed by a separator, as text: a sibling whose name starts with the
root's (IgorLM-other beside IgorLM) is another tree. The unit names are service_control's
(IGORLM_DAEMON_UNIT, IGORLM_BALANCER_UNIT), and IGORLM_REPORT_UNIT names the report timer,
so a test can install units that are not the user's.

`igorlmctl` on PATH. Linux: the symbolic link ~/.local/bin/igorlmctl. An ordinary Windows
account may not create symbolic links, so there it is a small launcher script,
~/.local/bin/igorlmctl.cmd (cmd and PowerShell find it by the bare name `igorlmctl`), with
a `sh` twin, ~/.local/bin/igorlmctl, for Git Bash, which runs no .cmd by its bare name. A
launcher states the file it stands for on a line of its own (TARGET_MARK), which is what a
link's text is: link_text() reads it back, and the rules of igorlm/ctl_link.py (whose
link is it, is it stale) are the same for both. A file without that line is not a link.
The user's PATH is never changed: path_advice() is the line that tells them how.

The desktop entry. Linux: ~/.local/share/applications/igorlm.desktop, rendered from
assets/igorlm.desktop.in. Windows: a Start Menu shortcut, IgorLM.lnk, that runs what
`igorlmctl open` runs (python -m igorlm.launch in the tree) on the interpreter that opens
no console window, so nothing flashes. The shortcut is written and read back through the
shell's own IShellLink interface (ctypes; no PowerShell is started).

Stdlib only (ctypes on Windows): the installer runs on the system Python, before the venv.
"""
import dataclasses
import os
import subprocess
import sys

from igorlm import service_control as sc
from igorlm.hostos import WINDOWS
from igorlm.hostos import files as hostfiles
from igorlm.hostos import services as hostservices
from igorlm.hostos import session as hostsession
from igorlm.hostos import supervise
from igorlm.hostos import tools as hosttools

REPORT_UNIT_ENV = "IGORLM_REPORT_UNIT"
REPORT_TIMER = "igorlm-report.timer"
BALANCER_PYTHON_ENV = "IGORLM_BALANCER_PYTHON"
TEMPLATE_ROOT = "__REPO__"
TARGET_MARK = "igorlmctl-target: "
LAUNCHER_NOTE = ("IgorLM: `igorlmctl` on PATH. The installer wrote this file; run the "
                 "installer again instead of editing it.")


def home():
    """The user's home directory (HOME; on Windows the profile, USERPROFILE)."""
    return os.path.expanduser("~")


def report_unit():
    """The report refresh timer's unit name: IGORLM_REPORT_UNIT, else igorlm-report.timer."""
    return os.environ.get(REPORT_UNIT_ENV) or REPORT_TIMER


def _stem(unit):
    """A unit's name without its .service or .timer."""
    for suffix in hostservices.UNIT_SUFFIXES:
        if unit.endswith(suffix):
            return unit[:-len(suffix)]
    return unit


def template(repo, name):
    """The text of the unit file systemd/<name> of the tree at `repo`. OSError."""
    with open(os.path.join(repo, "systemd", name), encoding="utf-8") as f:
        return f.read()


def _read(path):
    """The text of `path`, "" when it cannot be read."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _write(path, text, newline="\n"):
    """Make `text` the content of `path`, its folder made when missing. OSError."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline=newline) as f:
        f.write(text)


def points_into(text, root):
    """Whether `text` names something inside the tree `root`: the root and a separator, as
    this system compares paths. The separator is the point: see the module docstring."""
    return os.path.normcase(root + os.sep) in os.path.normcase(text)


class FileUnit:
    """A systemd user unit: the file ~/.config/systemd/user/<name>."""

    def __init__(self, unit, name, want):
        self.unit, self.name = unit, name
        self.where = os.path.join(home(), ".config", "systemd", "user", name)
        self._want = want.rstrip("\n")

    def exists(self):
        """Whether the unit file is there."""
        return os.path.isfile(self.where)

    def foreign(self, repo):
        """Whether a unit file is there that does not point into the tree `repo`."""
        return self.exists() and (repo + "/") not in _read(self.where)

    def shows(self, keys=("ExecStart",)):
        """The installed file's lines that say what it runs: those starting `<key>=`."""
        marks = tuple(key + "=" for key in keys)
        return [line for line in _read(self.where).splitlines() if line.startswith(marks)]

    def current(self):
        """Whether the installed file is exactly what this tree writes."""
        return self.exists() and _read(self.where).rstrip("\n") == self._want

    def write(self, keep_login=False):
        """Write the unit file. `keep_login` means nothing here: a unit's start at login is
        a link of its own, which a rewritten file leaves as it is. OSError."""
        _write(self.where, self._want + "\n")

    def masked(self):
        """Whether the user masked the unit (`systemctl --user mask`: a link to /dev/null)."""
        return os.path.islink(self.where) and os.readlink(self.where) == "/dev/null"


class TaskUnit:
    """A per-user scheduled task of igorlm/hostos/services.py."""

    def __init__(self, unit, spec, python, script):
        self.unit, self.name = unit, unit
        self.where = f"the scheduled task {hostservices.task_name(unit)}"
        self._spec = dataclasses.replace(spec, unit=unit)
        self._python, self._script = python, script

    def _task(self):
        """The registered task (hostservices.Task), or None when there is none to read."""
        try:
            text, _error = hostservices.definition(self.unit)
            return hostservices.parse_task(text) if text is not None else None
        except ValueError:
            return None

    def _xml(self, at_logon=True):
        spec = dataclasses.replace(self._spec, at_logon=at_logon)
        return hostservices.task_xml(spec, python=self._python, script=self._script)

    def exists(self):
        """Whether the task is registered."""
        return self._task() is not None

    def foreign(self, repo):
        """Whether a task is registered that does not point into the tree `repo`."""
        task = self._task()
        return task is not None and not points_into(
            " ".join((task.command, task.arguments, task.cwd)), repo)

    def shows(self, keys=("ExecStart",)):
        """What the registered task runs, in a unit file's words."""
        task = self._task()
        if task is None:
            return []
        return ["ExecStart=" + subprocess.list2cmdline(hostservices.task_argv(task))]

    def current(self):
        """Whether the registered task runs exactly what this tree registers. Its start at
        logon is the user's own switch and is not compared."""
        task = self._task()
        if task is None:
            return False
        want = hostservices.parse_task(self._xml())
        return (task.command, task.arguments, task.cwd) == (want.command, want.arguments,
                                                           want.cwd)

    def write(self, keep_login=False):
        """Register the task (replacing one of its name). With `keep_login` a task that is
        registered keeps its start at logon as it is. A running service is not touched.
        OSError when Task Scheduler refuses."""
        task = self._task() if keep_login else None
        at_logon = True if task is None else (task.enabled and task.at_logon)
        spec = dataclasses.replace(self._spec, at_logon=at_logon)
        done = hostservices.register(spec, python=self._python, script=self._script)
        if not done.ok:
            raise OSError(done.message)

    def masked(self):
        """Whether the user disabled the task as a whole in Task Scheduler."""
        task = self._task()
        return task is not None and not task.enabled


def _supervisor(repo):
    """(the interpreter, the script) a registered task's supervisor runs: the system
    interpreter's windowless sibling, and supervise.py of the tree being registered."""
    return (supervise.windowless(system_python()),
            os.path.join(repo, "igorlm", "hostos", "supervise.py"))


@dataclasses.dataclass(frozen=True)
class AppEntry:
    """The desktop's entry for IgorLM, as the installer's step 8 handles it.

    Attributes:
        path: The entry's file.
        label: What the step's lines call it.
        problem: Why it cannot be made from this tree ("" when it can).
    """
    path: str
    label: str
    problem: str
    _want: object
    _repo: str

    def exists(self):
        """Whether an entry is there."""
        return os.path.isfile(self.path)

    def foreign(self):
        """Whether an entry is there that does not point into this tree."""
        return self.exists() and not _entry_into(self.path, self._repo)

    def shows(self):
        """The lines of the installed entry that say what it starts."""
        return _entry_shows(self.path)

    def current(self):
        """Whether the installed entry is exactly what this tree writes."""
        return self.exists() and _entry_read(self.path) == self._want

    def write(self):
        """Write the entry. OSError."""
        _entry_write(self.path, self._want)


if WINDOWS:
    import ctypes
    from ctypes import wintypes

    LAUNCHER = "install.cmd"
    CTL_NAME = "igorlmctl.cmd"
    LINK_WORD, LINK_DO, LINK_DID = "launcher", "write the launcher", "wrote the launcher"
    NOT_A_LINK = "it is not an IgorLM launcher"
    LAUNCHER_SHOWN = "install.cmd"
    WRITES_NEED_MANAGER = True      # a unit is a task: writing one is a call to the manager
    RELOAD_OK = "the tasks are registered again (the units are started by the updater)"
    RELOAD_SKIPPED = "IGORLM_SKIP_SERVICES=1 — Task Scheduler was not asked anything"
    RELOAD_FAILED = "Task Scheduler did not take the tasks"
    LEGACY_TRAY = False
    PORT_HINT = "netstat -ano | findstr :{port}"
    SESSION_OK = "Task Scheduler (per-user tasks)"
    SESSION_CLAUDE_ONLY = "no Task Scheduler (not needed for --claude-only)"
    SESSION_REFRESH = "no Task Scheduler: --refresh cannot register the tasks again"
    SESSION_MISSING = ("Task Scheduler (schtasks.exe was not found on PATH; it is part of "
                       "Windows, in %SystemRoot%\\System32)")
    START_NOW = "start it now and at every logon"
    NOT_STARTED = "not started here: --refresh"

    def launcher_argv(root):
        """The argument vector that runs the installer of the tree at `root`."""
        return [os.path.join(root, LAUNCHER)]

    def system_python():
        """The interpreter IgorLM's programs outside the venv run on: the one this installer
        runs on, or the one its virtual environment was made from. A task must not name a
        virtual environment's python.exe that an update may remove."""
        override = os.environ.get(BALANCER_PYTHON_ENV)
        if override:
            return override
        return getattr(sys, "_base_executable", None) or sys.executable

    def log_hint(unit):
        """Where the unit's output is read."""
        return hostservices.log_path(unit)

    def down_hints(unit, port=None):
        """Where to look when the unit did not come up: its log, then who holds its port
        (or the task itself)."""
        second = PORT_HINT.format(port=port) if port else \
            f"schtasks /Query /TN {hostservices.task_name(unit)} /V /FO LIST"
        return f"{log_hint(unit)}; {second}"

    def shell_prerequisite():
        """(ok, line) for the bash IgorLM's scripts run in: Git for Windows', which is a
        separate install here (bin/igorlmctl and the daemon's run_and_digest tool are bash
        scripts, and Claude Code's own Bash tool is the same bash)."""
        found = hosttools.bash()
        if found:
            return True, f"Git Bash ({found})"
        return False, f"Git Bash — igorlmctl and run_and_digest need it: {hosttools.BASH_FIX}"

    def report_masked(units):
        """The line for a report refresh the user switched off themselves."""
        return (f"report refresh task disabled by you ({units[0].where}) — left alone "
                "(enable it in Task Scheduler to allow it)")

    def daemon(repo):
        """igorlm.service for the tree at `repo`, run by the tree's venv interpreter."""
        python = os.path.join(repo, ".venv", "Scripts", "python.exe")
        return [TaskUnit(sc.daemon_unit(), hostservices.daemon_spec(repo, python),
                         *_supervisor(repo))]

    def balancer(repo):
        """igorlm-balancer.service for the tree at `repo`, run by system_python()."""
        return [TaskUnit(sc.balancer_unit(),
                         hostservices.balancer_spec(repo, system_python()), *_supervisor(repo))]

    def report(repo):
        """The report refresh for the tree at `repo`: one task that repeats. OSError when
        nothing can run igorlmctl here (no Git Bash)."""
        program = ctl_argv(repo)
        if program is None:
            raise OSError(f"nothing runs igorlmctl here: {hosttools.BASH_FIX}")
        return [TaskUnit(report_unit(), hostservices.report_spec(repo, program),
                         *_supervisor(repo))]

    def report_enable(units):
        """Nothing more to switch on: a registered timer task starts ticking by itself.
        The lines to print, as (level, text)."""
        unit = units[0].unit
        return [("ok", f"report task registered: first run in a minute, then every 15 "
                       f"minutes ({log_hint(unit)})")]

    def report_what(units, refresh):
        """How the step names what it is about to write."""
        how = "not registered again as enabled: --refresh" if refresh else \
            "it runs every 15 minutes while you are logged on"
        return f"register {units[0].where} ({how})"

    def ctl_argv(repo):
        """The argument vector that runs igorlmctl of the tree at `repo`: the script, in
        Git for Windows' bash. None when there is no such bash (hosttools.BASH_FIX)."""
        shell = hosttools.bash()
        return [shell, os.path.join(repo, "bin", "igorlmctl")] if shell else None

    def _launcher_text(target):
        """The .cmd launcher for `target` (a tree's bin\\igorlmctl), or None when nothing
        runs that script here."""
        shell = hosttools.bash()
        if not shell:
            return None
        return (f"@rem {LAUNCHER_NOTE}\n@rem {TARGET_MARK}{target}\n"
                f'@"{shell}" "{target}" %*\n')

    def _twin(path):
        """The `sh` twin of the launcher `path`: the same name without .cmd."""
        return os.path.splitext(path)[0]

    def _twin_text(target):
        return (f"#!/bin/sh\n# {LAUNCHER_NOTE}\n# {TARGET_MARK}{target}\n"
                f'exec "{hosttools.slashed(target)}" "$@"\n')

    def link_text(path):
        """What the launcher `path` stands for (its TARGET_MARK line), or None when `path`
        is no launcher of IgorLM's: missing, or any other file."""
        for line in _read(path).splitlines()[:4]:
            mark = line.find(TARGET_MARK)
            if mark >= 0:
                return line[mark + len(TARGET_MARK):].strip() or None
        return None

    def link_points_at(path, target, resolve=False):
        """Whether the launcher `path` is exactly the one this system writes for `target`
        (`resolve` is a symbolic link's question and is not read)."""
        return _read(path).replace("\r\n", "\n") == _launcher_text(target)

    def link_resolved(path):
        """The file the launcher `path` stands for, links resolved; "" when it is none."""
        text = link_text(path)
        return os.path.realpath(text) if text else ""

    def link_write(path, target):
        """Write the launcher `path` for `target`, and its `sh` twin unless a file that is
        not IgorLM's stands there. OSError."""
        text = _launcher_text(target)
        if text is None:
            raise OSError(f"nothing runs igorlmctl here: {hosttools.BASH_FIX}")
        _write(path, text, newline="\r\n")
        twin = _twin(path)
        if not os.path.lexists(twin) or link_text(twin) is not None:
            _write(twin, _twin_text(target))

    def claims(tree):
        """The unit whose installed definition still runs the tree `tree`, or None."""
        for unit in (sc.daemon_unit(), sc.balancer_unit()):
            try:
                text, _error = hostservices.definition(unit)
                task = hostservices.parse_task(text) if text is not None else None
            except ValueError:
                task = None
            if task is not None and points_into(" ".join((task.command, task.arguments, task.cwd)),
                                          tree):
                return unit
        return None

    def on_path(directory, env=None):
        """Whether `directory` is one of PATH's folders."""
        env = os.environ if env is None else env
        want = os.path.normcase(os.path.normpath(directory))
        return any(os.path.normcase(os.path.normpath(os.path.expandvars(p))) == want
                   for p in (env.get("PATH") or "").split(os.pathsep) if p)

    def path_advice():
        """How the user puts ~/.local/bin on PATH (never done for them)."""
        return ("add it in PowerShell: [Environment]::SetEnvironmentVariable('Path', "
                "[Environment]::GetEnvironmentVariable('Path','User') + "
                "\";$env:USERPROFILE\\.local\\bin\", 'User') (then open a new terminal)")

    def desktop_session():
        """Whether this process runs in a desktop session (hostsession.desktop())."""
        return hostsession.desktop()[0]

    DESKTOP_NO_TIMER = ("desktop host: no report task (the dashboard's Refresh covers it; "
                        "IGORLM_REPORT_TIMER=on installs it anyway)")

    def enable_ansi():
        """Make this console draw ANSI colours (classic consoles do not until asked)."""
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetStdHandle.restype = wintypes.HANDLE
            k32.GetConsoleMode.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
            k32.SetConsoleMode.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            handle, mode = k32.GetStdHandle(-11), wintypes.DWORD()
            if k32.GetConsoleMode(handle, ctypes.byref(mode)):
                k32.SetConsoleMode(handle, mode.value | 0x0004)   # virtual terminal processing
        except (OSError, AttributeError):
            pass

    # ---- the Start Menu shortcut: IShellLinkW and IPersistFile through ctypes --------------
    _CLSID_SHELL_LINK = "{00021401-0000-0000-C000-000000000046}"
    _IID_SHELL_LINK = "{000214F9-0000-0000-C000-000000000046}"
    _IID_PERSIST_FILE = "{0000010B-0000-0000-C000-000000000046}"
    _TEXT = 1024                 # characters read back per field
    # Slots of the two interfaces' method tables (shobjidl_core.h, objidl.h).
    _RELEASE, _QUERY = 2, 0
    _GET_PATH, _SET_PATH = 3, 20
    _GET_DESCRIPTION, _SET_DESCRIPTION = 6, 7
    _GET_CWD, _SET_CWD = 8, 9
    _GET_ARGS, _SET_ARGS = 10, 11
    _GET_ICON, _SET_ICON = 16, 17
    _LOAD, _SAVE = 5, 6

    class _Guid(ctypes.Structure):
        _fields_ = (("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD),
                    ("d", ctypes.c_ubyte * 8))

    def _guid(text):
        found = _Guid()
        ctypes.WinDLL("ole32").CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(found))
        return found

    def _call(obj, slot, *args):
        """Call method `slot` of the COM object `obj`; OSError for a failed HRESULT."""
        table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        types = [ctypes.c_void_p] + [type(a) for a in args]
        result = ctypes.WINFUNCTYPE(ctypes.c_long, *types)(table[slot])(obj, *args)
        if result < 0:
            raise OSError(f"the shell refused the shortcut (HRESULT {result & 0xFFFFFFFF:#010x})")
        return result

    class _Link:
        """One IShellLinkW with its IPersistFile, released on exit."""

        def __enter__(self):
            ole = ctypes.WinDLL("ole32")
            ole.CoInitialize(None)
            ole.CoCreateInstance.argtypes = (
                ctypes.POINTER(_Guid), ctypes.c_void_p, wintypes.DWORD,
                ctypes.POINTER(_Guid), ctypes.POINTER(ctypes.c_void_p))
            ole.CoCreateInstance.restype = ctypes.c_long
            self.link, self.file = ctypes.c_void_p(), ctypes.c_void_p()
            made = ole.CoCreateInstance(ctypes.byref(_guid(_CLSID_SHELL_LINK)), None, 1,
                                        ctypes.byref(_guid(_IID_SHELL_LINK)),
                                        ctypes.byref(self.link))
            if made < 0 or not self.link:
                raise OSError("the shell's shortcut object could not be made (HRESULT "
                              f"{made & 0xFFFFFFFF:#010x})")
            try:
                iid = _guid(_IID_PERSIST_FILE)
                _call(self.link, _QUERY, ctypes.pointer(iid), ctypes.pointer(self.file))
            except OSError:
                _call(self.link, _RELEASE)
                raise
            return self

        def __exit__(self, *exc):
            for obj in (self.file, self.link):
                if obj:
                    _call(obj, _RELEASE)

        def text(self, slot, *more):
            buffer = ctypes.create_unicode_buffer(_TEXT)
            _call(self.link, slot, buffer, ctypes.c_int(_TEXT), *more)
            return buffer.value

    def _entry_write(path, want):
        target, arguments, cwd, icon, description = want
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with _Link() as shell:
            for slot, value in ((_SET_PATH, target), (_SET_ARGS, arguments), (_SET_CWD, cwd),
                                (_SET_DESCRIPTION, description)):
                _call(shell.link, slot, ctypes.c_wchar_p(value))
            _call(shell.link, _SET_ICON, ctypes.c_wchar_p(icon), ctypes.c_int(0))
            _call(shell.file, _SAVE, ctypes.c_wchar_p(path), wintypes.BOOL(True))

    def _entry_read(path):
        """(target, arguments, working directory, icon, description) of the shortcut
        `path`, or None when it cannot be read as one."""
        try:
            with _Link() as shell:
                _call(shell.file, _LOAD, ctypes.c_wchar_p(path), wintypes.DWORD(0))
                index = ctypes.c_int()
                return (shell.text(_GET_PATH, ctypes.c_void_p(), wintypes.DWORD(4)),
                        shell.text(_GET_ARGS), shell.text(_GET_CWD),
                        shell.text(_GET_ICON, ctypes.pointer(index)),
                        shell.text(_GET_DESCRIPTION))
        except OSError:
            return None

    def _entry_into(path, repo):
        found = _entry_read(path)
        return found is not None and points_into(found[2] + os.sep + " " + found[1], repo)

    def _entry_shows(path):
        found = _entry_read(path)
        if found is None:
            return []
        return [f"Exec={found[0]} {found[1]}".rstrip() + f" (in {found[2]})", f"Icon={found[3]}"]

    def app_launcher(repo):
        """The Start Menu shortcut that opens IgorLM from the tree at `repo`."""
        roaming = os.environ.get("APPDATA") or os.path.join(home(), "AppData", "Roaming")
        path = os.path.join(roaming, "Microsoft", "Windows", "Start Menu", "Programs",
                            "IgorLM.lnk")
        want = (supervise.windowless(system_python()), "-X utf8 -m igorlm.launch", repo,
                os.path.join(repo, "assets", "igorlm.ico"),
                "IgorLM dashboard: local-LLM offload for Claude Code")
        return AppEntry(path, "Start Menu entry", "", want, repo)

    def app_refresh(path):
        """Nothing: the Start Menu reads its folder itself."""
else:
    LAUNCHER = "install.sh"
    CTL_NAME = "igorlmctl"
    LINK_WORD, LINK_DO, LINK_DID = "symlink", "symlink", "symlinked"
    NOT_A_LINK = "it is not a symlink"
    LAUNCHER_SHOWN = "./install.sh"
    WRITES_NEED_MANAGER = False     # a unit is a file: the manager is asked afterwards
    RELOAD_OK = "systemd re-read the unit files (the units are started by the updater)"
    RELOAD_SKIPPED = ("IGORLM_SKIP_SERVICES=1 — systemd was not asked to re-read the unit "
                      "files")
    RELOAD_FAILED = ("systemctl --user daemon-reload failed: the new unit files are not "
                     "loaded yet")
    LEGACY_TRAY = True
    PORT_HINT = "ss -ltnp | grep {port}"
    SESSION_OK = "systemd user session"
    SESSION_CLAUDE_ONLY = "no systemd --user session (not needed for --claude-only)"
    SESSION_REFRESH = "no systemd --user session: --refresh writes the unit files only"
    SESSION_MISSING = ("systemd --user session (log in graphically, or: loginctl "
                       "enable-linger $USER)")
    START_NOW = "enable --now"
    NOT_STARTED = "not started here: --refresh"

    def launcher_argv(root):
        """The argument vector that runs the installer of the tree at `root`."""
        return [os.path.join(root, LAUNCHER)]

    def system_python():
        """The interpreter IgorLM's programs outside the venv run on: /usr/bin/python3, the
        one systemd/igorlm-balancer.service names (IGORLM_BALANCER_PYTHON: tests)."""
        return os.environ.get(BALANCER_PYTHON_ENV) or "/usr/bin/python3"

    def log_hint(unit):
        """Where the unit's output is read."""
        return f"journalctl --user -u {_stem(unit)}"

    def down_hints(unit, port=None):
        """Where to look when the unit did not come up: its journal, then who holds its
        port (or the unit's status)."""
        second = PORT_HINT.format(port=port) if port else \
            f"systemctl --user status {_stem(unit)}"
        return f"{log_hint(unit)}; {second}"

    def shell_prerequisite():
        """None: bash is part of a Linux system and has never been a named prerequisite."""
        return None

    def report_masked(units):
        """The line for a report refresh the user masked themselves."""
        folder = os.path.dirname(units[-1].where)
        return (f"report refresh timer masked by you ({folder}) — left alone (systemctl "
                f"--user unmask {units[-1].unit} to allow it)")

    def _units(repo, unit, names):
        """One FileUnit per template name; the first is installed under the unit's own
        name, the others under its stem and their own suffix."""
        out = []
        for name in names:
            installed = _stem(unit) + os.path.splitext(name)[1]
            out.append(FileUnit(unit if installed == unit else installed, installed,
                                template(repo, name).replace(TEMPLATE_ROOT, repo)))
        return out

    def daemon(repo):
        """igorlm.service for the tree at `repo`."""
        return _units(repo, sc.daemon_unit(), ("igorlm.service",))

    def balancer(repo):
        """igorlm-balancer.service for the tree at `repo`."""
        return _units(repo, sc.balancer_unit(), ("igorlm-balancer.service",))

    def report(repo):
        """The report refresh for the tree at `repo`: the service, then its timer."""
        return _units(repo, report_unit(), ("igorlm-report.service", "igorlm-report.timer"))

    def report_enable(units):
        """`enable --now` the timer and queue one catch-up run (--no-block: the run is a
        cold index build after an update that changed the indexed code, and the installer
        must not wait for it). The lines to print, as (level, text)."""
        service, timer = units[0].unit, units[-1].unit
        sc.reload_units()
        if not sc.enable_now(timer).ok:
            return [("todo", "could not enable the report timer — try: systemctl --user "
                             f"enable --now {timer}")]
        lines = [("ok", f"report timer enabled (systemctl --user list-timers {timer})")]
        if sc.start_queued(service).ok:
            lines.append(("ok", f"started one catch-up run (journalctl --user -u {service})"))
        return lines

    def report_what(units, refresh):
        """How the step names what it is about to write."""
        how = " (not enabled or started here: --refresh)" if refresh else \
            ", enable --now the timer and start one catch-up run"
        return "write " + " + ".join(unit.where for unit in units) + how

    def ctl_argv(repo):
        """The argument vector that runs igorlmctl of the tree at `repo`: the script."""
        return [os.path.join(repo, "bin", "igorlmctl")]

    def link_text(path):
        """What the symbolic link `path` names (its own text), or None when `path` is no
        symbolic link."""
        try:
            return os.readlink(path)
        except OSError:
            return None

    def link_points_at(path, target, resolve=False):
        """Whether the link `path` names `target`: by its own text, or with `resolve` by
        the file it leads to in the end (a checkout linked through a symlinked parent)."""
        return (os.path.realpath(path) if resolve else link_text(path)) == target

    def link_resolved(path):
        """The file the link `path` leads to in the end, as far as it exists; "" when a
        folder on the way is missing (`readlink -f`)."""
        found = os.path.realpath(path)
        return found if os.path.isdir(os.path.dirname(found)) else ""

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
            if not line.startswith(("ExecStart=", "WorkingDirectory=")):
                continue
            for word in line.partition("=")[2].split():
                if word[:1] in "-@+!":                   # systemd's ExecStart prefixes
                    word = word[1:]
                if not word.startswith("/"):
                    continue
                # An interpreter link such as .venv/bin/python resolves out of the tree; its
                # parent directory still says where it lives.
                for spelling in (word, os.path.dirname(word)):
                    if (os.path.realpath(spelling) + "/").startswith(tree + "/"):
                        return True
        return False

    def claims(tree):
        """The unit file (or drop-in), named relative to the unit directory, that still runs
        the tree `tree`; None when none does."""
        folder = os.path.join(home(), ".config", "systemd", "user")
        for unit in (sc.daemon_unit(), sc.balancer_unit()):
            drop_ins = os.path.join(folder, unit + ".d")
            try:
                extra = sorted(n for n in os.listdir(drop_ins) if n.endswith(".conf"))
            except OSError:
                extra = []
            for rel in [unit] + [os.path.join(unit + ".d", n) for n in extra]:
                path = os.path.join(folder, rel)
                if os.path.isfile(path) and _unit_names_tree(path, tree):
                    return rel
        return None

    def on_path(directory, env=None):
        """Whether `directory` is one of PATH's folders, as text."""
        env = os.environ if env is None else env
        return directory in (env.get("PATH") or "").split(os.pathsep)

    def path_advice():
        """How the user puts ~/.local/bin on PATH (never done for them)."""
        return ("add it: echo 'export PATH=\"$HOME/.local/bin:$PATH\"' >> ~/.bashrc (then "
                "restart your shell)")

    def desktop_session():
        """None: Linux keeps no such fact for a process; the environment decides."""
        return None

    DESKTOP_NO_TIMER = ("desktop host: no timer (the dashboard's Refresh covers it; "
                        "IGORLM_REPORT_TIMER=on installs it anyway)")

    def enable_ansi():
        """Nothing: a Linux terminal draws ANSI colours."""

    def _entry_write(path, want):
        _write(path, want + "\n")

    def _entry_read(path):
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read().rstrip("\n")
        except OSError:
            return None

    def _entry_into(path, repo):
        return (repo + "/") in _read(path)

    def _entry_shows(path):
        return [line for line in _read(path).splitlines()
                if line.startswith(("Exec=", "Icon="))]

    def app_launcher(repo):
        """The app-grid entry that opens IgorLM from the tree at `repo`, rendered from
        assets/igorlm.desktop.in: the one template, which `igorlmctl launcher` renders the
        same way (the "up to date" check compares text, so two copies drifted)."""
        path = os.path.join(home(), ".local", "share", "applications", "igorlm.desktop")
        source = os.path.join(repo, "assets", "igorlm.desktop.in")
        want = _read(source).replace(TEMPLATE_ROOT, repo).rstrip("\n")
        problem = "" if want else (f"app-grid launcher template missing ({source}): git -C "
                                   f"{repo} checkout -- assets")
        return AppEntry(path, "app-grid launcher", problem, want, repo)

    def app_refresh(path):
        """Tell the desktop its entries changed, where it has the tool for that."""
        tool = hosttools.on_path("update-desktop-database")
        if tool:
            subprocess.run([tool, os.path.dirname(path)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


EXECUTABLE_BITS = hostfiles.MODES_ENFORCED    # whether a script starts by its execute bit
