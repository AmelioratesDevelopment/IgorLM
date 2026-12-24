r"""What an install of IgorLM puts on this system, and how: the installer's host half.

igorlm/installer.py is ONE installer for Linux and Windows. Every step that differs between
the two asks the host layer, and each name below has one contract and two mechanisms. What
starts IgorLM from outside its tree (the launchers, the `igorlmctl` link on PATH, the
desktop's app entry) is igorlm/hostos/launchers.py; this module holds the rest:

  system_python()     the interpreter IgorLM's programs outside the venv run on (the
                      balancer's service)
  SESSION_*           how the step-1 lines name the service manager's user session
  shell_prerequisite()   the bash IgorLM's scripts need, where it is a separate install
  daemon(repo), balancer(repo), report(repo)
                      the installed definition of each service, as a list of Unit objects
                      (the report refresh is two unit files on Linux, one task on Windows)
  report_enable(units), report_what(units, refresh), report_masked(units)
                      switching the report refresh on, and its lines
  down_hints(unit, port)   where to look when a unit did not come up
  points_into(text, root)  whether a text names something inside the tree `root`
  entry_current(), entry_foreign(), entry_shows()
                      the installer's three questions about the installed app entry
  on_path(directory), path_advice()
                      whether ~/.local/bin is on PATH, and how the user puts it there
  PATH_SETTABLE, user_path_has(directory), put_on_path(directory), take_off_path(directory)
                      whether this system keeps a PATH of the user's own that a program can
                      add to, whether it lists `directory`, adding it (asked first) and
                      taking it out again (a clean uninstall)
  ENTRY_NAME          what the app entry is called here: "app-grid launcher" (a .desktop
                      file) on Linux, "Start Menu entry" (a shortcut) on Windows
  LEGACY_TRAY         whether this system ever had the legacy tray (step 8a)
  LINK_WORD, LINK_DO, LINK_DID
                      what the `igorlmctl` entry on PATH is called, the verb for making it,
                      and that verb's past
  EXECUTABLE_BITS     whether a script starts by its execute bit
  enable_ansi()       make this console draw the installer's colours
  vendor_line(text)   the argument vector that runs `text`, a vendor's one-line "paste this
                      to install" command, in the shell such lines are written for here:
                      bash on Linux (`curl ... | bash`), PowerShell on Windows
                      (`irm ... | iex`)
  vendor_env(env)     the environment such a line is run in

Services. A unit is a file in ~/.config/systemd/user on Linux and a per-user scheduled task
on Windows (igorlm/hostos/services.py). Both are made from the same systemd/*.service text,
so a change of a unit file changes both. A Unit answers the installer's questions the same
way on each: is it installed, does it point into this tree, is it exactly what this tree
would write, what does it run (for a collision message), and write it. "Points into this
tree" is the root followed by a separator, as text: a sibling whose name starts with the
root's (IgorLM-other beside IgorLM) is another tree. The unit names are service_control's
(IGORLM_DAEMON_UNIT, IGORLM_BALANCER_UNIT), and IGORLM_REPORT_UNIT names the report timer,
so a test can install units that are not the user's.

Writing a unit. On Linux a unit is a file and the manager is asked afterwards (reload,
enable, restart), so the file can be written where no manager runs. On Windows the task IS
the definition and registering it is a call to Task Scheduler, whose names are per user
whatever the home directory: WRITES_NEED_MANAGER says so, and the installer registers
nothing under IGORLM_SKIP_SERVICES=1.

The user's PATH. Windows keeps each user's own PATH as a value in the registry
(HKEY_CURRENT_USER\Environment), which installers add to and every program started afterwards
gets: put_on_path() appends the folder there, keeping the value's kind and every character of
what it held (a REG_EXPAND_SZ keeps its %VARIABLES%), and tells running programs the
environment changed. The installer asks before it calls it. Linux has no such setting: PATH
is built by the shell's start files, which are the user's own text and are never edited
(Ubuntu's ~/.profile adds ~/.local/bin at the next login once the folder exists), so there
PATH_SETTABLE is False and path_advice() is the line that tells the user how.

A vendor's line in Windows PowerShell. Started from PowerShell 7, or from anything PowerShell
7 started, Windows PowerShell inherits a PSModulePath that names PowerShell 7's modules and
then cannot load its own (measured 2026-12-24: Get-FileHash failed, and LM Studio's installer
skipped its checksum verification for that reason). vendor_env() leaves the variable out, so
Windows PowerShell works out its own.

Stdlib only (ctypes on Windows): the installer runs on the system Python, before the venv.
"""
import dataclasses
import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import time

from igorlm import service_control as sc
from igorlm.hostos import WINDOWS
from igorlm.hostos import files as hostfiles
from igorlm.hostos import launchers
from igorlm.hostos import services as hostservices
from igorlm.hostos import supervise
from igorlm.hostos import tools as hosttools

REPORT_UNIT_ENV = "IGORLM_REPORT_UNIT"
REPORT_TIMER = "igorlm-report.timer"
BALANCER_PYTHON_ENV = "IGORLM_BALANCER_PYTHON"
TEMPLATE_ROOT = launchers.TEMPLATE_ROOT       # a unit template's placeholder for the tree
CTL_SCRIPT = ("bin", "igorlmctl")
EXECUTABLE_BITS = hostfiles.MODES_ENFORCED    # whether a script starts by its execute bit
NOT_STARTED = "not started here: --refresh"


home = launchers.home                    # the user's home directory (the profile on Windows)
points_into = launchers.points_into      # whether a text names something inside a tree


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


def ctl_argv(repo):
    """The argument vector that runs igorlmctl of the tree at `repo`
    (launchers.script_argv), or None when it cannot be started here."""
    return launchers.script_argv(os.path.join(repo, *CTL_SCRIPT))


class FileUnit:
    """A systemd user unit: the file ~/.config/systemd/user/<name>."""

    def __init__(self, unit, name, want):
        self.unit, self.name = unit, name
        self.where = sc.unit_path(name, home()) or name
        self._want = want.rstrip("\n")

    def exists(self):
        """Whether the unit file is there."""
        return os.path.isfile(self.where)

    def foreign(self, repo):
        """Whether a unit file is there that does not point into the tree `repo`."""
        return self.exists() and not points_into(_read(self.where), repo)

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
        os.makedirs(os.path.dirname(self.where), exist_ok=True)
        with open(self.where, "w", encoding="utf-8", newline="\n") as f:
            f.write(self._want + "\n")

    def masked(self):
        """Whether the user masked the unit (`systemctl --user mask`)."""
        return sc.masked(self.where)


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

    def _wanted(self):
        return hostservices.parse_task(hostservices.task_xml(
            self._spec, python=self._python, script=self._script))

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
        want = self._wanted()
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


if WINDOWS:
    import ctypes
    from ctypes import wintypes

    ENTRY_NAME = "Start Menu entry"
    LEGACY_TRAY = False
    LINK_WORD, LINK_DO, LINK_DID = "launcher", "write the launcher", "wrote the launcher"
    WRITES_NEED_MANAGER = True      # a unit is a task: writing one is a call to the manager
    PORT_HINT = "netstat -ano | findstr :{port}"
    SESSION_OK = "Task Scheduler (per-user tasks)"
    SESSION_CLAUDE_ONLY = "no Task Scheduler (not needed for --claude-only)"
    SESSION_REFRESH = "no Task Scheduler: --refresh cannot register the tasks again"
    SESSION_MISSING = ("Task Scheduler (schtasks.exe was not found on PATH; it is part of "
                       "Windows, in %SystemRoot%\\System32)")
    START_NOW = "start it now and at every logon"
    RELOAD_OK = "the tasks are registered again (the units are started by the updater)"
    RELOAD_SKIPPED = "IGORLM_SKIP_SERVICES=1 — Task Scheduler was not asked anything"
    RELOAD_FAILED = "Task Scheduler did not take the tasks"
    DESKTOP_NO_TIMER = ("desktop host: no report task (the dashboard's Refresh covers it; "
                        "IGORLM_REPORT_TIMER=on installs it anyway)")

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
        separate install here (the daemon's run_and_digest tool runs its scripts in it, and
        Claude Code's own Bash tool is the same bash)."""
        found = hosttools.bash()
        if found:
            return True, f"Git Bash ({found})"
        return False, f"Git Bash — run_and_digest and Claude Code need it: {hosttools.BASH_FIX}"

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
        nothing can run igorlmctl here."""
        program = ctl_argv(repo)
        if program is None:
            raise OSError(f"nothing runs igorlmctl here: {hosttools.BASH_FIX}")
        return [TaskUnit(report_unit(), hostservices.report_spec(repo, program),
                         *_supervisor(repo))]

    def report_enable(units):
        """Nothing more to switch on: a registered timer task starts ticking by itself.
        The lines to print, as (level, text)."""
        return [("ok", f"report task registered: first run in a minute, then every 15 "
                       f"minutes ({log_hint(units[0].unit)})")]

    def report_what(units, refresh):
        """How the step names what it is about to write."""
        how = "its start at logon is left as it is: --refresh" if refresh else \
            "it runs every 15 minutes while you are logged on"
        return f"register {units[0].where} ({how})"

    def report_masked(units):
        """The line for a report refresh the user switched off themselves."""
        return (f"report refresh task disabled by you ({units[0].where}) — left alone "
                "(enable it in Task Scheduler to allow it)")

    def on_path(directory, env=None):
        """Whether `directory` is one of PATH's folders."""
        env = os.environ if env is None else env
        want = os.path.normcase(os.path.normpath(directory))
        return any(os.path.normcase(os.path.normpath(os.path.expandvars(p))) == want
                   for p in (env.get("PATH") or "").split(os.pathsep) if p)

    PATH_SETTABLE = True
    # Under HKEY_CURRENT_USER: the user's own variables. IGORLM_PATH_KEY names another key,
    # so that a test's "user PATH" is never the user's.
    PATH_KEY = os.environ.get("IGORLM_PATH_KEY") or "Environment"
    _REAL_PATH_KEY = "Environment"

    def _same_folder(entry, directory):
        spelled = os.path.normcase(os.path.normpath(os.path.expandvars(entry)))
        return spelled == os.path.normcase(os.path.normpath(directory))

    def _user_path(key):
        """(the user's own PATH text, its registry kind); ("", REG_EXPAND_SZ) when unset."""
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as handle:
                value, kind = winreg.QueryValueEx(handle, "Path")
        except OSError:
            return "", winreg.REG_EXPAND_SZ
        return (value, kind) if isinstance(value, str) else ("", winreg.REG_EXPAND_SZ)

    def user_path_has(directory, key=PATH_KEY):
        """Whether the user's own PATH, what a program started from now on gets, lists
        `directory` (however it is spelled there: %USERPROFILE%, case, slashes)."""
        return any(_same_folder(e, directory) for e in _user_path(key)[0].split(";") if e)

    def put_on_path(directory, key=PATH_KEY):
        """Append `directory` to the user's own PATH unless it is listed: True when it is
        there afterwards. What the value held stays, character for character, and so does its
        kind. Running programs are told the environment changed (a terminal already open
        keeps the PATH it started with). No administrator is needed. `key` is for tests."""
        import winreg
        if user_path_has(directory, key):
            return True
        value, kind = _user_path(key)
        if kind not in (winreg.REG_SZ, winreg.REG_EXPAND_SZ):
            kind = winreg.REG_EXPAND_SZ
        new = value + ("" if not value or value.endswith(";") else ";") + directory
        try:
            with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key, 0,
                                    winreg.KEY_SET_VALUE) as handle:
                winreg.SetValueEx(handle, "Path", 0, kind, new)
        except OSError:
            return False
        if key == _REAL_PATH_KEY:
            with contextlib.suppress(Exception):       # the value is written either way
                import ctypes
                reached = ctypes.c_size_t()
                # HWND_BROADCAST, WM_SETTINGCHANGE, SMTO_ABORTIFHUNG, one second a window
                ctypes.windll.user32.SendMessageTimeoutW(
                    0xFFFF, 0x001A, 0, "Environment", 0x0002, 1000, ctypes.byref(reached))
        return True

    def take_off_path(directory, key=PATH_KEY):
        """Take `directory` out of the user's own PATH, under whatever spelling it is listed:
        True when it is not there afterwards. Every other entry stays as it is spelled, and
        so does the value's kind. `key` is for tests."""
        import winreg
        value, kind = _user_path(key)
        entries = value.split(";")
        kept = [e for e in entries if not (e and _same_folder(e, directory))]
        if len(kept) == len(entries):
            return True
        try:
            with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key, 0,
                                    winreg.KEY_SET_VALUE) as handle:
                winreg.SetValueEx(handle, "Path", 0, kind, ";".join(kept))
        except OSError:
            return False
        if key == _REAL_PATH_KEY:
            with contextlib.suppress(Exception):
                import ctypes
                reached = ctypes.c_size_t()
                ctypes.windll.user32.SendMessageTimeoutW(
                    0xFFFF, 0x001A, 0, "Environment", 0x0002, 1000, ctypes.byref(reached))
        return True

    def vendor_env(env=None):
        """`env` (default: this process's) without PSModulePath: see the module's text."""
        env = os.environ if env is None else env
        return {k: v for k, v in env.items() if k.upper() != "PSMODULEPATH"}

    def vendor_line(text):
        """Run `text` in Windows PowerShell, which every Windows has (a line written for
        PowerShell runs in PowerShell 7 too, but that one is a separate install)."""
        shell = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32",
                             "WindowsPowerShell", "v1.0", "powershell.exe")
        return [shell if os.path.isfile(shell) else "powershell", "-NoProfile",
                "-ExecutionPolicy", "Bypass", "-Command", text]

    def path_advice():
        """How the user puts ~/.local/bin on PATH (never done for them)."""
        return ("add it in PowerShell: [Environment]::SetEnvironmentVariable('Path', "
                "[Environment]::GetEnvironmentVariable('Path','User') + "
                "\";$env:USERPROFILE\\.local\\bin\", 'User') (then open a new terminal)")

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

    def _remove_folder(folder, tries=20, pause_s=0.05):
        """Remove the temporary folder `folder` and what is in it. Something else on the
        machine (a virus scanner, the shell's own indexer) may hold a file that was just
        written for a moment, so a refused removal is tried again for a second; the answer
        the caller computed never depends on it."""
        for _ in range(tries):
            shutil.rmtree(folder, ignore_errors=True)
            if not os.path.lexists(folder):
                return
            time.sleep(pause_s)

    def entry_current(path, template_text, repo):
        """Whether the shortcut at `path` is what launchers.write_entry() writes for the
        tree `repo` from this template: the wanted one is written into a temporary folder,
        read back and compared (what a shortcut holds is the shell's business, so the shell
        answers). Nothing is written beside the entry: a dry run asks this too."""
        have = launchers.read_entry(path)
        if have is None:
            return False
        folder = tempfile.mkdtemp(prefix="igorlm-entry-")
        try:
            probe = os.path.join(folder, os.path.basename(path))
            launchers.write_entry(probe, template_text, repo)
            want = launchers.read_entry(probe)
        except OSError:
            want = None
        finally:
            _remove_folder(folder)
        keys = ("comment", "exec", "cwd", "icon")
        return want is not None and [have[k] for k in keys] == [want[k] for k in keys]

    def entry_foreign(path, repo):
        """Whether a shortcut is there that starts nothing inside the tree `repo` (it runs
        in another folder, and names no file of this tree)."""
        found = launchers.read_entry(path)
        if found is None:
            return os.path.isfile(path)
        words = [found["cwd"] + os.sep, *found["exec"], found["icon"]]
        return not any(points_into(word, repo) for word in words)

    def entry_shows(path):
        """What the installed shortcut starts, in a desktop entry's words."""
        found = launchers.read_entry(path)
        if found is None:
            return []
        return ["Exec=" + subprocess.list2cmdline(found["exec"]) + f" (in {found['cwd']})",
                f"Icon={found['icon']}"]
else:
    ENTRY_NAME = "app-grid launcher"
    LEGACY_TRAY = True
    LINK_WORD, LINK_DO, LINK_DID = "symlink", "symlink", "symlinked"
    WRITES_NEED_MANAGER = False     # a unit is a file: the manager is asked afterwards
    PORT_HINT = "ss -ltnp | grep {port}"
    SESSION_OK = "systemd user session"
    SESSION_CLAUDE_ONLY = "no systemd --user session (not needed for --claude-only)"
    SESSION_REFRESH = "no systemd --user session: --refresh writes the unit files only"
    SESSION_MISSING = ("systemd --user session (log in graphically, or: loginctl "
                       "enable-linger $USER)")
    START_NOW = "enable --now"
    RELOAD_OK = "systemd re-read the unit files (the units are started by the updater)"
    RELOAD_SKIPPED = ("IGORLM_SKIP_SERVICES=1 — systemd was not asked to re-read the unit "
                      "files")
    RELOAD_FAILED = ("systemctl --user daemon-reload failed: the new unit files are not "
                     "loaded yet")
    DESKTOP_NO_TIMER = ("desktop host: no timer (the dashboard's Refresh covers it; "
                        "IGORLM_REPORT_TIMER=on installs it anyway)")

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

    def _units(repo, unit, names):
        """One FileUnit per template name: each is installed under the unit's stem and the
        template's own suffix (igorlm-report.timer's service is igorlm-report.service)."""
        out = []
        for name in names:
            installed = _stem(unit) + os.path.splitext(name)[1]
            out.append(FileUnit(installed, installed,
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

    def report_masked(units):
        """The line for a report refresh the user masked themselves."""
        folder = os.path.dirname(units[-1].where)
        return (f"report refresh timer masked by you ({folder}) — left alone "
                f"({sc.unmask_text(units[-1].unit)} to allow it)")

    def on_path(directory, env=None):
        """Whether `directory` is one of PATH's folders, as text."""
        env = os.environ if env is None else env
        return directory in (env.get("PATH") or "").split(os.pathsep)

    PATH_SETTABLE = False

    def user_path_has(directory, key=None):
        """False: this system keeps no PATH setting of the user's own."""
        return False

    def put_on_path(directory, key=None):
        """False: nothing is written (a shell's start file is the user's own text)."""
        return False

    def take_off_path(directory, key=None):
        """True: there is no setting it could be in."""
        return True

    def vendor_env(env=None):
        """`env` (default: this process's), as it is."""
        return dict(os.environ if env is None else env)

    def vendor_line(text):
        """Run `text` in bash."""
        return ["bash", "-c", text]

    def path_advice():
        """How the user puts ~/.local/bin on PATH (never done for them)."""
        return ("add it: echo 'export PATH=\"$HOME/.local/bin:$PATH\"' >> ~/.bashrc (then "
                "restart your shell)")

    def enable_ansi():
        """Nothing: a Linux terminal draws ANSI colours."""

    def entry_current(path, template_text, repo):
        """Whether the desktop entry at `path` is the template's text with the tree `repo`
        filled in (the whole text, trailing line breaks aside: a change of any key of the
        template makes the entry out of date)."""
        want = template_text.replace(TEMPLATE_ROOT, repo).rstrip("\n")
        return os.path.isfile(path) and _read(path).rstrip("\n") == want

    def entry_foreign(path, repo):
        """Whether a desktop entry is there that does not point into the tree `repo`."""
        return os.path.isfile(path) and not points_into(_read(path), repo)

    def entry_shows(path):
        """The installed entry's lines that say what it starts."""
        return [line for line in _read(path).splitlines()
                if line.startswith(("Exec=", "Icon="))]
