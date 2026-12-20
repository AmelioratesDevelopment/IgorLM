"""IgorLM's services under the host's own service manager: systemd on Linux, Task Scheduler
on Windows.

igorlm/service_control.py is the interface every module calls (unit_facts, start,
stop_units, restart_self, is_enabled, run_transient, ...). It has one contract and two
mechanisms behind it:

  Linux     systemd's user manager. service_control.py speaks to it itself, with the
            `systemctl --user` and `systemd-run --user` calls it has always made (that file
            is the one place a systemctl call may be, which tests/test_lmstudio_power.py
            pins).
  Windows   this module: per-user Task Scheduler tasks, no administrator rights.

manager(platform) says which of the two a platform has, and service_control asks it instead
of holding an operating-system test of its own.

What a unit is on Windows. The unit `igorlm.service` is the scheduled task `igorlm` (the
name without its `.service` or `.timer`). Task Scheduler does two things only: it starts the
task at logon when the task's logon trigger is enabled (a unit that is "enabled"), and it
starts it on demand (`schtasks /Run`: start()), in the user's logon environment and outside
the caller's process tree, as systemd starts a unit. Everything else systemd promises a unit
is kept by the program the task runs, igorlm/hostos/supervise.py: Restart=always with its
RestartSec and RestartPreventExitStatus, the control group (a Job Object: a stop ends the
command and everything it started), the bounded stop, the log. This module tells a running
supervisor to stop or restart through its named events, and reads its state file:

  facts(unit)            the task (does it exist, what does it run) and the supervisor's
                         state: active, the main pid, when it started
  main_pid(unit)         the unit's main pid alone, with no schtasks call
  is_main(unit, pid)     whether `pid` is the unit's main process (managed_self()): a
                         small file read and, asked about the caller itself, no snapshot
  start(unit)            `schtasks /Run`, then wait until the supervisor reports the command
                         running; nothing to do when it already runs; a supervisor whose
                         command does not run is seen out first
  stop(unit)             set the supervisor's stop event: queued, returns at once
  restart(unit)          set its restart event (queued); a unit that is down is started
  enabled(unit)          whether the task's logon trigger is enabled
  set_enabled(unit, on)  register the task again with its logon trigger switched: the
                         running service is not touched (measured: Task Scheduler leaves a
                         running instance alone when its task is registered again)
  run_transient(...)     a supervisor of its own for one command, started OUTSIDE the
                         caller's job (CREATE_BREAKAWAY_FROM_JOB), so a stop or restart of
                         the caller's service does not reach it; no task is registered
  transient_status(unit) that run's state; one that has ended reads "not-found", as a
                         `systemd-run --collect` unit does. A run started with
                         collect=False keeps its last state instead (how it ended, its exit
                         code) until the next run of that name, as a unit started without
                         --collect stays readable: LM Studio's launch reads an early death
                         from it
  environment()          the user's logon environment (CreateEnvironmentBlock): what Task
                         Scheduler gives a task, as `systemctl show-environment` is what
                         systemd gives a unit

For the installer: ServiceSpec, task_xml(spec) (the task's XML), register(spec),
unregister(unit), and unit_spec(), which reads a systemd unit file into a ServiceSpec, so
that the Windows task is derived from the same systemd/*.service file the Linux unit is.

Where the state is. <state>/services/ under the user profile (IGORLM_SERVICE_DIR names
another directory, and a supervisor exports it to its command, so everything inside a
service agrees with its supervisor): <unit>.json is the supervisor's state, <unit>.log and
<unit>.log.1 the service's output (journalctl's stand-in; bounded, see supervise.py). That
directory is also part of a supervisor's identity: its events are named for it, so stop(),
restart() and main_pid() reach only the services of the state directory the caller reads.
Task Scheduler's own names are per user whatever the home, exactly as systemd's units are:
start(), enabled(), set_enabled() and register() act on the task of that name.

Stdlib only. The pure parts (the XML, the command line, the unit file reader) run on every
system and are tested on both; the calls that need Task Scheduler answer "unsupported" off
Windows and run nothing.
"""
import collections
import dataclasses
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

from igorlm.hostos import WINDOWS
from igorlm.hostos import procs as hostprocs
from igorlm.hostos import supervise

SYSTEMD, TASK_SCHEDULER = "systemd", "task-scheduler"
SCHTASKS = "schtasks.exe"
DIR_ENV = supervise.DIR_ENV
UNIT_SUFFIXES = (".service", ".timer")
SCHTASKS_TIMEOUT_S = 30.0
START_WAIT_S = 20.0            # start(): how long the supervisor has to report the command
RERUN_AFTER_S = 2.0            # start(): a task run that produced no supervisor is run again
POLL_S = 0.02
QUEUED = "queued"
NOT_RUNNING = "not running"
NOT_FOUND_HRESULT = 0x80070002          # schtasks /HRESULT: no such task
TASK_NS = "http://schemas.microsoft.com/windows/2004/02/mit/task"
AFTER_DELAY_S = 2.0            # After=: how long after logon an ordered unit's task starts
NORMAL_PRIORITY, LOW_PRIORITY = 4, 7    # a task's Priority: normal | below normal (Nice=)
RUNNING_STATES = (supervise.ACTIVE, supervise.ACTIVATING)
TRANSIENT_RUNNING_STATES = (*RUNNING_STATES, supervise.DEACTIVATING)

Facts = collections.namedtuple(
    "Facts", "loaded load_state active state exec_argv started main_pid error",
    defaults=(False, "", False, "", (), None, None, None))
Result = collections.namedtuple("Result", "ok argv message")
Login = collections.namedtuple("Login", "state enabled error", defaults=("", False, None))
Transient = collections.namedtuple(
    "Transient", "loaded load_state active state result exit_status error",
    defaults=(False, "", False, "", "", None, None))
Task = collections.namedtuple("Task", "enabled at_logon command arguments cwd")


@dataclasses.dataclass(frozen=True)
class ServiceSpec:
    """One service as an installer describes it: a unit file's content, in its words.

    Attributes:
        unit: The unit name ("igorlm.service"); the task is named without the suffix.
        argv: The command (ExecStart).
        description: Description=.
        cwd: The working directory (None: Task Scheduler's default).
        at_logon: Start at logon (an enabled unit that is WantedBy=default.target).
        restart: Restart=: "always" or "no" (a oneshot).
        restart_sec: RestartSec=.
        restart_prevent_exit_status: RestartPreventExitStatus=.
        success_exit_status: SuccessExitStatus=.
        timeout_stop_sec: TimeoutStopSec=.
        runtime_max_sec: RuntimeMaxSec= (a oneshot's TimeoutStartSec=), or None.
        after_sec: Seconds after logon at which the task starts (After=: an ordering).
        every_sec: A timer's period (OnUnitActiveSec=), or None for a service.
        low_priority: Nice= above 0: the task runs below normal priority.
    """
    unit: str
    argv: tuple[str, ...]
    description: str = ""
    cwd: str | None = None
    at_logon: bool = True
    restart: str = supervise.ALWAYS
    restart_sec: float = supervise.RESTART_SEC
    restart_prevent_exit_status: tuple[int, ...] = ()
    success_exit_status: tuple[int, ...] = ()
    timeout_stop_sec: float = supervise.TIMEOUT_STOP_SEC
    runtime_max_sec: float | None = None
    after_sec: float = 0.0
    every_sec: float | None = None
    low_priority: bool = False


# ---- which manager, and whether it is here ----------------------------------------------------
def manager(platform=None):
    """The service manager IgorLM's services run under on `platform` (a sys.platform value;
    default: this one): SYSTEMD on Linux, TASK_SCHEDULER on Windows, None anywhere else."""
    platform = sys.platform if platform is None else platform
    if platform.startswith("linux"):
        return SYSTEMD
    if platform.startswith("win"):
        return TASK_SCHEDULER
    return None


def _schtasks_exe():
    return shutil.which(SCHTASKS)


def unsupported_reason(platform=None):
    """Why Task Scheduler cannot be driven here, or None when it can: `platform` must be
    Windows AND this host must be (a Windows answer is never tried from another system,
    even where a schtasks.exe is reachable, as under WSL), with schtasks.exe on PATH."""
    platform = sys.platform if platform is None else platform
    if manager(platform) != TASK_SCHEDULER:
        return f"unsupported: Task Scheduler is the service manager of Windows, not {platform}"
    if not WINDOWS:
        return (f"unsupported: service control on {platform} needs Task Scheduler, and this "
                f"host is {sys.platform}")
    if _schtasks_exe() is None:
        return "schtasks.exe not found on PATH: service control needs Task Scheduler"
    return None


def directory():
    """Where the supervisors' state files and the services' logs are: IGORLM_SERVICE_DIR,
    else ~/.local/state/igorlm/services."""
    return os.environ.get(DIR_ENV) or os.path.join(
        os.path.expanduser("~"), ".local", "state", "igorlm", "services")


def task_name(unit):
    """The scheduled task (and supervisor) name of `unit`: without .service or .timer.
    ValueError for a name that is not a plain one (supervise.key())."""
    name = unit if isinstance(unit, str) else ""
    for suffix in UNIT_SUFFIXES:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    supervise.key(name)
    return name


def log_path(unit):
    """The file a service's output is kept in (its older half is <path>.1)."""
    return supervise.log_path(directory(), task_name(unit))


# ---- pure: a Windows command line ---------------------------------------------------------------
def split_command_line(text):
    """The words of a Windows command line, by the C runtime's rules: the inverse of
    subprocess.list2cmdline, which is how every task's Arguments are written here. Pure."""
    words, word, quoted, started, i = [], [], False, False, 0
    while i < len(text):
        c = text[i]
        if c == "\\":
            run = 0
            while i < len(text) and text[i] == "\\":
                run, i = run + 1, i + 1
            if i < len(text) and text[i] == '"':
                word.append("\\" * (run // 2))
                if run % 2:
                    word.append('"')
                    i += 1
            else:
                word.append("\\" * run)
            started = True
        elif c == '"':
            if quoted and text[i + 1:i + 2] == '"':
                word.append('"')
                i += 1
            else:
                quoted = not quoted
            started = True
            i += 1
        elif c in " \t" and not quoted:
            if started:
                words.append("".join(word))
                word, started = [], False
            i += 1
        else:
            word.append(c)
            started = True
            i += 1
    if started:
        words.append("".join(word))
    return words


# ---- pure: the task's XML -----------------------------------------------------------------------
def _duration(seconds):
    """An XML duration (PT5S, PT15M) for a whole number of seconds."""
    seconds = int(round(seconds))
    if seconds and seconds % 60 == 0:
        return f"PT{seconds // 60}M"
    return f"PT{seconds}S"


def supervisor_line(spec, *, service_dir=None, python=None, script=None):
    """The command a spec's task runs: the supervisor (supervise.command_line()) around
    spec.argv. `python`: the interpreter that runs the supervisor (default: this one's
    windowless sibling); `script`: supervise.py in the tree the installer registers
    (default: this tree's)."""
    if spec.restart not in (supervise.ALWAYS, supervise.NO):
        raise ValueError(f"Restart={spec.restart} is not kept on Windows: use "
                         f"{supervise.ALWAYS} or {supervise.NO}")
    if not spec.argv:
        raise ValueError(f"{spec.unit} has no command")
    return supervise.command_line(
        python or supervise.windowless(sys.executable), task_name(spec.unit),
        service_dir or directory(), list(spec.argv), restart=spec.restart,
        restart_sec=spec.restart_sec, prevent=spec.restart_prevent_exit_status,
        success=spec.success_exit_status, timeout_stop_sec=spec.timeout_stop_sec,
        runtime_max_sec=spec.runtime_max_sec, script=script)


def task_xml(spec, *, user=None, service_dir=None, python=None, script=None):
    """The Task Scheduler XML of `spec` (what `schtasks /Create /XML` registers). Pure.

    The task belongs to `user` (a SID or account name; default: this user), runs with that
    user's ordinary rights only while the user is logged on, and has one logon trigger,
    enabled when spec.at_logon (a timer also has a registration trigger, so that it starts
    ticking when it is installed, and both repeat every spec.every_sec). Task Scheduler's
    own limits are all switched off, because the unit files set none of them: no three-day
    execution limit, no stop on battery, no idle conditions; one instance at a time.
    """
    line = supervisor_line(spec, service_dir=service_dir, python=python, script=script)
    user = escape(user or (hostprocs.me() if WINDOWS else "") or "")
    if not user:
        raise ValueError("a task needs the user it belongs to")
    on = "true" if spec.at_logon else "false"
    repeat = ""
    if spec.every_sec:
        repeat = (f"      <Repetition><Interval>{_duration(spec.every_sec)}</Interval>"
                  "<StopAtDurationEnd>false</StopAtDurationEnd></Repetition>\n")
    delay = f"      <Delay>{_duration(spec.after_sec)}</Delay>\n" if spec.after_sec else ""
    triggers = (f"    <LogonTrigger>\n      <Enabled>{on}</Enabled>\n{repeat}"
                f"      <UserId>{user}</UserId>\n{delay}    </LogonTrigger>\n")
    if spec.every_sec:
        triggers += (f"    <RegistrationTrigger>\n      <Enabled>{on}</Enabled>\n{repeat}"
                     f"{delay}    </RegistrationTrigger>\n")
    cwd = (f"      <WorkingDirectory>{escape(spec.cwd)}</WorkingDirectory>\n"
           if spec.cwd else "")
    priority = LOW_PRIORITY if spec.low_priority else NORMAL_PRIORITY
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="{TASK_NS}">
  <RegistrationInfo>
    <Description>{escape(spec.description or spec.unit)}</Description>
  </RegistrationInfo>
  <Triggers>
{triggers}  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>{user}</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>false</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>false</WakeToRun>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Priority>{priority}</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{escape(line[0])}</Command>
      <Arguments>{escape(subprocess.list2cmdline(line[1:]))}</Arguments>
{cwd}    </Exec>
  </Actions>
</Task>
"""


def _tag(name):
    return f"{{{TASK_NS}}}{name}"


def _root(text):
    """The parsed task XML (its declaration names UTF-16, which a str is not: taken off)."""
    return ET.fromstring(re.sub(r"^\s*<\?xml[^>]*\?>", "", text.lstrip("\ufeff")))


def _is_true(element, default=True):
    return default if element is None else (element.text or "").strip().lower() == "true"


def parse_task(text):
    """A task's XML as a Task: whether it is enabled, whether a logon trigger of it is,
    and its first action's command, arguments and working directory. ValueError (a
    ParseError is one) when `text` is not a task's XML. Pure."""
    root = _root(text)
    if root.tag != _tag("Task"):
        raise ValueError("not a task's XML")
    enabled = _is_true(root.find(f"{_tag('Settings')}/{_tag('Enabled')}"))
    logons = root.findall(f"{_tag('Triggers')}/{_tag('LogonTrigger')}")
    at_logon = any(_is_true(t.find(_tag("Enabled"))) for t in logons)
    run = root.find(f"{_tag('Actions')}/{_tag('Exec')}")

    def word(name):
        found = run.find(_tag(name)) if run is not None else None
        return (found.text or "") if found is not None else ""
    return Task(enabled, at_logon, word("Command"), word("Arguments"), word("WorkingDirectory"))


def task_argv(task):
    """The command a parsed Task supervises (ExecStart's argv); the whole action when the
    task runs something else than a supervisor. Pure."""
    line = [task.command, *split_command_line(task.arguments)] if task.command else []
    return tuple(supervise.supervised(line) or line)


def with_logon(text, on):
    """The task XML `text` with every logon (and registration) trigger switched `on` or
    off; switching on also enables a task that was disabled as a whole. Everything else is
    kept. ValueError when it has no logon trigger to switch. Pure."""
    root = _root(text)
    triggers = root.find(_tag("Triggers"))
    logons = [] if triggers is None else triggers.findall(_tag("LogonTrigger"))
    if not logons:
        raise ValueError("the task has no logon trigger")
    for trigger in (*logons, *triggers.findall(_tag("RegistrationTrigger"))):
        flag = trigger.find(_tag("Enabled"))
        if flag is None:                      # the schema puts Enabled first
            flag = ET.Element(_tag("Enabled"))
            trigger.insert(0, flag)
        flag.text = "true" if on else "false"
    whole = root.find(f"{_tag('Settings')}/{_tag('Enabled')}")
    if on and whole is not None:
        whole.text = "true"
    ET.register_namespace("", TASK_NS)
    return '<?xml version="1.0" encoding="UTF-16"?>\n' + ET.tostring(root, encoding="unicode")


# ---- pure: a systemd unit file as a ServiceSpec ------------------------------------------------
_SPANS = {"": 1, "s": 1, "sec": 1, "min": 60, "m": 60, "h": 3600, "hr": 3600}


def _seconds(value):
    """A systemd time span of one number and unit ("5", "10s", "15min") in seconds."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([a-z]*)\s*", value)
    if not m or m.group(2) not in _SPANS:
        raise ValueError(f"not a time span this reader knows: {value!r}")
    return float(m.group(1)) * _SPANS[m.group(2)]


def _unit_values(text):
    """{(section, key): value} of a unit file; a repeated key keeps its last value."""
    values, section = {}, ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        k, sep, v = line.partition("=")
        if sep:
            values[(section, k.strip())] = v.strip()
    return values


def unit_spec(text, unit, repo, *, program=None, timer_text=None):
    """The ServiceSpec that says what the systemd unit file `text` says, for the tree at
    `repo` (which replaces __REPO__, as install.sh's sed does; a path under it is written
    as this system writes paths). Pure.

    Args:
        text: A systemd/*.service file's content.
        unit: Its unit name.
        repo: The install's root.
        program: What runs in place of ExecStart's first word, as one path or a list of
            words: the Windows interpreter for a unit that names a Linux one
            (/usr/bin/python3, __REPO__/.venv/bin/python). None keeps the word.
        timer_text: The matching *.timer file, for a unit a timer starts: its
            OnUnitActiveSec is the period and its OnActiveSec the first delay.

    Read: Description, ExecStart, Type (oneshot: no restart), Restart, RestartSec,
    RestartPreventExitStatus, SuccessExitStatus, TimeoutStopSec, RuntimeMaxSec (a oneshot's
    TimeoutStartSec), Nice, WorkingDirectory (default: the user's home, which is where
    systemd's user manager runs a unit that names none), and After (any After= orders the
    task AFTER_DELAY_S after logon). ValueError for a Restart= other than always or no, and
    for no ExecStart.
    """
    v = _unit_values(text)

    def get(key, default=""):
        return v.get(("Service", key), default)

    def path(word_):
        if not word_.startswith("__REPO__"):
            return word_
        rest = word_[len("__REPO__"):].lstrip("/")
        return os.path.join(repo, *rest.split("/")) if rest else repo
    words = [path(w) for w in shlex.split(get("ExecStart"))]
    if not words:
        raise ValueError(f"{unit} has no ExecStart")
    if program is not None:
        words[:1] = [program] if isinstance(program, str) else list(program)
    oneshot = get("Type") == "oneshot"
    restart = get("Restart", supervise.NO)
    if restart not in (supervise.ALWAYS, supervise.NO):
        raise ValueError(f"{unit}: Restart={restart} is not kept on Windows")
    limit = get("TimeoutStartSec") if oneshot else get("RuntimeMaxSec")
    timer = _unit_values(timer_text) if timer_text else {}
    every = timer.get(("Timer", "OnUnitActiveSec"))
    first = timer.get(("Timer", "OnActiveSec"))
    after = _seconds(first) if first else (AFTER_DELAY_S if v.get(("Unit", "After")) else 0.0)
    codes = lambda key: tuple(int(c) for c in get(key).split())     # noqa: E731
    return ServiceSpec(
        unit=unit, argv=tuple(words), description=v.get(("Unit", "Description"), ""),
        cwd=path(get("WorkingDirectory")) or os.path.expanduser("~"), restart=restart,
        restart_sec=_seconds(get("RestartSec")) if get("RestartSec") else 0.1,
        restart_prevent_exit_status=codes("RestartPreventExitStatus"),
        success_exit_status=codes("SuccessExitStatus"),
        timeout_stop_sec=(_seconds(get("TimeoutStopSec")) if get("TimeoutStopSec")
                          else supervise.TIMEOUT_STOP_SEC),
        runtime_max_sec=_seconds(limit) if limit else None, after_sec=after,
        every_sec=_seconds(every) if every else None,
        low_priority=bool(get("Nice")) and int(get("Nice")) > 0)


def _unit_file(repo, name):
    with open(os.path.join(repo, "systemd", name), encoding="utf-8") as f:
        return f.read()


def daemon_spec(repo, python):
    """igorlm.service for the tree at `repo`: systemd/igorlm.service, run by `python` (the
    install's venv interpreter)."""
    return unit_spec(_unit_file(repo, "igorlm.service"), "igorlm.service", repo,
                     program=python)


def balancer_spec(repo, python):
    """igorlm-balancer.service for the tree at `repo`: systemd/igorlm-balancer.service, run
    by `python` (the system interpreter: the balancer needs no venv)."""
    return unit_spec(_unit_file(repo, "igorlm-balancer.service"), "igorlm-balancer.service",
                     repo, program=python)


def report_spec(repo, program):
    """igorlm-report.timer and its service as one task: systemd/igorlm-report.service every
    OnUnitActiveSec. `program`: the words that stand for ExecStart's first word
    (__REPO__/bin/igorlmctl) on this system: what runs igorlmctl, the script included."""
    return unit_spec(_unit_file(repo, "igorlm-report.service"), "igorlm-report.timer", repo,
                     program=program, timer_text=_unit_file(repo, "igorlm-report.timer"))


# ---- Task Scheduler ------------------------------------------------------------------------------
def _off_windows():
    return unsupported_reason("win32")


def _schtasks(*args, timeout=SCHTASKS_TIMEOUT_S):
    """Run `schtasks.exe <args> /HRESULT` with no window. (exit code, output): the exit code
    is then an HRESULT, the same in every display language; None when it could not run."""
    exe = _schtasks_exe()
    if exe is None:
        return None, f"{SCHTASKS} not found on PATH"
    try:
        r = subprocess.run([exe, *args, "/HRESULT"], stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=timeout,
                           creationflags=supervise.CREATE_NO_WINDOW)
    except subprocess.TimeoutExpired:
        return None, f"`{SCHTASKS} {' '.join(args)}` did not finish within {timeout:g} s"
    except OSError as e:
        return None, f"`{SCHTASKS} {' '.join(args)}` could not run: {e}"
    text = (r.stderr or r.stdout).decode("oem", "replace").strip()
    return r.returncode & 0xFFFFFFFF, text if r.returncode else r.stdout.decode("oem", "replace")


def _failed(args, rc, text):
    detail = " ".join(text.split()) or (f"exit {rc:#x}" if rc is not None else "no answer")
    return f"`{SCHTASKS} {' '.join(args)}` failed: {detail}"


def _stored_xml(task):
    """The task's XML from Task Scheduler's own store (%SystemRoot%\\System32\\Tasks\\<task>,
    UTF-16), or None when it is not there or not readable by this user."""
    root = os.environ.get("SystemRoot") or os.environ.get("windir")
    if not root:
        return None
    try:
        with open(os.path.join(root, "System32", "Tasks", task), "rb") as f:
            raw = f.read()
        return raw.decode("utf-16")
    except (OSError, UnicodeError):
        return None


def _queried_xml(task):
    """(XML, error) from `schtasks /Query /XML`; (None, None) when there is no such task.
    schtasks writes to a pipe in the console's code page, which cannot hold every
    character: an answer with a "?" in it is asked for again in UTF-8 (chcp 65001)."""
    args = ("/Query", "/TN", task, "/XML")
    rc, text = _schtasks(*args)
    if rc == NOT_FOUND_HRESULT:
        return None, None
    if rc != 0:
        return None, _failed(args, rc, text)
    if "?" not in text.split("?>", 1)[-1]:
        return text, None
    comspec = os.environ.get("ComSpec") or "cmd.exe"
    try:
        r = subprocess.run([comspec, "/d", "/c", f"chcp 65001 >nul & {SCHTASKS} /Query /TN "
                            f"{task} /XML"], stdin=subprocess.DEVNULL, capture_output=True,
                           timeout=SCHTASKS_TIMEOUT_S, creationflags=supervise.CREATE_NO_WINDOW)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.decode("utf-8", "replace"), None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return text, None


def definition(unit, *, stored=True):
    """(the XML of the unit's task, error): (None, None) when no such task is registered.
    Read from Task Scheduler's store (no process, no loss) and, when that cannot be read
    (or `stored` is False), asked of schtasks."""
    task = task_name(unit)
    text = _stored_xml(task) if stored else None
    return (text, None) if text is not None else _queried_xml(task)


def _read_task(unit):
    """(Task or None, error) for the unit's registered task."""
    try:
        text, error = definition(unit)
        return (parse_task(text) if text is not None else None), error
    except ValueError as e:                    # a bad name, or XML that is not a task's
        return None, str(e)


def _view(unit):
    return supervise.view(supervise.read(directory(), task_name(unit)))


def facts(unit):
    """The unit's Facts: its task (loaded, the command) and its supervisor's state."""
    why = _off_windows()
    if why:
        return Facts(error=why)
    task, error = _read_task(unit)
    if error:
        return Facts(error=error)
    view = _view(unit)
    loaded = task is not None or view.live
    return Facts(loaded=loaded, load_state="loaded" if loaded else "not-found",
                 active=view.live and view.state in RUNNING_STATES,
                 state=view.state if view.found else supervise.INACTIVE,
                 exec_argv=task_argv(task) if task is not None else view.argv,
                 started=view.since,
                 main_pid=supervise.main_process(view.main_pid) if view.main_pid else None)


def main_pid(unit):
    """(the pid of the unit's main process or None, error): the process its supervisor
    started, or the interpreter behind it when that is a virtual environment's redirector.
    No schtasks call."""
    why = _off_windows()
    if why:
        return None, why
    try:
        main = _view(unit).main_pid
    except ValueError as e:
        return None, str(e)
    return (supervise.main_process(main) if main else None), None


def is_main(unit, pid):
    """(whether `pid` is the unit's main process, error): "systemd's MainPID is me". True
    for the process the unit's live supervisor started and, when that is a virtual
    environment's redirector, for the interpreter it runs. Reads the supervisor's state
    file; asked about the calling process itself it takes no process snapshot."""
    why = _off_windows()
    if why:
        return False, why
    try:
        main = _view(unit).main_pid
    except ValueError as e:
        return False, str(e)
    parent = os.getppid() if pid == os.getpid() else None
    return bool(main) and supervise.is_main(main, pid, parent), None


def _fresh(record, since):
    """Whether a state record was written at or after `since` (wall clock)."""
    updated = record.get("updated") if record else None
    return isinstance(updated, (int, float)) and updated >= since


def _who(record):
    """The supervisor a state record was written by (its pid and start time)."""
    return (record.get("pid"), record.get("born")) if record else None


def start(unit, wait_s=START_WAIT_S):
    """Start the unit and return once its supervisor reports the command running (or says
    why it is not). A unit that runs is left as it is. An earlier supervisor whose command
    does not run (it waits to restart, or is being stopped) is seen out first, and the
    task is then run afresh: a start always runs the task as it is registered now.

    ok means the command was started, as for `systemctl start` of a simple unit: one that
    then exits is the unit's later state (facts()), not a failed start. Not ok: no such
    task, Task Scheduler refused, the command could not be started at all (the supervisor's
    reason), or nothing was reported within `wait_s`."""
    try:
        task = task_name(unit)
    except ValueError as e:
        return Result(False, (), str(e))
    args = ("/Run", "/TN", task)
    argv = (SCHTASKS, *args)
    why = _off_windows()
    if why:
        return Result(False, argv, why)
    ran_at, before = None, None
    deadline = time.monotonic() + wait_s
    while True:
        record = supervise.read(directory(), task)
        view = supervise.view(record)
        ours = ran_at is not None and _who(record) != before    # the one this call started
        if view.live and view.state == supervise.ACTIVE:
            return Result(True, argv, "")
        if view.live and not ours:
            supervise.request(directory(), task, supervise.STOP)
        elif ours and view.error:
            return Result(False, argv, view.error)
        elif ours and view.live and record.get("starts"):
            return Result(True, argv, "")       # it ran, ended, and waits to be restarted
        elif ours and view.found and not view.live:
            # Over already: a oneshot that did its work, or an exit code that is never
            # restarted. The command WAS started.
            done = view.state == supervise.INACTIVE and view.result == supervise.SUCCESS
            return Result(True, argv, "" if done else (
                f"{unit} ran and ended at once (result {view.result}, exit code "
                f"{view.exit_status}); it is not restarted"))
        elif not view.live and (ran_at is None
                                or time.monotonic() - ran_at >= RERUN_AFTER_S):
            rc, text = _schtasks(*args)
            if rc != 0:
                return Result(False, argv, _failed(args, rc, text))
            ran_at, before = time.monotonic(), _who(record)
        if time.monotonic() >= deadline:
            return Result(False, argv, f"{unit} was started, but its supervisor did not "
                                       f"report it running within {wait_s:g} s")
        time.sleep(POLL_S)


def _request(unit, what):
    """Tell the unit's supervisor `what`. (Result, whether one was told)."""
    try:
        task = task_name(unit)
    except ValueError as e:
        return Result(False, (), str(e)), False
    argv = ("igorlm-supervise", what, task)
    why = _off_windows()
    if why:
        return Result(False, argv, why), False
    told = supervise.request(directory(), task, what)
    return Result(True, argv, QUEUED if told else NOT_RUNNING), told


def stop(unit):
    """Queue the unit's stop and return at once. Stopping a unit that is not running is
    done already (ok, NOT_RUNNING), as `systemctl stop` of an inactive unit is."""
    return _request(unit, supervise.STOP)[0]


def restart(unit):
    """Queue the unit's restart and return at once; a unit that is not running (down,
    waiting to restart, or just being stopped) is started instead, and that is waited for.

    Only a supervisor whose command runs is sure to hear a restart request: one that is on
    its way out no longer listens, so that case goes through start(), which sees it out
    and runs the task again."""
    if _off_windows():
        return _request(unit, supervise.RESTART)[0]         # says why nothing runs
    try:
        view = _view(unit)
    except ValueError as e:
        return Result(False, (), str(e))
    if view.live and view.state == supervise.ACTIVE:
        result, told = _request(unit, supervise.RESTART)
        if told or not result.ok:
            return result
    return start(unit)


def enabled(unit):
    """Whether the unit starts at logon: "enabled" (its task has an enabled logon trigger
    and is not disabled as a whole), "disabled", or "not-found"."""
    why = _off_windows()
    if why:
        return Login(error=why)
    task, error = _read_task(unit)
    if error:
        return Login(error=error)
    if task is None:
        return Login("not-found", False, None)
    on = task.enabled and task.at_logon
    return Login("enabled" if on else "disabled", on, None)


def _create(task, text):
    """Register `text` as the task `task` (replacing one of that name). (ok, message)."""
    fd, path = tempfile.mkstemp(prefix="igorlm-task-", suffix=".xml")
    try:
        with os.fdopen(fd, "w", encoding="utf-16", newline="\n") as f:
            f.write(text)
        args = ("/Create", "/TN", task, "/XML", path, "/F")
        rc, out = _schtasks(*args)
        return (True, " ".join(out.split())) if rc == 0 else (False, _failed(args, rc, out))
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def set_enabled(unit, on):
    """Switch the unit's start at logon on or off: its task is registered again with its
    logon trigger changed and nothing else. The running service is not touched."""
    try:
        task = task_name(unit)
    except ValueError as e:
        return Result(False, (), str(e))
    argv = (SCHTASKS, "/Create", "/TN", task, "/XML", "<logon trigger "
            + ("enabled" if on else "disabled") + ">", "/F")
    why = _off_windows()
    if why:
        return Result(False, argv, why)
    text, error = definition(unit)
    if error:
        return Result(False, argv, error)
    if text is None:
        return Result(False, argv, f"{unit} is not installed: there is no scheduled task "
                                   f"{task}")
    try:
        changed = with_logon(text, on)
    except ValueError as e:
        return Result(False, argv, f"the task {task} could not be changed: {e}")
    ok, message = _create(task, changed)
    return Result(ok, argv, message)


def register(spec, *, service_dir=None, python=None, script=None):
    """Register (or replace) the scheduled task of `spec` (the installer's call). Nothing is
    started: start() does that, and the next logon when spec.at_logon."""
    why = _off_windows()
    try:
        task = task_name(spec.unit)
        argv = (SCHTASKS, "/Create", "/TN", task, "/XML", "<task>", "/F")
        if why:
            return Result(False, argv, why)
        text = task_xml(spec, service_dir=service_dir, python=python, script=script)
    except ValueError as e:
        return Result(False, (), str(e))
    ok, message = _create(task, text)
    return Result(ok, argv, message)


def unregister(unit):
    """Delete the unit's scheduled task (the installer's uninstall). A task that does not
    exist is done already. A running service is not stopped by this: stop() it first."""
    try:
        task = task_name(unit)
    except ValueError as e:
        return Result(False, (), str(e))
    args = ("/Delete", "/TN", task, "/F")
    argv = (SCHTASKS, *args)
    why = _off_windows()
    if why:
        return Result(False, argv, why)
    rc, text = _schtasks(*args)
    if rc in (0, NOT_FOUND_HRESULT):
        return Result(True, argv, "" if rc else " ".join(text.split()))
    return Result(False, argv, _failed(args, rc, text))


# ---- a transient run -----------------------------------------------------------------------------
def _runtime_max(properties):
    """RuntimeMaxSec from systemd-run's Key=Value `properties` (the one property IgorLM
    sets), or None. ValueError for any other property: it would be silently dropped."""
    limit = None
    for prop in properties:
        k, _sep, value = prop.partition("=")
        if k != "RuntimeMaxSec":
            raise ValueError(f"the systemd property {prop!r} has no meaning on Windows")
        limit = _seconds(value)
    return limit


def transient_line(unit, command, *, log_path, properties=(), service_dir=None,
                   collect=True):
    """The argv run_transient() starts: a supervisor of its own for `command`, one run, its
    output appended to `log_path` (None: kept in the unit's own log, log_path(unit)), and
    nothing kept once it has ended unless `collect` is False (its last state then stays
    readable, as a systemd-run unit started without --collect does). Pure."""
    return supervise.command_line(
        supervise.windowless(sys.executable), task_name(unit), service_dir or directory(),
        list(command), restart=supervise.NO, collect=collect, direct_log=log_path,
        runtime_max_sec=_runtime_max(properties))


def run_transient(unit, command, *, log_path, description="", properties=(), env=None,
                  cwd=None, wait_s=START_WAIT_S, collect=True):
    """Start `command` as the transient unit `unit`, outside the caller's own service, and
    return once it runs. `env` is added to this process's environment for it; `cwd` is its
    working directory (default: this process's). `collect` False keeps the run's last state
    once it has ended (transient_status() then says how it ended) until the next run of the
    name; `log_path` None keeps its output in the unit's own log.

    The run gets a supervisor of its own (a job of its own, a stop event, RuntimeMaxSec),
    started with CREATE_BREAKAWAY_FROM_JOB: it leaves the job of the caller's supervisor,
    so that service's stop or restart does not end it. Where the caller sits in a job that
    lets nothing leave, the run starts inside that job and the message says so.
    """
    try:
        line = transient_line(unit, command, log_path=log_path, properties=properties,
                              collect=collect)
    except ValueError as e:
        return Result(False, (), str(e))
    argv = tuple(line)
    why = _off_windows()
    if why:
        return Result(False, argv, why)
    task, folder = task_name(unit), directory()
    if supervise.view(supervise.read(folder, task)).live:
        return Result(False, argv, f"{unit} already runs")
    merged = dict(os.environ)
    merged.update(env or {})
    began = time.time()
    try:
        os.makedirs(folder, exist_ok=True)
        proc, outside = supervise.spawn_outside(line, merged, cwd)
    except OSError as e:
        return Result(False, argv, f"could not start {line[0]}: {e}")
    deadline = time.monotonic() + wait_s
    while True:
        # The record of this name written since this call began is this run's: one name
        # has one supervisor at a time. (Its pid is not `proc`'s when the interpreter is
        # a virtual environment's redirector: supervise.redirects().)
        record = supervise.read(folder, task)
        mine = _fresh(record, began)
        view = supervise.view(record)
        if mine and view.live and view.state in TRANSIENT_RUNNING_STATES:
            note = "" if outside else (" (inside the caller's job, which lets no process "
                                       "leave it)")
            return Result(True, argv, f"Running as unit: {task}{note}")
        code = proc.poll()
        if code is not None:
            # It is over already: a command that could not be started left its reason; a
            # very short run left nothing, as a collected unit does.
            if mine and record.get("error"):
                _forget(folder, task)
                return Result(False, argv, str(record["error"]))
            if code == supervise.EXIT_BUSY:
                return Result(False, argv, f"{unit} already runs")
            if code != 0:
                return Result(False, argv, f"the supervisor of {unit} failed (exit code "
                                           f"{code}); see {task}.crash.log in {folder}")
            return Result(True, argv, f"Ran as unit: {task}")
        if time.monotonic() >= deadline:
            return Result(False, argv, f"the supervisor of {unit} did not report within "
                                       f"{wait_s:g} s")
        time.sleep(POLL_S)


def _forget(folder, task):
    try:
        os.remove(supervise.state_path(folder, task))
    except OSError:
        pass


def transient_status(unit):
    """The transient unit's Transient: loaded and active while its supervisor runs; one
    that has ended (or never was) reads "not-found", inactive, as systemd reports a
    collected unit."""
    why = _off_windows()
    if why:
        return Transient(error=why)
    try:
        view = _view(unit)
    except ValueError as e:
        return Transient(error=str(e))
    if view.live and view.state not in supervise.FINAL_STATES:
        return Transient(True, "loaded", view.state in TRANSIENT_RUNNING_STATES, view.state,
                         supervise.SUCCESS, 0, None)
    if view.found:      # ended: also in the moment its supervisor has written the end and
        #                 has not gone yet (a kept run's result must never read as success)
        return Transient(True, "loaded", False, view.state, view.result, view.exit_status, None)
    return Transient(False, "not-found", False, supervise.INACTIVE, supervise.SUCCESS, 0, None)


# ---- the logon environment -----------------------------------------------------------------------
def environment():
    """({NAME: value} of the user's logon environment, None), or ({}, why). This is what
    Task Scheduler gives a task it starts, built by Windows from the user's and the
    system's settings: not this process's environment, which may have been changed."""
    why = _off_windows()
    if why:
        return {}, why
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    userenv = ctypes.WinDLL("userenv", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    adv.OpenProcessToken.argtypes = (wintypes.HANDLE, wintypes.DWORD,
                                     ctypes.POINTER(wintypes.HANDLE))
    userenv.CreateEnvironmentBlock.argtypes = (ctypes.POINTER(ctypes.c_void_p),
                                               wintypes.HANDLE, wintypes.BOOL)
    userenv.DestroyEnvironmentBlock.argtypes = (ctypes.c_void_p,)
    token = wintypes.HANDLE()
    if not adv.OpenProcessToken(k32.GetCurrentProcess(), 0x0008 | 0x0002,   # query | duplicate
                                ctypes.byref(token)):
        return {}, ("the user's token could not be opened: "
                    f"{ctypes.WinError(ctypes.get_last_error())}")
    try:
        block = ctypes.c_void_p()
        if not userenv.CreateEnvironmentBlock(ctypes.byref(block), token, False):
            return {}, ("the logon environment could not be read: "
                        f"{ctypes.WinError(ctypes.get_last_error())}")
        try:
            found, at = {}, block.value
            while True:
                entry = ctypes.wstring_at(at)
                if not entry:
                    break
                name, sep, value = entry.partition("=")
                if sep and name:               # "=C:=C:\\..." entries have no name
                    found[name] = value
                at += (len(entry) + 1) * ctypes.sizeof(ctypes.c_wchar)
            return found, None
        finally:
            userenv.DestroyEnvironmentBlock(block)
    finally:
        k32.CloseHandle(token)


# ---- the installer's restart ---------------------------------------------------------------------
RESTART_GONE_WAIT_S = 30.0     # restart_fresh(): how long the running supervisor has to end


def restart_fresh(unit, wait_s=START_WAIT_S, gone_wait_s=RESTART_GONE_WAIT_S):
    """Restart the unit so that it runs its task AS REGISTERED NOW, and return once the
    command has started: `systemctl restart` after a unit file was rewritten. A running
    supervisor keeps the command line it was started with, whatever is registered since,
    so it is told to stop and seen out, and the task is run again (start()). restart()
    above keeps the running supervisor, which is right for a daemon that restarts itself
    and wrong after an install."""
    stopped = stop(unit)
    if not stopped.ok:
        return stopped
    deadline = time.monotonic() + gone_wait_s
    try:
        while _view(unit).live:
            if time.monotonic() >= deadline:
                return Result(False, stopped.argv, f"{unit} was told to stop, but its "
                                                   f"supervisor was still there after "
                                                   f"{gone_wait_s:g} s")
            time.sleep(POLL_S)
    except ValueError as e:
        return Result(False, (), str(e))
    return start(unit, wait_s)
