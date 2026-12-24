"""The supervisor of one IgorLM service on Windows: what systemd is to a unit's main process.

On Linux systemd's user manager starts a unit's process, restarts it when it exits, ends its
whole control group on a stop, and keeps its output. Windows has Task Scheduler, which only
starts a program (at logon, or on demand) and forgets it. So a service's scheduled task runs
THIS program, and this program keeps systemd's promises for the one command it is given
(igorlm/hostos/services.py registers the task and talks to the running supervisor):

    pythonw supervise.py --name igorlm --dir <state>/services --restart always --restart-sec 5
            --restart-prevent-exit-status 2 --timeout-stop-sec 10 -- <python> server.py ...

The flags carry the unit file's own words, and mean what they mean there:

  --restart always|no          Restart=. `always`: whenever the command exits, whatever its
                               exit code, it is started again after --restart-sec. No rate
                               limit (the units set StartLimitIntervalSec=0). `no`: one run.
  --restart-sec N              RestartSec=: the wait before a restart. A stop ends the wait;
                               a start or restart request ends it by starting now.
  --restart-prevent-exit-status N ...
                               RestartPreventExitStatus=: an exit with one of these codes is
                               never restarted; the service ends "failed".
  --success-exit-status N ...  SuccessExitStatus=: exit codes that count as success.
  --timeout-stop-sec N         TimeoutStopSec=: a stop first asks (see "Stop"), and after N
                               seconds ends every process of the service.
  --runtime-max-sec N          RuntimeMaxSec=: a run longer than N seconds is stopped; its
                               result is "timeout".
  --collect                    systemd-run's --collect: nothing is kept about the run once
                               it has ended (a transient unit).
  --direct-log FILE            StandardOutput=append:FILE: the command writes straight to
                               FILE (a transient unit's log, which its caller owns).
  --log FILE                   StandardOutput=journal: the command's output is read here and
                               written to FILE, which never passes --log-max-bytes: a full
                               FILE becomes FILE.1 (so at most twice that is on disk). The
                               supervisor's own lines (started, exited, restarting) go there
                               too, as systemd's go to the journal.

The control group. Each start of the command gets a Job Object with kill-on-close: every
process it starts is in the job (a child cannot leave it by accident; only a process created
with CREATE_BREAKAWAY_FROM_JOB does, which is how services.run_transient() starts a run that
must outlive its caller). The job is ended, with everything in it, when the command exits
(before a restart), on a stop, and by Windows itself the moment this supervisor is gone,
however it went. That is systemd's KillMode=control-group.

Stop. Windows has no SIGTERM. The nearest thing a console program can receive is
CTRL_BREAK_EVENT (Python: signal.SIGBREAK), so the command gets a console of its own with no
window and its own process group, and a stop sends CTRL_BREAK to that group. A program with
no handler for it exits at once (the default, as for SIGTERM); one with a handler has
--timeout-stop-sec to finish. Then the job is ended. A program with no console (pythonw, a
GUI program) cannot be asked, and is ended at once.

Control. Two named events, which exist exactly while the supervisor runs:
Global\\IgorLM-<user SID>-<directory>-<name>-stop and ...-restart (<directory> is a digest of
--dir, so only a caller that reads the same state directory reaches a supervisor: a process
with another home, a test's say, cannot stop the user's real service by its name). Setting
`stop` stops the command and ends the supervisor. Setting `restart` stops the command and
starts it again at once (during the wait before a restart: starts it now; set while a stop is
under way: starts it again after that stop). Creating the `stop` event is also the
single-instance check: a second supervisor of the same name exits with EXIT_BUSY.

The task's definition. systemd runs a unit as it is loaded at that moment, so a unit file
changed and reloaded takes effect at the unit's next start. Here, before every start of the
command but the first, the supervisor reads its own scheduled task again and takes the
command, its working directory and its restart settings from it as registered NOW (a
supervisor that has no task, a transient run, keeps what it was given).

State. <dir>/<name>.json, rewritten at every change: this supervisor's pid, the command's
pid (the unit's MainPID), each with its start time so that a reused pid is never mistaken
for it, the state in systemd's words (activating, active, deactivating, inactive, failed),
the last result and exit code. read() and view() are how services.py reads it.

Stdlib only (ctypes). The module imports on Linux, where the pure parts (the restart rule,
the command line, the state view, the log) are tested; main() runs on Windows only.
"""
import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback

if __package__ in (None, ""):          # run as a file: make `igorlm` importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402

ALWAYS, NO = "always", "no"
ACTIVATING, ACTIVE, DEACTIVATING = "activating", "active", "deactivating"
INACTIVE, FAILED = "inactive", "failed"
FINAL_STATES = (INACTIVE, FAILED)
SUCCESS, EXIT_CODE, TIMEOUT, SIGNAL = "success", "exit-code", "timeout", "signal"
STOP, RESTART = "stop", "restart"
EXIT_EXEC = 203                # systemd's status for a command that could not be started
# The supervisor's own exit codes. The command's exit code is in the state file and the log,
# never here: 0 means the supervisor did its work, whatever became of the command.
EXIT_CRASH = 1
EXIT_USAGE = 2
EXIT_BUSY = 3                  # another supervisor of this name already runs
CREATE_NO_WINDOW = 0x08000000             # Windows process creation flags
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_SUSPENDED = 0x00000004
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
DIR_ENV = "IGORLM_SERVICE_DIR"  # the command's environment names the supervisor's directory
UTF8_ENV = "PYTHONUTF8"          # Python's UTF-8 mode, for the command a unit runs
LOG_MAX_BYTES = 5 * 1024 * 1024
RESTART_SEC = 5.0
TIMEOUT_STOP_SEC = 10.0
JOB_EMPTY_WAIT_S = 5.0         # how long the end of a job may take before it is reported
KEY_MAX = 120
READ_TRIES, READ_RETRY_S = 5, 0.01    # read(): a state file caught while it is replaced
_KEY_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789-_.@")

Policy = collections.namedtuple("Policy", "restart restart_sec prevent success")
View = collections.namedtuple(
    "View", "found live state main_pid since result exit_status error argv collect")


# ---- pure: names, the restart rule, the command line, the state ------------------------------
def key(name):
    """The name a service's files and events carry: `name` in lower case (Task Scheduler and
    the file system ignore case; a kernel object's name does not). ValueError for a name
    that is empty, too long, or holds a character outside letters, digits and - _ . @ (so it
    is never a path)."""
    low = name.lower() if isinstance(name, str) else ""
    if not low or len(low) > KEY_MAX or not set(low) <= _KEY_CHARS or low.startswith("."):
        raise ValueError(f"not a service name: {name!r}")
    return low


def directory_id(directory):
    """A short digest of a state directory, the same for every spelling of it (links and
    short names resolved, case as the system compares it): part of a service's event names."""
    real = os.path.normcase(os.path.realpath(directory))
    return hashlib.sha256(real.encode("utf-8", "surrogatepass")).hexdigest()[:12]


def after_exit(policy, code):
    """What follows the command's exit with `code`: RESTART, or STOP (the service ends).
    Restart=always restarts after every exit but one named by RestartPreventExitStatus."""
    return RESTART if policy.restart == ALWAYS and code not in policy.prevent else STOP


def result_of(policy, code, timed_out=False):
    """systemd's Result for an exit: "timeout", "success" (0 or a SuccessExitStatus code),
    else "exit-code"."""
    if timed_out:
        return TIMEOUT
    return SUCCESS if code == 0 or code in policy.success else EXIT_CODE


def state_path(directory, name):
    """The state file of the service `name` under `directory`."""
    return os.path.join(directory, key(name) + ".json")


def log_path(directory, name):
    """Where a service's output is kept when its task names no other file."""
    return os.path.join(directory, key(name) + ".log")


def command_line(python, name, directory, argv, *, restart=NO, restart_sec=RESTART_SEC,
                 prevent=(), success=(), timeout_stop_sec=TIMEOUT_STOP_SEC,
                 runtime_max_sec=None, collect=False, log=None, direct_log=None,
                 log_max_bytes=None, script=None):
    """The argv that supervises `argv` as the service `name`: `python` (a windowless
    interpreter, see windowless()) running this file, or `script` (this file in another
    tree: the one an installer registers). Pure; parse_args() reads it back."""
    line = [python, script or os.path.abspath(__file__), "--name", name, "--dir", directory,
            "--restart", restart, "--restart-sec", f"{restart_sec:g}",
            "--timeout-stop-sec", f"{timeout_stop_sec:g}"]
    if prevent:
        line += ["--restart-prevent-exit-status", *(str(c) for c in prevent)]
    if success:
        line += ["--success-exit-status", *(str(c) for c in success)]
    if runtime_max_sec is not None:
        line += ["--runtime-max-sec", f"{runtime_max_sec:g}"]
    if collect:
        line.append("--collect")
    if direct_log:
        line += ["--direct-log", direct_log]
    if log:
        line += ["--log", log]
    if log_max_bytes is not None:
        line += ["--log-max-bytes", str(int(log_max_bytes))]
    return [*line, "--", *argv]


def supervised(line):
    """The command a supervisor line runs (the words after its `--`), or None when `line`
    is not one command_line() made. Pure."""
    words = list(line)
    if len(words) < 3 or "--" not in words:
        return None
    script = words[1].replace("\\", "/").rsplit("/", 1)[-1].lower()   # either system's path
    if script != os.path.basename(__file__).lower():
        return None
    return words[words.index("--") + 1:]


def parse_args(args):
    """The options of a supervisor line (without the interpreter and this file)."""
    p = argparse.ArgumentParser(prog="igorlm-supervise", description="Supervise one IgorLM "
                                "service (igorlm/hostos/supervise.py).")
    p.add_argument("--name", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--restart", choices=(ALWAYS, NO), default=NO)
    p.add_argument("--restart-sec", type=float, default=RESTART_SEC)
    p.add_argument("--restart-prevent-exit-status", type=int, nargs="*", default=[])
    p.add_argument("--success-exit-status", type=int, nargs="*", default=[])
    p.add_argument("--timeout-stop-sec", type=float, default=TIMEOUT_STOP_SEC)
    p.add_argument("--runtime-max-sec", type=float, default=None)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--log", default=None)
    p.add_argument("--direct-log", default=None)
    p.add_argument("--log-max-bytes", type=int, default=LOG_MAX_BYTES)
    p.add_argument("command", nargs=argparse.REMAINDER)
    opts = p.parse_args(args)
    if opts.command[:1] == ["--"]:
        opts.command = opts.command[1:]
    if not opts.command:
        p.error("no command to supervise (give it after --)")
    try:
        key(opts.name)
    except ValueError as e:
        p.error(str(e))
    return opts


def read(directory, name):
    """The state record of the service `name`, or None (no file, or one half written by
    something that is not a supervisor).

    A supervisor replaces its state file at every change. On Windows a reader that opens
    the file at that instant is refused (PermissionError; measured: 27 of 5,319 reads of a
    file replaced in a loop), which is not "no record": such a read is made again, a few
    times, before it counts as one. A stop that waited for the record to say "gone" used to
    return early on that, with the service still stopping."""
    for attempt in range(READ_TRIES):
        try:
            with open(state_path(directory, name), encoding="utf-8") as f:
                record = json.load(f)
        except PermissionError:
            if attempt + 1 < READ_TRIES:
                time.sleep(READ_RETRY_S)
                continue
            return None
        except (OSError, ValueError):
            return None
        return record if isinstance(record, dict) else None
    return None


def _same_process(pid, born):
    """Whether `pid` is still the process that started at `born`."""
    return hostprocs.valid_pid(pid) and born is not None and hostprocs.started(pid) == born


def venv_home(exe):
    """The `home` a pyvenv.cfg beside `exe`, or one directory above it, names (the folder
    of the Python a virtual environment was made from): "" when the file has no such
    line, None when `exe` is in no virtual environment. Pure but for reading that file."""
    folder = os.path.dirname(exe)
    for cfg in (os.path.join(folder, "pyvenv.cfg"),
                os.path.join(os.path.dirname(folder), "pyvenv.cfg")):
        try:
            with open(cfg, encoding="utf-8", errors="replace") as f:
                for line in f:
                    name, sep, value = line.partition("=")
                    if sep and name.strip().lower() == "home":
                        return value.strip()
            return ""
        except OSError:
            continue
    return None


def redirects(exe):
    """Whether the program file `exe` is a virtual environment's REDIRECTOR: a python.exe
    in a venv that is not the interpreter itself.

    Since Python 3.7.2 a venv's python.exe on Windows is a small launcher that starts the
    real interpreter (<home>\\python.exe) as its child and waits for it; the program a
    service runs is that child. A venv made with links, or an old one made of copies,
    holds the interpreter itself, which redirects nothing: so a file that IS <home>'s
    python (a link to it), or is as large as it (a copy), is not a redirector. Nothing
    here depends on how the launcher builds the child's command line, which differs
    between Python versions (see interpreter_of())."""
    home = venv_home(exe)
    if home is None:
        return False
    if home and hostprocs.same_exe(os.path.dirname(os.path.realpath(exe)), home):
        return False                    # a link into <home>, whatever the link is called
    base = os.path.join(home, os.path.basename(exe)) if home else ""
    if base and os.path.isfile(base):
        try:
            if os.path.getsize(exe) == os.path.getsize(base):
                return False            # a copy of <home>'s python
        except OSError:
            pass
    return True


def interpreter_of(redirector_exe, child_exe):
    """Whether a child running `child_exe` is the interpreter that the redirector
    `redirector_exe` runs: a Python (python.exe, pythonw.exe, python3.13t.exe, ...) that is
    another file than the redirector. A redirector starts nothing else; its only other
    child is the console host Windows gives it.

    Deliberately NOT a comparison of command lines. Python 3.13's launcher hands its own
    command line on unchanged (the interpreter's argv[0] is the venv's python.exe), while
    the launcher of 3.12 and earlier starts `"<home>\\python.exe" <the arguments>` and
    names the venv in __PYVENV_LAUNCHER__ instead (as multiprocessing does by hand to
    bypass it), so there the two command lines differ in their first word."""
    if not redirector_exe or not child_exe:
        return False
    name = os.path.basename(child_exe.replace("\\", "/")).lower()
    return name.startswith("python") and not hostprocs.same_exe(redirector_exe, child_exe)


def main_process(pid):
    """The process that does the work of the command started as `pid`: `pid` itself, or,
    when `pid` is a virtual environment's redirector, the one interpreter among its
    children (interpreter_of()). Costs a process snapshot in that case only."""
    if not hostprocs.valid_pid(pid):
        return pid
    exe = hostprocs.exe(pid)
    if not exe or not redirects(exe):
        return pid
    found = [c for c in hostprocs.children(pid) if interpreter_of(exe, hostprocs.exe(c))]
    return found[0] if len(found) == 1 else pid


def is_main(main, pid, parent=None):
    """Whether `pid` is the main process of a command started as `main`: `main` itself, or
    the interpreter that a virtual environment's redirector `main` runs (its child:
    interpreter_of()). `parent` is `pid`'s parent when the caller knows it (os.getppid()
    for itself, which costs nothing); otherwise it is looked up. A parent number the
    caller gives is believed only when `main` is older than `pid`: Windows keeps a dead
    parent's number, which another process may have since."""
    if not hostprocs.valid_pid(main) or not hostprocs.valid_pid(pid):
        return False
    if pid == main:
        return True
    if parent is None:
        parent = hostprocs.parent(pid)
    elif parent == main:
        born, main_born = hostprocs.started(pid), hostprocs.started(main)
        if born is None or main_born is None or main_born > born:
            return False
    if parent != main:
        return False
    exe = hostprocs.exe(main)
    return bool(exe) and redirects(exe) and interpreter_of(exe, hostprocs.exe(pid))


def account(main, pid, depth=3):
    """One compact line of the facts main_process() and is_main() decide on, for a failure
    message or a support log: the Python that asks, whether `main` is a redirector and
    what its pyvenv.cfg calls home, `main`'s children, and `pid`'s line of parents, each
    with its program and the first word of its command line (the last two path parts)."""
    def short(path):
        return "\\".join((path or "?").replace("/", "\\").split("\\")[-2:])

    def one(p):
        argv = hostprocs.cmdline(p) or ["?"]
        return f"{p}:{short(hostprocs.exe(p))} a0={short(argv[0])}"
    exe = hostprocs.exe(main) if hostprocs.valid_pid(main) else None
    kids = ",".join(f"{c}:{os.path.basename(hostprocs.exe(c) or '?')}"
                    for c in (hostprocs.children(main) if exe else []))
    chain, p = [], pid
    while hostprocs.valid_pid(p) and len(chain) < depth:
        chain.append(one(p))
        p = hostprocs.parent(p)
    home = venv_home(exe) if exe else None
    home = short(home) if home else str(home)
    return (f"py={sys.version.split()[0]} main={main} pid={pid} "
            f"is_main={is_main(main, pid)} redirects={bool(exe) and redirects(exe)} "
            f"home={home} kids={kids or '-'} chain={' < '.join(chain)}")


def view(record):
    """What a state record says NOW (the record was true when it was written).

    A record whose supervisor is gone tells of a run that is over: a --collect run reads as
    never there (found False), one that had ended in a final state keeps it, and one whose
    supervisor went without writing its end (killed, a logoff, a power cut) reads "failed"
    with the result "signal". A live supervisor's record is taken at its word; its main pid
    (the process the supervisor started: see main_process() and is_main() for the
    interpreter behind a virtual environment's redirector) is given only while that
    process is the one the record names.
    """
    gone = View(False, False, INACTIVE, None, None, SUCCESS, None, None, (), False)
    if not record:
        return gone
    argv = tuple(str(w) for w in record.get("argv") or ())
    collect = bool(record.get("collect"))
    state = record.get("state") if isinstance(record.get("state"), str) else INACTIVE
    result = record.get("result") if isinstance(record.get("result"), str) else SUCCESS
    status, error = record.get("exit_status"), record.get("error")
    status = status if isinstance(status, int) and not isinstance(status, bool) else None
    error = error if isinstance(error, str) else None
    if _same_process(record.get("pid"), record.get("born")):
        main = record.get("main_pid")
        if state != ACTIVE or not _same_process(main, record.get("main_born")):
            main = None
        since = record.get("since") if isinstance(record.get("since"), (int, float)) else None
        return View(True, True, state, main, since if main else None, result, status, error,
                    argv, collect)
    if collect:
        return gone._replace(argv=argv, collect=True)
    if state in FINAL_STATES:
        return View(True, False, state, None, None, result, status, error, argv, False)
    return View(True, False, FAILED, None, None, SIGNAL, status,
                "its supervisor ended without stopping it", argv, False)


class Log:
    """A service's log file, kept under `max_bytes` by moving a full file to <path>.1 (the
    one older file kept). write() is safe to call from several threads."""

    def __init__(self, path, max_bytes=LOG_MAX_BYTES):
        self.path, self.max_bytes = path, max(1, int(max_bytes))
        self._lock = threading.Lock()
        self._fd, self._size = None, 0

    def _open(self):
        self._fd = hostfiles.open_append(self.path)
        self._size = os.fstat(self._fd).st_size

    def write(self, data):
        """Append `data` (bytes). Neither file ever passes max_bytes: what does not fit goes
        to the next file, cut after a line's end where there is one. A failure to write is
        swallowed: a full disk must not end the service whose output this is."""
        with self._lock:
            try:
                while data:
                    if self._fd is None:
                        self._open()
                    room = self.max_bytes - self._size
                    if room <= 0:
                        os.close(self._fd)
                        self._fd = None
                        hostfiles.replace(self.path, self.path + ".1")
                        continue
                    piece = data[:room]
                    if len(piece) < len(data) and self._size and b"\n" not in piece:
                        room, piece = 0, b""          # no whole line fits: start a new file
                        self._size = self.max_bytes
                        continue
                    if len(piece) < len(data) and b"\n" in piece:
                        piece = piece[:piece.rindex(b"\n") + 1]
                    os.write(self._fd, piece)
                    self._size += len(piece)
                    data = data[len(piece):]
            except OSError:
                pass

    def note(self, name, text):
        """One line of the supervisor's own, stamped with the local time."""
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        self.write(f"{stamp} igorlm-supervise[{name}]: {text}\n".encode("utf-8", "replace"))

    def close(self):
        with self._lock:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None


def windowless(python):
    """The interpreter beside `python` that opens no console window (pythonw.exe), or
    `python` itself when there is none (a console interpreter is then started hidden)."""
    folder, base = os.path.split(python)
    stem, ext = os.path.splitext(base)
    if stem.lower().endswith("w") or not stem.lower().startswith("python"):
        return python
    candidate = os.path.join(folder, stem + "w" + ext)
    return candidate if os.path.isfile(candidate) else python


if WINDOWS:
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")

    _JOB_KILL_ON_CLOSE = 0x2000          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    _JOB_BREAKAWAY_OK = 0x0800           # JOB_OBJECT_LIMIT_BREAKAWAY_OK
    _JOB_EXTENDED_LIMITS = 9             # JobObjectExtendedLimitInformation
    _JOB_ACCOUNTING = 1                  # JobObjectBasicAccountingInformation
    _EVENT_MODIFY_STATE = 0x0002
    _SYNCHRONIZE = 0x00100000
    _ALREADY_EXISTS = 183
    _WAIT_TIMEOUT = 0x102
    _WAIT_FAILED = 0xFFFFFFFF
    _CTRL_BREAK = 1
    # set quota + terminate (to join a job), suspend/resume, query, wait
    _CHILD_ACCESS = 0x0100 | 0x0001 | 0x0800 | 0x1000 | _SYNCHRONIZE

    class _BasicLimits(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                    ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", _IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    class _Accounting(ctypes.Structure):
        _fields_ = [("TotalUserTime", ctypes.c_longlong),
                    ("TotalKernelTime", ctypes.c_longlong),
                    ("ThisPeriodTotalUserTime", ctypes.c_longlong),
                    ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
                    ("TotalPageFaultCount", wintypes.DWORD),
                    ("TotalProcesses", wintypes.DWORD),
                    ("ActiveProcesses", wintypes.DWORD),
                    ("TotalTerminatedProcesses", wintypes.DWORD)]

    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    _k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                             wintypes.DWORD)
    _k32.QueryInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                               wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
    _k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _k32.CreateEventW.restype = wintypes.HANDLE
    _k32.CreateEventW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL,
                                  wintypes.LPCWSTR)
    _k32.OpenEventW.restype = wintypes.HANDLE
    _k32.OpenEventW.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
    _k32.SetEvent.argtypes = (wintypes.HANDLE,)
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.WaitForSingleObject.restype = wintypes.DWORD
    _k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    _k32.WaitForMultipleObjects.restype = wintypes.DWORD
    _k32.WaitForMultipleObjects.argtypes = (wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE),
                                            wintypes.BOOL, wintypes.DWORD)
    _k32.AttachConsole.argtypes = (wintypes.DWORD,)
    _k32.GenerateConsoleCtrlEvent.argtypes = (wintypes.DWORD, wintypes.DWORD)
    _ntdll.NtResumeProcess.argtypes = (wintypes.HANDLE,)
    _ntdll.NtResumeProcess.restype = ctypes.c_long

    def event_name(directory, name, what):
        """The kernel name of the `what` event (STOP or RESTART) of the service `name`
        whose state is under `directory`: this user's, in the Global namespace so that
        every session of the user reaches it."""
        return (f"Global\\IgorLM-{hostprocs.me()}-{directory_id(directory)}-{key(name)}"
                f"-{what}")

    def request(directory, name, what):
        """Set the `what` event of the service `name` under `directory`. True when a
        supervisor of that name runs there and was told; False when none does (there is
        then no such event)."""
        handle = _k32.OpenEventW(_EVENT_MODIFY_STATE, False,
                                 event_name(directory, name, what))
        if not handle:
            return False
        try:
            return bool(_k32.SetEvent(handle))
        finally:
            _k32.CloseHandle(handle)

    def spawn_outside(line, env=None, cwd=None):
        """Start `line` with no window, outside every Job Object of the caller's that lets
        a process leave (a supervisor's does): the process a stop of the caller's own
        service must not reach. Returns (Popen, outside): `outside` is False when the
        caller's job allows no leaving, and the process was started inside it."""
        common = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                  "stderr": subprocess.DEVNULL, "env": env, "cwd": cwd, "close_fds": True}
        try:
            return subprocess.Popen(line, creationflags=CREATE_NO_WINDOW
                                    | CREATE_BREAKAWAY_FROM_JOB, **common), True
        except PermissionError:
            return subprocess.Popen(line, creationflags=CREATE_NO_WINDOW, **common), False

    def _wait(handles, seconds):
        """Wait until one of `handles` is signalled: its index, or None after `seconds`
        (None: no limit)."""
        array = (wintypes.HANDLE * len(handles))(*handles)
        ms = 0xFFFFFFFF if seconds is None else max(0, min(int(seconds * 1000), 0x7FFFFFFF))
        got = _k32.WaitForMultipleObjects(len(handles), array, False, ms)
        if got == _WAIT_FAILED:
            raise ctypes.WinError(ctypes.get_last_error())
        return None if got == _WAIT_TIMEOUT else got

    def _signalled(handle):
        """Whether an event is set (and, an auto-reset event, takes it)."""
        return _k32.WaitForSingleObject(handle, 0) == 0

    def _break_group(pid):
        """Send CTRL_BREAK to the process group `pid` leads. True when it was sent: the
        group has a console this process could attach to."""
        _k32.FreeConsole()
        if not _k32.AttachConsole(pid):
            return False
        try:
            return bool(_k32.GenerateConsoleCtrlEvent(_CTRL_BREAK, pid))
        finally:
            _k32.FreeConsole()

    class Supervisor:
        """One run of the supervisor: the events, the job, the command and its state."""

        def __init__(self, opts):
            self.opts = opts
            self.name, self.dir = opts.name, opts.dir
            self.policy = Policy(opts.restart, max(0.0, opts.restart_sec),
                                 frozenset(opts.restart_prevent_exit_status),
                                 frozenset(opts.success_exit_status))
            self.log = None if opts.direct_log else Log(
                opts.log or log_path(self.dir, self.name), opts.log_max_bytes)
            self.born = hostprocs.started(os.getpid())
            self.stop_event = self.restart_event = self.job = None
            self.proc = self.handle = self.pump = None
            self.cwd, self.attempts = None, 0
            self.main_born, self.since, self.starts = None, None, 0
            self.result, self.exit_status, self.error = SUCCESS, None, None

        # ---- output and state ----------------------------------------------------------
        def note(self, text):
            if self.log:
                self.log.note(self.name, text)

        def write(self, state):
            """Record `state` (atomically: a reader sees the old record or the new one)."""
            record = {"version": 1, "name": self.name, "pid": os.getpid(), "born": self.born,
                      "state": state, "starts": self.starts, "result": self.result,
                      "exit_status": self.exit_status, "error": self.error,
                      "argv": list(self.opts.command), "collect": bool(self.opts.collect),
                      "log": self.opts.direct_log or (self.log.path if self.log else None),
                      "main_pid": self.proc.pid if self.proc and state == ACTIVE else None,
                      "main_born": self.main_born if state == ACTIVE else None,
                      "since": self.since if state == ACTIVE else None,
                      "updated": time.time()}
            path = state_path(self.dir, self.name)
            tmp = f"{path}.{os.getpid()}.tmp"
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(record, f)
                hostfiles.replace(tmp, path)
            except OSError as e:
                self.note(f"the state file could not be written: {e}")

        # ---- the job -------------------------------------------------------------------
        def _new_job(self):
            job = _k32.CreateJobObjectW(None, None)
            if not job:
                raise ctypes.WinError(ctypes.get_last_error())
            info = _ExtendedLimits()
            info.BasicLimitInformation.LimitFlags = _JOB_KILL_ON_CLOSE | _JOB_BREAKAWAY_OK
            if not _k32.SetInformationJobObject(job, _JOB_EXTENDED_LIMITS, ctypes.byref(info),
                                                ctypes.sizeof(info)):
                raise ctypes.WinError(ctypes.get_last_error())
            return job

        def _job_size(self):
            info, got = _Accounting(), wintypes.DWORD()
            if not _k32.QueryInformationJobObject(self.job, _JOB_ACCOUNTING, ctypes.byref(info),
                                                  ctypes.sizeof(info), ctypes.byref(got)):
                return 0
            return info.ActiveProcesses

        def _end_job(self):
            """End every process in the job, wait until none is left, and let the job go:
            each start of the command gets a job of its own (a job that was ended while it
            held processes takes no new one)."""
            if not self.job:
                return
            _k32.TerminateJobObject(self.job, hostprocs.KILLED_EXIT)
            deadline = time.monotonic() + JOB_EMPTY_WAIT_S
            while self._job_size() and time.monotonic() < deadline:
                time.sleep(0.01)
            left = self._job_size()
            if left:
                self.note(f"{left} process(es) of the service were still ending after "
                          f"{JOB_EMPTY_WAIT_S:g} s")
            _k32.CloseHandle(self.job)
            self.job = None

        # ---- the command ---------------------------------------------------------------
        def _pump(self, stream):
            fd = stream.fileno()
            while True:
                try:
                    data = os.read(fd, 65536)
                except OSError:
                    break
                if not data:
                    break
                self.log.write(data)

        def _reload(self):
            """Take the command, its working directory and its restart settings from this
            service's scheduled task as it is registered now (module docstring). Anything
            unexpected (no task, a task that is not this supervisor's) leaves them alone."""
            from igorlm.hostos import services      # late: services imports this module
            try:
                text, _error = services.definition(self.name)
                if text is None:
                    return
                task = services.parse_task(text)
                line = [task.command, *services.split_command_line(task.arguments)]
                if supervised(line) is None:
                    return
                new = parse_args(line[2:])
                if key(new.name) != key(self.name) or \
                        directory_id(new.dir) != directory_id(self.dir):
                    return
            except (ValueError, OSError, SystemExit):       # argparse leaves by SystemExit
                return
            if new.command != self.opts.command:
                self.note("the task was registered anew; its command is now "
                          + subprocess.list2cmdline(new.command))
            for name in ("command", "restart", "restart_sec", "restart_prevent_exit_status",
                         "success_exit_status", "timeout_stop_sec", "runtime_max_sec"):
                setattr(self.opts, name, getattr(new, name))
            self.policy = Policy(new.restart, max(0.0, new.restart_sec),
                                 frozenset(new.restart_prevent_exit_status),
                                 frozenset(new.success_exit_status))
            self.cwd = task.cwd or None

        def spawn(self):
            """Start the command inside the job. True when it runs; False with self.error
            set when it could not be started."""
            if self.attempts:
                self._reload()
            self.attempts += 1
            env = dict(os.environ)
            env[DIR_ENV] = self.dir
            # A unit's command runs Python in UTF-8 mode, as every IgorLM launcher on Windows
            # does and as its suites always ran it. A task starts in the user's logon
            # environment, which sets no such thing: the daemon then read every program's
            # output in the legacy code page, and one byte outside it ended the reader
            # (found on the first real install, 2026-12-23: `lms load` printed one, and a
            # benchmark session ended before its run). A value the user set is kept.
            env.setdefault(UTF8_ENV, "1")
            out_fd = None
            try:
                self.job = self._new_job()
                if self.opts.direct_log:
                    out_fd = hostfiles.open_append(self.opts.direct_log)
                # Suspended, so that it is in the job before its first instruction runs:
                # nothing it starts can be outside.
                self.proc = subprocess.Popen(
                    self.opts.command, stdin=subprocess.DEVNULL,
                    stdout=out_fd if out_fd is not None else subprocess.PIPE,
                    stderr=subprocess.STDOUT, env=env, cwd=self.cwd, close_fds=True,
                    creationflags=CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
                    | CREATE_SUSPENDED)
            except (OSError, ValueError) as e:
                self._end_job()
                self.proc, self.error = None, f"could not start {self.opts.command[0]}: {e}"
                self.result, self.exit_status = EXIT_CODE, EXIT_EXEC
                self.note(self.error)
                return False
            finally:
                if out_fd is not None:
                    os.close(out_fd)
            self.handle = _k32.OpenProcess(_CHILD_ACCESS, False, self.proc.pid)
            joined = self.handle and _k32.AssignProcessToJobObject(self.job, self.handle)
            if not joined:
                why = ctypes.WinError(ctypes.get_last_error())
                self.proc.kill()
                self.proc.wait()
                self._close_child()
                self._end_job()
                self.error = f"could not put {self.opts.command[0]} in its job: {why}"
                self.result, self.exit_status = EXIT_CODE, EXIT_EXEC
                self.note(self.error)
                return False
            self.main_born = hostprocs.started(self.proc.pid)
            self.since, self.error = time.time(), None
            self.result, self.exit_status = SUCCESS, None
            self.starts += 1
            if self.proc.stdout is not None:
                self.pump = threading.Thread(target=self._pump, args=(self.proc.stdout,),
                                             name="igorlm-supervise-log", daemon=True)
                self.pump.start()
            _ntdll.NtResumeProcess(self.handle)
            self.note(f"started pid {self.proc.pid}: {subprocess.list2cmdline(self.opts.command)}")
            return True

        def _close_child(self):
            if self.pump is not None:
                self.pump.join(JOB_EMPTY_WAIT_S)
                self.pump = None
            if self.proc is not None and self.proc.stdout is not None:
                self.proc.stdout.close()
            if self.handle:
                _k32.CloseHandle(self.handle)
            self.proc = self.handle = None

        def _reap(self):
            """The command has ended, or is to be ended now: end what is left in its job,
            and take its exit code."""
            self._end_job()
            code = self.proc.wait()
            self._close_child()
            return code

        def stop_command(self):
            """Stop: ask (CTRL_BREAK), wait at most --timeout-stop-sec, end the job."""
            self.write(DEACTIVATING)
            if self.proc.poll() is None and self.opts.timeout_stop_sec > 0:
                if _break_group(self.proc.pid):
                    _wait([self.handle], self.opts.timeout_stop_sec)
                    if self.proc.poll() is None:
                        self.note(f"still running {self.opts.timeout_stop_sec:g} s after the "
                                  "stop request; ending it")
            return self._reap()

        # ---- the life of the service ---------------------------------------------------
        def _run_once(self):
            """Start the command and stay with it until it ends or is told to. Returns why
            it ended: "exit", STOP, RESTART or "timeout" (self.exit_status, self.result
            set), or "exec" when it could not be started."""
            if not self.spawn():
                self.write(ACTIVATING if after_exit(self.policy, EXIT_EXEC) == RESTART
                           else FAILED)
                return "exec"
            self.write(ACTIVE)
            limit = self.opts.runtime_max_sec
            got = _wait([self.handle, self.stop_event, self.restart_event], limit)
            if got == 0:
                code = self._reap()
                self.exit_status, self.result = code, result_of(self.policy, code)
                self.note(f"exited with code {code}")
                return "exit"
            if got is None:
                self.note(f"ran longer than {limit:g} s; stopping it")
                self.exit_status, self.result = self.stop_command(), TIMEOUT
                return "timeout"
            why = STOP if got == 1 else RESTART
            self.note(f"{why} requested")
            self.exit_status, self.result = self.stop_command(), SUCCESS
            return why

        def run(self):
            """The supervisor's whole run. Returns its exit code."""
            os.makedirs(self.dir, exist_ok=True)
            ctypes.set_last_error(0)
            self.stop_event = _k32.CreateEventW(None, False, False,
                                                event_name(self.dir, self.name, STOP))
            if not self.stop_event or ctypes.get_last_error() == _ALREADY_EXISTS:
                return EXIT_BUSY
            self.restart_event = _k32.CreateEventW(
                None, False, False, event_name(self.dir, self.name, RESTART))
            try:
                return self._serve()
            finally:
                self._end_job()
                if self.log:
                    self.log.close()

        def _serve(self):
            while True:
                why = self._run_once()
                if why == STOP and not _signalled(self.restart_event):
                    return self._ended(INACTIVE)
                if why == RESTART and _signalled(self.stop_event):
                    return self._ended(INACTIVE)
                if why in (STOP, RESTART):
                    continue                    # start again at once
                code = self.exit_status
                if after_exit(self.policy, code) == STOP:
                    good = self.result == SUCCESS
                    if not good:
                        self.note(f"not restarted (result {self.result}, code {code})")
                    return self._ended(INACTIVE if good else FAILED)
                self.note(f"restarting in {self.policy.restart_sec:g} s")
                self.write(ACTIVATING)
                got = _wait([self.stop_event, self.restart_event], self.policy.restart_sec)
                if got == 0:
                    self.note("stop requested")
                    self.result = SUCCESS
                    return self._ended(INACTIVE)

        def _ended(self, state):
            """The service is over: record how (or, a --collect run that ran, nothing)."""
            if self.opts.collect and self.starts:
                try:
                    os.remove(state_path(self.dir, self.name))
                except OSError:
                    pass
            else:
                self.write(state)
            self.note(f"ended ({state})")
            return 0


def _crash(opts_dir, name, text):
    """Leave a supervisor's own failure where it can be found (pythonw has no stderr)."""
    try:
        os.makedirs(opts_dir, exist_ok=True)
        with open(os.path.join(opts_dir, key(name) + ".crash.log"), "a",
                  encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")
    except (OSError, ValueError):
        pass


def main(argv=None):
    """Supervise the command named on the command line until it is over."""
    if not WINDOWS:
        print("igorlm-supervise: this is the Windows supervisor; on Linux systemd supervises "
              "IgorLM's units", file=sys.stderr)
        return EXIT_USAGE
    import signal
    opts = parse_args(sys.argv[1:] if argv is None else argv)
    for sig in (signal.SIGINT, signal.SIGBREAK):     # a stray console event is not a stop
        signal.signal(sig, signal.SIG_IGN)
    try:
        return Supervisor(opts).run()
    except Exception:                                # nothing else would ever show it
        _crash(opts.dir, opts.name, traceback.format_exc())
        return EXIT_CRASH


if __name__ == "__main__":
    sys.exit(main())
