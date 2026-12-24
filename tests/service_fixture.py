"""Real throwaway services for the Windows service suites (tests/test_hostos_services.py,
tests/test_service_control.py).

The suites drive the REAL Task Scheduler and real processes, so everything they make is
named so that it can never be mistaken for IgorLM's own services, and is always taken away:

  * every unit is `IgorLM-test-p<pid of the suite>-<random>-<tag>.service`: the scheduled
    task, the supervisor's events and its state file all carry that name. No function here
    creates, changes or deletes a task whose name does not start with `IgorLM-test-`
    (checked before each call), and the real igorlm / igorlm-balancer tasks are never named,
  * the supervisors' state and logs go to a temporary directory (IGORLM_SERVICE_DIR), never
    to the user's own state directory,
  * the services run a stand-in written here (STANDIN: stdlib Python that records what it
    sees and sleeps, exits, ignores a stop, starts a grandchild, or asks service_control
    about itself, as the test asks),
  * Stage.close() stops and deletes every unit the suite made, and then checks that no
    `IgorLM-test-` task or supervisor of this suite is left and that no process on the
    machine still runs the suite's stand-in; sweep() (run at
    the start and the end) does the same for leftovers of a suite that was killed. A task or
    supervisor whose name carries the pid of ANOTHER suite that is still running is left
    alone: two suites may run at once.

MOCKING (RULE 5): none. Task Scheduler, schtasks.exe, the supervisor and every process are
the real ones.
"""
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.hostos import services as hostservices  # noqa: E402
from igorlm.hostos import supervise  # noqa: E402

PREFIX = "IgorLM-test-"
_OWNED = re.compile(r"igorlm-test-p(\d+)-", re.IGNORECASE)
WAIT_S = 20.0
NOT_HERE = ("Task Scheduler is the service manager of Windows, and this host is "
            f"{sys.platform}: the tests against real scheduled tasks run on Windows")

# The stand-in a test service runs: standin.py <root> <out dir> <tag> <mode> [args...].
# It appends one JSON object per event to <out dir>/<tag>.jsonl.
STANDIN = r'''
import ctypes, json, os, signal, subprocess, sys, time
root, out, tag, mode, rest = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
sys.path.insert(0, root)


def say(**event):
    event.update(tag=tag, pid=os.getpid(), at=time.time())
    with open(os.path.join(out, tag + ".jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def console_visible():
    window = ctypes.windll.kernel32.GetConsoleWindow()
    return bool(window and ctypes.windll.user32.IsWindowVisible(window))


def here():
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.GetPriorityClass.argtypes = (ctypes.c_void_p,)
    return {"console_visible": console_visible(), "has_console": bool(k32.GetConsoleCP()),
            "priority": k32.GetPriorityClass(k32.GetCurrentProcess()),
            "service_dir": os.environ.get("IGORLM_SERVICE_DIR"), "cwd": os.getcwd(),
            "parent": os.getppid(), "extra": os.environ.get("IGORLM_TEST_EXTRA"),
            "utf8": sys.flags.utf8_mode,
            "stdout": getattr(sys.stdout, "encoding", None)}       # a detached child has none


def sleeper(name, *flags):
    # each stand-in records under a tag of its own: one writer per file
    return subprocess.Popen([sys.executable, sys.argv[0], root, out, tag + name, "sleep"],
                            creationflags=sum(flags))


try:
    print(f"standin {tag} {mode} says hello", flush=True)
except OSError:                     # a child with no usable stdout
    pass
if mode == "sleep":
    say(event="start", rest=rest, **here())
elif mode == "exit":
    say(event="start", parent=os.getppid())
    time.sleep(float(rest[1]) if len(rest) > 1 else 0.2)
    sys.exit(int(rest[0]))
elif mode == "tree":
    # a child, and a grandchild in a process group of its own with no console at all (the
    # nearest thing to a process that tried to get away): both must end with the service
    child = sleeper("-sub")
    loose = sleeper("-loose", subprocess.CREATE_NEW_PROCESS_GROUP, subprocess.DETACHED_PROCESS)
    say(event="start", child=child.pid, loose=loose.pid, parent=os.getppid())
elif mode == "polite":
    def leave(*_):
        say(event="break")
        sys.exit(0)
    signal.signal(signal.SIGBREAK, leave)
    say(event="start", parent=os.getppid())
elif mode == "stubborn":
    signal.signal(signal.SIGBREAK, lambda *_: say(event="break"))
    say(event="start")
elif mode == "managed":
    from igorlm import service_control as sc
    from igorlm.hostos import services as hs, supervise as sv
    verdict = sc.managed_self(unit=rest[0])
    recorded = sv.view(sv.read(hs.directory(), hs.task_name(rest[0]))).main_pid
    say(event="start", managed=verdict.managed, reason=verdict.reason, parent=os.getppid(),
        facts=sv.account(recorded, os.getpid()))
    if len(rest) < 2:               # the main process: its child asks the same question
        subprocess.Popen([sys.executable, sys.argv[0], root, out, tag + "-sub", "managed",
                          rest[0], "child"])
elif mode == "transient":
    from igorlm import service_control as sc
    unit, log = rest[0], rest[1]
    result = sc.run_transient(unit, [sys.executable, sys.argv[0], root, out, tag + "-run",
                                     "sleep"], log_path=log, description="IgorLM test run",
                              properties=("RuntimeMaxSec=120",),
                              env={"IGORLM_TEST_EXTRA": "from-the-caller"})
    say(event="start", ok=result.ok, message=result.message)
elif mode == "chatty":
    say(event="start")
    line = ("x" * 99 + "\n")
    for _ in range(int(rest[0])):
        sys.stdout.write(line)
    sys.stdout.flush()
elif mode == "selfstop":
    from igorlm import service_control as sc
    os.environ["IGORLM_DAEMON_UNIT"], os.environ["IGORLM_BALANCER_UNIT"] = rest[0], rest[1]
    say(event="start")
    result = sc.stop_self()
    say(event="stopping", ok=result.ok, message=result.message, argv=list(result.argv))
while True:
    time.sleep(0.05)
'''


def wait_for(predicate, seconds=WAIT_S, poll=0.02):
    """Poll `predicate` until it is true; its last value (so a failed wait is falsy)."""
    deadline = time.monotonic() + seconds
    while True:
        got = predicate()
        if got or time.monotonic() >= deadline:
            return got
        time.sleep(poll)


def _test_name(name):
    """`name` (a unit or task) is one of the test names; AssertionError when it is not: no
    call below may reach a task that is not a test's."""
    assert isinstance(name, str) and name.startswith(PREFIX), f"not a test unit: {name!r}"
    return name


def _owner_alive(name):
    """Whether `name` belongs to another suite process that still runs."""
    m = _OWNED.match(name)
    pid = int(m.group(1)) if m else None
    return bool(pid) and pid != os.getpid() and hostprocs.alive(pid)


def test_tasks():
    """The names of every registered `IgorLM-test-` task (root folder)."""
    r = subprocess.run([hostservices.SCHTASKS, "/Query", "/FO", "CSV", "/NH"],
                       capture_output=True, stdin=subprocess.DEVNULL, timeout=60,
                       creationflags=supervise.CREATE_NO_WINDOW)
    names = set()
    for line in r.stdout.decode("oem", "replace").splitlines():
        first = line.split(",", 1)[0].strip().strip('"')
        if first.startswith("\\" + PREFIX) and "\\" not in first[1:]:
            names.add(first[1:])
    return sorted(names)


def test_supervisors():
    """{pid: (service name, its state directory)} of every running supervisor of an
    `IgorLM-test-` service."""
    found = {}
    for pid in hostprocs.pids():
        argv = hostprocs.cmdline(pid) or []
        if len(argv) > 5 and os.path.basename(argv[1]).lower() == "supervise.py" \
                and "--name" in argv[:-1] and "--dir" in argv[:-1]:
            name = argv[argv.index("--name") + 1]
            if name.startswith(PREFIX):
                found[pid] = (name, argv[argv.index("--dir") + 1])
    return found


STAGE_PREFIX = "igorlm-svc-test-"


def _drop_stage_of(folder):
    """Remove the temporary directory of a dead suite, given its service directory
    (<temp>/igorlm-svc-test-.../services); nothing else is ever removed."""
    stage = os.path.dirname(os.path.abspath(folder or ""))
    if os.path.basename(folder or "") == "services" and os.path.basename(stage).startswith(
            STAGE_PREFIX) and hostprocs.same_exe(os.path.dirname(stage), tempfile.gettempdir()):
        shutil.rmtree(stage, ignore_errors=True)


def _task_dir(name):
    """The --dir a registered test task gives its supervisor, or None (also for a task that
    another suite, still running, deleted between the listing and this read)."""
    try:
        text, _error = hostservices.definition(name)
        if text is None:
            return None
        words = hostservices.split_command_line(hostservices.parse_task(text).arguments)
        return words[words.index("--dir") + 1]
    except (ValueError, TypeError, IndexError):
        return None


def sweep(mine_too=False):
    """Stop and delete what an earlier, killed suite left: every `IgorLM-test-` supervisor
    and task whose suite no longer runs (and this suite's own with `mine_too`), and that
    suite's temporary directory. Returns what it removed."""
    removed, folders = [], set()
    for pid, (name, folder) in test_supervisors().items():
        if _owner_alive(name) or (not mine_too and f"-p{os.getpid()}-" in name):
            continue
        supervise.request(folder, _test_name(name), supervise.STOP)
        if not wait_for(lambda: not hostprocs.alive(pid), 15):
            hostprocs.kill(pid)                # its job dies with it
        removed.append(f"supervisor {name} (pid {pid})")
        folders.add(folder)
    for name in test_tasks():
        if _owner_alive(name) or (not mine_too and f"-p{os.getpid()}-" in name):
            continue
        folders.add(_task_dir(_test_name(name)))
        hostservices.unregister(_test_name(name))
        removed.append(f"task {name}")
    if not mine_too:                # this suite's own directory is close()'s to remove
        for folder in folders - {None}:
            _drop_stage_of(folder)
    return removed


class Stage:
    """One suite's throwaway services: a temporary service directory, the stand-in, and the
    units made, which close() takes away."""

    def __init__(self):
        assert WINDOWS, NOT_HERE
        self.swept = sweep()
        self.dir = tempfile.mkdtemp(prefix=STAGE_PREFIX)
        self.services = os.path.join(self.dir, "services")
        self.out = os.path.join(self.dir, "out")
        os.makedirs(self.out)
        self.standin = os.path.join(self.dir, "standin.py")
        with open(self.standin, "w", encoding="utf-8") as f:
            f.write(STANDIN)
        self._old_dir = os.environ.get(hostservices.DIR_ENV)
        os.environ[hostservices.DIR_ENV] = self.services
        self.units, self.procs, self._venv, self._legacy = [], [], None, None

    # ---- names and commands ------------------------------------------------------------
    def unit(self, tag):
        """A new test unit name (nothing is registered)."""
        name = f"{PREFIX}p{os.getpid()}-{secrets.token_hex(3)}-{tag}.service"
        self.units.append(name)
        return name

    def command(self, tag, mode, *args, python=None):
        """The stand-in's command line for `mode`, recording under `tag`, run by `python`
        (default: this interpreter)."""
        return (python or sys.executable, self.standin, ROOT, self.out, tag, mode,
                *map(str, args))

    def legacy_redirector(self):
        """(python.exe of a stand-in for the venv redirector of Python 3.12 and earlier,
        None), or (None, why there is none here).

        That redirector starts `"<home>\\python.exe" <arguments>`: the interpreter's first
        command line word is the BASE python, not the venv's (Python 3.13's hands its own
        command line on). The Python launcher py.exe starts its Python the same way, so a
        copy of it as <dir>\\Scripts\\python.exe under a pyvenv.cfg whose home is this
        interpreter's folder has that shape. Usable only where py.exe exists and picks
        this very interpreter, which is checked by running it once."""
        if self._legacy is None:
            self._legacy = self._make_legacy()
        return self._legacy

    def _make_legacy(self):
        base = getattr(sys, "_base_executable", None) or sys.executable
        launcher = shutil.which("py") or os.path.join(os.environ.get("SystemRoot", ""),
                                                      "py.exe")
        if not os.path.isfile(launcher):
            return None, "no Python launcher (py.exe) on this machine"
        scripts = os.path.join(self.dir, "legacy", "Scripts")
        os.makedirs(scripts)
        fake = os.path.join(scripts, "python.exe")
        shutil.copyfile(launcher, fake)
        with open(os.path.join(self.dir, "legacy", "pyvenv.cfg"), "w", encoding="utf-8") as f:
            f.write(f"home = {os.path.dirname(base)}\n")
        try:
            ran = subprocess.run([fake, "-c", "import sys; print(sys.argv[0] or sys.executable)"
                                  "; print(sys.executable)"], capture_output=True, text=True,
                                 timeout=120, stdin=subprocess.DEVNULL,
                                 creationflags=supervise.CREATE_NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired) as e:
            return None, f"py.exe could not be run as a redirector: {e}"
        picked = ran.stdout.strip().splitlines()[-1:] or [""]
        if ran.returncode != 0 or not hostprocs.same_exe(picked[0], base):
            return None, (f"py.exe picks {picked[0] or ran.stderr.strip()[:80]!r}, not this "
                          f"interpreter ({base})")
        return fake, None

    def venv_python(self):
        """python.exe of a virtual environment made for this suite (no pip: about a
        second). On Windows it is a redirector that runs the real interpreter as its
        child, which is how IgorLM's daemon runs."""
        if self._venv is None:
            self._venv = os.path.join(self.dir, "venv")
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", self._venv],
                           check=True, capture_output=True, timeout=300)
        return os.path.join(self._venv, "Scripts", "python.exe")

    def register(self, tag, mode, *args, python=None, **spec):
        """Register a test unit running the stand-in in `mode`. Returns the unit name."""
        unit = self.unit(tag)
        spec.setdefault("restart_sec", 1.0)
        made = hostservices.register(hostservices.ServiceSpec(
            unit=_test_name(unit), argv=self.command(tag, mode, *args, python=python),
            description=f"IgorLM test service {tag} (safe to delete)", **spec),
            service_dir=self.services)
        assert made.ok, made
        return unit

    def supervise(self, tag, mode, *args, python=None, env=None, **options):
        """Start a supervisor directly (no task) around the stand-in. (name, Popen). `env`:
        the supervisor's environment (default: this process's)."""
        name = _test_name(self.unit(tag))[:-len(".service")]
        line = supervise.command_line(
            supervise.windowless(sys.executable), name, self.services,
            list(self.command(tag, mode, *args, python=python)), **options)
        proc = subprocess.Popen(line, env=env, creationflags=supervise.CREATE_NO_WINDOW)
        self.procs.append(proc)
        return name, proc

    # ---- what the stand-ins recorded ---------------------------------------------------
    def events(self, tag, event=None):
        try:
            with open(os.path.join(self.out, tag + ".jsonl"), encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        except OSError:
            return []
        return [r for r in rows if event is None or r.get("event") == event]

    def started(self, tag, count=1, seconds=WAIT_S):
        """Wait until the stand-in `tag` has started `count` times; its start events."""
        got = wait_for(lambda: len(self.events(tag, "start")) >= count, seconds)
        assert got, f"{tag}: {len(self.events(tag, 'start'))} of {count} starts in {seconds} s"
        return self.events(tag, "start")

    def state(self, unit):
        return supervise.view(supervise.read(self.services, hostservices.task_name(unit)))

    def log(self, unit):
        try:
            with open(supervise.log_path(self.services, hostservices.task_name(unit)),
                      encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    # ---- the end -------------------------------------------------------------------------
    def close(self):
        """Stop and delete every unit made here, then prove nothing is left: no task and no
        supervisor of this suite, and no stand-in process alive. Raises AssertionError
        naming what was left (after removing it)."""
        left = []
        try:
            for unit in self.units:
                hostservices.stop(_test_name(unit))
            for unit in self.units:
                wait_for(lambda u=unit: not self.state(u).live, 15)
                if hostservices.definition(unit)[0] is not None:
                    hostservices.unregister(_test_name(unit))
            for proc in self.procs:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(15)
            mine = f"-p{os.getpid()}-"
            left += [f"task {n}" for n in test_tasks() if mine in n]
            left += [f"supervisor {n} (pid {p})" for p, (n, _d) in test_supervisors().items()
                     if mine in n]
            if left:
                sweep(mine_too=True)
            time.sleep(0.2)
            # every process on the machine whose command line names this suite's stand-in
            # (the stand-ins themselves, and a supervisor around one)
            for pid in hostprocs.pids():
                if pid != os.getpid() and self.standin in (hostprocs.cmdline(pid) or []):
                    left.append(f"process {pid} ({' '.join(hostprocs.cmdline(pid) or [])})")
                    try:
                        hostprocs.kill(pid)
                    except OSError:
                        pass
        finally:
            if self._old_dir is None:
                os.environ.pop(hostservices.DIR_ENV, None)
            else:
                os.environ[hostservices.DIR_ENV] = self._old_dir
            shutil.rmtree(self.dir, ignore_errors=True)
        swept = sweep()
        assert not left, f"left behind (now removed): {left}"
        print(f"  nothing left behind: no {PREFIX}* task or supervisor of this suite, no "
              f"stand-in process (swept from earlier runs: {self.swept + swept or 'nothing'})")
