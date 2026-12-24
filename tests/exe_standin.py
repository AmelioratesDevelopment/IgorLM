"""A stand-in PROGRAM FILE at a path the test chooses, the same on Linux and on Windows (not
a suite: no TESTS list).

Code that finds a process by the program it runs (LM Studio's app by its executable's path,
an engine by the folder its executable lies in) can only be shown a stand-in whose program
file IS at the staged path: the system reports the file a process was started from, and for
a script that is the interpreter, wherever the script lies. So the stand-in here is a copy
of this Python's own program file under the staged name. What it does is the Python source
the test gives it, so one stand-in sleeps, another ignores the request to stop, another
starts a child first.

    path(wanted)              the path the stand-in will have: `wanted`, with `.exe` on Windows
    install(wanted)           put the stand-in there (its folder is made) and return path()
    env(base=None)            the environment a stand-in is started in (see below)
    start(exe, source, *args) start it, running `source` with `args` in sys.argv[1:], and
                              return the Popen once the SOURCE says it is ready: it prints
                              READY when everything it sets up is in place (a handler, a
                              child), so a test never signals it too early
    SLEEP                     a source that says READY and sleeps
    IGNORES_TERM              a source that ignores SIGTERM, then says READY and sleeps
    runs(pid, exe)            whether `pid` is alive and runs the stand-in `exe`

Why a copy needs an environment: away from its installation the interpreter no longer finds
its standard library by looking around itself, so env() names the installation
(PYTHONHOME). On Windows the program also needs the libraries that lie beside it
(python3xx.dll, the C runtime), which install() copies along. Both measured on Windows 11
with Python 3.11 and 3.13, from an installed Python and from a virtual environment.

This replaces a copy of the `sleep` binary, which the dashboard's power suite used on Linux:
Windows has no `sleep`, and on a system whose `sleep` is one multi-call binary (Ubuntu 26.04's
Rust coreutils) the copy exits at once under another name. Stdlib and igorlm.hostos only.
"""
import os
import shutil
import subprocess
import sys

from igorlm.hostos import WINDOWS      # the repo root is on sys.path of every suite
from igorlm.hostos import procs as hostprocs
from igorlm.hostos import tools as hosttools

READY = "READY"
READY_WAIT_S = 30.0
SLEEP = f"import time\nprint({READY!r}, flush=True)\ntime.sleep(600)\n"
IGNORES_TERM = ("import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                f"print({READY!r}, flush=True)\ntime.sleep(600)\n")


def _program():
    """This Python's real program file (never a virtual environment's redirector or link)."""
    return os.path.realpath(getattr(sys, "_base_executable", None) or sys.executable)


def path(wanted):
    """The path of the stand-in asked for at `wanted`, as this system starts programs."""
    return os.path.join(os.path.dirname(wanted), hosttools.exe_name(os.path.basename(wanted)))


def install(wanted):
    """Install a stand-in at `wanted` and return the path to start (path(wanted))."""
    exe = path(wanted)
    folder = os.path.dirname(exe)
    os.makedirs(folder, exist_ok=True)
    program = _program()
    shutil.copyfile(program, exe)
    os.chmod(exe, 0o755)
    if WINDOWS:                          # the libraries Windows loads from beside a program
        home = os.path.dirname(program)
        for name in os.listdir(home):
            if name.lower().endswith(".dll"):
                shutil.copyfile(os.path.join(home, name), os.path.join(folder, name))
    return exe


def env(base=None):
    """A copy of `base` (default: this process's environment) in which a stand-in finds the
    standard library of the Python it was copied from, and nothing of a virtual environment."""
    out = dict(os.environ if base is None else base)
    for name in ("PYTHONPATH", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__"):
        out.pop(name, None)
    out["PYTHONHOME"] = sys.base_prefix
    return out


def start(exe, source=SLEEP, *args):
    """Start the stand-in `exe` running `source`; the Popen, once the source printed READY.
    AssertionError when it ends first or says something else."""
    proc = subprocess.Popen([exe, "-c", source, *map(str, args)], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env(),
                            text=True)
    line = proc.stdout.readline().strip()
    if line != READY:
        proc.kill()
        _out, err = proc.communicate(timeout=READY_WAIT_S)
        raise AssertionError(f"the stand-in {exe} did not start: {line!r} {err.strip()[-400:]}")
    assert runs(proc.pid, exe), (hostprocs.exe(proc.pid), exe)
    return proc


def runs(pid, exe):
    """Whether `pid` is alive and the program the system says it runs is the stand-in `exe`
    (a process that has ended, or been collected, runs nothing)."""
    try:
        return hostprocs.same_exe(hostprocs.exe(pid), exe)
    except OSError:
        return False
