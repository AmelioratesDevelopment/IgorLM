"""Stop a daemon the way its service manager stops it: one call, the same on Linux and Windows.

A suite that starts the real daemon in a process of its own and then "stops the service" has
to deliver what the service manager delivers. Anything else tests another path, or none:

  Linux    systemd stops a unit with SIGTERM to its main process. request() sends SIGTERM to
           the one pid, nothing more (no control-group kill).
  Windows  has no SIGTERM to send: there Popen.send_signal(SIGTERM) and Popen.terminate() are
           TerminateProcess, which ends the process at once and runs none of its code. The
           service's supervisor (igorlm/hostos/supervise.py, "Stop") starts the command with a
           console of its own that has no window, as the head of its own process group, and a
           stop sends CTRL_BREAK to that group, which a Python program receives as
           signal.SIGBREAK. request() delivers exactly that, with the supervisor's own function
           (supervise._break_group: FreeConsole, AttachConsole(pid),
           GenerateConsoleCtrlEvent(CTRL_BREAK, pid)), run in a short-lived helper process:
           sending a console event means leaving one's own console for the target's, and a
           test must not do that to itself (its output would go nowhere afterwards).

    popen_kwargs()    Popen keyword arguments that start a daemon as its service manager does:
                      a new session on Linux; on Windows its own process group and its own
                      windowless console (the supervisor's creation flags)
    request(proc)     ask the Popen `proc` to stop; True when the request was delivered

Who receives the request. Linux: the one process. Windows: every process of the daemon's
group that shares its console, so the daemon and whatever it started without a group of its
own, exactly as under the real supervisor. A test whose point is that the daemon itself ends
one of its children must therefore give that child a reason to outlive the request (a child
that ignores SIGBREAK), or the request alone ends it and proves nothing.

The exit that follows. A daemon with no handler dies of the request on both systems. One
with a handler exits as it chooses; igorlm/shutdown.py says how the http daemon does.

On Windows request() costs one interpreter start (measured: 0.10 s), which a caller that
times the exit from before the call includes in its measure.

Stdlib and igorlm.hostos only; not a suite (no TESTS list).
"""
import os
import signal
import subprocess
import sys

from igorlm.hostos import WINDOWS      # the repo root is on sys.path of every suite
from igorlm.hostos import procs as hostprocs
from igorlm.hostos import supervise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELPER_WAIT_S = 30
# The helper's program: argv[1] the pid whose group gets the CTRL_BREAK, argv[2] the repo root.
_BREAK = ("import sys; sys.path.insert(0, sys.argv[2]); "
          "from igorlm.hostos import supervise; "
          "sys.exit(0 if supervise._break_group(int(sys.argv[1])) else 1)")


def popen_kwargs():
    """Popen keyword arguments for a daemon that request() can stop (module docstring)."""
    return hostprocs.detached_kwargs()


def request(proc):
    """Ask `proc` (a Popen started with popen_kwargs()) to stop, as its service manager
    would. True when the request was delivered; False when `proc` has already exited or, on
    Windows, has no console to reach it through. Returns at once: the exit is the caller's to
    wait for."""
    if proc.poll() is not None:
        return False
    if not WINDOWS:
        proc.send_signal(signal.SIGTERM)
        return True
    helper = subprocess.run([sys.executable, "-c", _BREAK, str(proc.pid), ROOT],
                            stdin=subprocess.DEVNULL, timeout=HELPER_WAIT_S,
                            creationflags=supervise.CREATE_NO_WINDOW)
    return helper.returncode == 0
