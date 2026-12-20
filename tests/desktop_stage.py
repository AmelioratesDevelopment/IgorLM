"""A process with a desktop, or without one, made for real on Linux and on Windows.

IgorLM opens the report or the dashboard in a browser only when its process is on the
desktop (igorlm/performance.py no_desktop_reason). What "on the desktop" is differs by
system, so a test that needs one case or the other asks here:

    command(argv, desktop, python=None)
        -> (argv to start, environment changes, the reason expected)
    recording_opener(directory) -> (the opener program, its log)
    opened(log, wait_s)         -> the targets the opener was given, one a call
    clean(env, extra)           an environment that says nothing about desktops or openers
    closed(env, extra)          clean(), with IGORLM_NO_OPEN=1: nothing can be opened
    watched(opener, env, extra) clean(), with IGORLM_OPEN_COMMAND naming the stand-in opener

  desktop=False   the command runs with no desktop; the reason is the text the run must
                  give for not opening anything
  desktop=True    the command runs on a desktop; the reason is None. Raises NoDesktop when
                  this machine cannot give it one (see below).

  Linux    the environment decides, so it is the environment that is staged: without
           DISPLAY and WAYLAND_DISPLAY there is no desktop, with DISPLAY=:0 there is one.
           RULE_VARS are the variables the rule reads; clean(env) drops them, so a test never
           depends on the shell it was started from.
  Windows  the process's window station decides, and the environment says nothing. A
           process WITHOUT a desktop is this file run as a program: it moves itself to a new
           window station that has no display (what a service and an ssh session are given;
           an ordinary user may create one), then runs the Python script it was given in
           that same process. A process WITH a desktop is any process of a logged-on user's
           session: the test's own, when hostos.desktop.session() says so. A test run
           started from a service has none to give, and NoDesktop says that.

`argv` must be a Python script and its arguments, as the suites start everything
(`[sys.executable, script, ...]` is built here; `python` is another interpreter and its
options, such as [the system python, "-I"]).

NOTHING A TEST STARTS MAY REACH A PERSON'S SCREEN. On Windows a test process is itself on
the desktop, so an unguarded run of the launcher or of a report hands its page to the real
browser of whoever runs the suite (it happened: a launch test's failure page opened in a
developer's browser). Three rules, which this file makes easy to keep:

  * a child that is not expected to open anything gets closed(): IGORLM_NO_OPEN=1, which
    the one opener (igorlm/hostos/desktop.py open) obeys before anything else. The test
    runner and CI set the same variable for every suite, as a second line;
  * a child that IS expected to open something gets watched(): IGORLM_NO_OPEN removed and
    IGORLM_OPEN_COMMAND naming a stand-in this file installs (recording_opener, through
    tests/standin.py), which only writes its argument to a log. With that variable set the
    opener tries nothing else, so even a failed stand-in opens nothing;
  * a child that must have no desktop for a rule other than the switch (the "no display"
    reason) gets command(..., desktop=False) and still watched(): staged headless, and with
    a stand-in opener in case the staging did not take.

A test helper, not product code. Stdlib and igorlm only; not a suite (no TESTS list).
"""
import os
import sys
import time

_PATH_AS_STARTED = list(sys.path)      # before this file adds the repo root (see __main__)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _dir in (os.path.dirname(os.path.abspath(__file__)), ROOT):     # -I leaves both out
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
import standin  # noqa: E402  (beside this file)
from igorlm.hostos import desktop as hostdesktop  # noqa: E402

RULE_VARS = ("DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "SSH_TTY", "XDG_SESSION_TYPE")
SWITCHES = (hostdesktop.NO_OPEN_VAR, hostdesktop.OPEN_COMMAND_VAR)
# The stand-in opener: appends its one argument, one line a call, to the log beside it.
_RECORDER = ("import os, sys\n"
             "log = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'opened.log')\n"
             "with open(log, 'a', encoding='utf-8') as f:\n"
             "    f.write(' '.join(sys.argv[1:]) + '\\n')\n")
LOCAL_DESKTOP = {"DISPLAY": ":0"}
NO_DISPLAY = "no display here (DISPLAY and WAYLAND_DISPLAY unset)"
# Whether the environment is what decides on this system (hostdesktop.session() has no
# answer of its own). Where it is False, the cases of the environment rule cannot be staged
# through a real run: the rule itself is pure and is tested over fixed environments.
ENVIRONMENT_DECIDES = hostdesktop.session() is None


class NoDesktop(Exception):
    """This machine cannot give a test process a desktop (the suite runs outside one)."""


def clean(env=None, extra=None):
    """`env` (default: this process's) without RULE_VARS and SWITCHES, plus `extra`: what
    the desktop rule is judged over. NOT for a child that could open something."""
    env = {k: v for k, v in (os.environ if env is None else env).items()
           if k not in RULE_VARS and k not in SWITCHES}
    env.update(extra or {})
    return env


def closed(env=None, extra=None):
    """clean() with IGORLM_NO_OPEN=1: the environment of a child that must open nothing."""
    return clean(env, {**(extra or {}), hostdesktop.NO_OPEN_VAR: "1"})


def watched(opener, env=None, extra=None):
    """clean() with IGORLM_OPEN_COMMAND=`opener` (recording_opener()'s program): the
    environment of a child whose opening, or not opening, the test observes."""
    return clean(env, {**(extra or {}), hostdesktop.OPEN_COMMAND_VAR: opener})


def recording_opener(directory):
    """Install the stand-in opener in `directory` (created when missing). Returns (the
    program to name in IGORLM_OPEN_COMMAND, the log it appends each target to)."""
    os.makedirs(directory, exist_ok=True)
    log = os.path.join(directory, "opened.log")
    if os.path.exists(log):
        os.remove(log)
    return standin.program(directory, "recording-opener", _RECORDER), log


def opened(log, wait_s=0.0):
    """The targets the stand-in recorded, polling up to `wait_s` for the first."""
    deadline = time.monotonic() + wait_s
    while True:
        if os.path.exists(log) and os.path.getsize(log):
            with open(log, encoding="utf-8") as f:
                return f.read().split("\n")[:-1]
        if time.monotonic() >= deadline:
            return []
        time.sleep(0.05)


def command(argv, desktop, python=None):
    """(argv to start, environment changes, expected reason): module docstring."""
    python = [sys.executable] if python is None else list(python)
    script = [*python, *argv]
    if ENVIRONMENT_DECIDES:
        return (script, dict(LOCAL_DESKTOP), None) if desktop else (script, {}, NO_DISPLAY)
    if not desktop:
        return [*python, os.path.abspath(__file__), *argv], {}, hostdesktop.NO_SESSION
    if not hostdesktop.session():
        raise NoDesktop("this test run has no desktop session of its own (it was started "
                        "from a service or over ssh), so a run on the desktop cannot be made")
    return script, {}, None


def _leave_the_desktop():
    """Move this process to a new window station without a display. Raises OSError."""
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.CreateWindowStationW.restype = wintypes.HANDLE
    user32.CreateWindowStationW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                            ctypes.c_void_p)
    user32.SetProcessWindowStation.argtypes = (wintypes.HANDLE,)
    all_access = 0x000F037F                       # WINSTA_ALL_ACCESS
    station = user32.CreateWindowStationW(None, 0, all_access, None)
    if not station or not user32.SetProcessWindowStation(station):
        raise ctypes.WinError(ctypes.get_last_error())


if __name__ == "__main__":
    import runpy
    _leave_the_desktop()
    if hostdesktop.session() is not False:
        sys.exit("desktop_stage: this process still reads as on the desktop")
    sys.argv = sys.argv[1:]
    # The module search path the script would have had if Python had started it itself: this
    # file's directory, where Python put it first (not in isolated mode, -I), becomes the
    # script's; the directories this file added are taken out again.
    here = os.path.dirname(os.path.abspath(__file__))
    path = list(_PATH_AS_STARTED)
    if path and os.path.abspath(path[0]) == here:
        path[0] = os.path.dirname(os.path.abspath(sys.argv[0]))
    sys.path[:] = path
    runpy.run_path(sys.argv[0], run_name="__main__")
