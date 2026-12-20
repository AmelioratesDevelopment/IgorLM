"""The desktop this process may or may not be on: whether a window opened from here would be
seen, and handing a file or a page to the desktop's own opener.

  session()        True when this process runs in a session with a visible desktop, False
                   when it provably does not, None when the system itself does not say
  NO_SESSION       the words for a False, as a "why nothing was opened" reason
  switched_off()   NO_OPEN ("IGORLM_NO_OPEN is set") when the environment forbids opening
                   anything, else None
  open(target)     hand a file path or a URL to the desktop's opener; whether one was started
  opener(target)   the command open() would start, or None for the system's own opener
  OPENERS          the opener programs looked for on PATH, in order

Two environment variables rule the opener, the same on both systems:

  IGORLM_NO_OPEN=1          nothing is ever opened: open() starts nothing and returns False,
                            and switched_off() gives the reason a caller prints, as it
                            prints "no display". For any run that must not reach a person's
                            screen: every test run sets it (tests/run_all.py, CI), because a
                            test process on Windows IS on the desktop and would otherwise
                            hand its pages to the real browser of whoever runs the suite.
  IGORLM_OPEN_COMMAND=PATH  the program at PATH is the opener, started as `PATH target`,
                            and nothing else is tried: when it cannot be started nothing is
                            opened. For a person who wants another opener, and for a test
                            that must see what would be opened (a stand-in it controls).
IGORLM_NO_OPEN wins over IGORLM_OPEN_COMMAND.

Whether there is a desktop.
  Linux    the system keeps no such fact for a process: what there is, is the environment
           (DISPLAY, WAYLAND_DISPLAY, the ssh variables, XDG_SESSION_TYPE). session() is
           None there, and the caller's rule over those variables decides
           (igorlm/performance.py no_desktop_reason, which bin/igorlmctl keeps a copy of).
  Windows  has none of those variables, so that rule always answered "no display" and no
           report or dashboard was ever opened. The system does keep the fact: every process
           belongs to a window station, and only the interactive one ("WinSta0", of a
           logged-on user's session) has a display. A service, a scheduled task that runs
           "whether the user is logged on or not" and an OpenSSH session are given a station
           without one. session() reads that flag (GetProcessWindowStation,
           GetUserObjectInformation: WSF_VISIBLE), and is False when it cannot be read: a
           doubt opens no window.

Opening, when neither variable says otherwise.
  Both     a program named `xdg-open`, else `gio` (run as `gio open`), when one is on PATH:
           what a Linux desktop provides.
  Windows  ships neither, and falls back to the shell's own "open" (os.startfile): the
           default browser for a page or an .html file, as a double click would.
The opener is started and not waited for, with its output discarded. Nothing is raised: a
host without an opener still has the file, and the caller has printed where it is.

Stdlib only (ctypes on Windows).
"""
import os
import shutil
import subprocess

from igorlm.hostos import WINDOWS

OPENERS = ("xdg-open", "gio")
NO_OPEN_VAR = "IGORLM_NO_OPEN"
OPEN_COMMAND_VAR = "IGORLM_OPEN_COMMAND"
NO_OPEN = f"{NO_OPEN_VAR} is set"
NO_SESSION = ("no display here (this process runs outside the desktop session: a service, a "
              "background task or an ssh session)")
_GIO_VERB = "open"

if WINDOWS:
    import ctypes
    from ctypes import wintypes

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _UOI_FLAGS = 1
    _WSF_VISIBLE = 0x0001

    class _UserObjectFlags(ctypes.Structure):
        _fields_ = [("fInherit", wintypes.BOOL), ("fReserved", wintypes.BOOL),
                    ("dwFlags", wintypes.DWORD)]

    _user32.GetProcessWindowStation.restype = wintypes.HANDLE
    _user32.GetProcessWindowStation.argtypes = ()
    _user32.GetUserObjectInformationW.argtypes = (
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD))

    def session():
        """Whether this process's window station has a display (module docstring). False
        when the station cannot be read."""
        station = _user32.GetProcessWindowStation()
        if not station:
            return False
        flags, needed = _UserObjectFlags(), wintypes.DWORD()
        if not _user32.GetUserObjectInformationW(station, _UOI_FLAGS, ctypes.byref(flags),
                                                 ctypes.sizeof(flags), ctypes.byref(needed)):
            return False
        return bool(flags.dwFlags & _WSF_VISIBLE)

    def _system_open(target):
        os.startfile(target)                    # the shell's "open" verb
        return True
else:
    def session():
        """None: Linux keeps no such fact for a process; the environment rule decides."""
        return None

    def _system_open(target):
        return False                            # no opener beyond those on PATH


def switched_off(env=None):
    """NO_OPEN when `env` (default: this process's environment) has IGORLM_NO_OPEN=1, which
    forbids opening anything; else None."""
    env = os.environ if env is None else env
    return NO_OPEN if env.get(NO_OPEN_VAR) == "1" else None


def opener(target, env=None):
    """The command that hands `target` to the opener: IGORLM_OPEN_COMMAND's program when
    `env` (default: this process's environment) names one, else the first of OPENERS on
    PATH. None when there is neither: the system's own opener, where it has one."""
    env = os.environ if env is None else env
    if env.get(OPEN_COMMAND_VAR):
        return [env[OPEN_COMMAND_VAR], target]
    for name in OPENERS:
        program = shutil.which(name)
        if program:
            return [program, target] if name != "gio" else [program, _GIO_VERB, target]
    return None


def open(target):       # noqa: A001  (hostdesktop.open reads as what it does)
    """Hand `target` (a file path or a URL) to the desktop's opener. True when an opener
    was started; False when IGORLM_NO_OPEN forbids it, when the system says this process
    has no desktop (session() is False), when there is no opener, or when it could not be
    started. Never raises."""
    if switched_off() or session() is False:
        return False
    argv = opener(target)
    try:
        if argv is None:
            return _system_open(target)
        subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except (OSError, ValueError):
        return False
