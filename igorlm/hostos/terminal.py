"""Is a person at the other end of this stream: a terminal, as against a file, a pipe or
nothing at all.

  interactive(stream)   True when `stream` (default: sys.stdin) is a terminal a person can
                        type on or read
  utf8_streams(newline) stdout and stderr write UTF-8, whatever the locale or code page
  ensure_streams()      stdout and stderr exist, also in a process started with none

A command that asks "Continue? [y/N]" must not ask a stream nobody answers: it refuses
instead and names the flag that confirms.

  Linux    the stream's isatty(): a terminal is a tty, and /dev/null is not one.
  Windows  isatty() is not enough there: it is true for every character device, and NUL (what
           a stream redirected to "nothing" is) is one, so a command started with no input
           would wait for an answer that cannot come. A console is the device whose console
           mode can be read (GetConsoleMode), so the stream must pass both.

utf8_streams: a command line run directly (`python -m igorlm.setup_check > out.txt`) writes
text with characters outside ASCII (a check mark, an arrow, a dash). Python encodes a
redirected stdout in the system's code page on Windows, where such a character raises
UnicodeEncodeError, and in the locale's charset on Linux (ASCII under LC_ALL=C). So every
command-line entry point calls it first: both streams become UTF-8 with errors="backslashreplace"
(a character that cannot be written never ends the run), and `newline`, when given, sets the
line end too ("\\n" on both systems for the commands whose output is read back). A stream that
cannot be reconfigured (a test's StringIO) is left alone.

ensure_streams: a process started without a console and without streams of its own has
sys.stdout and sys.stderr set to None, and the first line it prints ends it with
AttributeError where nobody sees why. That is every program a Windows shortcut starts on
pythonw.exe (the Start Menu entry "IgorLM": measured 2026-12-24, the launcher ended on its
first progress line and the dashboard never opened), and a Linux process started with its
output closed. ensure_streams() gives each missing stream a writer that discards what it is
handed, so the program runs as it does with a terminal. A program a shortcut starts calls it
first.

Never raises: a closed stream, or one with no file descriptor, is not interactive. Stdlib
only (ctypes and msvcrt on Windows).
"""
import os
import sys

from igorlm.hostos import WINDOWS


def _is_tty(stream):
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def ensure_streams():
    """Give sys.stdout and sys.stderr a discarding writer where the process has none (None:
    a windowless start). Streams that exist are left alone."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name, None) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115


def utf8_streams(newline=None):
    """Make sys.stdout and sys.stderr UTF-8 (errors="backslashreplace"); with `newline`, that
    line end as well. Streams that cannot be reconfigured are left alone."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if newline is None:
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")
            else:
                stream.reconfigure(encoding="utf-8", errors="backslashreplace", newline=newline)
        except (AttributeError, ValueError, OSError):
            pass


if WINDOWS:
    def interactive(stream=None):
        """Whether `stream` (default: sys.stdin) is a console: a tty whose console mode can
        be read."""
        stream = sys.stdin if stream is None else stream
        if not _is_tty(stream):
            return False
        try:
            import ctypes
            import msvcrt
            from ctypes import wintypes
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetConsoleMode.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
            mode = wintypes.DWORD()
            return bool(kernel32.GetConsoleMode(msvcrt.get_osfhandle(stream.fileno()),
                                                ctypes.byref(mode)))
        except (AttributeError, OSError, ValueError):
            return False
else:
    def interactive(stream=None):
        """Whether `stream` (default: sys.stdin) is a terminal."""
        return _is_tty(sys.stdin if stream is None else stream)
