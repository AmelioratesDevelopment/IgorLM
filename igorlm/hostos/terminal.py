"""Is a person at the other end of this stream: a terminal, as against a file, a pipe or
nothing at all.

  interactive(stream)   True when `stream` (default: sys.stdin) is a terminal a person can
                        type on or read

A command that asks "Continue? [y/N]" must not ask a stream nobody answers: it refuses
instead and names the flag that confirms.

  Linux    the stream's isatty(): a terminal is a tty, and /dev/null is not one.
  Windows  isatty() is not enough there: it is true for every character device, and NUL (what
           a stream redirected to "nothing" is) is one, so a command started with no input
           would wait for an answer that cannot come. A console is the device whose console
           mode can be read (GetConsoleMode), so the stream must pass both.

Never raises: a closed stream, or one with no file descriptor, is not interactive. Stdlib
only (ctypes and msvcrt on Windows).
"""
import sys

from igorlm.hostos import WINDOWS


def _is_tty(stream):
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError, ValueError):
        return False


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
