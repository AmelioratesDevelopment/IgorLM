"""A real terminal for a program under test, the same on Linux and on Windows (not a suite).

A command that asks "Run it? [y/N]" first checks that a person is at the other end
(igorlm/hostos/terminal.py), so it can only be tested with a terminal on its stdin and stdout
and something typing the answer:

    run(argv, env=..., cwd=..., prompt=None, answer=None, timeout=90) -> (exit code, text)

starts `argv` with a terminal of its own on stdin, stdout and stderr; when `prompt` appears
in what it prints, types `answer` and Enter, once; returns its exit code and everything it
printed, as text.

  Linux    a pseudo-terminal (pty.openpty): the program gets the slave end, this process
           reads and writes the master.
  Windows  a pseudo-console (CreatePseudoConsole, Windows 10 1809 and later): the program is
           attached to a console of its own that has no window, whose input and output are
           two pipes of this process. What the pipe carries is the console's SCREEN, drawn
           with terminal control sequences, so the text returned is that stream with the
           sequences taken out (a cursor move to the right is the blanks it skips). A line
           longer than the screen is wide would be wrapped by the console: COLUMNS is wide
           enough that no line of IgorLM's is.

Nothing opens on the desktop on either system: a pseudo-terminal and a pseudo-console have
no window.

MOCKING (RULE 5): none. The terminal is the system's own, and isatty() / GetConsoleMode say
so to the program.

Stdlib only (ctypes on Windows).
"""
import os
import re
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from igorlm.hostos import WINDOWS  # noqa: E402

COLUMNS, ROWS = 400, 60
EXIT_WAIT_S = 10

# A control sequence (CSI ... final byte), an operating-system command (OSC ... BEL or ST),
# and the two-character escapes.
_CURSOR_RIGHT = re.compile(r"\x1b\[(\d*)C")
_CONTROL = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")


def plain(text):
    """`text` as a console drew it, without its control sequences: a cursor move to the right
    becomes the blanks it skips, every other sequence goes."""
    text = _CURSOR_RIGHT.sub(lambda m: " " * int(m.group(1) or 1), text)
    return _CONTROL.sub("", text)


if WINDOWS:
    import ctypes
    import _winapi
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _EXTENDED_STARTUPINFO_PRESENT = 0x00080000
    _CREATE_UNICODE_ENVIRONMENT = 0x00000400
    _PSEUDOCONSOLE = 0x00020016            # PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE
    _STARTF_USESTDHANDLES = 0x00000100

    class _Coord(ctypes.Structure):
        _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]

    class _StartupInfo(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR),
                    ("lpDesktop", wintypes.LPWSTR), ("lpTitle", wintypes.LPWSTR),
                    ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
                    ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD),
                    ("dwXCountChars", wintypes.DWORD), ("dwYCountChars", wintypes.DWORD),
                    ("dwFillAttribute", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                    ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD),
                    ("lpReserved2", ctypes.c_void_p), ("hStdInput", wintypes.HANDLE),
                    ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE)]

    class _StartupInfoEx(ctypes.Structure):
        _fields_ = [("StartupInfo", _StartupInfo), ("lpAttributeList", ctypes.c_void_p)]

    class _ProcessInformation(ctypes.Structure):
        _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
                    ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD)]

    _k32.CreatePseudoConsole.argtypes = (_Coord, wintypes.HANDLE, wintypes.HANDLE,
                                         wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p))
    _k32.CreatePseudoConsole.restype = ctypes.c_long
    _k32.ClosePseudoConsole.argtypes = (ctypes.c_void_p,)
    _k32.ClosePseudoConsole.restype = None
    _k32.InitializeProcThreadAttributeList.argtypes = (
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_size_t))
    _k32.UpdateProcThreadAttribute.argtypes = (
        ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p)
    _k32.DeleteProcThreadAttributeList.argtypes = (ctypes.c_void_p,)
    _k32.DeleteProcThreadAttributeList.restype = None
    _k32.CreateProcessW.argtypes = (
        wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL,
        wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR, ctypes.POINTER(_StartupInfoEx),
        ctypes.POINTER(_ProcessInformation))
    _k32.ReadFile.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                              ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p)
    _k32.WriteFile.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                               ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p)
    _k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    _k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    _k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)

    def _fail(what):
        raise OSError(f"{what} failed: {ctypes.WinError(ctypes.get_last_error())}")

    def _environment_block(env):
        """`env` as CreateProcessW takes it: NAME=VALUE strings, each ended by a NUL, sorted
        by name as Windows expects, and one more NUL at the end."""
        text = "".join(f"{k}={v}\0" for k, v in sorted(env.items(), key=lambda kv: kv[0].upper()))
        return ctypes.create_unicode_buffer(text + "\0", len(text) + 1)

    def _attribute_list(console):
        """(buffer, pointer) of a process attribute list that attaches the new process to
        the pseudo-console `console`."""
        size = ctypes.c_size_t()
        _k32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
        buffer = ctypes.create_string_buffer(size.value)
        if not _k32.InitializeProcThreadAttributeList(buffer, 1, 0, ctypes.byref(size)):
            _fail("InitializeProcThreadAttributeList")
        if not _k32.UpdateProcThreadAttribute(buffer, 0, _PSEUDOCONSOLE, console,
                                              ctypes.sizeof(ctypes.c_void_p), None, None):
            _fail("UpdateProcThreadAttribute")
        return buffer

    def _drain(handle, chunks):
        """Read the console's output pipe until its other end is closed."""
        buffer = ctypes.create_string_buffer(4096)
        got = wintypes.DWORD()
        while _k32.ReadFile(handle, buffer, len(buffer), ctypes.byref(got), None) and got.value:
            chunks.append(buffer.raw[:got.value])

    def _type(handle, text):
        data = text.encode("utf-8")
        done = wintypes.DWORD()
        if not _k32.WriteFile(handle, data, len(data), ctypes.byref(done), None):
            _fail("WriteFile to the console's input")

    def run(argv, *, env, cwd, prompt=None, answer=None, timeout=90):
        """Run `argv` on a pseudo-console of its own; when `prompt` appears, type `answer`
        and Enter, once. Returns (exit code, everything the console drew as plain text)."""
        in_read, in_write = _winapi.CreatePipe(None, 0)
        out_read, out_write = _winapi.CreatePipe(None, 0)
        console = ctypes.c_void_p()
        failed = _k32.CreatePseudoConsole(_Coord(COLUMNS, ROWS), in_read, out_write, 0,
                                          ctypes.byref(console))
        _winapi.CloseHandle(in_read)            # the console holds its own copies now
        _winapi.CloseHandle(out_write)
        if failed:
            _winapi.CloseHandle(in_write)
            _winapi.CloseHandle(out_read)
            raise OSError(f"CreatePseudoConsole failed: HRESULT {failed & 0xFFFFFFFF:#010x}")
        chunks, proc = [], _ProcessInformation()
        reader = threading.Thread(target=_drain, args=(out_read, chunks), daemon=True)
        reader.start()
        attributes = _attribute_list(console)
        try:
            start = _StartupInfoEx()
            start.StartupInfo.cb = ctypes.sizeof(_StartupInfoEx)
            # "These are the standard handles", and none is given: the program then takes
            # the console's own. Left out, a program started by a process whose output is
            # redirected (a suite under a runner) is handed that process's pipes instead,
            # and never sees the console it is attached to (measured 2026-12-20).
            start.StartupInfo.dwFlags = _STARTF_USESTDHANDLES
            start.lpAttributeList = ctypes.cast(attributes, ctypes.c_void_p)
            line = ctypes.create_unicode_buffer(subprocess.list2cmdline(argv))
            if not _k32.CreateProcessW(
                    None, line, None, None, False,
                    _EXTENDED_STARTUPINFO_PRESENT | _CREATE_UNICODE_ENVIRONMENT,
                    _environment_block(env), cwd, ctypes.byref(start), ctypes.byref(proc)):
                _fail(f"starting {argv[0]}")
            _k32.CloseHandle(proc.hThread)
            answered, deadline = prompt is None, time.monotonic() + timeout
            while _k32.WaitForSingleObject(proc.hProcess, 50) != 0:
                if not answered and prompt in plain(b"".join(chunks).decode("utf-8", "replace")):
                    _type(in_write, answer + "\r")
                    answered = True
                if time.monotonic() >= deadline:
                    _k32.TerminateProcess(proc.hProcess, 1)
                    _k32.WaitForSingleObject(proc.hProcess, EXIT_WAIT_S * 1000)
                    break
            code = wintypes.DWORD()
            _k32.GetExitCodeProcess(proc.hProcess, ctypes.byref(code))
        finally:
            _k32.ClosePseudoConsole(console)    # draws what is left, then closes its pipes
            reader.join(EXIT_WAIT_S)
            _k32.DeleteProcThreadAttributeList(attributes)
            if proc.hProcess:
                _k32.CloseHandle(proc.hProcess)
            _winapi.CloseHandle(in_write)
            _winapi.CloseHandle(out_read)
        return code.value, plain(b"".join(chunks).decode("utf-8", "replace"))
else:
    import pty
    import select

    def run(argv, *, env, cwd, prompt=None, answer=None, timeout=90):
        """Run `argv` on a pseudo-terminal of its own; when `prompt` appears, type `answer`
        and Enter, once. Returns (exit code, everything printed)."""
        master, slave = pty.openpty()
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=slave, stdout=slave,
                                stderr=slave, start_new_session=True)
        os.close(slave)
        out, answered, deadline = b"", prompt is None, time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                ready, _w, _x = select.select([master], [], [], 0.2)
                if ready:
                    try:
                        chunk = os.read(master, 4096)
                    except OSError:                       # the child closed the terminal
                        break
                    if not chunk:
                        break
                    out += chunk
                if not answered and prompt.encode() in out:
                    os.write(master, answer.encode() + b"\n")
                    answered = True
                if proc.poll() is not None and not ready:
                    break
            rc = proc.wait(timeout=EXIT_WAIT_S)
        finally:
            if proc.poll() is None:
                proc.kill()
            os.close(master)
        return rc, out.decode("utf-8", "replace")
