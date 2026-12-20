"""Stand-in programs a test starts by path, the same on Linux and on Windows.

A test double that has to be STARTED (a fake `llama-server`, a fake `lms`, a fake `clew-mcp`)
used to be a shell script with a `#!` line and the execute bit. Windows starts no file by its
`#!` line ("WinError 193: not a valid Win32 application") and has no /bin/sh. Here the
stand-in is written once, in Python, and installed so that the code under test starts it by
path exactly as it starts the real program:

  Linux    <dir>/<name>        the source under a `#!<this interpreter>` line, mode 0755
  Windows  <dir>/<name>.py     the source
           <dir>/<name>.cmd    a one-line shim: this interpreter runs the source with the
                               same arguments, and its exit code is handed back

    program(directory, name, source) -> the path to start

The returned path is what igorlm.hostos.tools.program(directory, name) finds, so discovery
code under test sees the stand-in as it sees the real program.

Limits, so a test does not lean on what is not there:
  * On Windows the process started is cmd.exe and the Python stand-in is its child. A test
    that must stop "the" process, or read its pid, starts the source directly instead:
    [sys.executable, source_path(...)], as tests/test_vision_cpu_engine.py's RTM-02 does.
  * cmd.exe reads `%`, `^`, `&`, `|`, `<`, `>` in arguments its own way. Pass plain arguments.

Stdlib and igorlm.hostos only (which system this is: the host layer's one answer); not a
suite (no TESTS list).
"""
import os
import sys

from igorlm.hostos import WINDOWS      # the repo root is on sys.path of every suite


def source_path(directory, name):
    """Where program() puts the Python source of the stand-in `name`."""
    return os.path.join(directory, name + ".py" if WINDOWS else name)


def program(directory, name, source):
    """Install the stand-in `name` in `directory` (which must exist) and return the path to
    start. `source` is Python; inside it `__file__` is its own path in `directory`."""
    script = source_path(directory, name)
    with open(script, "w", encoding="utf-8", newline="\n") as f:
        if not WINDOWS:
            f.write(f"#!{sys.executable}\n")
        f.write(source)
    if not WINDOWS:
        os.chmod(script, 0o755)
        return script
    shim = os.path.join(directory, name + ".cmd")
    with open(shim, "w", encoding="utf-8", newline="\r\n") as f:
        f.write(f'@"{sys.executable}" "%~dp0{name}.py" %*\n@exit /b %ERRORLEVEL%\n')
    return shim
