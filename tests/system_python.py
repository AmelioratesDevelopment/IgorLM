"""The system's own Python, started in an environment built from nothing, for the suites that
pin "this module runs where igorlmctl and the installer run it".

`igorlmctl`, the installer and the hooks run IgorLM's stdlib-only modules on the system's
Python, never on the daemon's virtualenv. A suite that pins that a module works there starts
that interpreter itself, the same way on Linux and on Windows:

    exe()                    the system's Python: the name it has on this system
                             (igorlm.hostos.shell.PYTHON: python3 | python) as PATH finds it
    env(home, **more)        an environment for it, built from nothing and rooted at the
                             throwaway `home`
    run(args, home, **kw)    subprocess.run of `exe() *args` in that environment, from the
                             repo root, output captured as text

The interpreter is named by its full path. Windows does not look a bare `python` up on PATH
first: it starts the python.exe beside the program that asks, which for a suite running on
the virtualenv is the virtualenv's own.

The environment holds the home (HOME, and USERPROFILE where the system names it there), a
PATH with the interpreter's own folder and nothing else, LC_ALL=C.UTF-8, and what a Windows
process cannot start without (tests/bench_fixture.py system_env; nothing on Linux). Python's
UTF-8 mode is set the way igorlmctl sets it for the modules it starts
(igorlm.hostos.launchers.python_utf8: PYTHONUTF8=1 on Windows, nothing on Linux, where a
Python writes UTF-8 already), so a child's text is UTF-8 on both and is read as UTF-8 here.

Test helper, not product code. Stdlib, igorlm.hostos and tests/bench_fixture.py only; not a
suite (no TESTS list).
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "tests") not in sys.path:      # a suite started from another directory
    sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench_fixture  # noqa: E402  beside this file: what names the home, what a child needs
from igorlm.hostos import launchers as hostlaunchers  # noqa: E402
from igorlm.hostos import shell as hostshell  # noqa: E402

RUN_TIMEOUT_S = 60
home_vars = bench_fixture.home_vars     # {variable: home}: HOME, and USERPROFILE where it is


def exe():
    """The full path of the system's Python (hostshell.PYTHON on PATH). A system without one
    cannot run igorlmctl either, so that is a failure here, never a skip."""
    found = shutil.which(hostshell.PYTHON)
    assert found, f"no {hostshell.PYTHON} on PATH: the system's Python is what igorlmctl runs on"
    return os.path.realpath(found)


def env(home, **more):
    """An environment built from nothing and rooted at the throwaway `home` (module
    docstring). `more` adds or overrides variables."""
    out = bench_fixture.system_env(home)
    out.update(home_vars(home), PATH=os.path.dirname(exe()), LC_ALL="C.UTF-8")
    hostlaunchers.python_utf8(out)
    out.update(more)
    return out


def run(args, home, timeout=RUN_TIMEOUT_S, **more):
    """Run the system's Python with `args` from the repo root, in env(home, **more). Returns
    the CompletedProcess, stdout and stderr as text (UTF-8)."""
    return subprocess.run([exe(), *args], cwd=ROOT, env=env(home, **more), capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout)
