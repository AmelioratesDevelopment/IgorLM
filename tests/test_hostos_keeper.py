#!/usr/bin/env python3
"""Tests for the host functions the model keeper, its lease and the LM Studio owner detection
stand on: the appended parts of igorlm/hostos/procs.py (STARTED_UNIT, zombie, started_at,
cgroup, service_session) and of igorlm/hostos/paths.py (open_nofollow, opened_owner,
runtime_dir). One contract on Linux and Windows.

Every test runs on both systems against real processes and real files. Where the two systems
keep different records (a cgroup on Linux, the services' session on Windows) the test says
which record each has and asserts the documented "none here" answer on the other. Pinned:

  * STARTED_UNIT names the unit started() counts in, and it is this system's;
  * started_at() of a child started now is now, on the wall clock (whole seconds on Linux);
    a process that is gone has none;
  * a child that has exited and was not collected is not running: zombie() says so on Linux,
    and on Windows it is not alive() at all; a live child is neither;
  * cgroup() is the process's control-group text on Linux and None on Windows;
    service_session() is None on Linux, and on Windows True for the System process (always in
    session 0) and a plain answer for this process;
  * open_nofollow() opens a regular file for reading and leaves it writable, renamable and
    deletable by others while open, raises FileNotFoundError for nothing, refuses a symbolic
    link AT the path with an error, and does not wait on a FIFO (Linux) or a named pipe
    (Windows), which is handed back and is not a regular file;
  * opened_owner() of a file this test wrote is owner() of its path: this user (or the
    administrators' group in an elevated Windows session); a file of the operating system's
    belongs to the administrator;
  * runtime_dir() is /run/user/<uid> on Linux and <profile>\\.local\\state on Windows, from the
    environment it is given.

Nothing is mocked. A symbolic link needs a privilege on Windows (developer mode, or an
elevated session); where this user has none the link case says so and the rest still runs.

Run: python3 tests/test_hostos_keeper.py
"""
import contextlib
import errno
import os
import stat
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm.hostos import WINDOWS, paths, procs  # noqa: E402

# A file of the operating system's own, readable by everyone, and not a link.
SYSTEM_FILE = (os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32",
                            "kernel32.dll") if WINDOWS else "/etc/passwd")
SLEEP = "import time; time.sleep(120)"


_COLLECTED = []        # see _exited_pid()


def _exited_pid():
    """The pid of a child that has exited and been collected. The Popen is kept: on Windows
    its handle keeps the number from being given to a new process while a test still asks
    about it (Windows reuses a free number at once; Linux only after the counter wraps)."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(30)
    _COLLECTED.append(child)
    return child.pid


def t01_the_unit_started_counts_in_is_named():
    assert procs.STARTED_UNIT == (procs.FILETIME if WINDOWS else procs.BOOT_TICKS)
    assert procs.BOOT_TICKS != procs.FILETIME and procs.BOOT_TICKS and procs.FILETIME
    mine = procs.started(os.getpid())
    assert isinstance(mine, int) and mine > 0, mine


def t02_started_at_is_the_wall_clock_start():
    before = time.time()
    child = subprocess.Popen([sys.executable, "-c", SLEEP])
    try:
        after = time.time()
        born = procs.started_at(child.pid)
        # Linux counts from a boot time in whole seconds; Windows records the instant
        assert born is not None and before - 1.5 <= born <= after + 1.5, (before, born, after)
        assert procs.started_at(os.getpid()) <= born + 1.5, "this process began first"
    finally:
        child.kill()
        child.wait(30)
    assert procs.started_at(_exited_pid()) is None, "a process that is gone has no start"
    assert procs.started_at(-1) is None and procs.started_at(True) is None


def t03_an_exited_child_that_was_not_collected_is_not_running():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        deadline = time.monotonic() + 30
        while procs.running_since(child.pid) is not None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert procs.running_since(child.pid) is None, "it has exited"
        # Linux keeps the entry until the parent collects it (a zombie); Windows keeps none
        assert procs.zombie(child.pid) or not procs.alive(child.pid), \
            (procs.zombie(child.pid), procs.alive(child.pid))
        assert procs.zombie(child.pid) is (not WINDOWS), procs.zombie(child.pid)
    finally:
        child.wait(30)
    assert procs.zombie(child.pid) is False, "collected: nothing is left"
    live = subprocess.Popen([sys.executable, "-c", SLEEP])
    try:
        assert procs.zombie(live.pid) is False and procs.running_since(live.pid) is not None
    finally:
        live.kill()
        live.wait(30)
    assert procs.zombie(-1) is False and procs.zombie(os.getpid()) is False


def t04_each_system_has_its_own_record_of_what_runs_a_process():
    me = os.getpid()
    if WINDOWS:
        assert procs.cgroup(me) is None, "Windows has no control groups"
        assert procs.service_session(me) in (True, False), procs.service_session(me)
        assert procs.service_session(4) is True, "the System process is in session 0"
    else:
        text = procs.cgroup(me)
        assert isinstance(text, str) and ":" in text and len(text) <= 4096, text
        assert procs.service_session(me) is None and procs.service_session(1) is None, \
            "Linux keeps no session for services: the cgroup names the service"
    gone = _exited_pid()
    assert procs.cgroup(gone) is None and procs.service_session(gone) is None
    for bad in (0, -1, True, None, "7"):
        assert procs.cgroup(bad) is None and procs.service_session(bad) is None, bad


def _symlink(target, link):
    """Make a symbolic link; False where Windows does not let this user make one."""
    try:
        os.symlink(target, link)
    except OSError as e:
        if WINDOWS and getattr(e, "winerror", None) == 1314:
            return False
        raise
    return True


@contextlib.contextmanager
def _never_answers(tmp):
    """A path with no regular file at it, where a plain open-and-read would wait for ever:
    a FIFO nobody writes to (Linux), a named pipe whose server never writes (Windows)."""
    if not WINDOWS:
        fifo = os.path.join(tmp, "fifo")
        os.mkfifo(fifo)
        yield fifo
        return
    from multiprocessing.connection import Listener
    name = rf"\\.\pipe\igorlm-test-{os.getpid()}-{os.urandom(4).hex()}"
    with Listener(name, family="AF_PIPE"):
        yield name


def t05_open_nofollow_opens_the_file_that_is_at_the_path():
    with tempfile.TemporaryDirectory() as d:
        plain = os.path.join(d, "plain.json")
        with open(plain, "wb") as f:
            f.write(b'{"a": 1}\n')
        fd = paths.open_nofollow(plain)
        with os.fdopen(fd, "rb") as f:
            assert stat.S_ISREG(os.fstat(f.fileno()).st_mode)
            assert f.read() == b'{"a": 1}\n', "bytes as written: no line-ending rewriting"
            # while it is open another program can still write it and rename it away (on
            # Windows a file opened the usual way can be neither renamed nor deleted)
            with open(plain, "wb") as g:
                g.write(b'{"a": 2}\n')
            os.rename(plain, plain + ".old")
            os.remove(plain + ".old")
        with open(plain, "wb") as f:
            f.write(b"{}")
        try:
            paths.open_nofollow(os.path.join(d, "absent.json"))
            raise AssertionError("a missing file opened")
        except FileNotFoundError:
            pass
        link = os.path.join(d, "link.json")
        if _symlink(plain, link):
            try:
                os.close(paths.open_nofollow(link))
                raise AssertionError("a symbolic link at the path was followed")
            except OSError as e:
                assert e.errno == errno.ELOOP, e
        else:
            print("NOTE t05: this user may not make symbolic links on this machine, so the "
                  "link case did not run")
        with _never_answers(d) as pipe:
            t0 = time.monotonic()
            fd = paths.open_nofollow(pipe)
            try:
                assert time.monotonic() - t0 < 5, "the open waited"
                assert not stat.S_ISREG(os.fstat(fd).st_mode), "a pipe is no regular file"
            finally:
                os.close(fd)


def t06_opened_owner_is_the_owner_of_the_file_that_was_opened():
    with tempfile.TemporaryDirectory() as d:
        mine = os.path.join(d, "mine.json")
        with open(mine, "w", encoding="utf-8") as f:
            f.write("{}")
        fd = paths.open_nofollow(mine)
        try:
            owner = paths.opened_owner(fd)
        finally:
            os.close(fd)
        assert owner is not None and owner == paths.owner(mine), (owner, paths.owner(mine))
        assert type(owner) is type(procs.me()), (owner, procs.me())
        assert owner == procs.me() or paths.administrator(owner), (owner, procs.me())
    fd = paths.open_nofollow(SYSTEM_FILE)
    try:
        theirs = paths.opened_owner(fd)
    finally:
        os.close(fd)
    assert paths.administrator(theirs), (SYSTEM_FILE, theirs, paths.owner_text(theirs))
    assert paths.opened_owner(-1) is None


def t07_the_runtime_directory():
    if WINDOWS:
        profile = {"USERPROFILE": r"D:\profiles\someone"}
        assert paths.runtime_dir("S-1-5-21-1-2-3-1001", profile) == \
            r"D:\profiles\someone\.local\state"
        assert paths.runtime_dir(procs.me(), {}) == os.path.join(
            os.path.expanduser("~"), ".local", "state"), "no profile given: this process's home"
    else:
        assert paths.runtime_dir(1000, {}) == "/run/user/1000"
        assert paths.runtime_dir(0, {"HOME": "/root", "USERPROFILE": "x"}) == "/run/user/0"


TESTS = [t01_the_unit_started_counts_in_is_named, t02_started_at_is_the_wall_clock_start,
         t03_an_exited_child_that_was_not_collected_is_not_running,
         t04_each_system_has_its_own_record_of_what_runs_a_process,
         t05_open_nofollow_opens_the_file_that_is_at_the_path,
         t06_opened_owner_is_the_owner_of_the_file_that_was_opened,
         t07_the_runtime_directory]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
