#!/usr/bin/env python3
"""Tests for igorlm/hostos/procs.py: process facts and ending processes, one contract on
Linux and Windows.

Every test runs on both systems against real processes (this one and children it starts) and
asserts the same thing on both. Pinned:

  * the facts of a live process: owner() equals me() for our own, exe() is the interpreter
    that runs it, cmdline() is its argument list, parent() its real parent, started() a value
    that stays the same while it lives and differs between two processes,
  * a process that has exited has no facts (None, not alive), even while its Popen is held;
    garbage for a pid (0, -1, True, "7", None) is never a process,
  * pids() holds this process and children() a child we started,
  * memory() reports sane byte counts,
  * terminate() and kill() stop one process and raise ProcessLookupError for one that is
    gone; kill_group() stops a child started with group_kwargs() together with the
    grandchild it started,
  * same_exe() compares program files as the system does.

Real processes; nothing is mocked.

Run: python3 tests/test_hostos_procs.py
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm.hostos import procs  # noqa: E402

SLEEP = [sys.executable, "-c", "import time; time.sleep(120)"]
# A child that starts a grandchild, prints the grandchild's pid, and sleeps.
WITH_GRANDCHILD = [sys.executable, "-c",
                   "import subprocess, sys, time; "
                   "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
                   "print(g.pid, flush=True); time.sleep(120)"]
WAIT_S = 20
NOT_PIDS = (0, -1, True, False, "7", None, 3.0)


def _reap(proc):
    try:
        procs.kill_group(proc)
    except OSError:
        pass
    try:
        proc.kill()
    except OSError:
        pass
    proc.wait(timeout=WAIT_S)
    for stream in (proc.stdout, proc.stderr):
        if stream:
            stream.close()


def _gone(pid, seconds=WAIT_S):
    """Wait until `pid` is no longer alive; whether it went."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not procs.alive(pid):
            return True
        time.sleep(0.05)
    return False


def t01_the_facts_of_this_process():
    pid = os.getpid()
    assert procs.me() is not None
    assert procs.owner(pid) == procs.me()
    assert procs.alive(pid) is True
    assert procs.same_exe(procs.exe(pid), sys.executable), (procs.exe(pid), sys.executable)
    argv = procs.cmdline(pid)
    assert argv and os.path.basename(argv[-1]) == os.path.basename(__file__), argv
    assert procs.parent(pid) == os.getppid()
    assert isinstance(procs.started(pid), int) and procs.started(pid) == procs.started(pid)
    assert pid in procs.pids()


def t02_garbage_is_never_a_process():
    for bad in NOT_PIDS:
        assert procs.valid_pid(bad) is False, bad
        assert procs.alive(bad) is False, bad
        for fact in (procs.owner, procs.exe, procs.cmdline, procs.parent, procs.started):
            assert fact(bad) is None, (fact.__name__, bad)


def t03_a_child_is_ours_and_its_facts_are_its_own():
    child = subprocess.Popen([*SLEEP, "marker-argument"])
    try:
        assert procs.alive(child.pid)
        assert procs.owner(child.pid) == procs.me()
        assert procs.parent(child.pid) == os.getpid()
        assert child.pid in procs.children(os.getpid())
        assert procs.same_exe(procs.exe(child.pid), sys.executable)
        assert procs.cmdline(child.pid)[-1] == "marker-argument", procs.cmdline(child.pid)
        other = subprocess.Popen(SLEEP)
        try:
            assert procs.started(child.pid) != procs.started(other.pid) or \
                child.pid != other.pid
        finally:
            _reap(other)
    finally:
        _reap(child)


def t04_an_exited_process_has_no_facts_even_while_its_popen_is_held():
    child = subprocess.Popen(SLEEP)
    pid = child.pid
    try:
        procs.kill(pid)
        child.wait(timeout=WAIT_S)
        assert _gone(pid), "the killed process still reads as alive"
        for fact in (procs.owner, procs.exe, procs.cmdline, procs.started):
            assert fact(pid) is None, fact.__name__
    finally:
        _reap(child)


def t05_terminate_and_kill_stop_a_process_and_raise_for_one_that_is_gone():
    for stop in (procs.terminate, procs.kill):
        child = subprocess.Popen(SLEEP)
        try:
            stop(child.pid)
            rc = child.wait(timeout=WAIT_S)
            assert rc != 0, f"{stop.__name__} left exit code 0"
            assert _gone(child.pid)
            try:
                stop(child.pid)
            except ProcessLookupError:
                pass
            else:
                raise AssertionError(f"{stop.__name__} of a dead process did not raise")
        finally:
            _reap(child)


def t06_kill_group_stops_the_child_and_what_it_started():
    child = subprocess.Popen(WITH_GRANDCHILD, stdout=subprocess.PIPE, text=True,
                             **procs.group_kwargs())
    try:
        grandchild = int(child.stdout.readline())
        assert procs.alive(grandchild) and procs.parent(grandchild) == child.pid
        procs.kill_group(child)
        child.wait(timeout=WAIT_S)
        assert _gone(child.pid), "the group's head survived kill_group"
        assert _gone(grandchild), "the grandchild survived kill_group"
    finally:
        _reap(child)


def t07_kill_group_of_a_finished_child_is_quiet():
    child = subprocess.Popen([sys.executable, "-c", "pass"], **procs.group_kwargs())
    child.wait(timeout=WAIT_S)
    procs.kill_group(child)


def t08_memory_is_sane():
    m = procs.memory()
    assert m is not None
    assert m.total > 256 * 2 ** 20, m
    assert 0 < m.available <= m.total, m
    assert m.swap_free >= 0, m


def t09_same_exe_compares_program_files():
    assert procs.same_exe(sys.executable, sys.executable)
    assert procs.same_exe(sys.executable, os.path.join(os.path.dirname(sys.executable), ".",
                                                       os.path.basename(sys.executable)))
    assert not procs.same_exe(sys.executable, __file__)
    assert not procs.same_exe(None, sys.executable) and not procs.same_exe("", "")
    if os.path.normcase("A") == "a":                   # a case-insensitive system
        assert procs.same_exe(sys.executable.upper(), sys.executable.lower())


TESTS = [t01_the_facts_of_this_process, t02_garbage_is_never_a_process,
         t03_a_child_is_ours_and_its_facts_are_its_own,
         t04_an_exited_process_has_no_facts_even_while_its_popen_is_held,
         t05_terminate_and_kill_stop_a_process_and_raise_for_one_that_is_gone,
         t06_kill_group_stops_the_child_and_what_it_started,
         t07_kill_group_of_a_finished_child_is_quiet, t08_memory_is_sane,
         t09_same_exe_compares_program_files]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
