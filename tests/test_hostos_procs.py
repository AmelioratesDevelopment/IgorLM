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
  * parent() never names a process that has exited: for a real orphan (its starter has
    gone) it is None or a live process that took it over, never the dead starter's number,
  * memory() reports sane byte counts, and its free swap is what the system's own swap
    table says (the page files on Windows, /proc/swaps on Linux), not a commit figure,
  * meminfo_kb() reads `Key:  N kB` lines and skips everything else,
  * started_with() finds exactly the processes a caller marked through their environment
    (a child and the grandchild that inherits the mark), never this process, and never the
    console host Windows puts behind each of them: a program whose console host is stopped
    while it starts dies with it,
  * terminate() and kill() stop one process and raise ProcessLookupError for one that is
    gone; kill_group() stops a child started with group_kwargs() together with the
    grandchild it started,
  * stop_tree() means stopped: when it returns, no process of the tree is alive (the
    grandchild whose own parent has already exited included), so the files they held can
    be removed at once; end_tree() gives the same promise after asking first; both are
    quiet for a tree that has already ended,
  * same_exe() compares program files as the system does.

Real processes; nothing is mocked.

Run: python3 tests/test_hostos_procs.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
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
# A middle process that starts a sleeping grandchild, prints "<grandchild pid>", and exits.
LEAVES_AN_ORPHAN = [sys.executable, "-c",
                    "import subprocess, sys; "
                    "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], "
                    "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
                    "stderr=subprocess.DEVNULL); print(g.pid, flush=True)"]
WAIT_S = 20
TOOL_TIMEOUT_S = 60
MIB = 2 ** 20
# How far two readings of free swap, taken a moment apart by different means, may differ.
SWAP_SLACK = 256 * MIB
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


def t10_the_parent_of_an_orphan_is_never_its_dead_starter():
    """A middle process starts a grandchild and exits. Windows keeps the dead middle's
    number in the grandchild for ever (parent() used to return it); Linux hands the
    grandchild to another process. On both, parent() is None or a process that is alive."""
    middle = subprocess.Popen(LEAVES_AN_ORPHAN, stdout=subprocess.PIPE, text=True)
    orphan = None
    try:
        orphan = int(middle.stdout.readline())
        middle.wait(timeout=WAIT_S)
        assert _gone(middle.pid), "the middle process still reads as alive"
        assert procs.alive(orphan), "the grandchild did not outlive its starter"
        deadline = time.monotonic() + WAIT_S       # Linux hands it over a moment later
        while procs.parent(orphan) == middle.pid and time.monotonic() < deadline:
            time.sleep(0.05)
        now = procs.parent(orphan)
        assert now != middle.pid, f"parent() still names the dead starter {middle.pid}"
        assert now is None or procs.alive(now), now
        assert orphan not in procs.children(middle.pid)
        assert procs.parents().get(orphan) != middle.pid
    finally:
        if orphan:
            try:
                procs.kill(orphan)
            except OSError:
                pass
        _reap(middle)


def _system_swap_free():
    """Free swap in bytes as the system's own swap table has it, read by another means than
    procs.memory(): /proc/swaps on Linux (Size and Used, in kB), the page files' allocated
    size and current usage on Windows (Win32_PageFileUsage, in MB). None when unreadable."""
    if os.path.exists("/proc/swaps"):
        with open("/proc/swaps") as f:
            rows = [line.split() for line in f.read().splitlines()[1:]]
        return sum((int(r[2]) - int(r[3])) * 1024 for r in rows if len(r) >= 4)
    r = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command",
         "Get-CimInstance Win32_PageFileUsage | ForEach-Object "
         "{ '{0} {1}' -f $_.AllocatedBaseSize, $_.CurrentUsage }"],
        capture_output=True, text=True, timeout=TOOL_TIMEOUT_S)
    if r.returncode != 0:
        return None
    rows = [line.split() for line in r.stdout.splitlines() if line.strip()]
    return sum((int(a) - int(b)) * MIB for a, b in rows)


def t11_free_swap_is_what_the_systems_swap_table_says():
    """memory().swap_free read 0 on a Windows machine whose 4 GiB page file was nearly
    empty (it was a commit figure). It is the swap that is free, on both systems."""
    want = _system_swap_free()
    assert want is not None, "the system's swap table could not be read"
    got = procs.memory().swap_free
    assert abs(got - want) <= SWAP_SLACK, (got, want)
    kb = procs.meminfo_kb(procs.meminfo())
    assert kb["SwapFree"] <= kb["SwapTotal"], kb
    assert abs(kb["SwapFree"] * 1024 - got) <= SWAP_SLACK, (kb, got)


def t12_meminfo_kb_reads_the_kb_lines_and_skips_the_rest():
    text = ("MemTotal:       16000000 kB\nMemAvailable:    8000000 kB\n"
            "HugePages_Total:       0\nnot a line\nSwapFree:  12 kB\nOdd: x kB\n\n")
    assert procs.meminfo_kb(text) == {"MemTotal": 16000000, "MemAvailable": 8000000,
                                      "HugePages_Total": 0, "SwapFree": 12}
    assert procs.meminfo_kb("") == {} and procs.meminfo_kb(None) == {}


def t13_started_with_finds_the_marked_processes_and_nothing_else():
    """A detached child marked through its environment, and the grandchild that inherits
    the mark, are found; nothing else is. On Windows each of the two has a console host
    that carries the same environment: listing it would have it stopped with them, which
    ends a program that is still starting (and one a caller means to spare)."""
    mark = f"igorlm-test-mark-{os.getpid()}-{time.monotonic_ns()}"
    env = dict(os.environ, IGORLM_TEST_MARK=mark)
    assert procs.started_with("IGORLM_TEST_MARK", mark) == []
    child = subprocess.Popen(WITH_GRANDCHILD, stdout=subprocess.PIPE, text=True, env=env,
                             **procs.detached_kwargs())
    grandchild = None
    try:
        grandchild = int(child.stdout.readline())
        deadline = time.monotonic() + WAIT_S
        want = sorted((child.pid, grandchild))
        while procs.started_with("IGORLM_TEST_MARK", mark) != want and \
                time.monotonic() < deadline:
            time.sleep(0.05)
        found = procs.started_with("IGORLM_TEST_MARK", mark)
        assert found == want, (found, want, [procs.exe(p) for p in found])
        assert procs.started_with("IGORLM_TEST_MARK", mark + "-other") == []
        os.environ["IGORLM_TEST_MARK"] = mark              # this process is never listed
        try:
            assert os.getpid() not in procs.started_with("IGORLM_TEST_MARK", mark)
        finally:
            del os.environ["IGORLM_TEST_MARK"]
    finally:
        if grandchild:
            try:
                procs.kill(grandchild)
            except OSError:
                pass
        _reap(child)


# A tree for stop_tree: the head starts a middle process and waits; the middle starts a
# grandchild and EXITS (so the grandchild's parent link is dead); the grandchild writes its
# pid into the directory argv[1] and holds the file out.log there open, as a command that
# is still writing its output does.
HOLDER = ("import os, sys, time\n"
          "f = open(os.path.join(sys.argv[1], 'out.log'), 'w')\n"
          "f.write('x' * 4096); f.flush()\n"
          "with open(os.path.join(sys.argv[1], 'pid.tmp'), 'w') as p: p.write(str(os.getpid()))\n"
          "os.replace(os.path.join(sys.argv[1], 'pid.tmp'), os.path.join(sys.argv[1], 'pid'))\n"
          "time.sleep(120)\n")
MIDDLE = ("import subprocess, sys\n"
          "subprocess.Popen([sys.executable, '-c', sys.argv[2], sys.argv[1]])\n")
HEAD = ("import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', sys.argv[2], sys.argv[1], sys.argv[3]])\n"
        "time.sleep(120)\n")


def _held_tree(directory):
    """(the head's Popen, the grandchild's pid) of a start_tree() tree whose grandchild
    holds a file in `directory` open."""
    head = procs.start_tree([sys.executable, "-c", HEAD, directory, MIDDLE, HOLDER],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    deadline = time.monotonic() + WAIT_S
    pid_file = os.path.join(directory, "pid")
    while not os.path.exists(pid_file):
        assert time.monotonic() < deadline, "the tree's grandchild never started"
        time.sleep(0.02)
    with open(pid_file) as f:
        return head, int(f.read())


def t14_a_stopped_tree_is_stopped_when_stop_tree_returns():
    """The defect: after a timeout the stopped tree still held its output file for a moment
    on Windows, and removing its directory failed (WinError 32) about one run in two. Each
    way of stopping returns only once no process of the tree is alive, on both systems, so
    the directory is removed in the very next statement."""
    for stop in (procs.stop_tree, procs.end_tree):
        for _round in range(3):                      # it was a race: more than one try
            d = tempfile.mkdtemp(prefix="igorlm-stop-tree-")
            head, grandchild = _held_tree(d)
            try:
                assert procs.alive(grandchild) and procs.alive(head.pid)
                t0 = time.monotonic()
                stop(head)
                took = time.monotonic() - t0
                assert not procs.alive(grandchild), f"{stop.__name__}: the grandchild lives"
                assert not procs.alive(head.pid) or procs.zombie(head.pid), stop.__name__
                shutil.rmtree(d)                     # no ignore_errors: it must just work
                assert not os.path.exists(d)
                assert took < procs.STOP_WAIT_S + 3, f"{stop.__name__} took {took:.1f} s"
            finally:
                _reap(head)
                try:
                    procs.kill(grandchild)
                except OSError:
                    pass
                shutil.rmtree(d, ignore_errors=True)
            assert head.returncode is not None
            stop(head)                               # a tree that has ended: quiet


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
         t09_same_exe_compares_program_files,
         t10_the_parent_of_an_orphan_is_never_its_dead_starter,
         t11_free_swap_is_what_the_systems_swap_table_says,
         t12_meminfo_kb_reads_the_kb_lines_and_skips_the_rest,
         t13_started_with_finds_the_marked_processes_and_nothing_else,
         t14_a_stopped_tree_is_stopped_when_stop_tree_returns]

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
