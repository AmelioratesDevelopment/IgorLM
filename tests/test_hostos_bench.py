#!/usr/bin/env python3
"""Tests for the host-layer functions the bench port added: igorlm/hostos/links.py,
igorlm/hostos/machine.py, and in igorlm/hostos/procs.py status(), memory_pressure(),
stop_signals() and signal_self().

Every test runs on Linux AND on Windows against real files and real processes and asserts the
same thing on both. Pinned:

  * links: directory() makes a name through which the target's files are read and whose
    realpath is the target's; is_link() tells it from a real directory; remove() removes the
    name and nothing of the target, and leaves a real directory or file alone; deleting a
    tree that holds a link (shutil.rmtree) leaves the target whole; a second link at the same
    place and a link to a file are refused,
  * machine: os_release() is an os-release text whose PRETTY_NAME names this system, and
    cpuinfo() a cpuinfo text with a `model name`, each read by the bench's own pure parsers,
  * procs.status(): a live process's memory as `Key:  N kB` lines with VmRSS and VmHWM, sane
    for this process and for a child, growing when the process holds more memory; None for a
    process that is gone and for what is no pid,
  * procs.memory_pressure(): None (not known) or a PSI text, never anything else,
  * procs.stop_signals(): SIGTERM first, then at least one more, each one a signal a handler
    can be installed for,
  * procs.signal_self(): the handler installed for the signal runs in the main thread, in a
    child process (never this one), also when it is called from another thread.

Nothing is mocked.

Run: python3 tests/test_hostos_bench.py
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import bench_host  # noqa: E402
from igorlm import bench_probe  # noqa: E402
from igorlm.hostos import links  # noqa: E402
from igorlm.hostos import machine  # noqa: E402
from igorlm.hostos import procs  # noqa: E402

WAIT_S = 30
NOT_PIDS = (0, -1, True, None, "7")
# A child that installs a handler for the first stop signal, sends itself that signal through
# the host layer (from the thread named in argv[2]) and reports where the handler ran.
SIGNAL_CHILD = """
import signal, sys, threading, time
sys.path.insert(0, sys.argv[1])
from igorlm.hostos import procs
seen = []
sig = procs.stop_signals()[0]
signal.signal(sig, lambda signum, frame: seen.append(
    (signum == sig, threading.current_thread() is threading.main_thread())))
if sys.argv[2] == "thread":
    t = threading.Thread(target=procs.signal_self, args=(sig,))
    t.start()
    t.join()
else:
    procs.signal_self(sig)
deadline = time.monotonic() + 10
while not seen and time.monotonic() < deadline:
    time.sleep(0.05)
print(seen)
"""


# ---- links ------------------------------------------------------------------------------------
def _tree(d):
    """<d>/target/models/weights.bin and an empty <d>/stage; returns (target, stage)."""
    target, stage = os.path.join(d, "target"), os.path.join(d, "stage")
    os.makedirs(os.path.join(target, "models"))
    os.makedirs(stage)
    with open(os.path.join(target, "models", "weights.bin"), "wb") as f:
        f.write(b"precious")
    return target, stage


def t01_a_link_reads_the_targets_files_and_resolves_to_the_target():
    with tempfile.TemporaryDirectory() as d:
        target, stage = _tree(d)
        link = os.path.join(stage, ".lmstudio")
        links.directory(target, link)
        assert links.is_link(link) and not links.is_link(target) and not links.is_link(stage)
        with open(os.path.join(link, "models", "weights.bin"), "rb") as f:
            assert f.read() == b"precious"
        assert os.path.realpath(os.path.join(link, "models")) == os.path.realpath(
            os.path.join(target, "models"))
        assert sorted(os.listdir(link)) == ["models"]
        assert links.remove(link) is True


def t02_removing_a_link_leaves_the_target_whole():
    with tempfile.TemporaryDirectory() as d:
        target, stage = _tree(d)
        link = os.path.join(stage, ".lmstudio")
        links.directory(target, link)
        assert links.remove(link) is True
        assert not os.path.lexists(link)
        assert os.path.isfile(os.path.join(target, "models", "weights.bin"))
        assert links.remove(link) is False, "nothing there any more"


def t03_remove_never_removes_what_is_not_a_link():
    with tempfile.TemporaryDirectory() as d:
        target, _stage = _tree(d)
        weights = os.path.join(target, "models", "weights.bin")
        for real in (target, os.path.join(target, "models"), weights):
            assert links.remove(real) is False, real
        assert os.path.isfile(weights), "a real directory or file was removed"


def t04_deleting_a_tree_that_holds_a_link_never_enters_the_target():
    with tempfile.TemporaryDirectory() as d:
        target, stage = _tree(d)
        links.directory(target, os.path.join(stage, ".lmstudio"))
        shutil.rmtree(stage)
        assert not os.path.exists(stage)
        with open(os.path.join(target, "models", "weights.bin"), "rb") as f:
            assert f.read() == b"precious", "deleting the stage reached the linked directory"


def t05_a_link_needs_a_free_name_and_a_directory_to_name():
    with tempfile.TemporaryDirectory() as d:
        target, stage = _tree(d)
        link = os.path.join(stage, ".lmstudio")
        links.directory(target, link)
        for bad_target, bad_link in ((target, link),                       # the name is taken
                                     (os.path.join(target, "models", "weights.bin"),
                                      os.path.join(stage, "to-a-file")),   # not a directory
                                     (os.path.join(d, "absent"), os.path.join(stage, "x"))):
            try:
                links.directory(bad_target, bad_link)
            except OSError:
                continue
            raise AssertionError(f"linked {bad_link} -> {bad_target}")
        assert not os.path.lexists(os.path.join(stage, "to-a-file"))
        links.remove(link)


# ---- machine ----------------------------------------------------------------------------------
def t06_os_release_names_this_system():
    text = machine.os_release()
    assert text, "this system did not say what it is"
    name = bench_probe._os_version(text)                # the bench's own pure parser
    assert name and len(name) > 3, (name, text)
    assert 'PRETTY_NAME=' in text or 'VERSION_ID=' in text, text


def t07_cpuinfo_names_the_processor():
    text = machine.cpuinfo()
    assert text, "this machine's processor could not be read"
    model = bench_probe._cpu(text)                      # the bench's own pure parser
    assert model and len(model) > 3 and "\n" not in model, (model, text[:200])


# ---- procs: one process's memory ----------------------------------------------------------------
def t08_status_is_a_status_text_with_the_resident_memory_of_this_process():
    text = procs.status(os.getpid())
    rss, hwm = bench_host.status_mib(text, "VmRSS"), bench_host.status_mib(text, "VmHWM")
    assert rss is not None and hwm is not None, text
    assert 4 <= rss <= hwm + 1 < 64 * 1024, (rss, hwm)      # a Python process: a few MiB up
    for line in text.splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            assert line.split()[-1] == "kB" and line.split()[1].isdigit(), line


def t09_status_follows_what_a_process_holds():
    """A child that holds 96 MiB of touched memory reads at least that much larger than one
    that holds none."""
    hold = ("import sys, time; block = bytearray(int(sys.argv[1]) * 2**20); "
            "block[::4096] = b'x' * len(block[::4096]); print('ready', flush=True); "
            "time.sleep(60)")
    small = subprocess.Popen([sys.executable, "-c", hold, "0"], stdout=subprocess.PIPE)
    large = subprocess.Popen([sys.executable, "-c", hold, "96"], stdout=subprocess.PIPE)
    try:
        for child in (small, large):
            assert child.stdout.readline().strip() == b"ready"
        a = bench_host.status_mib(procs.status(small.pid), "VmRSS")
        b = bench_host.status_mib(procs.status(large.pid), "VmRSS")
        assert a is not None and b is not None and b - a >= 80, (a, b)
        assert bench_probe._freeable_mib(procs.status(large.pid)) >= 80
    finally:
        for child in (small, large):
            child.kill()
            child.wait(timeout=WAIT_S)
            child.stdout.close()


def t10_status_of_a_process_that_is_gone_or_is_no_pid_is_none():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(timeout=WAIT_S)
    deadline = time.monotonic() + WAIT_S
    while procs.alive(child.pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert procs.status(child.pid) is None
    for junk in NOT_PIDS:
        assert procs.status(junk) is None, junk


def t11_memory_pressure_is_a_psi_text_or_not_known():
    text = procs.memory_pressure()
    assert text is None or isinstance(text, str)
    if text is not None:                                 # a kernel with PSI
        assert bench_host.psi_value(text, "some", "avg10") is not None, text
    else:                                                # not known: every reader's null
        assert bench_host.psi_value(text, "full", "avg10") is None


# ---- procs: the stop signals --------------------------------------------------------------------
def t12_the_stop_signals_start_with_sigterm_and_can_be_handled():
    stops = procs.stop_signals()
    assert stops[0] == signal.SIGTERM and len(stops) >= 2 and len(set(stops)) == len(stops)
    assert signal.SIGINT not in stops, "Ctrl-C is Python's own KeyboardInterrupt"
    for sig in stops:
        previous = signal.signal(sig, signal.SIG_IGN)     # a handler can be installed
        signal.signal(sig, previous)


def _signalled(where):
    r = subprocess.run([sys.executable, "-c", SIGNAL_CHILD, ROOT, where], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, (r.returncode, r.stderr[-800:])
    return r.stdout.strip()


def t13_signal_self_runs_the_installed_handler_in_the_main_thread():
    assert _signalled("main") == "[(True, True)]", _signalled("main")


def t14_signal_self_from_another_thread_still_reaches_the_main_threads_handler():
    assert _signalled("thread") == "[(True, True)]", _signalled("thread")


TESTS = [t01_a_link_reads_the_targets_files_and_resolves_to_the_target,
         t02_removing_a_link_leaves_the_target_whole,
         t03_remove_never_removes_what_is_not_a_link,
         t04_deleting_a_tree_that_holds_a_link_never_enters_the_target,
         t05_a_link_needs_a_free_name_and_a_directory_to_name,
         t06_os_release_names_this_system, t07_cpuinfo_names_the_processor,
         t08_status_is_a_status_text_with_the_resident_memory_of_this_process,
         t09_status_follows_what_a_process_holds,
         t10_status_of_a_process_that_is_gone_or_is_no_pid_is_none,
         t11_memory_pressure_is_a_psi_text_or_not_known,
         t12_the_stop_signals_start_with_sigterm_and_can_be_handled,
         t13_signal_self_runs_the_installed_handler_in_the_main_thread,
         t14_signal_self_from_another_thread_still_reaches_the_main_threads_handler]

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
