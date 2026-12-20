#!/usr/bin/env python3
"""Tests for what the daemon's service-manager work added to the host layer, the same
assertions on Linux and on Windows:

  * igorlm/hostos/session.py: desktop() answers (ok, why) for this very process and never
    raises; the two rules behind it are pure and are run on both systems whichever one the
    host uses (sockets(): the Linux display-socket rule over real temp files; interactive():
    the Windows session rule); parse_env() reads NAME=VALUE text,
  * igorlm/hostos/procs.py end_tree(): a start_tree() process and everything it started are
    gone when it returns, a member that ignores a polite stop included, within its bound;
    a tree that has already ended is quiet,
  * the host layer's one answer to "is this local port down" (hostos.ports.port_open's
    "no", and hostos.net.loopback_down for the address in a URL): down for a port nothing
    listens on, in a few milliseconds on both systems and for every loopback name (the
    refused connect alone costs Windows a quarter second), up for a listening port, and
    never down for a port that accepts a connection,
  * igorlm/marked_run.py (the long verbs' wrapper, started by path on both systems): the
    command's output comes first and its exit code is the last line, one line of its own
    ending in a bare newline; a command that does not exist is 127, with a line saying so;
    the wrapper's own exit code is 0.

MOCKING (RULE 5): none. Real processes (this interpreter with one-line programs), real
temp files. desktop() is asked about the process the suite runs in, so its verdict is this
machine's and is printed, not pinned: only its shape and its agreement with the host's rule
are asserted.

Run: python3 tests/test_hostos_session.py (from the repo root)
"""
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import marked_run  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import net as hostnet  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.hostos import session  # noqa: E402

WAIT_S = 20.0

# A tree with a stubborn member: the head writes its pid to argv[1], starts a child that
# ignores SIGTERM and writes its pid to argv[2], and waits for it.
STUBBORN = """
import os, signal, subprocess, sys, time
if sys.argv[3:] == ["child"]:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with open(sys.argv[2], "w") as f:
        f.write(str(os.getpid()))
    time.sleep(120)
else:
    with open(sys.argv[1], "w") as f:
        f.write(str(os.getpid()))
    subprocess.call([sys.executable, __file__, sys.argv[1], sys.argv[2], "child"])
"""


def _pid_in(path):
    deadline = time.monotonic() + WAIT_S
    while time.monotonic() < deadline:
        try:
            with open(path) as f:
                text = f.read().strip()
            if text:
                return int(text)
        except OSError:
            pass
        time.sleep(0.02)
    raise AssertionError(f"no pid was written to {path}")


def t01_desktop_answers_for_this_process_and_agrees_with_the_hosts_rule():
    ok, why = session.desktop()
    print(f"  this process: desktop={ok} ({why})")
    assert isinstance(ok, bool) and isinstance(why, str) and why
    if WINDOWS:
        assert (ok, why) == session.interactive(*session.where())
        assert session.desktop({"DISPLAY": ":0"}) == (ok, why), "the environment is not read"
    else:
        assert (ok, why) == session.sockets(os.environ)
        with tempfile.TemporaryDirectory() as rt:
            open(os.path.join(rt, "wayland-9"), "w").close()
            env = {"WAYLAND_DISPLAY": "wayland-9", "XDG_RUNTIME_DIR": rt}
            assert session.desktop(env)[0] is True, "the environment given decides"
            assert session.desktop({})[0] is False


def t02_the_display_socket_rule_over_real_files():
    with tempfile.TemporaryDirectory() as rt, tempfile.TemporaryDirectory() as x11:
        env = {"WAYLAND_DISPLAY": "wayland-0", "XDG_RUNTIME_DIR": rt, "DISPLAY": ":1"}
        ok, why = session.sockets(env, x11)
        assert ok is False and "socket" in why, why
        open(os.path.join(rt, "wayland-0"), "w").close()
        ok, why = session.sockets(env, x11)
        assert ok is True and "wayland-0" in why, why
        os.unlink(os.path.join(rt, "wayland-0"))
        open(os.path.join(x11, "X1"), "w").close()
        ok, why = session.sockets(env, x11)
        assert ok is True and ":1" in why, why
        text = f"XDG_RUNTIME_DIR={rt}\nDISPLAY=unix:1.0\n"
        assert session.sockets(text, x11)[0] is True, "text works like a dict"
        assert session.sockets({"DISPLAY": "remote:0"}, x11)[0] is False, "not a local display"
        ok, why = session.sockets({}, x11)
        assert ok is False and why == "no WAYLAND_DISPLAY or DISPLAY", why
    assert session.parse_env("A=1\nB=$'x y'\nnot a line\nC=\n") == {"A": "1", "B": "x y", "C": ""}
    assert session.parse_env(None) == {}


def t03_the_interactive_session_rule():
    ok, why = session.interactive(1, "WinSta0")
    assert ok is True and "session 1" in why, why
    ok, why = session.interactive(0, "Service-0x0-3e7$")
    assert ok is False and "session 0" in why, why
    ok, why = session.interactive(0, "WinSta0")
    assert ok is False, "session 0 has no desktop the user sees, whatever its station"
    ok, why = session.interactive(2, "Service-0x0-1f$")
    assert ok is False and "Service-0x0-1f$" in why, why
    assert session.interactive(None, "WinSta0")[0] is False
    assert session.interactive(3, "")[0] is False, "not known is not a desktop"


def t04_end_tree_leaves_nothing_of_the_tree_within_its_bound():
    with tempfile.TemporaryDirectory() as d:
        script = os.path.join(d, "stubborn.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(STUBBORN)
        head_file, child_file = os.path.join(d, "head.pid"), os.path.join(d, "child.pid")
        with open(os.path.join(d, "out.log"), "ab") as log:
            proc = hostprocs.start_tree([sys.executable, script, head_file, child_file],
                                        stdin=subprocess.DEVNULL, stdout=log,
                                        stderr=subprocess.STDOUT)
        head, child = _pid_in(head_file), _pid_in(child_file)
        assert hostprocs.alive(head) and hostprocs.alive(child)
        began = time.monotonic()
        hostprocs.end_tree(proc, 1.0)
        took = time.monotonic() - began
        print(f"  end_tree returned after {took:.2f} s")
        assert took < 2 * 1.0 + 3.0, f"bounded: {took:.1f} s"
        assert proc.poll() is not None, "the head is collected"
        for pid in (head, child):
            assert hostprocs.running_since(pid) is None, f"process {pid} is still running"
        os.remove(os.path.join(d, "out.log"))       # nothing holds the tree's files any more
        hostprocs.end_tree(proc, 0.2)               # a tree that is gone: quiet


def t05_end_tree_of_a_child_that_ended_by_itself_is_quiet():
    proc = hostprocs.start_tree([sys.executable, "-c", "pass"])
    proc.wait(WAIT_S)
    hostprocs.end_tree(proc, 0.2)
    assert proc.returncode == 0


def _wrapped(*command):
    return subprocess.run([sys.executable, os.path.abspath(marked_run.__file__), *command],
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=WAIT_S)


def t06_the_wrapper_records_the_exit_code_as_the_last_line():
    r = _wrapped(sys.executable, "-c", "import sys; print('boom'); sys.exit(3)")
    assert r.returncode == 0, "the wrapper's own exit code is 0, whatever the command's"
    lines = r.stdout.split(b"\n")
    assert lines[-2:] == [f"{marked_run.MARK} 3".encode(), b""], r.stdout
    assert b"\r" not in lines[-2], "a bare newline on both systems"
    assert lines[0].rstrip(b"\r") == b"boom", "the command's output comes first"
    ok = _wrapped(sys.executable, "-c", "print('fine')")
    assert ok.stdout.endswith(f"{marked_run.MARK} 0\n".encode()), ok.stdout
    quoted = _wrapped(sys.executable, "-c", "import sys; print(sys.argv[1:])", "a b", 'c"d')
    assert b"['a b', 'c\"d']" in quoted.stdout, "arguments reach the command as they are"


def t07_the_wrapper_names_a_command_that_does_not_exist():
    with tempfile.TemporaryDirectory() as d:
        missing = os.path.join(d, "no-such-program")
        r = _wrapped(missing, "x")
        assert r.returncode == 0
        assert r.stdout.endswith(f"{marked_run.MARK} {marked_run.NOT_FOUND}\n".encode()), r.stdout
        assert b"not found" in r.stdout, r.stdout
    bare = subprocess.run([sys.executable, os.path.abspath(marked_run.__file__)],
                          capture_output=True, timeout=WAIT_S)
    assert bare.returncode == 2 and marked_run.MARK.encode() not in bare.stdout, bare


def t08_a_dead_local_port_is_known_down_at_once_and_never_guessed():
    """The host layer's one answer to "is this local port down": port_open()'s "no"
    (hostos.ports), and loopback_down() for the address in a URL. What was port_closed()
    is that same probe now, for every loopback name."""
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        url = f"http://127.0.0.1:{port}/status"
        assert hostnet.port_open(port) is False, "bound but not listening accepts nothing"
        assert hostnet.loopback_down(url) is True
        s.listen()
        assert hostnet.port_open(port) is True and hostnet.loopback_down(url) is False
        assert hostnet.port_open(port, "localhost") is True
        assert hostnet.loopback_down(f"http://localhost:{port}/status") is False
    began = time.perf_counter()
    for _ in range(5):
        assert hostnet.loopback_down(url) is True, "released: nothing listens there"
        assert hostnet.loopback_down(f"http://localhost:{port}/status") is True
    each = (time.perf_counter() - began) / 10
    print(f"  a closed loopback port is known closed in {each * 1000:.2f} ms")
    assert each < 0.1, f"{each * 1000:.0f} ms: the refused connect was waited out"
    for bad in (0, -1, 70000, None, "x"):
        assert hostnet.port_open(bad) is False, bad
        assert isinstance(hostnet.loopback_down(f"http://127.0.0.1:{bad}/"), bool), bad


TESTS = [t01_desktop_answers_for_this_process_and_agrees_with_the_hosts_rule,
         t02_the_display_socket_rule_over_real_files, t03_the_interactive_session_rule,
         t04_end_tree_leaves_nothing_of_the_tree_within_its_bound,
         t05_end_tree_of_a_child_that_ended_by_itself_is_quiet,
         t06_the_wrapper_records_the_exit_code_as_the_last_line,
         t07_the_wrapper_names_a_command_that_does_not_exist,
         t08_a_dead_local_port_is_known_down_at_once_and_never_guessed]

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
