#!/usr/bin/env python3
"""Tests for igorlm/hostos/desktop.py: whether this process has a desktop, and the ONE
function that hands a page to the desktop's opener. One contract on Linux and Windows.

Pinned, with the same assertions on both systems:

  * IGORLM_NO_OPEN=1 shuts the opener: open() starts nothing and returns False, even with an
    opener named, and switched_off() gives the reason ("IGORLM_NO_OPEN is set"); any other
    value, and no value, is not the switch;
  * IGORLM_OPEN_COMMAND names the opener: open() starts exactly that program with the target
    as its one argument (a file path, and a URL with a query and a fragment, unchanged), and
    tries nothing else when the program cannot be started;
  * opener() is the named program first, else `xdg-open`, else `gio open`, from PATH, else
    None (the system's own opener);
  * session() is None where the system keeps no such fact (Linux) and a bool where it does
    (Windows); a process moved to a window station without a display reads False there, and
    its open() starts nothing; where it is None the environment rule is the caller's
    (tests/test_performance_refresh.py);
  * open() never raises, whatever it is given.

THE SYSTEM'S OWN OPENER IS NEVER REACHED HERE: every open() in this suite runs with
IGORLM_OPEN_COMMAND naming a stand-in that only records its argument (tests/desktop_stage.py,
installed through tests/standin.py), or with IGORLM_NO_OPEN=1, and each runs in a child
process whose environment says so. The stand-in is the suite's one test double: the thing it
stands in for is the user's real browser.

Run: python3 tests/test_hostos_desktop.py
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import desktop_stage  # noqa: E402
import standin  # noqa: E402
from igorlm.hostos import desktop  # noqa: E402

os.environ["IGORLM_NO_OPEN"] = "1"      # this process itself never opens anything
CHILD_TIMEOUT_S = 60
# A child that hands argv[2] to desktop.open() and prints what it returned.
OPEN = ("import sys; sys.path.insert(0, sys.argv[1])\n"
        "from igorlm.hostos import desktop\n"
        "print(desktop.session(), desktop.open(sys.argv[2]))\n")
PAGE_URL = "http://127.0.0.1:1236/dashboard?checkout=%2Fhome%2Fu%2FIgorLM#home"


def child_open(target, env):
    """(session(), open(target)) as a child process with `env` printed them."""
    r = subprocess.run([sys.executable, "-c", OPEN, ROOT, target], capture_output=True,
                       text=True, timeout=CHILD_TIMEOUT_S, env=env)
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


def t01_the_switch_shuts_the_opener_whatever_else_is_set():
    assert desktop.switched_off({"IGORLM_NO_OPEN": "1"}) == "IGORLM_NO_OPEN is set"
    assert desktop.NO_OPEN == "IGORLM_NO_OPEN is set"
    for env in ({}, {"IGORLM_NO_OPEN": ""}, {"IGORLM_NO_OPEN": "0"}, {"IGORLM_NO_OPEN": "yes"}):
        assert desktop.switched_off(env) is None, env
    assert desktop.switched_off() == desktop.NO_OPEN, "this suite runs with the switch on"
    with tempfile.TemporaryDirectory() as d:
        opener, log = desktop_stage.recording_opener(d)
        page = os.path.join(d, "page.html")
        open(page, "w").close()
        env = desktop_stage.watched(opener, extra={"IGORLM_NO_OPEN": "1"})
        assert child_open(page, env)[1] == "False"
        assert desktop_stage.opened(log, wait_s=0.7) == [], "the switch did not stop the opener"
        assert desktop.open(page) is False, "in this process too"


def t02_the_named_opener_is_started_with_the_target_and_nothing_else_is_tried():
    with tempfile.TemporaryDirectory() as d:
        opener, log = desktop_stage.recording_opener(d)
        page = os.path.join(d, "report page.html")
        open(page, "w").close()
        env = desktop_stage.watched(opener, extra=desktop_stage.LOCAL_DESKTOP)
        seen, done = child_open(page, env)
        if seen == "False":
            print("SKIP t02: this test run has no desktop session, so nothing may be opened")
            return
        assert done == "True", done
        assert desktop_stage.opened(log, wait_s=10.0) == [page], desktop_stage.opened(log)
        os.remove(log)
        assert child_open(PAGE_URL, env)[1] == "True"
        assert desktop_stage.opened(log, wait_s=10.0) == [PAGE_URL], "a URL arrives unchanged"
        # a named opener that cannot be started: nothing is opened, and nothing else tried
        missing = desktop_stage.watched(os.path.join(d, "no-such-opener"),
                                        extra=desktop_stage.LOCAL_DESKTOP)
        os.remove(log)
        assert child_open(page, missing)[1] == "False"
        assert desktop_stage.opened(log, wait_s=0.7) == []


def _same(argv, want):
    """Two commands with the same arguments and the same program file (a file name's case
    is not significant on Windows, where PATH lookup may answer in another case)."""
    return argv is not None and argv[1:] == want[1:] and \
        os.path.normcase(argv[0]) == os.path.normcase(want[0])


def t03_opener_is_the_named_program_then_xdg_open_then_gio_from_path():
    with tempfile.TemporaryDirectory() as d:
        named = {"IGORLM_OPEN_COMMAND": os.path.join(d, "mine"), "PATH": d}
        assert desktop.opener("x", named) == [os.path.join(d, "mine"), "x"]
        saved = os.environ["PATH"]
        try:
            os.environ["PATH"] = d                       # shutil.which reads the real PATH
            assert desktop.opener("x", {}) is None, "an empty PATH has no opener"
            gio = standin.program(d, "gio", "")
            assert _same(desktop.opener("x", {}), [gio, "open", "x"]), desktop.opener("x", {})
            xdg = standin.program(d, "xdg-open", "")
            assert _same(desktop.opener("x", {}), [xdg, "x"]), "xdg-open comes before gio"
        finally:
            os.environ["PATH"] = saved
    assert desktop.OPENERS == ("xdg-open", "gio")


def t04_session_is_the_systems_own_fact_or_none():
    seen = desktop.session()
    assert seen is None or isinstance(seen, bool), seen
    assert desktop_stage.ENVIRONMENT_DECIDES is (seen is None)
    assert isinstance(desktop.NO_SESSION, str) and desktop.NO_SESSION.startswith("no display")


def t05_a_process_without_a_desktop_opens_nothing():
    """Staged for real on each system (tests/desktop_stage.py). Where the system knows the
    session (Windows: a window station without a display) session() is False and open()
    starts nothing; where the environment decides (Linux) session() stays None and the
    caller's rule is what refuses, so open() itself is not asked: asserted as such."""
    with tempfile.TemporaryDirectory() as d:
        opener, log = desktop_stage.recording_opener(d)
        script = os.path.join(d, "ask.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(OPEN.replace("sys.argv[1]", repr(ROOT)).replace("sys.argv[2]", repr(d)))
        argv, extra, _reason = desktop_stage.command([script], desktop=False)
        r = subprocess.run(argv, capture_output=True, text=True, timeout=CHILD_TIMEOUT_S,
                           env=desktop_stage.watched(opener, extra=extra))
        assert r.returncode == 0, r.stderr
        seen, done = r.stdout.split()
        if desktop_stage.ENVIRONMENT_DECIDES:
            assert seen == "None", seen
        else:
            assert (seen, done) == ("False", "False"), r.stdout
            assert desktop_stage.opened(log, wait_s=0.7) == []


def t06_open_never_raises():
    for junk in ("", "no/such/file.html", None, 7, "\x00"):
        assert desktop.open(junk) is False, junk         # the switch is on: nothing starts


TESTS = [t01_the_switch_shuts_the_opener_whatever_else_is_set,
         t02_the_named_opener_is_started_with_the_target_and_nothing_else_is_tried,
         t03_opener_is_the_named_program_then_xdg_open_then_gio_from_path,
         t04_session_is_the_systems_own_fact_or_none,
         t05_a_process_without_a_desktop_opens_nothing, t06_open_never_raises]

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
