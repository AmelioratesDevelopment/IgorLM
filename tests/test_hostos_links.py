#!/usr/bin/env python3
"""Tests for igorlm/hostos/links.py point(): switching a link that is in use.

A release install's `current` names the version that runs (igorlm/release/layout.py), and an
update switches it while programs read through it. The contract, the same on Linux (a symbolic
link renamed over the old one) and on Windows (a junction whose target is rewritten in place):

  * T-01  point() makes the link when the name is free, and switches it when it is a link;
          either way `<link>/file` reads the new target's file, realpath resolves to the
          target, both targets keep their files, and no `<link>.new` is left;
  * T-02  while 500 switches run, a reader in another thread opens `<link>/file` and never
          finds it missing; it sees both targets;
  * T-03  a switch goes through while a file under the link is open and while a child's
          working directory is the link; the open file still reads the OLD target's bytes;
  * T-04  another process sees the switch at once;
  * T-05  a real directory or a file where the link goes is refused and left alone; a target
          that is no directory is refused and the link keeps naming what it named;
  * T-06  a `<link>.new` left by a crash (itself a link) does not stop the next switch, and
          is gone after it;
  * T-07  relative=True: the link survives moving the folder that holds it and its target
          exactly where links.MOVABLE says so (Linux: yes; Windows: a junction is absolute),
          and point() mends it after the move on both.

Nothing is mocked: real directories, real links of the kind this system has, a real second
thread and real child processes. No case needs the privilege Windows asks for a symbolic link.

Run: python3 tests/test_hostos_links.py
"""
import os
import subprocess
import sys
import tempfile
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm.hostos import links  # noqa: E402

SWITCHES = 500


def _tree(d):
    """<d>/a/who holding b"a", <d>/b/who holding b"b"; returns (a, b, the link's path)."""
    made = []
    for name in ("a", "b"):
        path = os.path.join(d, name)
        os.makedirs(path)
        with open(os.path.join(path, "who"), "wb") as f:
            f.write(name.encode())
        made.append(path)
    return made[0], made[1], os.path.join(d, "current")


def _who(link):
    with open(os.path.join(link, "who"), "rb") as f:
        return f.read()


def t01_point_makes_the_link_and_then_switches_it():
    with tempfile.TemporaryDirectory() as d:
        a, b, link = _tree(d)
        links.point(a, link)
        assert links.is_link(link) and _who(link) == b"a"
        assert os.path.realpath(link) == os.path.realpath(a)
        links.point(b, link)
        assert links.is_link(link) and _who(link) == b"b"
        assert os.path.realpath(os.path.join(link, "who")) == os.path.realpath(
            os.path.join(b, "who"))
        assert _who(a) == b"a" and _who(b) == b"b", "a target was changed by the switch"
        assert sorted(os.listdir(d)) == ["a", "b", "current"], os.listdir(d)
        links.point(b, link)                              # to what it already names: no change
        assert _who(link) == b"b"
        assert links.remove(link) is True and _who(b) == b"b"


def t02_a_reader_never_finds_the_link_missing_during_switches():
    with tempfile.TemporaryDirectory() as d:
        a, b, link = _tree(d)
        links.point(a, link)
        stop, misses, seen, looks = threading.Event(), [], set(), [0]

        def watch():
            while not stop.is_set():
                looks[0] += 1
                try:
                    seen.add(_who(link))
                except OSError as e:
                    misses.append(repr(e))

        reader = threading.Thread(target=watch)
        reader.start()
        try:
            for i in range(SWITCHES):
                links.point(b if i % 2 == 0 else a, link)
        finally:
            stop.set()
            reader.join()
        assert not misses, f"{len(misses)} of {looks[0]} looks failed: {misses[:2]}"
        assert seen == {b"a", b"b"}, (seen, looks[0])
        links.remove(link)


def t03_a_switch_goes_through_while_the_link_is_in_use():
    with tempfile.TemporaryDirectory() as d:
        a, b, link = _tree(d)
        links.point(a, link)
        child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                                 cwd=link, stdin=subprocess.PIPE)
        try:
            with open(os.path.join(link, "who"), "rb") as held:
                links.point(b, link)
                assert _who(link) == b"b"
                assert held.read() == b"a", "the file open through the old target changed"
        finally:
            child.communicate(b"")
        assert child.returncode == 0
        links.remove(link)


def t04_another_process_sees_the_switch():
    with tempfile.TemporaryDirectory() as d:
        a, b, link = _tree(d)
        code = ("import os, sys; f = open(os.path.join(sys.argv[1], 'who'), 'rb'); "
                "sys.stdout.write(f.read().decode() + ' ' + "
                "os.path.basename(os.path.realpath(sys.argv[1])))")
        for target, want in ((a, "a a"), (b, "b b"), (a, "a a")):
            links.point(target, link)
            out = subprocess.run([sys.executable, "-c", code, link], capture_output=True,
                                 text=True, check=True).stdout
            assert out == want, (out, want)
        links.remove(link)


def t05_what_is_not_a_link_is_refused_and_left_alone():
    with tempfile.TemporaryDirectory() as d:
        a, b, link = _tree(d)
        real = os.path.join(d, "real")
        os.makedirs(real)
        with open(os.path.join(real, "keep"), "wb") as f:
            f.write(b"mine")
        plain = os.path.join(d, "plain.txt")
        with open(plain, "wb") as f:
            f.write(b"text")
        for taken in (real, plain):
            try:
                links.point(a, taken)
            except OSError:
                pass
            else:
                raise AssertionError(f"point() replaced {taken}, which is no link")
        with open(os.path.join(real, "keep"), "rb") as f:
            assert f.read() == b"mine"
        with open(plain, "rb") as f:
            assert f.read() == b"text"
        assert not links.is_link(real) and not links.is_link(plain)
        links.point(a, link)
        for bad in (os.path.join(a, "who"), os.path.join(d, "absent")):
            try:
                links.point(bad, link)
            except OSError:
                pass
            else:
                raise AssertionError(f"point() took {bad}, which is no directory")
        assert _who(link) == b"a", "a refused switch moved the link"
        links.remove(link)
        for leftover in (real + links.NEW_SUFFIX, plain + links.NEW_SUFFIX):
            links.remove(leftover)                        # a refused call may leave its scratch


def t06_a_scratch_link_left_by_a_crash_does_not_stop_the_next_switch():
    with tempfile.TemporaryDirectory() as d:
        a, b, link = _tree(d)
        links.point(a, link)
        links.directory(a, link + links.NEW_SUFFIX)       # a crash between "make" and "rename"
        links.point(b, link)
        assert _who(link) == b"b" and not os.path.lexists(link + links.NEW_SUFFIX)
        links.remove(link)
        links.directory(a, link + links.NEW_SUFFIX)       # the same, before the link existed
        links.point(b, link)
        assert _who(link) == b"b" and not os.path.lexists(link + links.NEW_SUFFIX)
        assert _who(a) == b"a", "removing the stale scratch reached its target"
        links.remove(link)


def t07_a_relative_link_follows_its_folder_where_the_system_can():
    with tempfile.TemporaryDirectory() as d:
        app = os.path.join(d, "app")
        os.makedirs(app)
        a, b, link = _tree(app)
        links.point(a, link, relative=True)
        assert _who(link) == b"a"
        moved = os.path.join(d, "moved")
        os.rename(app, moved)
        link = os.path.join(moved, "current")
        try:
            follows = _who(link) == b"a"
        except OSError:
            follows = False
        assert follows is links.MOVABLE, (follows, links.MOVABLE)
        links.point(os.path.join(moved, "b"), link, relative=True)    # and it can be mended
        assert _who(link) == b"b"
        assert os.path.realpath(link) == os.path.realpath(os.path.join(moved, "b"))
        links.remove(link)


TESTS = [t01_point_makes_the_link_and_then_switches_it,
         t02_a_reader_never_finds_the_link_missing_during_switches,
         t03_a_switch_goes_through_while_the_link_is_in_use,
         t04_another_process_sees_the_switch,
         t05_what_is_not_a_link_is_refused_and_left_alone,
         t06_a_scratch_link_left_by_a_crash_does_not_stop_the_next_switch,
         t07_a_relative_link_follows_its_folder_where_the_system_can]

if __name__ == "__main__":
    fx.run(TESTS)
