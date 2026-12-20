#!/usr/bin/env python3
"""Tests for igorlm/hostos/paths.py: who owns a path, whether this user may write in it, and
the version a program file states, one contract on Linux and Windows.

Every test runs on both systems against real files and folders and asserts the same thing on
both. Pinned:

  * owner() of a folder this test creates is one identity, the same for two such folders, and
    the same kind of value as hostos.procs.me(); a path that does not exist has no owner;
  * the folder the operating system itself is installed in belongs to the system's
    administrator, and a folder this test creates does not, unless this very user is the
    administrator (root, or an elevated Windows session, whose files belong to the
    Administrators group);
  * writable() is True for a folder this test creates, False once this user is refused
    writing in it (a real refusal: the mode bits on Linux, a deny entry on Windows), and None
    for a file and for a path that does not exist;
  * owner_text() puts an identity in words;
  * program_version() is the same answer every time for this interpreter (a version text on
    Windows, None on Linux, where program files state none), and None for a file that is no
    program and for a missing one.

Real folders, real access checks; nothing is mocked. The one command run is Windows' own
`icacls`, to add and remove a deny entry on a folder this test created.

Run: python3 tests/test_hostos_paths.py
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm.hostos import WINDOWS, paths, procs  # noqa: E402

# Where the operating system itself is installed: never this user's own folder.
SYSTEM_FOLDER = os.environ.get("SystemRoot", r"C:\Windows") if WINDOWS else "/usr"


def _refuse_writes(folder):
    """Make the system refuse this user's writes in `folder`; returns the undo."""
    if not WINDOWS:
        os.chmod(folder, 0o555)
        return lambda: os.chmod(folder, 0o755)
    me = procs.me()
    subprocess.run(["icacls", folder, "/deny", f"*{me}:(W)"], check=True, capture_output=True)
    return lambda: subprocess.run(["icacls", folder, "/remove:d", f"*{me}"], check=True,
                                  capture_output=True)


def t01_the_owner_of_a_folder_this_test_creates():
    with tempfile.TemporaryDirectory() as d:
        other = os.path.join(d, "other")
        os.makedirs(other)
        mine = paths.owner(d)
        assert mine is not None and mine == paths.owner(other), (mine, paths.owner(other))
        assert type(mine) is type(procs.me()), (mine, procs.me())
        # The owner is this user, or (an elevated Windows session) the administrators' group.
        assert mine == procs.me() or paths.administrator(mine), (mine, procs.me())
        leaf = os.path.join(d, "f")
        open(leaf, "w").close()
        assert paths.owner(leaf) == mine, "a file has an owner as a folder has"
        assert paths.owner(os.path.join(d, "absent")) is None


def t02_the_systems_own_folder_belongs_to_the_administrator():
    owner = paths.owner(SYSTEM_FOLDER)
    assert owner is not None and paths.administrator(owner) is True, (SYSTEM_FOLDER, owner)
    assert paths.administrator(None) is False
    assert paths.administrator(True) is False and paths.administrator("nobody") is False
    with tempfile.TemporaryDirectory() as d:
        mine = paths.owner(d)
        if mine == procs.me() and not paths.administrator(procs.me()):
            assert paths.administrator(mine) is False, mine


def t03_writable_is_the_systems_own_answer():
    with tempfile.TemporaryDirectory() as d:
        assert paths.writable(d) is True
        leaf = os.path.join(d, "f")
        open(leaf, "w").close()
        assert paths.writable(leaf) is None, "a file is no folder to write in"
        assert paths.writable(os.path.join(d, "absent")) is None
        if not WINDOWS and procs.me() == 0:
            print("   (running as root: no folder refuses root, the refusal is skipped)")
            return
        locked = os.path.join(d, "locked")
        os.makedirs(locked)
        undo = _refuse_writes(locked)
        try:
            assert paths.writable(locked) is False, "the system refuses a write here"
            try:
                open(os.path.join(locked, "probe"), "w").close()
            except OSError:
                pass
            else:
                raise AssertionError("the folder took a file: the refusal was not staged")
        finally:
            undo()
        assert paths.writable(locked) is True, "and allows it again"
        assert os.listdir(locked) == [], "asking created nothing"


def t04_an_identity_in_words():
    for who in (procs.me(), paths.owner(SYSTEM_FOLDER)):
        text = paths.owner_text(who)
        assert isinstance(text, str) and text.strip(), (who, text)
    assert paths.owner_text(procs.me()) == paths.owner_text(procs.me())


def t05_the_version_a_program_file_states():
    exe = procs.exe(os.getpid())                  # the interpreter running this test
    stated = paths.program_version(exe)
    assert stated == paths.program_version(exe), "the same file states the same version"
    if WINDOWS:
        assert isinstance(stated, str) and stated[:1].isdigit(), stated
        assert stated.startswith(f"{sys.version_info.major}.{sys.version_info.minor}."), stated
    else:
        assert stated is None, "a Linux program file states no version"
    with tempfile.TemporaryDirectory() as d:
        text = os.path.join(d, "notes.txt")
        with open(text, "w", encoding="utf-8") as f:
            f.write("version 1.2.3\n")
        assert paths.program_version(text) is None, "not a program"
        assert paths.program_version(os.path.join(d, "absent.exe")) is None


TESTS = [t01_the_owner_of_a_folder_this_test_creates,
         t02_the_systems_own_folder_belongs_to_the_administrator,
         t03_writable_is_the_systems_own_answer, t04_an_identity_in_words,
         t05_the_version_a_program_file_states]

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
