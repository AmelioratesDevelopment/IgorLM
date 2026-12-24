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
    program and for a missing one;
  * a path as text (t06..t09): two spellings have one key exactly when the file system
    itself takes them for one file (asked of a real file: another letter case, the other
    separator); names() matches whole trailing components only; a path that starts at a
    separator is absolute() exactly when making it absolute adds no drive; unrooted() drops
    the root and reads `//a/b` alike on both systems; below() gives the relative path or
    None and never raises; shown() names the same file, is stable, and prints `/` between
    the parts of a relative path on both systems.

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


def _one_file(spelling, real):
    """Whether the file system takes `spelling` for the existing file `real`."""
    return os.path.exists(spelling) and os.path.samefile(spelling, real)


def t06_two_spellings_have_one_key_when_the_system_takes_them_for_one_file():
    with tempfile.TemporaryDirectory() as d:
        real = os.path.join(os.path.realpath(d), "Dir", "File.txt")
        os.makedirs(os.path.dirname(real))
        with open(real, "w", encoding="utf-8") as f:
            f.write("x\n")
        spellings = {"other case": real.swapcase(), "forward slashes": real.replace(os.sep, "/"),
                     "backslashes": real.replace("/", "\\"), "upper": real.upper()}
        for name, other in spellings.items():
            assert paths.same(other, real) == _one_file(other, real), (name, other)
            assert (paths.key(other) == paths.key(real)) == paths.same(other, real), name
        # What no system tells apart: `.`, `..` and doubled separators inside the path
        # (`x` is a real folder, no link: the text's `..` is then the file system's).
        os.makedirs(os.path.join(os.path.dirname(real), "x"))
        noisy = os.path.join(os.path.dirname(real), ".", "x", "..") + os.sep * 2 + "File.txt"
        assert paths.same(noisy, real) and _one_file(noisy, real), noisy
        assert not paths.same(real + "x", real) and not paths.same(os.path.dirname(real), real)
    assert paths.same("a/b/../c/./d.py", "a/c/d.py") and paths.same("a//b", "a/b")


def t07_names_matches_whole_trailing_components():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "repo", "sub", "a.py")
        for token, named in ((path, True), (os.path.join("sub", "a.py"), True), ("a.py", True),
                             ("sub/a.py", True),            # `/` separates on both systems
                             (os.path.join("repo", "sub", "a.py"), True),
                             (os.path.join("ub", "a.py"), False), (".py", False),
                             (os.path.join("xsub", "a.py"), False),
                             (os.path.join("sub", "a.py") + "c", False),
                             (os.path.join(d, "other", "sub", "a.py"), False)):
            assert paths.names(path, token) is named, token
        # The other spellings name it exactly when the system takes them for the same path.
        for token in ("SUB/A.PY", "sub\\a.py"):
            assert paths.names(path, token) == paths.same(os.path.join(d, "repo", token),
                                                          path), token


def t08_absolute_unrooted_and_below():
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        inside = os.path.join(d, "a", "b.txt")
        assert paths.absolute(inside) and paths.absolute(d)
        for relative in ("x", os.path.join("a", "b"), "", ".", "~", os.path.join("~", "x")):
            assert not paths.absolute(relative), relative
        # A path that starts at a separator names one place exactly when the system needs
        # no drive to complete it (always on Linux; never on Windows, where it means the
        # current drive's).
        for rooted in (os.sep + "igorlm-absent", "/igorlm-absent"):
            drive_added = os.path.splitdrive(os.path.abspath(rooted))[0] != \
                os.path.splitdrive(rooted)[0]
            assert paths.absolute(rooted) == (not drive_added), rooted
        assert paths.unrooted(os.path.join("a", "b")) is None and paths.unrooted("x") is None
        assert paths.unrooted("/a/b") == "a/b" and paths.unrooted("//a/b") == "a/b"
        tail = paths.unrooted(inside)
        assert tail and not paths.absolute(tail) and paths.unrooted(tail) is None, tail
        assert paths.names(inside, tail), "what is left still names the path's components"
        assert paths.below(os.path.join(d, tail), d) == tail, "and can be put below any folder"
        assert paths.below(inside, d) == os.path.join("a", "b.txt")
        assert paths.below(d, d) == os.curdir
        for outside in (os.path.dirname(d), d + "x", os.path.join(os.path.dirname(d), "z")):
            assert paths.below(outside, d) is None, outside
        assert paths.below(os.path.join(d, "a", "..", "..", "z"), d) is None, "`..` is folded"
    # Never an exception, whatever the two paths are (on Windows: two drives).
    assert paths.below("C:\\a\\x.c", "D:\\b") is None
    assert paths.below("D:/b/x.c", "C:/b") is None


def t09_shown_is_one_stable_spelling_that_names_the_same_file():
    with tempfile.TemporaryDirectory() as d:
        real = os.path.join(os.path.realpath(d), "src", "a.py")
        os.makedirs(os.path.dirname(real))
        with open(real, "w", encoding="utf-8") as f:
            f.write("x\n")
        shown = paths.shown(real)
        assert os.path.samefile(shown, real), "the printed path opens the same file"
        assert paths.same(shown, real) and paths.shown(shown) == shown, shown
        assert paths.absolute(shown), "an absolute path stays one that can be pasted"
    # A relative path reads the same on both systems: `/` between its parts.
    assert paths.shown(os.path.join("src", "sub", "a.py")) == "src/sub/a.py"
    assert paths.shown("src/a.py") == "src/a.py" and paths.shown("a.py") == "a.py"


TESTS = [t01_the_owner_of_a_folder_this_test_creates,
         t02_the_systems_own_folder_belongs_to_the_administrator,
         t03_writable_is_the_systems_own_answer, t04_an_identity_in_words,
         t05_the_version_a_program_file_states,
         t06_two_spellings_have_one_key_when_the_system_takes_them_for_one_file,
         t07_names_matches_whole_trailing_components, t08_absolute_unrooted_and_below,
         t09_shown_is_one_stable_spelling_that_names_the_same_file]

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
