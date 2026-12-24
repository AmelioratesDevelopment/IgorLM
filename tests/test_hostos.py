#!/usr/bin/env python3
"""Tests for igorlm/hostos: the one layer where IgorLM's code differs by operating system.

Every test here runs on Linux AND on Windows and asserts the same thing on both, because the
package's whole point is one contract with two implementations. Pinned:

  * locks: exclusive between two opens of a file in one process and across processes;
    a busy lock is BlockingIOError at once; released by release() and by closing the
    descriptor; holding it never stops the file being read or appended to; the descriptor's
    position is where it was,
  * files.open_append: bytes are stored as written (no line-ending rewriting), several
    processes appending at once lose and tear no line, and the file can be renamed while a
    writer still holds it open (what rotation needs),
  * files.replace: replaces a file, and outlasts a reader that holds the destination open
    for a moment,
  * files.private: sets the mode where modes are what keeps a file private
    (files.MODES_ENFORCED), and is harmless where they are not,
  * files.create_temp / create_temp_dir: a new, uniquely named, empty file (or directory)
    where it was asked for, holding the bytes written to it; in a directory that refuses
    new files both fail with PermissionError at once (tempfile.mkstemp hangs there on
    Windows), and in a directory that is not there with FileNotFoundError,
  * files.replace across processes: a file another PROCESS is reading is still replaced,
  * briefing_log.append_bytes (the shared appender built on both): a rotation under
    concurrent writers leaves every line whole in the log or its `.1` generation.

Real temp files, real locks, real child processes and a directory whose access really
refuses new files (tests/file_trouble.py); nothing is mocked.

Run: python3 tests/test_hostos.py
"""
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import file_trouble  # noqa: E402
from igorlm import briefing_log  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import locks  # noqa: E402

CHILD_TIMEOUT_S = 120
PROMPT_S = 10                   # "at once", with room for a slow machine; the hang was hours
# A child that asks for a temporary file (argv[3] "file") or directory in argv[2] and prints
# the error's class name, or "created". A child, so that a hang fails this suite by its
# timeout instead of hanging it.
MAKE_TEMP = ("import os, sys; sys.path.insert(0, sys.argv[1])\n"
             "from igorlm.hostos import files\n"
             "make = files.create_temp if sys.argv[3] == 'file' else files.create_temp_dir\n"
             "try:\n"
             "    made = make(sys.argv[2], prefix='x.', suffix='.tmp')\n"
             "except OSError as e:\n"
             "    print(type(e).__name__)\n"
             "else:\n"
             "    print('created')\n")
# A child that tries the lock on argv[2] and prints whether it got it.
TRY_LOCK = ("import os, sys; sys.path.insert(0, sys.argv[1]); "
            "from igorlm.hostos import locks; "
            "fd = os.open(sys.argv[2], os.O_RDWR); print(locks.held(fd))")
# A child that appends argv[5] numbered lines through briefing_log.append_bytes, with the
# rotation threshold argv[4].
APPENDER = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "from igorlm import briefing_log as bl; bl.ROTATE_BYTES = int(sys.argv[4]); "
            "[bl.append_bytes(sys.argv[3], (sys.argv[2] + ':%05d:' % i + 'x' * 60 + '\\n')"
            ".encode()) for i in range(int(sys.argv[5]))]")
LINE_BYTES = 70                 # one APPENDER line: "wN:00000:" + 60 x + "\n"


def _child(code, *args):
    return subprocess.run([sys.executable, "-c", code, ROOT, *args], capture_output=True,
                          text=True, timeout=CHILD_TIMEOUT_S)


def t01_a_lock_is_exclusive_between_two_opens_in_one_process():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.lock")
        a = os.open(p, os.O_RDWR | os.O_CREAT, 0o600)
        b = os.open(p, os.O_RDWR)
        try:
            locks.acquire(a)
            try:
                locks.acquire(b)
            except BlockingIOError as e:
                assert isinstance(e, OSError)          # `except OSError` callers still catch it
            else:
                raise AssertionError("a second open took a held lock")
            assert locks.held(b) is False
            locks.release(a)
            assert locks.held(b) is True, "the lock was not free after release()"
            assert locks.held(a) is False
        finally:
            os.close(a)
            os.close(b)


def t02_a_lock_is_exclusive_across_processes_and_dropped_on_close():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.lock")
        fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            locks.acquire(fd)
            r = _child(TRY_LOCK, p)
            assert r.stdout.strip() == "False", (r.stdout, r.stderr)
        finally:
            os.close(fd)                               # closing drops the lock: no release()
        r = _child(TRY_LOCK, p)
        assert r.stdout.strip() == "True", (r.stdout, r.stderr)


def t03_releasing_a_lock_that_is_not_held_does_nothing():
    with tempfile.TemporaryDirectory() as d:
        fd = os.open(os.path.join(d, "x.lock"), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            locks.release(fd)
            assert locks.held(fd) is True
        finally:
            os.close(fd)


def t04_a_held_lock_leaves_the_content_readable_appendable_and_the_position_alone():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "data")
        with open(p, "wb") as f:
            f.write(b"one\n")
        fd = os.open(p, os.O_RDWR | hostfiles.O_BINARY)
        try:
            os.lseek(fd, 2, os.SEEK_SET)
            locks.acquire(fd)
            assert os.lseek(fd, 0, os.SEEK_CUR) == 2, "acquire() moved the file position"
            with open(p, "rb") as f:
                assert f.read() == b"one\n"
            w = hostfiles.open_append(p)
            try:
                os.write(w, b"two\n")
            finally:
                os.close(w)
            assert os.path.getsize(p) == 8, "the lock changed the file's size"
            locks.release(fd)
            assert os.lseek(fd, 0, os.SEEK_CUR) == 2, "release() moved the file position"
        finally:
            os.close(fd)
        with open(p, "rb") as f:
            assert f.read() == b"one\ntwo\n"


def t05_open_append_stores_the_bytes_it_is_given():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "log")
        for chunk in (b"a\n", b"b\r\n", b"\x00\xff\n"):
            fd = hostfiles.open_append(p)
            try:
                assert os.write(fd, chunk) == len(chunk)
            finally:
                os.close(fd)
        with open(p, "rb") as f:
            assert f.read() == b"a\nb\r\n\x00\xff\n"
        if hostfiles.MODES_ENFORCED:
            assert stat.S_IMODE(os.stat(p).st_mode) == 0o600


def t06_an_append_descriptor_always_writes_at_the_end():
    """Two descriptors opened before either wrote: neither overwrites the other."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "log")
        a, b = hostfiles.open_append(p), hostfiles.open_append(p)
        try:
            os.write(a, b"aaaa\n")
            os.write(b, b"bbbb\n")
            os.write(a, b"cccc\n")
        finally:
            os.close(a)
            os.close(b)
        with open(p, "rb") as f:
            assert f.read() == b"aaaa\nbbbb\ncccc\n"


def t07_a_file_open_for_append_can_be_renamed_and_keeps_taking_writes():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "log")
        fd = hostfiles.open_append(p)
        try:
            os.write(fd, b"before\n")
            hostfiles.replace(p, p + ".1")
            os.write(fd, b"after\n")                  # lands in the renamed file: not lost
        finally:
            os.close(fd)
        assert not os.path.exists(p)
        with open(p + ".1", "rb") as f:
            assert f.read() == b"before\nafter\n"


def t08_replace_replaces_and_outlasts_a_brief_reader():
    with tempfile.TemporaryDirectory() as d:
        dst, src = os.path.join(d, "state.json"), os.path.join(d, "state.json.tmp")
        with open(dst, "w") as f:
            f.write("old")
        with open(src, "w") as f:
            f.write("new")
        reader = open(dst)                             # a reader mid-read
        timer = threading.Timer(0.3, reader.close)
        timer.start()
        try:
            t0 = time.monotonic()
            hostfiles.replace(src, dst)
            waited = time.monotonic() - t0
        finally:
            timer.cancel()
            reader.close()
        assert waited < hostfiles.REPLACE_WAIT_S, waited
        with open(dst) as f:
            assert f.read() == "new"
        assert not os.path.exists(src)


def t09_replace_raises_when_the_source_is_missing():
    with tempfile.TemporaryDirectory() as d:
        try:
            hostfiles.replace(os.path.join(d, "absent"), os.path.join(d, "dst"), wait_s=0.1)
        except FileNotFoundError:
            return
        raise AssertionError("replace() of a missing source did not raise")


def t10_private_sets_the_mode_where_modes_are_enforced():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "f")
        with open(p, "w") as f:
            hostfiles.private(f.fileno(), 0o600)
            hostfiles.private(f.fileno(), None)        # None: leave it alone
        if hostfiles.MODES_ENFORCED:
            assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
        assert os.access(p, os.R_OK | os.W_OK)


def _lines(d, name):
    """(whole lines seen, torn lines, CRLF count) over the log and its `.1` generation."""
    seen, torn, crlf = set(), 0, 0
    for path in (os.path.join(d, name + ".1"), os.path.join(d, name)):
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            data = f.read()
        crlf += data.count(b"\r\n")
        for raw in data.split(b"\n"):
            parts = raw.decode().split(":")
            if not raw:
                continue
            if len(parts) == 3 and parts[2] == "x" * 60:
                seen.add((parts[0], parts[1]))
            else:
                torn += 1
    return seen, torn, crlf


def _append_concurrently(d, rotate_bytes, writers, lines):
    path = os.path.join(d, "journal.jsonl")
    procs = [subprocess.Popen([sys.executable, "-c", APPENDER, ROOT, f"w{n}", path,
                               str(rotate_bytes), str(lines)], stderr=subprocess.PIPE)
             for n in range(writers)]
    errs = [p.communicate(timeout=CHILD_TIMEOUT_S)[1].decode(errors="replace") for p in procs]
    assert [p.returncode for p in procs] == [0] * writers, errs
    return _lines(d, "journal.jsonl")


def t11_concurrent_appenders_lose_and_tear_no_line():
    writers, lines = 5, 300
    with tempfile.TemporaryDirectory() as d:
        seen, torn, crlf = _append_concurrently(d, 10 ** 9, writers, lines)
        assert (len(seen), torn, crlf) == (writers * lines, 0, 0), (len(seen), torn, crlf)


def t12_a_rotation_under_concurrent_appenders_loses_and_tears_no_line():
    """The threshold allows at most one rotation, so the log and `.1` together hold every
    line: a line written to the old file by a writer that still held it survives in `.1`."""
    writers, lines = 5, 300
    total = writers * lines * LINE_BYTES
    with tempfile.TemporaryDirectory() as d:
        seen, torn, crlf = _append_concurrently(d, total * 2 // 3, writers, lines)
        assert os.path.exists(os.path.join(d, "journal.jsonl.1")), "the log never rotated"
        assert (len(seen), torn, crlf) == (writers * lines, 0, 0), (len(seen), torn, crlf)


def t13_repeated_rotations_never_fail_a_writer_or_tear_a_line():
    """Older generations are dropped by design (one is kept); no writer may fail and no line
    that is kept may be torn."""
    with tempfile.TemporaryDirectory() as d:
        seen, torn, crlf = _append_concurrently(d, 20_000, 5, 300)
        assert seen and (torn, crlf) == (0, 0), (len(seen), torn, crlf)
        assert os.path.getsize(os.path.join(d, "journal.jsonl")) < 20_000 + 5 * LINE_BYTES


def t14_the_shared_appender_is_the_host_layers():
    """briefing_log's descriptor is hostfiles.open_append's (one implementation)."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "log")
        briefing_log.append_bytes(p, b"x\n")
        with open(p, "rb") as f:
            assert f.read() == b"x\n"


def t15_create_temp_makes_a_new_empty_file_that_holds_what_is_written():
    with tempfile.TemporaryDirectory() as d:
        fd, path = hostfiles.create_temp(d, prefix="state.json.", suffix=".tmp")
        try:
            assert os.path.isabs(path) and os.path.samefile(os.path.dirname(path), d), path
            name = os.path.basename(path)
            assert name.startswith("state.json.") and name.endswith(".tmp"), name
            assert os.path.getsize(path) == 0
            assert os.write(fd, b"a\nb\r\n\x00") == 6      # bytes as given: no text mode
        finally:
            os.close(fd)
        with open(path, "rb") as f:
            assert f.read() == b"a\nb\r\n\x00"
        if hostfiles.MODES_ENFORCED:
            assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        other_fd, other = hostfiles.create_temp(d, prefix="state.json.", suffix=".tmp")
        os.close(other_fd)
        assert other != path, "two temporary files got one name"
        made = hostfiles.create_temp_dir(d, prefix="stage-")
        assert os.path.isdir(made) and os.listdir(made) == [], made
        assert os.path.basename(made).startswith("stage-")
        assert hostfiles.create_temp_dir(d, prefix="stage-") != made


def t16_a_directory_that_refuses_files_fails_a_temp_file_at_once():
    """The hang: tempfile.mkstemp on Windows tries 2^31 names in a directory whose access
    list refuses files. create_temp and create_temp_dir answer PermissionError promptly on
    both systems, and the directory is left empty."""
    with tempfile.TemporaryDirectory() as d:
        locked = os.path.join(d, "locked")
        os.mkdir(locked)
        with file_trouble.refusing(locked) as refused:
            if not refused:
                print("SKIP t16: this user is not refused by the directory's permissions "
                      "(root?), so the case cannot be made here")
                return
            for kind in ("file", "dir"):
                t0 = time.monotonic()
                r = subprocess.run([sys.executable, "-c", MAKE_TEMP, ROOT, locked, kind],
                                   capture_output=True, text=True, timeout=PROMPT_S * 3)
                took = time.monotonic() - t0
                assert r.stdout.strip() == "PermissionError", (kind, r.stdout, r.stderr)
                assert took < PROMPT_S, f"{kind}: refused only after {took:.1f} s"
        assert os.listdir(locked) == [], os.listdir(locked)


def t17_a_missing_directory_fails_a_temp_file_with_file_not_found():
    with tempfile.TemporaryDirectory() as d:
        for make in (hostfiles.create_temp, hostfiles.create_temp_dir):
            try:
                make(os.path.join(d, "absent"), prefix="x")
            except FileNotFoundError:
                continue
            raise AssertionError(f"{make.__name__} in a missing directory did not raise")


def t18_replace_outlasts_a_reader_in_another_process():
    """The reader that matters is another process (the daemon reading while the CLI saves):
    it holds the destination for 0.3 s and the replace still lands, on both systems."""
    with tempfile.TemporaryDirectory() as d:
        dst, src = os.path.join(d, "state.json"), os.path.join(d, "state.json.tmp")
        with open(dst, "w") as f:
            f.write("old")
        with open(src, "w") as f:
            f.write("new")
        with file_trouble.reader(dst, hold_s=0.3) as holder:
            assert holder.poll() is None, "the reader had gone before the replace"
            t0 = time.monotonic()
            hostfiles.replace(src, dst)
            waited = time.monotonic() - t0
        assert waited < hostfiles.REPLACE_WAIT_S, waited
        with open(dst) as f:
            assert f.read() == "new"
        assert not os.path.exists(src)


TESTS = [t01_a_lock_is_exclusive_between_two_opens_in_one_process,
         t02_a_lock_is_exclusive_across_processes_and_dropped_on_close,
         t03_releasing_a_lock_that_is_not_held_does_nothing,
         t04_a_held_lock_leaves_the_content_readable_appendable_and_the_position_alone,
         t05_open_append_stores_the_bytes_it_is_given,
         t06_an_append_descriptor_always_writes_at_the_end,
         t07_a_file_open_for_append_can_be_renamed_and_keeps_taking_writes,
         t08_replace_replaces_and_outlasts_a_brief_reader,
         t09_replace_raises_when_the_source_is_missing,
         t10_private_sets_the_mode_where_modes_are_enforced,
         t11_concurrent_appenders_lose_and_tear_no_line,
         t12_a_rotation_under_concurrent_appenders_loses_and_tears_no_line,
         t13_repeated_rotations_never_fail_a_writer_or_tear_a_line,
         t14_the_shared_appender_is_the_host_layers,
         t15_create_temp_makes_a_new_empty_file_that_holds_what_is_written,
         t16_a_directory_that_refuses_files_fails_a_temp_file_at_once,
         t17_a_missing_directory_fails_a_temp_file_with_file_not_found,
         t18_replace_outlasts_a_reader_in_another_process]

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
