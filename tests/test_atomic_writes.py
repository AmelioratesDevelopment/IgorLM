#!/usr/bin/env python3
"""Every atomic write site meets the two troubles a real host gives it, on Linux and Windows.

IgorLM's small state files (a setting, the catalog's per-model defaults, the holdout stamp,
the release client's state, the first backends.toml) are replaced through a temporary sibling
and one rename, by one process while others read them. Two things went wrong on Windows and
nowhere else, and each site now goes through igorlm/hostos/files.py for both:

  * a reader: Windows refuses to replace a file another process has open (PermissionError),
    so a save failed whenever the daemon, a hook or the dashboard was mid-read. Pinned: with
    a reader process holding the file for 0.3 s the write lands, the file holds the new
    content, and no temporary sibling is left;
  * a directory that refuses new files: tempfile.mkstemp tries 2^31 names there on Windows,
    so the writer hung. Pinned: the write fails (or, for a site that is documented to fail
    silently, returns) promptly, and nothing is written.

The same assertions run on both systems. The model list has its own cases in
tests/test_model_select.py and the index files in tests/test_statefile.py; the host-layer
functions themselves are in tests/test_hostos.py.

Real files, a real reader process and a directory whose access really refuses files
(tests/file_trouble.py); nothing is mocked.

Run: python3 tests/test_atomic_writes.py
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.environ["IGORLM_BALANCER"] = "http://127.0.0.1:9/v1"     # never the user's balancer
import file_trouble  # noqa: E402
from igorlm import backends  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import holdout  # noqa: E402
from igorlm import setting  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.release import atomic  # noqa: E402
from igorlm.release import state as release_state  # noqa: E402

PROMPT_S = 10                   # "at once", with room for a slow machine; the hang was hours
HOLD_S = 0.3                    # how long the reader holds the file: a slow read, not a stuck one
CLOSED_URL = "http://127.0.0.1:9"       # first_config's engine URL; nothing is asked of it


def promptly(call):
    """(what `call` returned, the exception it raised or None); the exception is TimeoutError
    when it was still running after PROMPT_S, so a hang fails the test, not the suite."""
    got = []

    def run():
        try:
            got.append((call(), None))
        except Exception as e:                 # each test names what it expected
            got.append((None, e))
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(PROMPT_S)
    return got[0] if got else (None, TimeoutError(f"still running after {PROMPT_S} s"))


def mode_setting(path):
    return setting.Setting("mode", "a", "IGORLM_TEST_UNUSED", path, values=("a", "b"))


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def leftovers(directory, keep):
    """The names in `directory` that are not in `keep`: a temporary sibling left behind."""
    return sorted(set(os.listdir(directory)) - set(keep))


# ---- a reader in another process ---------------------------------------------------------------
def under_a_reader(path, write):
    """Run `write` while another process holds `path` open; fail unless it returned."""
    with file_trouble.reader(path, hold_s=HOLD_S) as holder:
        assert holder.poll() is None, "the reader had gone before the write"
        t0 = time.monotonic()
        _out, error = promptly(write)
        took = time.monotonic() - t0
    assert error is None, f"the write failed under a reader: {error!r}"
    assert took < hostfiles.REPLACE_WAIT_S + HOLD_S, took


def a_setting_is_written_while_another_process_reads_it():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "mode")
        s = mode_setting(path)
        s.write("a")
        under_a_reader(path, lambda: s.write("b"))
        assert s.read() == ("b", ""), s.read()
        with open(path, "rb") as f:
            assert f.read() == b"b\n", "a setting file is its value and one line end"
        assert leftovers(d, ["mode"]) == []


def the_catalog_defaults_file_is_written_while_another_process_reads_it():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "model.gguf.json")
        catalog._write_json_atomic(path, {"fields": [1]})
        under_a_reader(path, lambda: catalog._write_json_atomic(path, {"fields": [1, 2]}))
        assert read_json(path) == {"fields": [1, 2]}
        assert leftovers(d, ["model.gguf.json"]) == []


def the_holdout_stamp_is_replaced_while_another_process_reads_it():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "holdout.json")
        holdout._write_stamp(path, {"start": 1})
        assert read_json(path) == {"start": 1}
        under_a_reader(path, lambda: holdout._write_stamp(path, {"start": 2}, replace=True))
        assert read_json(path) == {"start": 2}, "the stamp was not replaced under a reader"
        assert leftovers(d, ["holdout.json"]) == []


def the_release_state_is_written_and_set_aside_while_another_process_reads_it():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "release-state.json")
        atomic.write_json(path, {"current": "1.0.0"})
        under_a_reader(path, lambda: atomic.write_json(path, {"current": "1.1.0"}))
        assert atomic.read_json_object(path) == {"current": "1.1.0"}
        assert leftovers(d, ["release-state.json"]) == []
        moved = []
        under_a_reader(path, lambda: moved.append(release_state._set_aside(path)))
        assert not os.path.exists(path), "the untrusted state was not moved out of the way"
        assert atomic.read_json_object(moved[0]) == {"current": "1.1.0"}


# ---- a directory that refuses new files --------------------------------------------------------
def in_a_refusing_directory(check):
    """check(directory) inside a directory that refuses new files; the directory's content
    must be what it was. Says so, and tests nothing, where this user cannot be refused."""
    with tempfile.TemporaryDirectory() as d:
        locked = os.path.join(d, "state")
        os.mkdir(locked)
        mode_setting(os.path.join(locked, "mode")).write("a")
        with file_trouble.refusing(locked) as refused:
            if not refused:
                print("SKIP: this user is not refused by the directory's permissions "
                      "(root?), so the case cannot be made here")
                return
            check(locked)
        assert os.listdir(locked) == ["mode"], os.listdir(locked)
        assert mode_setting(os.path.join(locked, "mode")).read() == ("a", "")


def a_setting_write_in_a_refusing_directory_fails_at_once():
    def check(locked):
        _out, error = promptly(lambda: mode_setting(os.path.join(locked, "mode")).write("b"))
        assert isinstance(error, PermissionError), repr(error)
    in_a_refusing_directory(check)


def a_release_file_write_in_a_refusing_directory_fails_at_once():
    def check(locked):
        path = os.path.join(locked, "release-state.json")
        _out, error = promptly(lambda: atomic.write_json(path, {"current": "1.0.0"}))
        assert isinstance(error, PermissionError), repr(error)
    in_a_refusing_directory(check)


def the_holdout_stamp_in_a_refusing_directory_returns_at_once_with_nothing_written():
    """_write_stamp fails silently by contract: the read that follows finds nothing."""
    def check(locked):
        path = os.path.join(locked, "holdout.json")
        _out, error = promptly(lambda: holdout._write_stamp(path, {"start": 1}))
        assert error is None, repr(error)
    in_a_refusing_directory(check)


def the_first_backends_toml_in_a_refusing_directory_is_an_error_line_at_once():
    """backends.first_config never raises: exit code 1 and one line that names the cause."""
    def check(locked):
        path = os.path.join(locked, "backends.toml")
        out, error = promptly(lambda: backends.first_config(path, "some-model", 8192, "yes",
                                                            url=CLOSED_URL))
        assert error is None, repr(error)
        code, line = out
        assert code == backends.FIRST_CONFIG_ERROR and line.startswith("nothing written"), out
    in_a_refusing_directory(check)


_REPLACER = """
import json, os, sys
sys.path.insert(0, sys.argv[1])
from igorlm.hostos import files as hostfiles
path, stop = sys.argv[2], sys.argv[3]
n = 0
while not os.path.exists(stop):
    n += 1
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"n": n, "pad": "x" * 200}, f)
    hostfiles.replace(tmp, path)
"""


def a_file_replaced_in_a_loop_by_another_process_is_never_read_as_missing():
    """The reading side of an atomic write. A child process replaces a small JSON file in a
    tight loop (hostfiles.replace, as every writer does) while this process reads it 5,000
    times through hostfiles.read_replaced: every read returns a whole document.

    Measured here (Windows 11, Python 3.13, two runs of 5,000 reads each): a plain
    open(path, "rb") in the same loop was refused with PermissionError 7 and 9 times (about
    0.15%), and through read_replaced 0 times in both. On Linux a plain open is never
    refused, and the loop also reads whole documents."""
    reads = 5000
    with tempfile.TemporaryDirectory() as d:
        path, stop = os.path.join(d, "state.json"), os.path.join(d, "stop")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"n": 0}, f)
        child = subprocess.Popen([sys.executable, "-c", _REPLACER, ROOT, path, stop])
        try:
            last = 0
            for _ in range(reads):
                doc = json.loads(hostfiles.read_replaced(path))
                assert doc["n"] >= last, doc
                last = doc["n"]
        finally:
            with open(stop, "w"):
                pass
            child.wait(timeout=PROMPT_S)
        assert last > 0, "the other process never replaced the file"
    try:
        hostfiles.read_replaced(os.path.join(d, "absent"))
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("a missing file was read")


TESTS = [a_setting_is_written_while_another_process_reads_it,
         a_file_replaced_in_a_loop_by_another_process_is_never_read_as_missing,
         the_catalog_defaults_file_is_written_while_another_process_reads_it,
         the_holdout_stamp_is_replaced_while_another_process_reads_it,
         the_release_state_is_written_and_set_aside_while_another_process_reads_it,
         a_setting_write_in_a_refusing_directory_fails_at_once,
         a_release_file_write_in_a_refusing_directory_fails_at_once,
         the_holdout_stamp_in_a_refusing_directory_returns_at_once_with_nothing_written,
         the_first_backends_toml_in_a_refusing_directory_is_an_error_line_at_once]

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
