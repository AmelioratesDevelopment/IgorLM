#!/usr/bin/env python3
"""Tests for igorlm/statefile.py — the one durability layer behind IgorLM's indexes.

The cost usage index and the effectiveness index both hold history that Claude Code's
30-day transcript deletion makes irreplaceable. Both used to need the same code: a lock for
a whole load-scan-save, an atomic save that keeps the previous version, a corrupt file kept
aside instead of overwritten, an older schema copied before its one rebuild, a newer schema
never touched, and a day-bucketed set of 8-byte id hashes that dedupes replays and prunes
itself to the live-transcript horizon. This module is that code, once (FR-16). Pinned:

  * open_state: missing -> empty and writable; corrupt -> kept as .corrupt-<ts>, then .bak
    restored when good, else rebuilt; older schema -> .v<N>.bak copy and one rebuild (or
    in memory when the copy fails); newer schema -> in memory, file untouched; unreadable
    -> in memory. Every warning names the index by its label,
  * save_state: atomic, previous version kept as .bak, no tmp left behind, optional mode
    (asserted where modes are what keeps a file private, hostfiles.MODES_ENFORCED),
  * save_state / save_text into a directory that refuses new files: a PermissionError at
    once on both systems (tempfile.mkstemp hung there on Windows), nothing left behind, and
    state_lock yields False there,
  * save_state / save_text while another process is reading the file: the save lands,
  * save_text stores the same bytes on both systems: UTF-8, "\n" line ends,
  * state_lock: an unwritable directory or a held lock yields False within the timeout,
  * SeenSet: packs to {day: concatenated hashes}, a replay with a later day moves the id,
    "unknown" never moves it, and prune drops only ids older than the horizon.

Real temp files, real locks, a real reader process and a directory that really refuses new
files (tests/file_trouble.py); nothing is mocked.

Run: python3 tests/test_statefile.py
"""
import json
import os
import stat
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import file_trouble  # noqa: E402
from igorlm import statefile as sf  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import locks  # noqa: E402

PROMPT_S = 10                   # "at once", with room for a slow machine; the hang was hours

SPEC = sf.StateSpec(label="test index", schema=2, tables=("files", "days"),
                    fresh=lambda roots: {"schema": 2, "roots": list(roots), "files": {},
                                         "days": {}})
PRIVATE = SPEC._replace(mode=0o600)


def mode_of(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def private(*paths):
    """Whether every path has mode 0600, where the mode is what keeps a file private (Linux).
    On Windows a file is private by where it lies (hostos.files), and there is no mode to
    read back: True."""
    return not hostfiles.MODES_ENFORCED or all(mode_of(p) == 0o600 for p in paths)


def promptly(call):
    """The exception `call` raised (None when it returned), or TimeoutError when it was
    still running after PROMPT_S: a hang fails the test instead of hanging the suite."""
    got = []

    def run():
        try:
            call()
            got.append(None)
        except Exception as e:                 # the test names what it expected
            got.append(e)
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(PROMPT_S)
    return got[0] if got else TimeoutError(f"still running after {PROMPT_S} s")


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def t39a_open_state_missing_corrupt_and_bak():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "idx.json")
        state, warning, writable = sf.open_state(p, SPEC, ["/r"])
        assert (state["roots"], warning, writable) == (["/r"], None, True)
        good = {"schema": 2, "roots": ["/r"], "files": {"a": 1}, "days": {"2026-10-01": {}}}
        write(p + ".bak", json.dumps(good))
        write(p, "{broken")
        state, warning, writable = sf.open_state(p, SPEC, ["/r"])
        assert state == good and writable and "restored from .bak" in warning, warning
        assert warning.startswith("test index was corrupt; kept as idx.json.corrupt-"), warning
        kept = [n for n in os.listdir(d) if n.startswith("idx.json.corrupt-")]
        assert kept and open(os.path.join(d, kept[0])).read() == "{broken"
        assert not os.path.exists(p), "the corrupt file was moved, not copied"
        os.unlink(p + ".bak")
        write(p, json.dumps({"schema": 2, "files": []}))      # current schema, bad table
        state, warning, _ = sf.open_state(p, SPEC, ["/r"])
        assert state["files"] == {} and "rebuilt from live transcripts" in warning, warning


def t39b_open_state_schema_older_newer_and_unreadable():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "idx.json")
        old = {"schema": 1, "files": {"x": 1}}
        write(p, json.dumps(old))
        os.chmod(p, 0o600)
        state, warning, writable = sf.open_state(p, PRIVATE, ["/r"])
        assert private(p + ".v1.bak"), "a private index's schema backup stays private"
        os.unlink(p + ".v1.bak")
        state, warning, writable = sf.open_state(p, SPEC, ["/r"])
        assert writable and state["files"] == {} and state["rebuilt"]["from_schema"] == 1
        assert json.load(open(p + ".v1.bak")) == old, "the old index is kept"
        assert warning == ("test index upgraded from schema 1 to 2: rebuilt once from live "
                           "transcripts (old file kept as idx.json.v1.bak)"), warning
        os.unlink(p + ".v1.bak")
        os.mkdir(p + ".v1.bak")                       # the copy cannot be made
        state, warning, writable = sf.open_state(p, SPEC, ["/r"])
        assert not writable and "is not overwritten: this run is in memory" in warning
        newer = {"schema": 9, "files": {}, "days": {}, "future": True}
        write(p, json.dumps(newer))
        state, warning, writable = sf.open_state(p, SPEC, ["/r"])
        assert not writable and "newer than this code (2); not overwritten" in warning
        assert json.load(open(p)) == newer
        os.unlink(p)
        os.mkdir(p)                                   # unreadable as a file
        state, warning, writable = sf.open_state(p, SPEC, ["/r"])
        assert not writable and warning.startswith("test index unreadable"), warning


def t39c_save_state_is_atomic_keeps_bak_and_sets_mode():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "sub", "idx.json")
        sf.save_state(p, {"v": 1}, mode=0o600)
        assert not os.path.exists(p + ".bak"), "no previous version yet"
        old_umask = os.umask(0o002)                   # the umask this host runs with
        try:
            sf.save_state(p, {"v": 2}, mode=0o600)
        finally:
            os.umask(old_umask)
        assert json.load(open(p)) == {"v": 2} and json.load(open(p + ".bak")) == {"v": 1}
        assert private(p, p + ".bak"), \
            "the .bak holds the same text as the index: it must be as private (FR-18)"
        assert not [n for n in os.listdir(os.path.dirname(p)) if n.endswith(".tmp")]
        q = os.path.join(d, "plain.json")
        sf.save_state(q, {"v": 1})
        assert json.load(open(q)) == {"v": 1}


def t39d_state_lock_times_out_and_survives_an_unwritable_dir():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "idx.json")
        with open(p + ".lock", "a") as held:
            locks.acquire(held.fileno())
            got = []
            t = threading.Thread(target=lambda: got.append(
                sf.state_lock(p, timeout=0.2).__enter__()))
            t.start()
            t.join(5)
            assert got == [False], got
        with sf.state_lock(p, timeout=0.2) as ok:
            assert ok
        with sf.state_lock(os.path.join(p + ".lock", "nested", "idx.json"), 0.1) as ok:
            assert ok is False, "a path that cannot hold a lock file yields False"


def t39e_seen_set_packs_moves_and_prunes():
    h1, h2, h3 = sf.id_hash("a"), sf.id_hash("b"), sf.id_hash("c")
    assert len(h1) == 16 and h1 != h2
    seen = sf.SeenSet.unpack({"2026-10-01": "".join(sorted((h1, h2))), "unknown": h3})
    assert h1 in seen and h3 in seen and len(seen) == 3 and sf.id_hash("z") not in seen
    seen.mark(h1, "2026-10-05")                       # a replay with a later day moves it
    seen.mark(h2, "unknown")                          # "unknown" never moves an id
    seen.mark(h3, "2026-10-02")                       # nor does a day "earlier" than unknown
    assert seen.day(h1) == "2026-10-05" and seen.day(h2) == "2026-10-01"
    assert seen.day(h3) == "unknown"
    assert seen.pack() == {"2026-10-01": h2, "2026-10-05": h1, "unknown": h3}
    assert list(seen.pack()) == sorted(seen.pack()), "days in order"
    assert seen.prune(None) == 0 and len(seen) == 3, "no live files: no horizon, no prune"
    assert seen.prune("2026-10-03") == 1 and h2 not in seen and h1 in seen and h3 in seen
    assert sf.SeenSet.unpack({}).pack() == {}


def t39f_same_roots_normalizes_and_accepts_an_unrecorded_set():
    home = os.path.expanduser("~")
    assert sf.same_roots(["~/x/"], [os.path.join(home, "x")])
    assert sf.same_roots([], ["/a"]) and sf.same_roots(None, ["/a"])
    assert not sf.same_roots(["/a"], ["/b"]) and not sf.same_roots(["/a"], ["/a", "/b"])


def t39g_a_directory_that_refuses_files_fails_a_save_at_once():
    """The hang (Windows: tempfile.mkstemp tried 2^31 names where the directory's access
    list refuses files). A save there is the PermissionError its callers handle, promptly
    on both systems; the old file is as it was and state_lock says it cannot be held."""
    with tempfile.TemporaryDirectory() as d:
        locked = os.path.join(d, "state")
        os.mkdir(locked)
        p = os.path.join(locked, "idx.json")
        sf.save_state(p, {"v": 1})
        before = sorted(os.listdir(locked))
        with file_trouble.refusing(locked) as refused:
            if not refused:
                print("SKIP t39g: this user is not refused by the directory's permissions "
                      "(root?), so the case cannot be made here")
                return
            for save in (lambda: sf.save_state(p, {"v": 2}),
                         lambda: sf.save_text(os.path.join(locked, "page.html"), "x"),
                         lambda: sf.save_text(p, "x", makedirs=False)):
                t0 = time.monotonic()
                error = promptly(save)
                assert isinstance(error, PermissionError), repr(error)
                assert time.monotonic() - t0 < PROMPT_S
            with sf.state_lock(os.path.join(locked, "other.json"), 0.1) as held:
                assert held is False, "a lock file was made in a directory that refuses files"
        assert sorted(os.listdir(locked)) == before, os.listdir(locked)
        assert json.load(open(p)) == {"v": 1}


def t39h_a_save_lands_while_another_process_reads_the_file():
    """A reader in another process holds the file for 0.3 s (the daemon reading while the
    CLI saves). On Windows a plain os.replace fails for as long as it does; the save waits
    it out on both systems, keeps the previous version and leaves no tmp."""
    with tempfile.TemporaryDirectory() as d:
        p, page = os.path.join(d, "idx.json"), os.path.join(d, "page.html")
        sf.save_state(p, {"v": 1})
        sf.save_text(page, "old")
        for path, save in ((p, lambda: sf.save_state(p, {"v": 2})),
                           (page, lambda: sf.save_text(page, "new"))):
            with file_trouble.reader(path, hold_s=0.3) as holder:
                assert holder.poll() is None, "the reader had gone before the save"
                error = promptly(save)
            assert error is None, repr(error)
        assert json.load(open(p)) == {"v": 2} and json.load(open(p + ".bak")) == {"v": 1}
        assert open(page).read() == "new"
        assert not [n for n in os.listdir(d) if n.endswith(".tmp")], os.listdir(d)


def t39i_text_is_stored_as_the_same_bytes_on_every_system():
    """UTF-8 and "\\n" whatever the system's own text encoding and line end are (a Windows
    code page could not store the arrow at all, and wrote "\\r\\n")."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "page.html")
        sf.save_text(p, "one → two\nthree\n")
        with open(p, "rb") as f:
            assert f.read() == "one → two\nthree\n".encode("utf-8")
        sf.save_state(p, {"name": "é"})
        with open(p, "rb") as f:
            assert f.read() == b'{"name":"\\u00e9"}'


TESTS = [t39a_open_state_missing_corrupt_and_bak,
         t39b_open_state_schema_older_newer_and_unreadable,
         t39c_save_state_is_atomic_keeps_bak_and_sets_mode,
         t39d_state_lock_times_out_and_survives_an_unwritable_dir,
         t39e_seen_set_packs_moves_and_prunes,
         t39f_same_roots_normalizes_and_accepts_an_unrecorded_set,
         t39g_a_directory_that_refuses_files_fails_a_save_at_once,
         t39h_a_save_lands_while_another_process_reads_the_file,
         t39i_text_is_stored_as_the_same_bytes_on_every_system]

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
