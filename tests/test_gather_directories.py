#!/usr/bin/env python3
"""A directory given to locate, digest or draft reads every text file below it
(bug_locate_directory_paths, Option A, the user's decision of 2026-11-25).

Before the fix _gather kept only the glob hits that were regular files, so a bare directory
was "unmatched": alone it aborted the call with "no files matched" before any model call
(bench loc-06/dig-06 erred in 0 ms), beside a file it was dropped with only a note (loc-08,
loc-09, dig-09 read a 399-byte file instead of their L-sized haystack). _locate_scan carried
its own copy of the same filter. Now one expander (server._expand_paths) serves both.
Pinned:

  RT-01   a bare directory: its files, recursively, each under its own FILE header, no error,
  RT-02   a trailing slash and a `~` path under a temp HOME read the same,
  RT-03   a directory beside a file (the loc-08 shape): each file fed once, no
          "matched NO files" note; a file inside the directory is not fed twice,
  RT-04   the narrowing scan (_locate_scan) sees exactly the files _gather reads,
  RT-05   dot-entries, __pycache__, binary files (a NUL in the first 8 KB) and symlinked
          directories below a directory are skipped, and the note counts them,
  RT-05b  (quality gate M1, L1-L3) the counts read right ("2 hidden entries"), an unreadable
          directory is counted (and a given one is not called empty), a binary-only
          directory beside a file is reported once, two spellings of a file feed it once,
  RT-05c  (quality gate H1, L6, L7) one call's walks stop at their shared limit and say so
          loudly; one huge file does not stop a walk; a walk cut before any text file is
          an error with its skip counts,
  RT-06   an empty or binary-only directory is an IGORLM ERROR saying it is a directory
          with no readable text files (not "no files matched"); a nonexistent path still
          says "no files matched",
  RT-06b  locate and digest return that error themselves, before any model call,
  RT-07   a directory over the budget: the later files are named "skipped entirely" under
          a loud INPUT TRUNCATED note, never dropped in silence,
  RT-08   for every corpus 0.1 task whose tool reads `paths`/`context_paths`, the files the
          server reads equal bench_corpus's files_under for the same paths (the bench's
          tool/corpus contract; kept permanently, Prevention 2),
  NC-01   no clew: directory expansion never consults clew, its index or its state; with no
          clew on PATH and an empty HOME it reads the same files (the user's requirement
          of 2026-11-25 that clew stays optional).

No mocking: real files in temporary directories, the real server module; HOME and the ledger
point into a temp dir; no engine is contacted (every call here returns before _chat). RT-05c
passes a smaller file limit through _WalkLimit(max_files=3); no module state is changed.

Run: .venv/bin/python tests/test_gather_directories.py
"""
import contextlib
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench_fixture as fx  # noqa: E402  (home_vars: what names the home on this system)
import file_trouble  # noqa: E402  (unlistable: a directory nobody can read, on both systems)

_CONFIG = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
_CONFIG.write('[engine.local]\nurl = "http://127.0.0.1:1234"\nmodel = "test-local-model"\n'
              "context_budget = 8192\n")
_CONFIG.close()
os.environ["IGORLM_BACKENDS"] = _CONFIG.name
from igorlm import bench_corpus as bc  # noqa: E402
from igorlm import server  # noqa: E402

BIG = 10 ** 7                       # a budget no test tree reaches: every file is fed
PATH_TOOLS = {"digest": "paths", "locate": "paths", "draft": "context_paths"}


@contextlib.contextmanager
def isolated(home_env=True, path=None):
    """A temp tree; with `home_env` the home directory is in it (HOME, and where the system
    names the home in USERPROFILE, which is what `~` reads on Windows, that too), and the
    ledger (also the gate journal's dir) lives in it. `path` replaces PATH for the block."""
    saved_env = {k: os.environ.get(k) for k in (*fx.HOME_VARS, "PATH")}
    saved = (server.LEDGER_DIR, server.LEDGER, server._TRANSPORT)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.realpath(tmp)
        if home_env:
            os.environ.update(fx.home_vars(tmp))
        if path is not None:
            os.environ["PATH"] = path
        state = os.path.join(tmp, ".local", "state", "igorlm")
        server.LEDGER_DIR, server.LEDGER = state, os.path.join(state, "ledger.jsonl")
        try:
            yield tmp
        finally:
            server.LEDGER_DIR, server.LEDGER, server._TRANSPORT = saved
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def put(path, text="x = 1\n", data=None):
    """Write a file (text, or raw bytes with `data`), making its directories."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data if data is not None else text.encode())
    return path


def tree(root):
    """A small tree: a.py and sub/b.py. Returns (dir, a, b)."""
    d = os.path.join(root, "proj")
    a = put(os.path.join(d, "a.py"), "def alpha():\n    return 1\n")
    b = put(os.path.join(d, "sub", "b.py"), "def beta():\n    return 2\n")
    return d, a, b


def read(paths, budget=BIG):
    """_gather with line numbers at `budget`: (content, note, the files fed)."""
    content, _total, note, fed = server._gather(paths, True, budget, model_key=None)
    return content, note, list(fed)


def headers(content):
    """The files named by FILE headers, in order."""
    return [line[len("=== FILE: "):-len(" ===")] for line in content.split("\n")
            if line.startswith("=== FILE: ")]


def rt_01_a_bare_directory_reads_every_file_below_it():
    """RT-01: no error; a.py then sub/b.py, each under its header."""
    with isolated() as tmp:
        d, a, b = tree(tmp)
        content, note, fed = read([d])
    assert content is not None, note
    assert headers(content) == [a, b], headers(content)
    assert fed == [a, b], fed
    assert "def beta" in content and "matched NO files" not in note, note


def rt_02_a_trailing_slash_and_a_tilde_path_read_the_same():
    """RT-02: `dir/` and `~/proj` (HOME is the temp dir) feed the same files as `dir`."""
    with isolated() as tmp:
        d, a, b = tree(tmp)
        for given in (d + "/", "~/proj", "~/proj/"):
            content, note, fed = read([given])
            assert content is not None, (given, note)
            assert fed == [a, b], (given, fed)


def rt_03_a_directory_beside_a_file_feeds_each_file_once():
    """RT-03 (loc-08 shape): depot dir + another file: every file once, no dropped-dir note;
    a file inside the given directory, named again, is not fed twice."""
    with isolated() as tmp:
        d, a, b = tree(tmp)
        other = put(os.path.join(tmp, "quarry", "routing.py"), "DOCK = 1\n")
        content, note, fed = read([d, other])
        assert fed == [a, b, other], fed
        assert "matched NO files" not in note, note
        content, note, fed = read([d, b])
        assert fed == [a, b], fed
        assert headers(content) == [a, b], headers(content)


def rt_04_the_narrowing_scan_sees_the_files_gather_reads():
    """RT-04: _locate_scan([dir]) scans exactly _gather's files, none unmatched."""
    with isolated() as tmp:
        d, a, b = tree(tmp)
        put(os.path.join(d, "__pycache__", "a.cpython-312.pyc"), data=b"\0\1\2")
        _, _, fed = read([d])
        scan = server._locate_scan([d])
    assert scan is not None
    assert [fp for fp, _ in scan.files] == fed == [a, b], (scan.files, fed)
    assert scan.expansion.unmatched == [], scan.expansion


def rt_05_skipped_entries_below_a_directory_are_counted_loudly():
    """RT-05: only x.py is fed; the note counts the hidden entry, the __pycache__ directory,
    the binary file and the symlinked directory it did not read."""
    with isolated() as tmp:
        d = os.path.join(tmp, "proj")
        x = put(os.path.join(d, "x.py"), "X = 1\n")
        put(os.path.join(d, ".hidden", "y.py"), "Y = 1\n")
        put(os.path.join(d, "__pycache__", "z.cpython-312.pyc"), data=b"\x00" * 16)
        put(os.path.join(d, "blob.bin"), data=b"head\x00tail" * 10)
        outside = os.path.join(tmp, "outside")
        put(os.path.join(outside, "w.py"), "W = 1\n")
        os.symlink(outside, os.path.join(d, "linked"))
        content, note, fed = read([d])
    assert fed == [x], fed
    for words in ("1 hidden", "1 __pycache__", "1 binary", "1 symlinked"):
        assert words in note, (words, note)
    assert "matched NO files" not in note, note


def rt_06_an_empty_or_binary_only_directory_is_a_specific_error():
    """RT-06: an empty dir and a binary-only dir each name themselves as directories with no
    readable text files; a nonexistent path keeps "no files matched"; a mix names both."""
    with isolated() as tmp:
        empty = os.path.join(tmp, "empty")
        os.makedirs(empty)
        binary = os.path.join(tmp, "binary")
        put(os.path.join(binary, "a.bin"), data=b"\x00\x01" * 8)
        put(os.path.join(binary, "b.bin"), data=b"\x00\x02" * 8)
        missing = os.path.join(tmp, "nope")
        out = {p: server._gather([p], True, BIG, model_key=None) for p in (empty, binary)}
        both = server._gather([missing, empty], True, BIG, model_key=None)
        gone = server._gather([missing], True, BIG, model_key=None)
    for p, (content, _, note, _) in out.items():
        assert content is None and note.startswith("IGORLM ERROR: "), note
        assert f"{p!r} is a directory with no readable text files" in note, note
        assert "no files matched" not in note, note
    assert "2 binary" in out[binary][2], out[binary][2]
    assert "(empty)" in out[empty][2], out[empty][2]
    assert both[0] is None and f"no files matched: {missing!r}" in both[2] \
        and f"{empty!r} is a directory with no readable text files" in both[2], both[2]
    assert gone[2] == f"IGORLM ERROR: no files matched: {missing!r}", gone[2]


def rt_06b_locate_and_digest_return_the_directory_error_before_the_model():
    """RT-06b: the tools return the directory error themselves (no engine is contacted)."""
    with isolated() as tmp:
        empty = os.path.join(tmp, "empty")
        os.makedirs(empty)
        located = server.locate(paths=[empty], question="where is anything?")
        digested = server.digest(paths=[empty], question="what is here?")
    for out in (located, digested):
        assert out.startswith("IGORLM ERROR: "), out
        assert f"{empty!r} is a directory with no readable text files" in out, out


def rt_07_a_directory_over_the_budget_is_loud():
    """RT-07: 30 files of 1 KB at a 6,000-char budget: the files that did not fit are named
    "skipped entirely" under INPUT TRUNCATED, in order, and the ones past the note's list
    are counted ("+N more files"): every file is fed, named or counted."""
    with isolated() as tmp:
        d = os.path.join(tmp, "many")
        files = [put(os.path.join(d, f"m{i:02d}.py"), f"# file {i}\n" + "y = 2\n" * 170)
                 for i in range(30)]
        content, note, fed = read([d], budget=6_000)
    assert content is not None, note
    assert "INPUT TRUNCATED" in note and "skipped entirely" in note, note
    assert 0 < len(fed) < len(files), fed
    unfed = [fp for fp in files if fp not in fed]
    shown = [fp for fp in unfed if f"{fp} (skipped entirely)" in note]
    assert shown == unfed[:len(shown)] and shown, (shown, note)
    rest = len(unfed) - len(shown)
    assert rest == 0 or f"+{rest} more files" in note, (rest, note)


def rt_05b_skip_details_are_exact():
    """RT-05b: plurals read right; an unreadable subdirectory is counted, and an unreadable
    given directory is not called empty; a binary-only directory beside a file is reported
    once, not again in the skip counts; a file named twice in two spellings is fed once."""
    with isolated() as tmp:
        d = os.path.join(tmp, "proj")
        x = put(os.path.join(d, "x.py"), "X = 1\n")
        put(os.path.join(d, ".a"), "")
        put(os.path.join(d, ".b"), "")
        locked = os.path.join(d, "locked")
        put(os.path.join(locked, "y.py"), "Y = 1\n")
        bins = os.path.join(tmp, "bins")
        put(os.path.join(bins, "z.bin"), data=b"\0" * 4)
        with file_trouble.unlistable(locked) as kept_out:
            _, note, fed = read([d, bins, d + "/./x.py"])
            closed = server._gather([locked], True, BIG, model_key=None)[2]
    assert fed == [x], fed
    assert "2 hidden entries" in note and "1 unreadable dir" in note, note
    assert note.count("1 binary file") == 1, note
    assert f"{bins!r} is a directory with no readable text files (1 skipped: 1 binary file)" \
        in note, note
    if kept_out:                                # root reads a mode-000 directory anyway
        assert "(1 skipped: 1 unreadable dir)" in closed and "(empty)" not in closed, closed


def rt_05c_the_walk_is_bounded_and_says_so():
    """RT-05c (the quality gate's H1, L6, L7): one call's walks share one limit (3 files
    here, through _WalkLimit's max_files): the feed and the scan read the same first files
    and say loudly, naming every directory, that the walk stopped; the file that uses up the
    8 MiB byte allowance ends the walk after it; one file larger than the whole allowance
    does not stop the walk; a walk cut before any text file is an error with
    its skip counts and no "PARTIAL" (there is no answer)."""
    def limited(paths):
        exp = server._expand_paths(paths, server._WalkLimit(max_files=3))
        gathered = server._gather(paths, True, BIG, model_key=None, expansion=exp)
        return gathered, server._locate_scan(paths, exp)

    with isolated() as tmp:
        d = os.path.join(tmp, "big")
        files = [put(os.path.join(d, f"f{i}.py"), f"F = {i}\n") for i in range(5)]
        e = os.path.join(tmp, "later")
        put(os.path.join(e, "g.py"), "G = 1\n")
        (_, _, note, fed), scan = limited([d, e])
        bins = os.path.join(tmp, "bins")
        for i in range(5):
            put(os.path.join(bins, f"b{i}.bin"), data=b"\0" * 4)
        (none, _, error, _), _ = limited([bins])
        huge = os.path.join(tmp, "huge")
        log = put(os.path.join(huge, "a.log"), data=b"z" * (server._narrow.SCAN_CHARS + 1))
        small = put(os.path.join(huge, "b.py"), "B = 1\n")
        after_huge = server._expand_paths([huge])
        heavy = os.path.join(tmp, "heavy")
        half = server._narrow.SCAN_CHARS * 5 // 8                  # two of them pass 8 MiB
        bulky = [put(os.path.join(heavy, f"h{i}.txt"), data=b"h" * half) for i in range(3)]
        by_bytes = server._expand_paths([heavy])
    assert list(fed) == files[:3], fed
    assert [fp for fp, _ in scan.files] == files[:3], scan.files
    assert "INPUT TRUNCATED" in note and "walk stopped at the" in note, note
    assert repr(d) in note and repr(e) in note and "PARTIAL" in note, note
    assert "no readable text files" not in note, note
    assert none is None and error.startswith("IGORLM ERROR: "), error
    assert repr(bins) in error and "(3 binary files skipped)" in error, error
    assert "PARTIAL" not in error, error
    assert after_huge.files == [log, small] and after_huge.cut == [], after_huge
    assert by_bytes.files == bulky[:2] and [p for p, _ in by_bytes.cut] == [heavy], by_bytes


def rt_08_the_tools_read_the_files_the_corpus_means():
    """RT-08: for every corpus 0.1 task of a path-reading tool, the server reads exactly the
    files bench_corpus counts as the task's input (files_under, relative to the root)."""
    corpus = bc.load("0.1")
    root = os.path.realpath(corpus.root)
    files = bc._Files(root)
    wrong, checked = [], 0
    for task in corpus:
        key = PATH_TOOLS.get(task.tool)
        rels = list((task.args or {}).get(key) or []) if key else []
        if not rels:
            continue
        checked += 1
        want = list(dict.fromkeys(f for rel in rels for f in files.files_under(rel)))
        content, _, note, fed = server._gather([os.path.join(root, r) for r in rels], True,
                                               BIG, model_key=None)
        # corpus-relative names are written with `/` on every system (bc._Files.files_under)
        got = [] if content is None else [os.path.relpath(fp, root).replace(os.sep, "/")
                                          for fp in fed]
        if sorted(got) != sorted(want) or (content is not None and "matched NO" in note):
            wrong.append(task.id)
    assert checked >= 10, checked
    assert not wrong, f"tasks the tools read differently from the corpus: {sorted(wrong)}"


def nc_01_directory_expansion_needs_no_clew():
    """NC-01: no clew on PATH, an empty HOME (no clew index or state anywhere): the same
    files are expanded, gathered and scanned, and the expansion module code names no clew."""
    with tempfile.TemporaryDirectory() as bare:
        with isolated(path=bare) as tmp:
            assert shutil.which("clew") is None, "the test needs a PATH with no clew"
            d, a, b = tree(tmp)
            _, _, fed = read([d])
            scan = server._locate_scan([d])
    assert fed == [a, b] and [fp for fp, _ in scan.files] == [a, b], (fed, scan)
    import inspect
    for fn in (server._expand_paths, server._walk_text_files, server._dir_skip_reason,
               server._file_skip_reason, server._gather, server._locate_scan):
        assert "clew" not in inspect.getsource(fn).lower(), fn.__name__


def buc_rt05_a_directory_and_a_glob_label_a_file_alike():
    """bug_bench_unverified_citations RT-05 (guard): the labels are not the cause of dig-06.
    A directory and a glob give one file the same absolute label, and _gather keys the fed
    lines by the path its FILE header prints, so the evidence source and the model's header
    name a file identically."""
    with isolated() as tmp:
        d = os.path.join(tmp, "sources", "quarry")
        orders = put(os.path.join(d, "orders.py"), "def cancel_order():\n    pass\n")
        by_dir = server._expand_paths([d]).files
        by_glob = server._expand_paths([os.path.join(d, "*.py")]).files
        content, _note, fed = read([d])
    assert by_dir == by_glob == [orders], (by_dir, by_glob)
    assert os.path.isabs(by_dir[0]), by_dir
    assert headers(content) == fed == [orders], (headers(content), fed)


TESTS = [buc_rt05_a_directory_and_a_glob_label_a_file_alike,
         rt_01_a_bare_directory_reads_every_file_below_it,
         rt_02_a_trailing_slash_and_a_tilde_path_read_the_same,
         rt_03_a_directory_beside_a_file_feeds_each_file_once,
         rt_04_the_narrowing_scan_sees_the_files_gather_reads,
         rt_05_skipped_entries_below_a_directory_are_counted_loudly,
         rt_05b_skip_details_are_exact,
         rt_05c_the_walk_is_bounded_and_says_so,
         rt_06_an_empty_or_binary_only_directory_is_a_specific_error,
         rt_06b_locate_and_digest_return_the_directory_error_before_the_model,
         rt_07_a_directory_over_the_budget_is_loud,
         rt_08_the_tools_read_the_files_the_corpus_means,
         nc_01_directory_expansion_needs_no_clew]


def run_tests():
    """Run every test; 0 when all pass."""
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        code = run_tests()
    finally:
        os.unlink(_CONFIG.name)
    sys.exit(code)
