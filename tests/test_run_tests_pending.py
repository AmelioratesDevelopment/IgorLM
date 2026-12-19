#!/usr/bin/env python3
"""Tests for the test runner's Windows pending list (tests/run_all.py, tests/windows_pending.txt).

IgorLM is one code base for Linux and Windows, and the runner holds it to that. While the
Windows port is under way, windows_pending.txt lists the suites that do not pass there yet.
Pinned, on both systems (the functions take the system's name, so Windows' rules are checked
on Linux too):

  * the list is read on Windows only; comments and blank lines are ignored; a listed name
    that is not a suite is a configuration error, so the list cannot rot,
  * a pending suite is not run and is counted in the verdict, which then never reads
    "ALL SUITES PASSED"; a suite that is not listed and fails still fails the run,
  * --pending runs only the listed suites and exits 1 naming those that pass (they must be
    taken off the list), 0 while none does,
  * the shipped list names only real suites, and never this suite or the host layer's own.

Real temp trees and real suite subprocesses; nothing is mocked.

Run: python3 tests/test_run_tests_pending.py
"""
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import run_all  # noqa: E402

PASSING = 'print("1/1 passed")\n'
FAILING = 'import sys\nprint("0/1 passed")\nsys.exit(1)\n'


def _tree(base, suites, pending_text=None):
    tests = Path(base) / "tests"
    tests.mkdir()
    for name, body in suites.items():
        (tests / f"{name}.py").write_text(body, encoding="utf-8")
    if pending_text is not None:
        (tests / run_all.PENDING_FILE).write_text(pending_text, encoding="utf-8")
    return tests, sorted(tests.glob("test_*.py"))


def _quiet(fn, *args):
    """fn(*args) with its printed lines captured: (result, text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = fn(*args)
    return result, out.getvalue()


def t01_the_list_is_read_on_windows_only():
    with tempfile.TemporaryDirectory() as d:
        tests, _ = _tree(d, {"test_a": PASSING, "test_b": PASSING},
                         "# a comment\n\ntest_b   # why it waits\n")
        names = ["test_a", "test_b"]
        assert run_all.pending_suites(tests, "windows", names) == {"test_b"}
        assert run_all.pending_suites(tests, "linux", names) == frozenset()
        assert run_all.pending_suites(tests, "darwin", names) == frozenset()


def t02_no_list_means_nothing_is_pending():
    with tempfile.TemporaryDirectory() as d:
        tests, _ = _tree(d, {"test_a": PASSING})
        assert run_all.pending_suites(tests, "windows", ["test_a"]) == frozenset()


def t03_a_listed_name_that_is_no_suite_is_a_configuration_error():
    with tempfile.TemporaryDirectory() as d:
        tests, _ = _tree(d, {"test_a": PASSING}, "test_a\ntest_renamed_away\n")
        try:
            run_all.pending_suites(tests, "windows", ["test_a"])
        except run_all.VenvError as e:
            assert "test_renamed_away" in str(e) and "test_a," not in str(e), str(e)
        else:
            raise AssertionError("a stale name in the list was accepted")


def t04_a_pending_suite_is_not_run_and_the_verdict_counts_it():
    with tempfile.TemporaryDirectory() as d:
        _tests, suites = _tree(d, {"test_ported": PASSING, "test_waiting": FAILING})
        tally, text = _quiet(run_all.run_suites, suites, None, dict(os.environ), "NOT RUN",
                             frozenset({"test_waiting"}))
        assert (tally.ran, tally.failed, tally.pending) == (1, [], 1), tally
        assert "test_waiting PENDING" in text, text
        code, text = _quiet(run_all.verdict, tally, False)
        last = text.strip().splitlines()[-1]
        assert code == run_all.EXIT_PASSED, text
        assert "ALL PORTED SUITES PASSED, 1 PENDING ON WINDOWS" in last, last
        assert "ALL SUITES PASSED" not in text, text


def t05_a_suite_that_is_not_listed_and_fails_still_fails_the_run():
    with tempfile.TemporaryDirectory() as d:
        _tests, suites = _tree(d, {"test_new_feature": FAILING, "test_waiting": FAILING})
        tally, _ = _quiet(run_all.run_suites, suites, None, dict(os.environ), "NOT RUN",
                          frozenset({"test_waiting"}))
        code, text = _quiet(run_all.verdict, tally, False)
        assert code == run_all.EXIT_FAILED and "FAILED: test_new_feature" in text, text


def t06_with_nothing_pending_the_verdict_is_the_plain_one():
    with tempfile.TemporaryDirectory() as d:
        _tests, suites = _tree(d, {"test_a": PASSING})
        tally, _ = _quiet(run_all.run_suites, suites, None, dict(os.environ), "NOT RUN")
        code, text = _quiet(run_all.verdict, tally, False)
        assert code == run_all.EXIT_PASSED and text.strip().endswith("ALL SUITES PASSED"), text


def t07_pending_mode_names_the_suites_that_pass_now():
    with tempfile.TemporaryDirectory() as d:
        _tests, suites = _tree(d, {"test_fixed": PASSING, "test_still_broken": FAILING})
        code, text = _quiet(run_all.run_pending, suites, None, dict(os.environ))
        assert code == run_all.EXIT_FAILED, text
        assert "REMOVE FROM tests/windows_pending.txt: test_fixed" in text, text
        assert "test_still_broken still pending" in text, text
        code, text = _quiet(run_all.run_pending, [s for s in suites if "broken" in s.name],
                            None, dict(os.environ))
        assert code == run_all.EXIT_PASSED and "NO PENDING SUITE PASSES YET" in text, text


def t08_the_shipped_list_names_only_real_suites_and_never_the_host_layers():
    tests = Path(ROOT) / "tests"
    names = [p.stem for p in tests.glob("test_*.py")]
    pending = run_all.pending_suites(tests, "windows", names)       # raises on a stale name
    for must_pass in ("test_hostos", "test_hostos_procs", "test_run_tests_pending"):
        assert must_pass not in pending, f"{must_pass} must pass on Windows"


TESTS = [t01_the_list_is_read_on_windows_only, t02_no_list_means_nothing_is_pending,
         t03_a_listed_name_that_is_no_suite_is_a_configuration_error,
         t04_a_pending_suite_is_not_run_and_the_verdict_counts_it,
         t05_a_suite_that_is_not_listed_and_fails_still_fails_the_run,
         t06_with_nothing_pending_the_verdict_is_the_plain_one,
         t07_pending_mode_names_the_suites_that_pass_now,
         t08_the_shipped_list_names_only_real_suites_and_never_the_host_layers]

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
