#!/usr/bin/env python3
"""Tests for what the test runner reports (tests/run_all.py): its verdict, its one retry, and
its annotations on GitHub Actions.

IgorLM is one code base for Linux and Windows, and the runner holds it to that: every suite
must pass on both. Pinned:

  * a suite that fails, fails the run, on every system: there is no list of suites excused
    on one of them (there was one while Windows support was being built,
    tests/windows_pending.txt; it was emptied on 2026-12-21 and removed), and the runner
    has no option that reads one,
  * with every suite passing the verdict is "ALL SUITES PASSED",
  * a suite that fails is run once more; one that then passes is named loudly as unreliable,
    one that fails twice fails the run, and --no-retry runs each once,
  * a failure is annotated on GitHub Actions only, with the failing cases or the end of the
    output.

Real temp trees and real suite subprocesses; nothing is mocked.

Run: python3 tests/test_run_tests_report.py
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
# A suite that fails its first run and passes its second: it leaves a marker file behind.
FLAKY = ('import os, sys\nmark = __file__ + ".ran"\n'
         'if os.path.exists(mark):\n    print("1/1 passed")\n    sys.exit(0)\n'
         'open(mark, "w").close()\nprint("FAIL slow: took 2.02 s")\nprint("0/1 passed")\n'
         'sys.exit(1)\n')


def _tree(base, suites):
    tests = Path(base) / "tests"
    tests.mkdir()
    for name, body in suites.items():
        (tests / f"{name}.py").write_text(body, encoding="utf-8")
    return tests, sorted(tests.glob("test_*.py"))


def _quiet(fn, *args):
    """fn(*args) with its printed lines captured: (result, text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = fn(*args)
    return result, out.getvalue()


def t05_a_suite_that_fails_fails_the_run_and_nothing_excuses_one():
    """Every suite counts on every system. The runner takes no list of suites to leave out
    and has no option for one; the old list's file is gone from the tree."""
    with tempfile.TemporaryDirectory() as d:
        _tests, suites = _tree(d, {"test_new_feature": FAILING, "test_other": PASSING})
        tally, _ = _quiet(run_all.run_suites, suites, None, dict(os.environ), "NOT RUN")
        code, text = _quiet(run_all.verdict, tally, False)
        assert tally.ran == 2 and tally.failed == ["test_new_feature"], tally
        assert code == run_all.EXIT_FAILED and "FAILED: test_new_feature" in text, text
    assert not os.path.exists(os.path.join(ROOT, "tests", "windows_pending.txt")), \
        "the list of suites excused on Windows is back"
    with open(os.path.join(ROOT, "tests", "run_all.py"), encoding="utf-8") as f:
        runner = f.read()
    assert '"--pending"' not in runner and "PENDING" not in runner, \
        "the runner reads a list of excused suites again"


def t06_with_every_suite_passing_the_verdict_is_the_plain_one():
    with tempfile.TemporaryDirectory() as d:
        _tests, suites = _tree(d, {"test_a": PASSING})
        tally, _ = _quiet(run_all.run_suites, suites, None, dict(os.environ), "NOT RUN")
        code, text = _quiet(run_all.verdict, tally, False)
        assert code == run_all.EXIT_PASSED and text.strip().endswith("ALL SUITES PASSED"), text


def t12_a_suite_that_passes_on_its_second_run_passes_and_is_named_three_times():
    with tempfile.TemporaryDirectory() as d:
        _tests, suites = _tree(d, {"test_flaky": FLAKY, "test_good": PASSING})
        on = dict(os.environ, GITHUB_ACTIONS="true")
        tally, text = _quiet(run_all.run_suites, suites, None, on, "NOT RUN")
        assert (tally.ran, tally.failed, tally.retried) == (2, [], ("test_flaky",)), tally
        assert "test_flaky FAILED (exit 1): running it once more" in text, text
        assert "test_flaky PASSED ON RETRY" in text, text
        assert "::warning title=test_flaky passed on retry (first run: exit 1)::" \
            "FAIL slow: took 2.02 s" in text, text
        assert "::error" not in text, "a suite that passed on retry is not an error"
        code, text = _quiet(run_all.verdict, tally, False)
        lines = text.strip().splitlines()
        assert code == run_all.EXIT_PASSED, text
        assert "PASSED ON RETRY: test_flaky" in lines[-2], lines
        assert lines[-1] == "ALL SUITES PASSED, 1 PASSED ON RETRY (test_flaky)", lines[-1]


def t13_a_suite_that_fails_twice_fails_the_run_and_is_run_twice_only():
    counting = ('import sys\nwith open(__file__ + ".runs", "a") as f:\n    f.write("x")\n'
                'print("FAIL always")\nsys.exit(1)\n')
    with tempfile.TemporaryDirectory() as d:
        tests, suites = _tree(d, {"test_broken": counting})
        on = dict(os.environ, GITHUB_ACTIONS="true")
        tally, text = _quiet(run_all.run_suites, suites, None, on, "NOT RUN")
        assert (tally.failed, tally.retried) == (["test_broken"], ()), tally
        assert (tests / "test_broken.py.runs").read_text() == "xx", "run exactly twice"
        assert text.count("::error title=test_broken failed (exit 1)::") == 1, text
        assert "::warning" not in text, text
        code, text = _quiet(run_all.verdict, tally, False)
        assert code == run_all.EXIT_FAILED and "PASSED ON RETRY" not in text, text


def t14_without_retry_a_first_failure_is_the_failure():
    with tempfile.TemporaryDirectory() as d:
        # Off GitHub Actions a suite writes straight to the terminal, so this one is silent
        # (a "FAIL" line of a fixture would read as a failing case of THIS suite).
        quiet_flaky = ('import os, sys\nmark = __file__ + ".ran"\n'
                       'if os.path.exists(mark):\n    sys.exit(0)\n'
                       'open(mark, "w").close()\nsys.exit(1)\n')
        tests, suites = _tree(d, {"test_flaky": quiet_flaky})
        off = {k: v for k, v in os.environ.items() if k != "GITHUB_ACTIONS"}
        tally, text = _quiet(run_all.run_suites, suites, None, off, "NOT RUN", False)
        assert (tally.failed, tally.retried) == (["test_flaky"], ()), tally
        assert "once more" not in text and "PASSED ON RETRY" not in text, text


def t11_a_case_whose_message_runs_over_several_lines_shows_its_last_line_too():
    """An assertion that prints a whole usage text puts the fact on its last line: the
    annotation names the case and that line, and a later passing case ends the message."""
    out = ("PASS a\n"
           "FAIL b: AssertionError: usage: tool [-h]\n"
           "            [--more]\n"
           "tool: error: the fact\n"
           "PASS c\n"
           "this line belongs to no failing case\n"
           "FAIL d: boom\n"
           "2/4 passed\n")
    assert run_all.failing_cases([ln.strip() for ln in out.splitlines()]) == [
        "FAIL b: AssertionError: usage: tool [-h] [...] tool: error: the fact", "FAIL d: boom"]
    note = run_all.annotation("test_x", out, 1)
    assert note.endswith("tool: error: the fact%0AFAIL d: boom"), note


def t09_a_failed_suite_is_annotated_on_github_actions_only():
    """A run's log needs a signed-in reader, its annotations do not: on GitHub Actions a
    failed suite prints one error annotation naming its failing cases; elsewhere, and for a
    suite that passes, nothing is added."""
    body = ('import sys\nprint("PASS a")\nprint("FAIL b: AssertionError: 50% of x")\n'
            'print("FAIL c: boom")\nsys.exit(1)\n')
    with tempfile.TemporaryDirectory() as d:
        _tests, suites = _tree(d, {"test_bad": body, "test_good": PASSING,
                                   "test_quiet_bad": "import sys\nsys.exit(1)\n"})
        bad, good, quiet_bad = suites
        on = dict(os.environ, GITHUB_ACTIONS="true")
        off = {k: v for k, v in os.environ.items() if k != "GITHUB_ACTIONS"}
        # run_suites() is what annotates; --no-retry's form, so there is one run to read
        tally, text = _quiet(run_all.run_suites, [bad], None, on, "NOT RUN", False)
        assert tally.failed == ["test_bad"], tally
        note = [ln for ln in text.splitlines() if ln.startswith("::error ")]
        assert note == ["::error title=test_bad failed (exit 1)::"
                        "FAIL b: AssertionError: 50%25 of x%0AFAIL c: boom"], text
        assert "PASS a" in text, "the suite's own output is still shown"
        tally, text = _quiet(run_all.run_suites, [good], None, on, "NOT RUN")
        assert tally.failed == [] and "::error" not in text and "::warning" not in text, text
        # Off GitHub Actions the suite writes straight to the terminal, so a quiet one is used.
        (code, output), text = _quiet(run_all.run_one, sys.executable, quiet_bad, off)
        assert code == 1 and output is None and text == "", text


def t10_an_annotation_without_failing_cases_shows_the_end_of_the_output():
    out = "\n".join(f"line {i}" for i in range(20)) + "\nTraceback (most recent call last):\nKeyError: 'x'\n"
    note = run_all.annotation("test_crash", out, 2)
    assert note.startswith("::error title=test_crash failed (exit 2)::"), note
    assert note.endswith("Traceback (most recent call last):%0AKeyError: 'x'"), note
    assert "line 3%0A" not in note, "only the end is shown"
    assert run_all.annotation("test_silent", "", 3).endswith("::exit 3, no output")


TESTS = [t12_a_suite_that_passes_on_its_second_run_passes_and_is_named_three_times,
         t13_a_suite_that_fails_twice_fails_the_run_and_is_run_twice_only,
         t14_without_retry_a_first_failure_is_the_failure,
         t11_a_case_whose_message_runs_over_several_lines_shows_its_last_line_too,
         t09_a_failed_suite_is_annotated_on_github_actions_only,
         t10_an_annotation_without_failing_cases_shows_the_end_of_the_output,
         t05_a_suite_that_fails_fails_the_run_and_nothing_excuses_one,
         t06_with_every_suite_passing_the_verdict_is_the_plain_one]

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
