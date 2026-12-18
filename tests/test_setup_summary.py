#!/usr/bin/env python3
"""T-18 (feature_dashboard Task 1.4, FR-1): `setup_check.summary(result)`, the ONE definition
of the setup sentence "N of M checks ok".

The LM Studio tab counted in JS (`settings_panels/lmstudio.html` renderSetup): ok over every
check minus the `n/a` ones. The Home tab, the LM Studio tab and the TUI are to read one
Python helper instead, carried in evaluate()'s result as result["summary"]. This suite runs
the helper on the existing setup fixtures (tests/test_setup_check.py, imported for them) and
checks it against that JS formula, the view-only note and `ready`, and that evaluate() only
gained the one key.

MOCKING (RULE 5): none. The fact dicts are plain data; every function called is the real one.
Hermetic: importing tests/test_setup_check.py stages HOME, IGORLM_BACKENDS, the models and
mode files, closed engine URLs and missing `lms` / nvidia-smi before any igorlm import.

Run: python3 tests/test_setup_summary.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_setup_check as fx  # noqa: E402  (stages the hermetic world first)

sc = fx.sc
KEYS = {"ok", "applicable", "ready", "note", "text"}


def fixtures():
    """(name, facts) for the existing fixtures: a ready host, a view-only host whose engine
    answers, one whose engine does not, and a host with no engine configured."""
    return [("ready", fx.ready()),
            ("view-only, answering", fx._nothing_local()),
            ("view-only, not answering", fx._nothing_local(compat=False, api_up=False)),
            ("no engine", fx.ready(engines={"count": 0, "problem": "no engine enabled"}))]


def js_count(result):
    """renderSetup's arithmetic, verbatim: counts.ok, and checks.length - counts["n/a"]."""
    counts = result["counts"]
    return counts.get("ok", 0), len(result["checks"]) - counts.get("n/a", 0)


def t18_summary_is_ok_over_all_checks_but_na():
    saw_na = saw_not_ready = saw_note = False
    for name, facts in fixtures():
        result = sc.evaluate(facts, "Linux")
        ok, applicable = js_count(result)
        got = sc.summary(result)
        assert set(got) == KEYS, (name, got)
        assert (got["ok"], got["applicable"]) == (ok, applicable), (name, got, result["counts"])
        assert got["ready"] is result["ready"], (name, got)
        assert got["note"] == result.get("note"), (name, got)
        assert got["text"] == f"{ok} of {applicable} checks ok", (name, got)
        saw_na |= result["counts"].get("n/a", 0) > 0
        saw_not_ready |= not result["ready"]
        saw_note |= bool(got["note"])
    assert saw_na and saw_not_ready and saw_note, "the fixtures must cover n/a, not ready, a note"


def t18_evaluate_carries_the_summary_and_changes_no_other_key():
    for name, facts in fixtures():
        result = sc.evaluate(facts, "Linux")
        assert result["summary"] == sc.summary(result), name
        want = {"system", "checks", "counts", "ready", "fingerprint", "summary"}
        if "note" in result:
            want.add("note")
        assert set(result) == want, (name, sorted(result))
        assert result["fingerprint"] == sc.fingerprint(result["checks"]), name


def t18_a_ready_host_has_no_note_and_a_view_only_host_keeps_its_note():
    ready = sc.summary(sc.evaluate(fx.ready(), "Linux"))
    assert ready["ready"] is True and ready["note"] is None, ready
    down = sc.evaluate(fx._nothing_local(compat=False, api_up=False), "Linux")
    got = sc.summary(down)
    assert got["ready"] is False and got["note"] == down["note"] and got["note"], got


TESTS = [t18_summary_is_ok_over_all_checks_but_na,
         t18_evaluate_carries_the_summary_and_changes_no_other_key,
         t18_a_ready_host_has_no_note_and_a_view_only_host_keeps_its_note]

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
