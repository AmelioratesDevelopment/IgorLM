#!/usr/bin/env python3
"""Tests for the one outcome vocabulary of both updaters (feature_release_updates FR-13, Task 3.3,
register row 3.3): igorlm/update_result.py holds the lines, update_job.py reads them.

Pinned:

  * T-25  update_job.derive() and answer() over the log of either updater: the git updater's
          lines (igorlm/ctl.py do_update, pinned to update_result's constants by reading its
          source) and the release updater's (the update_result functions it prints through):
          "updated to <v> (was <v>)", "already current at <v>", and a rollback the user asked
          for are done; "rolled back to <v>: <why>" (an automatic rollback) and "FAILED: <why>"
          are failed with the reason; "REFUSING: <code>: <why>" is refused with the reason,
          whose code leads it (downgrade, min-version, python, state-schema; git's stays
          "you have local changes ..." verbatim, code local-changes);
  * T-25  update_job.command() builds `<repo>/bin/igorlmctl update [--stash]` for a checkout
          exactly as before, and release_command() the release module's own argv on the
          RESOLVED versions/<v> interpreter (EC-25), never a path through `current`;
  * EC-9  the single-flight refusal text is one constant shared by both updaters.

MOCKING (RULE 5): none. A transient unit's status is the plain data
service_control.transient_status() returns; the release tree is a real temp directory.

Run: python3 tests/test_update_result.py
"""
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench_fixture as fx  # noqa: E402
import ctl_fixture  # noqa: E402
from igorlm import service_control as sc  # noqa: E402
from igorlm import update_job as uj  # noqa: E402
from igorlm import update_result as ur  # noqa: E402

UNIT = "igorlm-update-20261123-101500"
NOT_FOUND = sc.TransientStatus(unit=UNIT + ".service", loaded=False, state="inactive",
                               result="success", exit_status=0)
RECORD = {"unit": UNIT, "started": 0.0, "final": None}
HEAD = "igorlm: the dashboard's Update started ...\n"


def ended(exit_status: int) -> sc.TransientStatus:
    return sc.TransientStatus(unit=UNIT + ".service", loaded=True, load_state="loaded",
                              active=False, state="inactive",
                              result="success" if exit_status == 0 else "exit-code",
                              exit_status=exit_status)


def judged(text: str, status: sc.TransientStatus = NOT_FOUND) -> dict:
    state = uj.derive(RECORD, status, text, 1.0)
    return uj.answer(state, text, UNIT, [])


def t25_the_git_lines_are_update_results_and_the_script_prints_them():
    """`igorlmctl update` (igorlm/ctl.py do_update) prints the git updater's lines from the
    constants here: the two marks by name, and the two done lines in the shape DONE_RE reads."""
    body = ctl_fixture.function_source("do_update")
    assert uj.REFUSAL_MARK is ur.GIT_REFUSAL_MARK and uj.FETCH_FAIL_MARK is ur.FETCH_FAIL_MARK
    assert ur.GIT_REFUSAL_MARK.startswith(ur.REFUSED_MARK), ur.GIT_REFUSAL_MARK
    assert 'log(f"  {result.GIT_REFUSAL_MARK}")' in body, "do_update's refusal line changed"
    assert 'log(f"  {result.FETCH_FAIL_MARK} ' in body, "do_update's fetch line changed"
    assert "from igorlm import update_result as result" in body, "the constants are these"
    assert 'log(f"  updated (was {previous[:7]})")' in body, "the done line changed"
    assert 'log(f"  already current with {upstream} — nothing to do")' in body, "the current line"
    assert "return result.EXIT_REFUSED" in body, "a refusal exits with the refusal code"
    for line in ("  updated (was 1a2b3c4)", "  already current with origin/main — nothing to do"):
        assert ur.DONE_RE.search(line), line


def t25_git_outcomes_are_judged_as_before():
    done = HEAD + "  now at 1a2b3c4 — x\n  updated (was 0f0f0f0)\n"
    assert judged(done)["state"] == uj.DONE
    refused = HEAD + f"  {ur.GIT_REFUSAL_MARK}\n     M igorlm/x.py\n"
    got = judged(refused, ended(2))
    assert (got["state"], got["refused_reason"], got["changed_files"]) == \
        (uj.REFUSED, ur.GIT_REFUSAL_REASON, ["igorlm/x.py"]), got
    assert ur.refusal_code(got["refused_reason"]) == ur.GIT_REFUSAL_CODE == "local-changes"
    fetch = HEAD + f"  {ur.FETCH_FAIL_MARK} could not resolve host — nothing changed, still at ab\n"
    got = judged(fetch)
    assert (got["state"], got["failed_reason"]) == (uj.FAILED, "could not resolve host"), got


def t25_release_done_lines_are_done():
    for line in (ur.updated("0.9.4", "0.9.3"), ur.already_current("0.9.4"),
                 ur.rolled_back_by_request("0.9.3", "0.9.4")):
        text = HEAD + ur.step("checking the pilot channel") + "\n" + line + "\n"
        got = judged(text)
        assert got["state"] == uj.DONE, (line, got)
        assert got["failed_reason"] is None and got["refused_reason"] is None, got
        assert judged(text, ended(0))["state"] == uj.DONE, line


def t25_release_failures_are_failed_with_their_reason():
    auto = HEAD + ur.rolled_back("0.9.3", "the daemon did not answer on 1236 within 60 s") + "\n"
    got = judged(auto)
    assert got["state"] == uj.FAILED, got
    assert got["failed_reason"] == "rolled back to 0.9.3: the daemon did not answer on 1236 " \
                                   "within 60 s", got
    assert judged(auto, ended(1))["state"] == uj.FAILED
    plain = HEAD + ur.failed("0.9.4 was not installed: sha256 mismatch") + "\n"
    got = judged(plain, ended(1))
    assert (got["state"], got["failed_reason"]) == \
        (uj.FAILED, "0.9.4 was not installed: sha256 mismatch"), got


def t25_release_refusals_are_refused_with_their_code():
    for code, why in (("downgrade", "stable is at 0.9.4, you have 0.9.6"),
                      ("min-version", "0.9.6 needs at least 0.9.5 installed first"),
                      ("python", "0.9.6 needs Python 3.13"),
                      ("state-schema", "rolling back across a state format change")):
        text = HEAD + ur.refused(f"{code}: {why}") + "\n"
        for status in (NOT_FOUND, ended(2)):
            got = judged(text, status)
            assert got["state"] == uj.REFUSED, (code, got)
            assert got["refused_reason"] == f"{code}: {why}" and got["changed_files"] == [], got
            assert ur.refusal_code(got["refused_reason"]) == code
    busy = judged(HEAD + ur.refused(ur.UPDATE_RUNNING) + "\n", ended(2))
    assert (busy["state"], busy["refused_reason"]) == (uj.REFUSED, ur.UPDATE_RUNNING), busy
    assert ur.refusal_code(ur.UPDATE_RUNNING) is None


def ec9_one_single_flight_text():
    assert uj.UPDATE_RUNNING is ur.UPDATE_RUNNING


def t25_the_git_command_is_unchanged():
    """The checkout's own launcher of the control command, as this system starts it
    (bin/igorlmctl where a file starts by its `#!` line: the command it has always been)."""
    launcher = ctl_fixture.launcher("/home/u/IgorLM")
    assert os.path.basename(launcher) in ("igorlmctl", "igorlmctl.cmd"), launcher
    assert uj.command("/home/u/IgorLM", False) == [launcher, "update"]
    assert uj.command("/home/u/IgorLM", True) == [launcher, "update", "--stash"]


def t25_the_release_command_runs_the_resolved_version():
    with tempfile.TemporaryDirectory() as tmp:
        app = os.path.join(tmp, "app")
        from igorlm.release import layout, tree
        lay = layout.Layout(app)
        vdir = lay.version_dir("0.9.3")
        os.makedirs(os.path.dirname(tree.venv_python(vdir)))
        layout._make_link(lay, "0.9.3", lay.current)     # the layout's own link, incomplete tree
        upd = uj.release_command(app, "update")
        assert upd[0] == tree.venv_python(vdir), upd     # versions/<v>'s own interpreter
        assert layout.CURRENT not in " ".join(upd), upd  # nothing goes through `current`
        assert upd[-1] == "update" and re.search(r"0\.9\.3", upd[3]), upd
        back = uj.release_command(app, "rollback", restore_state=True)
        assert back[-2:] == ["rollback", "--restore-state"], back
        try:
            uj.release_command(app, "install")
        except ValueError:
            pass
        else:
            raise AssertionError("an unknown action was accepted")


if __name__ == "__main__":
    fx.run([t25_the_git_lines_are_update_results_and_the_script_prints_them,
            t25_git_outcomes_are_judged_as_before, t25_release_done_lines_are_done,
            t25_release_failures_are_failed_with_their_reason,
            t25_release_refusals_are_refused_with_their_code, ec9_one_single_flight_text,
            t25_the_git_command_is_unchanged, t25_the_release_command_runs_the_resolved_version])
