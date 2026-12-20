#!/usr/bin/env python3
"""Tests for igorlm/update_job.py: Home's Update button, its outcome and its record
(feature_dashboard Phase 9: FR-51, FR-52, EC-50).

Pinned:

  * T-93 (pure): the refusal is parsed from `igorlmctl update`'s own output, the lines
    do_update prints ("REFUSING: you have local changes that a pull could clobber:", then
    `git status --short` lines indented four spaces, only the changes a pull could clobber:
    tracked changes, and untracked files an incoming commit creates): the reason and the
    changed files. The untracked files the pull leaves alone are listed before the refusal,
    so they are never among the changed files. The
    fixtures are do_update's literal log lines with `git status --short` lines recorded from a
    real dirty checkout; a pin checks that `igorlmctl update` (igorlm/ctl.py do_update) still
    prints those lines, so the parser cannot drift from the command unnoticed,
  * the outcome table (pure): a loaded, active transient unit is running; a loaded, ended one
    is done on exit 0, refused on exit 2 with the refusal in the log, failed otherwise
    (EC-50); a collected unit (LoadState=not-found, as --collect leaves it) is judged from the
    log's last lines: "updated (was ...)" or "already current" is done, the refusal is refused,
    anything else (an update killed before its last line) is failed; a unit whose status
    cannot be read is running until the log ends, or until the run is older than the unit's
    own time limit,
  * the GET answer: {"state", "log_tail" (the last 40 lines), "refused_reason",
    "changed_files", "unit", "pending"}; the unit name is igorlm-update-<local time>, and the
    command is <repo>/bin/igorlmctl update [--stash],
  * the record and the log live in the state directory, so a daemon started after the update
    restarted IgorLM reads the same run; a final outcome is kept in the record, so a settled
    run is never asked about again; an unknown or malformed unit name in the record is never
    passed to systemctl,
  * a log whose lines end "\\r\\n" (what a program writing to a file produces on Windows, so
    what update.log holds there) is judged exactly as one whose lines end "\\n".

bug_update_fetch_failure: do_update's "fetch FAILED:" line is pinned to FETCH_FAIL_MARK (RT-7),
and the real `igorlmctl update` output of a run whose fetch failed, run on a throwaway checkout
(tests/test_igorlmctl_update.py's fixtures: temp HOME, IGORLM_SKIP_SERVICES=1, a stub
installer), is judged failed, with git's reason as "failed_reason" (RT-11). No systemd unit is
started: the unit's status is plain data, as below.

MOCKING (RULE 5): none. The transient unit's status is passed in as the plain data
service_control.transient_status() returns (its parser is tested on recorded `systemctl show`
output in tests/test_service_control.py); the record and the log are real staged files.

Run: python3 tests/test_update_job.py
"""
import atexit
import datetime
import os
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import ctl_fixture  # noqa: E402
import test_igorlmctl_update as mctl  # noqa: E402  (its real-checkout fixtures, for RT-11)
from igorlm import service_control as sc  # noqa: E402
from igorlm import update_result as ur  # noqa: E402
try:
    from igorlm import update_job as uj    # noqa: E402
except ImportError as _exc:                # the red phase: every test fails on its own
    print(f"update_job not importable: {_exc}")
    uj = None

SAFE = tempfile.mkdtemp(prefix="igorlm-update-job-test-")
atexit.register(shutil.rmtree, SAFE, ignore_errors=True)    # staged records and logs only
REPO = "/home/u/IgorLM"
USER_HOME = "/home/u"


def path_of(*entries):
    """A PATH value holding `entries`, as this system writes one."""
    return os.pathsep.join(entries)
UNIT = "igorlm-update-20261119-101500"

# do_update's own lines (bin/igorlmctl), with the `git status --short` lines recorded from a
# dirty checkout (" M" a modified file, "??" an untracked one), indented by do_update's sed.
REFUSED_OUTPUT = f"""\
igorlm: the dashboard's Update started {UNIT}: {REPO}/bin/igorlmctl update
── update ({REPO})
  REFUSING: you have local changes that a pull could clobber:
     M igorlm/settings_page.py
     M tests/dashboard_test.sh
    ?? laptop-notes.txt
  either send them back   : igorlmctl contribute -m 'what changed'
  or set them aside first : igorlmctl update --stash
"""
DONE_OUTPUT = f"""\
igorlm: the dashboard's Update started {UNIT}: {REPO}/bin/igorlmctl update --stash
── update ({REPO})
  stashing local changes (restored after the pull)
  Updating 3245479..9f1c2d0
  Fast-forward
  now at 9f1c2d0 — feat(dashboard) - the Update button
  running ./install.sh --no-doctrine
  restarting units
    IgorLM doctor: READY
  restoring your stashed changes
  updated (was 3245479)
"""
CURRENT_OUTPUT = f"""\
── update ({REPO})
  already current with origin/main — nothing to do
"""
INSTALLER_FAILED_OUTPUT = f"""\
── update ({REPO})
  now at 9f1c2d0 — feat(dashboard) - the Update button
  running ./install.sh --no-doctrine
  installer FAILED — code is at 9f1c2d0; roll back with: git -C {REPO} reset --hard 3245479
    [1/11] prerequisites
    ✗ jq (apt install jq) — this installer needs it (it reads LM Studio's model lists with it)
"""
MIDWAY_OUTPUT = f"""\
── update ({REPO})
  now at 9f1c2d0 — feat(dashboard) - the Update button
  running ./install.sh --no-doctrine
"""


def status(state="active", loaded=True, result="success", exit_status=0, error=None):
    """A transient unit's status as service_control.transient_status() returns it."""
    load = "loaded" if loaded else "not-found"
    return sc.TransientStatus(unit=UNIT + ".service", loaded=loaded, load_state=load,
                              active=state in ("active", "activating", "deactivating",
                                               "reloading"),
                              state=state, result=result, exit_status=exit_status, error=error)


NOT_FOUND = status(state="inactive", loaded=False, result="success", exit_status=0)
UNREADABLE = sc.TransientStatus(unit=UNIT + ".service", error="Failed to connect to bus")


def write_log(d, text, newline="\n"):
    """Stage update.log holding `text` as UTF-8 (the updaters' encoding), its lines ended by
    `newline`."""
    with open(uj.log_path(d), "w", encoding="utf-8", newline=newline) as f:
        f.write(text)


def record(started=None):
    return {"unit": UNIT, "started": time.time() if started is None else started,
            "stash": False, "final": None}


# ---- T-93: the refusal, from update's own output ----------------------------------------------
def t93_the_refusal_and_the_changed_files_are_parsed_from_updates_output():
    reason, files = uj.parse_refusal(REFUSED_OUTPUT)
    assert reason == "you have local changes that a pull could clobber", reason
    assert files == ["igorlm/settings_page.py", "tests/dashboard_test.sh", "laptop-notes.txt"], \
        files
    for text in (DONE_OUTPUT, CURRENT_OUTPUT, INSTALLER_FAILED_OUTPUT, MIDWAY_OUTPUT, ""):
        assert uj.parse_refusal(text) == (None, []), text


def t93_a_rename_and_a_quoted_path_are_kept_whole():
    text = ("  REFUSING: you have local changes that a pull could clobber:\n"
            "    R  old name.py -> new name.py\n"
            "     M \"caf\\303\\251.txt\"\n"
            "  either send them back   : igorlmctl contribute -m 'what changed'\n")
    assert uj.parse_refusal(text)[1] == ["old name.py -> new name.py", "\"caf\\303\\251.txt\""]


def t93_bin_igorlmctl_still_prints_the_lines_the_parser_reads():
    """The lines parse_refusal() reads are the ones `igorlmctl update` prints: its code
    (igorlm/ctl.py do_update) writes the refusal mark from update_result's own constant, the
    changed-file lines after it (git status --short lines, indented four spaces), the list of
    untracked files a pull leaves alone BEFORE it, and exits with the refusal code. The real
    output of a real refusal is parsed in tests/test_igorlmctl_update.py (refused_files)."""
    body = ctl_fixture.function_source("do_update")
    mark = 'log(f"  {result.GIT_REFUSAL_MARK}")'
    assert uj.REFUSAL_MARK is ur.GIT_REFUSAL_MARK and body.count(mark) == 1, \
        "do_update's refusal line changed"
    before, after = body.split(mark)
    assert after.split("\n", 3)[1:3] == ["            for line in blockers:",
                                         '                log("    " + line)'], \
        "the changed-file lines (git status --short format, indented four spaces) changed"
    assert 'log("  left alone (untracked' in before[-600:], \
        "the untracked files a pull leaves alone are listed BEFORE the refusal, never in it"
    assert 'log(f"  updated (was {previous[:7]})")' in body, "do_update's last line changed"
    assert 'log(f"  already current with {upstream} — nothing to do")' in body
    assert "return result.EXIT_REFUSED" in after[:500] and ur.EXIT_REFUSED == 2, \
        "the refusal exits 2"


# ---- the outcome table (pure) -----------------------------------------------------------------
def outcome_while_the_unit_runs_it_is_running():
    for state in ("active", "activating", "deactivating"):
        assert uj.derive(record(), status(state=state), MIDWAY_OUTPUT, time.time()) == uj.RUNNING
    # Active wins over a log that already shows an end: the unit has not exited yet.
    assert uj.derive(record(), status(), DONE_OUTPUT, time.time()) == uj.RUNNING


def outcome_of_an_ended_unit_that_is_still_loaded_follows_its_exit_status():
    now = time.time()
    ended = status(state="inactive", result="success", exit_status=0)
    assert uj.derive(record(), ended, DONE_OUTPUT, now) == uj.DONE
    refused = status(state="failed", result="exit-code", exit_status=2)
    assert uj.derive(record(), refused, REFUSED_OUTPUT, now) == uj.REFUSED
    assert uj.derive(record(), refused, MIDWAY_OUTPUT, now) == uj.FAILED, \
        "exit 2 without the refusal (an unknown flag) is a failure"
    failed = status(state="failed", result="exit-code", exit_status=1)
    assert uj.derive(record(), failed, INSTALLER_FAILED_OUTPUT, now) == uj.FAILED
    timeout = status(state="failed", result="timeout", exit_status=0)
    assert uj.derive(record(), timeout, MIDWAY_OUTPUT, now) == uj.FAILED, "killed at the limit"


def outcome_of_a_collected_unit_is_read_from_the_log():
    now = time.time()
    assert uj.derive(record(), NOT_FOUND, DONE_OUTPUT, now) == uj.DONE
    assert uj.derive(record(), NOT_FOUND, CURRENT_OUTPUT, now) == uj.DONE
    assert uj.derive(record(), NOT_FOUND, REFUSED_OUTPUT, now) == uj.REFUSED
    assert uj.derive(record(), NOT_FOUND, INSTALLER_FAILED_OUTPUT, now) == uj.FAILED
    assert uj.derive(record(), NOT_FOUND, MIDWAY_OUTPUT, now) == uj.FAILED, \
        "a unit gone without its last line was killed: failed (EC-50)"


def outcome_of_an_unreadable_unit_waits_for_the_log_or_the_limit():
    now = time.time()
    assert uj.derive(record(), UNREADABLE, MIDWAY_OUTPUT, now) == uj.RUNNING
    assert uj.derive(record(), UNREADABLE, DONE_OUTPUT, now) == uj.DONE
    assert uj.derive(record(), UNREADABLE, REFUSED_OUTPUT, now) == uj.REFUSED
    old = record(started=now - uj.STALE_S - 1)
    assert uj.derive(old, UNREADABLE, MIDWAY_OUTPUT, now) == uj.FAILED, "never running forever"


# ---- the answer -------------------------------------------------------------------------------
def the_answer_carries_the_tail_the_refusal_and_the_pending_commits():
    pending = [{"sha": "9f1c2d0", "subject": "feat(dashboard) - the Update button"}]
    got = uj.answer(uj.REFUSED, REFUSED_OUTPUT, UNIT, pending)
    assert set(got) == {"state", "log_tail", "refused_reason", "changed_files", "unit",
                        "pending", "failed_reason"}, got
    assert got["state"] == "refused" and got["unit"] == UNIT and got["pending"] == pending, got
    assert got["refused_reason"] == "you have local changes that a pull could clobber", got
    assert got["changed_files"] == ["igorlm/settings_page.py", "tests/dashboard_test.sh",
                                    "laptop-notes.txt"], got
    assert got["log_tail"] == REFUSED_OUTPUT.rstrip("\n"), got["log_tail"]
    done = uj.answer(uj.DONE, DONE_OUTPUT, UNIT, [])
    assert done["refused_reason"] is None and done["changed_files"] == [], done
    idle = uj.answer(uj.IDLE, "", None, pending)
    assert idle == {"state": "idle", "log_tail": "", "refused_reason": None,
                    "changed_files": [], "unit": None, "pending": pending,
                    "failed_reason": None}, idle
    long = "\n".join(f"line {i}" for i in range(100)) + "\n"
    tail = uj.answer(uj.RUNNING, long, UNIT, [])["log_tail"].split("\n")
    assert len(tail) == uj.LOG_TAIL_LINES == 40 and tail[0] == "line 60" and tail[-1] == "line 99"


def the_unit_name_and_the_command():
    when = datetime.datetime(2026, 11, 19, 10, 15, 0).timestamp()
    assert uj.unit_name(when) == UNIT, uj.unit_name(when)
    assert uj.valid_unit(UNIT) and uj.valid_unit(uj.unit_name(time.time()))
    for bad in ("igorlm.service", "igorlm-update-x; rm -rf ~", "", None, 7,
                "igorlm-update-20261119-101500 --now"):
        assert not uj.valid_unit(bad), bad
    # the checkout's own launcher of the control command, as this system starts it
    assert uj.command(REPO, False) == [ctl_fixture.launcher(REPO), "update"]
    assert uj.command(REPO, True) == [ctl_fixture.launcher(REPO), "update", "--stash"]
    assert os.path.basename(ctl_fixture.launcher(REPO)) in ("igorlmctl", "igorlmctl.cmd")
    assert f"RuntimeMaxSec={uj.LIMIT_S}" in uj.properties(), uj.properties()
    # PATH in this system's own form (os.pathsep between entries, os.sep inside one)
    local_bin = os.path.join(USER_HOME, ".local", "bin")
    env = uj.environment(path=path_of("/usr/bin", "/bin"), home=USER_HOME)
    assert env == {"PATH": path_of(local_bin, "/usr/bin", "/bin"), **uj.no_prompt()}, env
    assert uj.environment(path=path_of(local_bin, "/usr/bin"), home=USER_HOME)["PATH"] == \
        path_of(local_bin, "/usr/bin"), "already on PATH: not added twice"


# ---- the SSH agent and the fetch note (pure) -------------------------------------------------
def the_ssh_agent_comes_from_the_user_manager_else_the_daemon():
    manager = {"SSH_AUTH_SOCK": "/run/user/1000/keyring/ssh", "HOME": "/home/u"}
    daemon = {"SSH_AUTH_SOCK": "/tmp/ssh-x/agent.1", "SSH_AGENT_PID": "77"}
    assert uj.ssh_environment(manager, daemon) == {"SSH_AUTH_SOCK": "/run/user/1000/keyring/ssh"}
    assert uj.ssh_environment({}, daemon) == daemon, "the daemon's own when the manager has none"
    assert uj.ssh_environment({"SSH_AUTH_SOCK": "/a", "SSH_AGENT_PID": "9"}, {}) == \
        {"SSH_AUTH_SOCK": "/a", "SSH_AGENT_PID": "9"}
    assert uj.ssh_environment({"SSH_AGENT_PID": "9"}, {}) == {}, "a pid with no socket is none"
    assert uj.ssh_environment({"SSH_AUTH_SOCK": ""}, {}) == {}
    env = uj.environment(path="/usr/bin", home=USER_HOME, ssh={"SSH_AUTH_SOCK": "/a"})
    assert env == {"PATH": path_of(os.path.join(USER_HOME, ".local", "bin"), "/usr/bin"),
                   "SSH_AUTH_SOCK": "/a", **uj.no_prompt()}, env


def nothing_the_fetch_runs_can_prompt():
    got = uj.no_prompt()
    assert got == {"GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "",
                   "SSH_ASKPASS_REQUIRE": "never"}, got
    # The gate's H1: no GIT_SSH_COMMAND is ever set, so core.sshCommand and GIT_SSH (a deploy
    # key, another ssh) still decide how git reaches origin.
    assert "GIT_SSH_COMMAND" not in uj.environment(path="/usr/bin", home="/home/u")


def an_ssh_origin_is_told_apart_from_others():
    for url in ("ssh://git.example.invalid/owner/IgorLM.git", "git@github.com:u/r.git",
                "git+ssh://host/r", "ssh+git://host/r", "host.example:r.git"):
        assert uj.is_ssh_url(url), url
    for url in ("https://host/r.git", "http://host/r", "/srv/git/r.git", "./r.git",
                "file:///srv/r.git", "", None, "../origin.git"):
        assert not uj.is_ssh_url(url), url


def the_fetch_note_names_the_missing_agent_and_the_last_fetch():
    when = datetime.datetime(2026, 11, 19, 9, 5, 0).timestamp()
    ssh = "ssh://git.example.invalid/owner/IgorLM.git"
    # RT-12 (bug_update_fetch_failure FR-8): the note no longer promises the commits fetched
    # last; an update whose fetch cannot reach origin stops.
    assert uj.fetch_note({}, ssh, when) == (
        "may not reach origin (no SSH agent in IgorLM's environment): the update stops if "
        "its fetch cannot reach origin (last fetched 2026-11-19 09:05)"), \
        uj.fetch_note({}, ssh, when)
    assert "updating to the commits fetched last" not in uj.fetch_note({}, ssh, when)
    assert uj.fetch_note({}, ssh, None).endswith("(last fetched never)")
    assert uj.fetch_note({"SSH_AUTH_SOCK": "/a"}, ssh, when) is None, "an agent: no note"
    assert uj.fetch_note({}, "https://host/r.git", when) is None, "no ssh needed: no note"
    assert uj.fetch_note({}, None, when) is None


# ---- the record, the log and the settled outcome (staged files) ------------------------------
def the_record_and_the_log_are_in_the_state_dir_and_a_final_outcome_is_kept():
    d = tempfile.mkdtemp(prefix="state-", dir=SAFE)
    assert uj.record_path(d) == os.path.join(d, uj.RECORD_FILE)
    assert uj.log_path(d) == os.path.join(d, uj.LOG_FILE)
    assert uj.read_record(d) is None
    assert uj.current(None, None, "", time.time()) == uj.IDLE
    rec = record()
    uj.write_record(d, rec)
    assert uj.read_record(d) == rec
    assert uj.ask_about(rec) == UNIT + ".service", "an unsettled run is asked about"
    write_log(d, DONE_OUTPUT)
    assert uj.read_log(d) == DONE_OUTPUT
    assert uj.current(rec, NOT_FOUND, uj.read_log(d), time.time()) == uj.DONE
    final = uj.settled(rec, uj.DONE)
    assert final["final"] == {"state": "done"} and final["unit"] == UNIT, final
    uj.write_record(d, final)
    kept = uj.read_record(d)
    assert uj.ask_about(kept) is None, "a settled run is never asked about again"
    assert uj.current(kept, None, "", time.time()) == uj.DONE, "the kept outcome is the answer"
    assert uj.settled(rec, uj.RUNNING) is None, "a running unit is not settled"


def a_bad_record_is_never_passed_to_systemctl():
    for unit in ("igorlm.service", "igorlm-update-x; rm -rf ~", None, 7):
        rec = dict(record(), unit=unit)
        assert uj.ask_about(rec) is None, unit
        assert uj.current(rec, None, "", time.time()) == uj.FAILED, unit
    rec = dict(record(), final={"state": "bogus"})
    assert uj.ask_about(rec) == UNIT + ".service", "an unknown kept outcome is not trusted"
    d = tempfile.mkdtemp(prefix="state-", dir=SAFE)
    with open(uj.record_path(d), "w") as f:
        f.write("not json")
    assert uj.read_record(d) is None
    with open(uj.record_path(d), "w") as f:
        f.write("[1, 2]")
    assert uj.read_record(d) is None


def the_log_read_is_bounded():
    d = tempfile.mkdtemp(prefix="state-", dir=SAFE)
    write_log(d, "x" * (uj.LOG_READ_BYTES * 3) + "\n" + DONE_OUTPUT)
    text = uj.read_log(d)
    assert len(text.encode()) <= uj.LOG_READ_BYTES and text.endswith(DONE_OUTPUT), len(text)
    assert uj.read_log(tempfile.mkdtemp(prefix="state-", dir=SAFE)) == ""


RELEASE_DONE_OUTPUT = f"""\
igorlm: the dashboard's Update started {UNIT}: python -m igorlm.release update
{ur.step("downloading igorlm-0.9.4.zip (2052423 bytes)")}
{ur.updated("0.9.4", "0.9.3")}
"""


def a_log_with_windows_line_ends_is_judged_like_any_other():
    """A program whose output goes to a file ends its lines "\\r\\n" on Windows (measured:
    `python -c "print('x')" > f` stores b"x\\r\\n"), so that is what update.log holds there.
    The outcome is read from whole lines, so the reader hands them on ended "\\n". Staged with
    explicit line ends, so both systems run both forms."""
    now = time.time()
    release_failed = RELEASE_DONE_OUTPUT.replace(ur.updated("0.9.4", "0.9.3"),
                                                 ur.failed("the venv was not built"))
    cases = ((DONE_OUTPUT, uj.DONE), (CURRENT_OUTPUT, uj.DONE), (REFUSED_OUTPUT, uj.REFUSED),
             (RELEASE_DONE_OUTPUT, uj.DONE), (release_failed, uj.FAILED),
             (MIDWAY_OUTPUT, uj.FAILED))
    for text, want in cases:
        seen = []
        for newline in ("\n", "\r\n"):
            d = tempfile.mkdtemp(prefix="state-", dir=SAFE)
            write_log(d, text, newline)
            with open(uj.log_path(d), "rb") as f:
                assert (b"\r\n" in f.read()) is (newline == "\r\n")
            seen.append(uj.read_log(d))
            assert uj.current(record(), NOT_FOUND, seen[-1], now) == want, (newline, text)
        assert seen[0] == seen[1] == text, seen
    d = tempfile.mkdtemp(prefix="state-", dir=SAFE)
    write_log(d, REFUSED_OUTPUT, "\r\n")
    got = uj.answer(uj.REFUSED, uj.read_log(d), UNIT, [])
    assert got["changed_files"] == ["igorlm/settings_page.py", "tests/dashboard_test.sh",
                                    "laptop-notes.txt"], got
    assert "\r" not in got["log_tail"], got["log_tail"]


# ---- bug_update_fetch_failure: a failed fetch is a failed run (RT-7, RT-11) --------------------
def rt7_bin_igorlmctl_stops_on_a_failed_fetch_before_reading_the_upstream():
    body = ctl_fixture.function_source("do_update")
    mark = 'log(f"  {result.FETCH_FAIL_MARK} '
    assert uj.FETCH_FAIL_MARK is ur.FETCH_FAIL_MARK == "fetch FAILED:" and mark in body, \
        "do_update's fetch line"
    assert body.index(mark) < body.index("upstream = git_upstream(tree)"), \
        "the fetch is judged before the upstream is read"
    block = body.split(mark, 1)[1].split("\n")[2].strip()
    assert block == "return 1", f"exit 1 right after the fetch FAILED line, not {block!r}"
    assert "— nothing changed, " in body.split(mark, 1)[1].split("\n", 1)[0]


def _real_update_output(tmp):
    """The real `igorlmctl update` output for RT-3's case: origin moved and was fetched, then
    became unreachable (scenario B). Real git and the real script; no service is touched."""
    work, origin = mctl.make_checkout(tmp)
    mctl.advance_origin(tmp, origin)
    mctl.git(work, "fetch", "-q", "origin")
    mctl.git(work, "remote", "set-url", "origin", os.path.join(tmp, "no-such-origin.git"))
    rc, out = mctl.ctl(work, "update", env={"GIT_SSH_COMMAND": None})
    return rc, out


def rt11_a_transient_run_whose_fetch_failed_is_failed_with_the_reason():
    with tempfile.TemporaryDirectory(dir=SAFE) as tmp:
        rc, out = _real_update_output(tmp)
        d = os.path.join(tmp, "state")
        os.makedirs(d)
        rec = record()
        uj.write_record(d, rec)
        write_log(d, f"igorlm: the dashboard's Update started {UNIT}: {REPO}/bin/igorlmctl "
                     f"update\n" + out)
        text = uj.read_log(d)
        now = time.time()
        assert uj.current(rec, NOT_FOUND, text, now) == uj.FAILED, (rc, text)
        ended = status(state="failed", result="exit-code", exit_status=rc)
        assert uj.current(rec, ended, text, now) == uj.FAILED, (rc, text)
        got = uj.answer(uj.FAILED, text, UNIT, [])
        assert got["failed_reason"] and "does not appear to be a git repository" in \
            got["failed_reason"], got
        assert "nothing changed" not in got["failed_reason"], got["failed_reason"]
        assert uj.parse_fetch_failure(text) == got["failed_reason"]
        assert uj.parse_fetch_failure(DONE_OUTPUT) is None
        assert uj.answer(uj.FAILED, INSTALLER_FAILED_OUTPUT, UNIT, [])["failed_reason"] is None
        assert uj.answer(uj.DONE, DONE_OUTPUT, UNIT, [])["failed_reason"] is None


TESTS = [t93_the_refusal_and_the_changed_files_are_parsed_from_updates_output,
         t93_a_rename_and_a_quoted_path_are_kept_whole,
         t93_bin_igorlmctl_still_prints_the_lines_the_parser_reads,
         outcome_while_the_unit_runs_it_is_running,
         outcome_of_an_ended_unit_that_is_still_loaded_follows_its_exit_status,
         outcome_of_a_collected_unit_is_read_from_the_log,
         outcome_of_an_unreadable_unit_waits_for_the_log_or_the_limit,
         the_answer_carries_the_tail_the_refusal_and_the_pending_commits,
         the_unit_name_and_the_command,
         the_record_and_the_log_are_in_the_state_dir_and_a_final_outcome_is_kept,
         a_bad_record_is_never_passed_to_systemctl,
         the_log_read_is_bounded,
         a_log_with_windows_line_ends_is_judged_like_any_other,
         the_ssh_agent_comes_from_the_user_manager_else_the_daemon,
         an_ssh_origin_is_told_apart_from_others,
         the_fetch_note_names_the_missing_agent_and_the_last_fetch,
         nothing_the_fetch_runs_can_prompt,
         rt7_bin_igorlmctl_stops_on_a_failed_fetch_before_reading_the_upstream,
         rt11_a_transient_run_whose_fetch_failed_is_failed_with_the_reason]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                                       # report and go on
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
