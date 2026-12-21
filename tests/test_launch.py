#!/usr/bin/env python3
"""Tests for igorlm/launch.py, the app-grid launcher (feature_dashboard Phase 4, Task 4.1).

User decision U-1 (2026-11-18) sets the launcher's job: start a unit only when it is down, wait
until the daemon answers, then open /dashboard#home. It never restarts a running daemon because
its code is older, never waits for idle engines, and never runs git. Pinned:

  * T-40: everything running from this checkout -> no action (open only),
  * T-41 / EC-1 / EC-16: an inactive daemon -> start it; an inactive balancer -> start it first,
  * RT-7 (bug_daemon_slow_stop FR-5, EC-4, decision D-3): whenever the daemon is started, the
    balancer is started with it, first, even when it reads active (a pending stop job leaves
    ActiveState=active, and `start` replaces that job); a foreign or missing balancer is still
    only reported, and a daemon that is not started starts no balancer,
  * T-42 (rewritten by U-1): a stale daemon or balancer is NOT restarted; the launcher has no
    restart action at all,
  * T-43 / EC-8: a unit whose ExecStart is outside this checkout -> refuse foreign-unit, nothing
    started; a daemon answering with another checkout's repo -> a foreign-daemon notice,
  * EC-10: a daemon that answers while its unit is inactive (run by hand) is not started again,
  * a missing unit, or no service control, starts nothing,
  * T-45 / FR-11 / EC-12: the failure page (named step, journalctl and igorlmctl status
    commands, HTML-escaped, in the state dir); headless, nothing is opened and the way in from another machine is
    printed,
  * T-06 / NFR-4: `--help` runs on the system python3 in isolated mode, with no venv,
  * T-47 / EC-9: a launcher that finds the launch lock held waits for it, then only opens the
    page; H1: a state dir that cannot hold the lock is not taken for a held lock,
  * T-48 / NFR-5: launch and service_control import nothing platform-bound at module level,
  * T-66 / FR-24: the opened page is /dashboard?checkout=<this checkout, url-encoded>#home, and
    a path home.html would refuse (not absolute, not one line, over 4096 UTF-16 units) is left
    out, so the page opens on plain /dashboard#home,
  * RT-03 / FR-3 (bug_release_install_fresh_findings D1): decide() compares the resolved forms
    gather() records beside the raw strings, so `<app>/current` and `<app>/versions/<v>` are one
    tree, and its notices show the raw spellings; NFR-2: decide() and its helpers make no
    filesystem call; FR-15: the fix advice names the command for the install kind (a checkout's
    `igorlmctl install --force`, a release's `<app>/current/install.sh --refresh --force`,
    the installer named and written as a person types it on this system).

bug_stop_everything_relaunch_race Phase A (pinned before the fix, recorded red):

  * RT-01: the daemon answers with home.power.stop.pending true while both units read active
    (Stop everything's LM Studio quit) -> decide() returns only WAIT_STOP,
  * RT-02: a deactivating unit while the daemon still answers -> WAIT_STOP, never
    UNMANAGED_DAEMON; RT-03 (guard, EC-2): a deactivating unit with nothing answering -> start,
  * RT-04: answer_from() reads power.stop.pending only when it is True (EC-5: an older daemon
    without it reads as not stopping); RT-05 (EC-6): LOCK_WAIT_S outlasts the stop wait plus a
    whole launch,
  * EC-7: a stop still standing after STOP_WAIT_S shows the failure page at once and starts
    nothing; Q-6: a launch that worked deletes a stale failure page; run() re-gathers through
    await_stop() before execute(). RT-06 and RTM-02 (real systemd units) are not written: the
    user ruled scratch units out on this host (Q-7), and the laptop check M-1 is the proof.

MOCKING (RULE 5): the opener recorders in t45_headless_failure_opens_nothing and
m1_a_daemon_unit_that_cannot_start_fails_at_once_with_its_cause are TM-3's fake
browser opener (APPROVED by the user, 2026-11-18, decision U-6). decide() is pure and is tested
on plain facts, with no double. The launcher processes of T-47 are real and read only units that
do not exist (`systemctl --user show` of a staged name); nothing is started. T-47's lock holder
is this test process itself, through statefile.state_lock: a real flock, not a double.

Run: python3 tests/test_launch.py
"""
import ast
import html
import io
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import desktop_stage  # noqa: E402

# Nothing this suite runs may open a real browser (the one opener obeys this).
os.environ["IGORLM_NO_OPEN"] = "1"
from igorlm import launch  # noqa: E402
from igorlm import service_control as sc  # noqa: E402
from igorlm.hostos import launchers as hostlaunchers  # noqa: E402
from igorlm.hostos import links as hostlinks  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402

REPO = "/home/u/IgorLM"
OTHER = "/home/u/IgorLM-other"
LAUNCH_PY = os.path.join(ROOT, "igorlm", "launch.py")
SC_PY = os.path.join(ROOT, "igorlm", "service_control.py")
STAGED_DAEMON = "igorlm-test-no-such-unit-launch.service"
STAGED_BALANCER = "igorlm-test-no-such-unit-launch-balancer.service"
OLD = 1.0                                   # 1970: older than any checkout's code


def balancer(active=True, repo=REPO, loaded=True, started=OLD):
    argv = ("/usr/bin/python3", f"{repo}/igorlm/balancer.py", "--port", "1235")
    return sc.UnitFacts("igorlm-balancer.service", loaded=loaded, active=active,
                        state="active" if active else "inactive", exec_argv=argv,
                        started=started if active else None, main_pid=11 if active else None)


def daemon(active=True, repo=REPO, loaded=True, started=OLD, error=None, load_state=None):
    argv = (f"{repo}/.venv/bin/python", f"{repo}/igorlm/server.py", "--transport", "http")
    load_state = load_state or ("loaded" if loaded else "not-found")
    return sc.UnitFacts("igorlm.service", loaded=loaded, load_state=load_state, active=active,
                        state="active" if active else "inactive", exec_argv=argv,
                        started=started if active else None, main_pid=22 if active else None,
                        error=error)


def facts(bal=None, dmn=None, answering=True, repo=REPO):
    return launch.Facts(repo=REPO, balancer=bal or balancer(), daemon=dmn or daemon(),
                        answer=launch.Answer(answering, repo if answering else None))


def kinds(actions):
    return [(a.kind, a.unit) for a in actions]


def closed_base():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


# ---- decide(): pure, on plain facts ---------------------------------------------------------
def t40_everything_current_is_open_only():
    assert launch.decide(facts()) == []
    # running but not answering yet (still starting): nothing to start, wait_answering waits
    assert launch.decide(facts(answering=False)) == []


def t41_a_down_daemon_is_started_and_the_balancer_first():
    # (the first case was "start the daemon only"; D-3 of bug_daemon_slow_stop changed it: RT-7)
    assert kinds(launch.decide(facts(dmn=daemon(active=False), answering=False))) == [
        ("start", "igorlm-balancer.service"), ("start", "igorlm.service")]
    assert kinds(launch.decide(facts(bal=balancer(active=False), dmn=daemon(active=False),
                                     answering=False))) == [
        ("start", "igorlm-balancer.service"), ("start", "igorlm.service")]
    assert kinds(launch.decide(facts(bal=balancer(active=False)))) == [
        ("start", "igorlm-balancer.service")]


def rt7_starting_the_daemon_always_starts_the_balancer_first():
    # 10:12:55 on the laptop: the balancer still read active (its stop job pending), the daemon
    # was down. D-3: start both; `start` on an active unit replaces a pending stop job.
    pending = balancer(active=True)
    actions = launch.decide(facts(bal=pending, dmn=daemon(active=False), answering=False))
    assert kinds(actions) == [("start", "igorlm-balancer.service"),
                              ("start", "igorlm.service")], actions
    assert not any(a.fatal for a in actions), actions
    # a foreign or a missing balancer is reported, never started; the daemon is still started
    actions = launch.decide(facts(bal=balancer(repo=OTHER), dmn=daemon(active=False),
                                  answering=False))
    assert kinds(actions) == [("foreign-unit", "igorlm-balancer.service"),
                              ("start", "igorlm.service")], actions
    actions = launch.decide(facts(bal=balancer(active=False, loaded=False),
                                  dmn=daemon(active=False), answering=False))
    assert kinds(actions) == [("missing-unit", "igorlm-balancer.service"),
                              ("start", "igorlm.service")], actions
    # no daemon start, no balancer start: a running daemon, or one run by hand (EC-10)
    assert launch.decide(facts()) == []
    actions = launch.decide(facts(dmn=daemon(active=False), answering=True))
    assert kinds(actions) == [("unmanaged-daemon", "igorlm.service")], actions


def _shown(unit, state, script):
    """UnitFacts through the real parser, from `systemctl show` text in `state`."""
    text = (f"LoadState=loaded\nActiveState={state}\nMainPID=0\n"
            f"ExecStart={{ path=/usr/bin/python3 ; argv[]={script} ; ignore_errors=no }}\n")
    return sc.parse_show(unit, text, now=1000.0, mono_now=100.0)


def rt_a2_a_relaunch_during_the_stop_starts_both_units_balancer_first():
    """RT-A2 (bug_dashboard_followups FR-A4, a guard for H-A2): the facts the laptop's
    relaunch saw after Stop everything. (a) balancer inactive, daemon still deactivating
    (not an active state), nothing answering: start both, the balancer first. (b) a balancer
    in auto-restart reads activating (active): the daemon's start still inserts it (D-3)."""
    bal_py = f"/usr/bin/python3 {REPO}/igorlm/balancer.py --port 1235"
    srv_py = f"{REPO}/.venv/bin/python {REPO}/igorlm/server.py --transport http"
    stopping = _shown("igorlm.service", "deactivating", srv_py)
    assert stopping.active is False, stopping
    both = [("start", "igorlm-balancer.service"), ("start", "igorlm.service")]
    actions = launch.decide(facts(bal=_shown("igorlm-balancer.service", "inactive", bal_py),
                                  dmn=stopping, answering=False))
    assert kinds(actions) == both, actions
    looping = _shown("igorlm-balancer.service", "activating", bal_py)
    assert looping.active is True, looping
    actions = launch.decide(facts(bal=looping, dmn=_shown("igorlm.service", "inactive", srv_py),
                                  answering=False))
    assert kinds(actions) == both, actions


# ---- bug_stop_everything_relaunch_race Phase A: a stop in progress is waited for ------------
def _wait_stop_only(actions):
    assert kinds(actions) == [(launch.WAIT_STOP, None)], actions
    assert not actions[0].fatal, actions
    assert "stopping" in actions[0].detail and "starting it again" in actions[0].detail, actions


def rt01_a_stop_in_progress_with_both_units_active_waits():
    """RT-01 (the main race, the quit phase): the daemon answers and says its stop is pending
    while both units still read active. decide() waits for the stop; it never opens the page
    over a stop that is about to end IgorLM."""
    stopping = launch.Facts(repo=REPO, balancer=balancer(), daemon=daemon(),
                            answer=launch.Answer(True, REPO, stopping=True))
    assert launch.stop_in_progress(stopping)
    _wait_stop_only(launch.decide(stopping))
    assert launch.WAIT_STOP in launch.KINDS
    assert not launch.stop_in_progress(facts())          # EC-5 / today: not stopping, no wait
    assert launch.decide(facts()) == []


def rt02_a_deactivating_unit_while_the_daemon_answers_waits():
    """RT-02 (the second window): the daemon unit is deactivating (active=False) and uvicorn
    still answers, with no stop flag (an older daemon, or the flag already gone). That is a
    stop in progress, never a daemon run by hand (UNMANAGED_DAEMON)."""
    srv_py = f"{REPO}/.venv/bin/python {REPO}/igorlm/server.py --transport http"
    bal_py = f"/usr/bin/python3 {REPO}/igorlm/balancer.py --port 1235"
    leaving = _shown("igorlm.service", "deactivating", srv_py)
    assert leaving.active is False and leaving.state == "deactivating", leaving
    actions = launch.decide(facts(dmn=leaving, answering=True))
    _wait_stop_only(actions)
    assert launch.UNMANAGED_DAEMON not in [a.kind for a in actions], actions
    # the balancer deactivating while the daemon answers is the same stop
    _wait_stop_only(launch.decide(facts(bal=_shown("igorlm-balancer.service", "deactivating",
                                                   bal_py), answering=True)))
    # EC-10 is unchanged: an inactive unit (not deactivating) with an answer is a hand-run daemon
    assert kinds(launch.decide(facts(dmn=daemon(active=False), answering=True))) == [
        (launch.UNMANAGED_DAEMON, "igorlm.service")]


def rt03_a_deactivating_unit_with_nothing_answering_is_started():
    """RT-03 (guard, EC-2): the daemon is gone and the balancer is still deactivating: start
    both, the balancer first (systemd queues the start behind the stop). No wait."""
    bal_py = f"/usr/bin/python3 {REPO}/igorlm/balancer.py --port 1235"
    srv_py = f"{REPO}/.venv/bin/python {REPO}/igorlm/server.py --transport http"
    f = facts(bal=_shown("igorlm-balancer.service", "deactivating", bal_py),
              dmn=_shown("igorlm.service", "inactive", srv_py), answering=False)
    assert not launch.stop_in_progress(f)
    assert kinds(launch.decide(f)) == [("start", "igorlm-balancer.service"),
                                       ("start", "igorlm.service")]


def rt04_answer_from_reads_the_stop_flag_of_the_home_payload():
    """RT-04: the contract with Phase B is home.power.stop.pending, a bool. Anything else (an
    older daemon without it, a value that is not True) reads as not stopping."""
    r = "/home/u/IgorLM"
    assert launch.answer_from({"daemon": {"repo": r}, "power": {"stop": {"pending": True}}}) == \
        launch.Answer(True, r, stopping=True)
    assert launch.answer_from({"daemon": {"repo": r}}) == launch.Answer(True, r, stopping=False)
    for odd in ("yes", 1, None, {"x": 1}, [True]):
        got = launch.answer_from({"daemon": {"repo": r}, "power": {"stop": {"pending": odd}}})
        assert got == launch.Answer(True, r), (odd, got)
    for power in (None, "x", {"stop": None}, {"stop": "pending"}, {"restart": {"pending": True}}):
        assert launch.answer_from({"power": power}) == launch.Answer(True), power
    for doc in (None, [], "text", 3, {}):
        assert launch.answer_from(doc) == launch.Answer(True), doc
    assert launch.answer_from({"daemon": {"repo": ""}}).repo is None
    assert launch.Answer(True).stopping is False                    # the default


def rt05_the_lock_wait_outlasts_a_stop_wait_and_a_whole_launch():
    """RT-05 (EC-6): a second launcher waits for the first one's stop wait, both starts and the
    answer deadline before it gives up the lock (user decision Q-2: 90 s and 300 s)."""
    assert launch.STOP_WAIT_S == 90.0 and launch.LOCK_WAIT_S == 300.0
    assert launch.LOCK_WAIT_S > (launch.STOP_WAIT_S + launch.ANSWER_DEADLINE_S
                                 + 2 * sc.START_TIMEOUT_S)


def ec7_a_stop_that_outlasts_the_wait_fails_with_nothing_started():
    """EC-7: run() hands execute() a WAIT_STOP still standing after STOP_WAIT_S. The failure
    page says so at once (no answer wait, nothing started), even though the daemon may still
    answer. Headless: nothing is opened, so no opener double is needed."""
    # built as await_stop() builds it when its wait runs out (the pure still_stopping())
    still = launch.still_stopping(launch.Action(launch.WAIT_STOP, None, launch.WAIT_STOP_DETAIL),
                                  90.0)
    assert (still.kind, still.unit, still.fatal) == (launch.WAIT_STOP, None, False), still
    out = io.StringIO()
    with tempfile.TemporaryDirectory(prefix="igorlm-launch-") as state:
        t0 = time.monotonic()
        code = launch.execute([still], base=closed_base(), opener=launch._open_on_desktop,
                              state=state, deadline_s=30.0, headless="test", out=out)
        elapsed = time.monotonic() - t0
        with open(os.path.join(state, launch.ERROR_PAGE_NAME), encoding="utf-8") as f:
            body = f.read()
    text = out.getvalue()
    assert code == 1 and elapsed < 5.0, (code, elapsed, text)
    assert "starting " not in text, text
    assert "still stopping after 90 s; open IgorLM again in a moment" in body, body
    assert body.count("still stopping after 90 s") == 1, body       # not again in the notes
    step = html.escape(launch.FATAL_STEPS[launch.WAIT_STOP])
    assert f"<strong>{step}</strong>" in body, body


def q6_a_launch_that_worked_removes_a_stale_failure_page():
    """Q-6: the failure page of an earlier launch is deleted once a launch works, in the state
    dir and in the temp-dir fallback; a missing page is not an error."""
    with tempfile.TemporaryDirectory(prefix="igorlm-launch-") as state, \
            tempfile.TemporaryDirectory(prefix="igorlm-launch-tmp-") as tmp:
        stale = [os.path.join(state, launch.ERROR_PAGE_NAME),
                 os.path.join(tmp, launch._fallback_name())]
        for path in stale:
            with open(path, "w", encoding="utf-8") as f:
                f.write("<html>old</html>")
        keep = os.path.join(state, "other.html")
        with open(keep, "w", encoding="utf-8") as f:
            f.write("x")
        launch.clear_error_page(state, temp_dir=tmp)
        assert not any(os.path.exists(p) for p in stale), os.listdir(state) + os.listdir(tmp)
        assert os.path.isfile(keep)
        launch.clear_error_page(state, temp_dir=tmp)                 # nothing there: no error
        launch.clear_error_page(os.path.join(state, "missing"), temp_dir=tmp)
    # only the path that showed the dashboard clears it (static: execute's success branch)
    src = _function_source("execute")
    shown = src.index("_show(out, url, opener, headless)")
    assert "clear_error_page(" in src[:shown + 200] and src.index("clear_error_page(") < \
        src.index("return _fail("), src


def n1_a_lock_waiter_that_waited_for_the_stop_starts_igorlm():
    """N1 (gate on 4785ee2): the launcher that waited for the lock starts nothing when it found
    no stop in progress (EC-3: the first launcher started what was down). When it did wait for
    a stop, the first launcher cannot have started anything (its own wait ran out, EC-7), so
    the waiter's actions are kept as they are: the STARTs after the stop, or a WAIT_STOP still
    standing (never the page over a pending stop)."""
    starts = [launch.Action(launch.START, "igorlm-balancer.service"),
              launch.Action(launch.START, "igorlm.service")]
    assert launch.for_lock_waiter(starts, waited=True) == starts
    still = launch.still_stopping(launch.Action(launch.WAIT_STOP, None, "x"), 90.0)
    assert launch.for_lock_waiter([still], waited=True) == [still]
    assert launch.for_lock_waiter([], waited=True) == []          # EC-1: the stop failed
    notice = launch.Action(launch.FOREIGN_DAEMON, None, "another checkout")
    assert launch.for_lock_waiter(starts + [notice], waited=False) == []


def run_waits_for_the_stop_before_execute():
    """FR (Phase A step 4, static): every path of run() decides through await_stop(), which
    re-gathers while decide() says WAIT_STOP and says whether it waited. The launcher that
    waited for the lock passes that through for_lock_waiter() (EC-3, EC-7, N1)."""
    src = _function_source("run")
    called = [getattr(n.func, "id", "") for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.Call)]
    assert called.count("await_stop") == 1 and "decide" not in called, called
    assert called.count("decided") == 3 and "execute([], **kw)" not in src, called
    assert "execute(for_lock_waiter(*decided()), **kw)" in src, src
    wait = _function_source("await_stop")
    assert "gather(" in wait and "decide(" in wait and "time.sleep(" in wait, wait
    assert "time.monotonic()" in wait, wait
    assert "-> tuple[list[Action], bool]" in wait, wait


def _function_source(name):
    with open(LAUNCH_PY, encoding="utf-8") as f:
        text = f.read()
    fn = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(text, fn)


def t42_a_stale_daemon_is_not_restarted_by_the_launcher():
    # Both units entered active in 1970, long before this checkout's code changed: under U-1
    # the launcher still only opens the page (Home shows the older code beside Restart).
    stale = facts(bal=balancer(started=OLD), dmn=daemon(started=OLD))
    assert launch.decide(stale) == []
    assert "restart" not in " ".join(launch.KINDS)
    assert not any("restart" in k for k in launch.KINDS)


def t43_a_foreign_unit_or_daemon_is_never_started_or_restarted():
    actions = launch.decide(facts(dmn=daemon(active=False, repo=OTHER), answering=False))
    assert kinds(actions) == [("foreign-unit", "igorlm.service")], actions
    assert OTHER in actions[0].detail and "igorlmctl install --force" in actions[0].detail
    # a sibling path sharing the prefix is foreign too
    actions = launch.decide(facts(bal=balancer(repo=REPO + "-dev")))
    assert kinds(actions) == [("foreign-unit", "igorlm-balancer.service")], actions
    actions = launch.decide(facts(repo=OTHER))
    assert kinds(actions) == [("foreign-daemon", None)], actions
    assert OTHER in actions[0].detail


def ec10_a_daemon_run_by_hand_is_not_started_again():
    actions = launch.decide(facts(dmn=daemon(active=False), answering=True))
    assert kinds(actions) == [("unmanaged-daemon", "igorlm.service")], actions


def missing_units_and_no_service_control_start_nothing():
    actions = launch.decide(facts(dmn=daemon(active=False, loaded=False), answering=False))
    assert kinds(actions) == [("missing-unit", "igorlm.service")], actions
    assert "igorlmctl install" in actions[0].detail
    broken = daemon(active=False, error="unsupported: no systemd here")
    actions = launch.decide(facts(bal=sc.UnitFacts("igorlm-balancer.service",
                                                   error="unsupported: no systemd here"),
                                  dmn=broken, answering=False))
    assert kinds(actions) == [("no-service-control", None)], actions
    assert "unsupported" in actions[0].detail


def h2_nothing_able_to_start_the_daemon_is_fatal_only_when_nothing_answers():
    """H2: a foreign, missing or masked daemon unit, or no service control, fails the launch
    only when the daemon did not answer gather()'s probe; when it answers, the notice is still
    reported but the dashboard opens."""
    cases = {
        "foreign-unit": dict(dmn=daemon(repo=OTHER)),
        "missing-unit": dict(dmn=daemon(active=False, loaded=False)),
        "masked": dict(dmn=daemon(active=False, loaded=False, load_state="masked")),
        "no-service-control": dict(bal=sc.UnitFacts("igorlm-balancer.service", error="x"),
                                   dmn=sc.UnitFacts("igorlm.service", error="x")),
    }
    for name, units in cases.items():
        down = launch.decide(facts(answering=False, **units))
        up = launch.decide(facts(answering=True, **units))
        assert [a.fatal for a in down] == [True], (name, down)
        assert kinds(up) == kinds(down), (name, up, down)          # still reported
        assert not any(a.fatal for a in up), (name, up)
    # a foreign or missing BALANCER never stops the launch: the daemon falls back without it
    for bal in (balancer(repo=OTHER), balancer(active=False, loaded=False)):
        assert not any(a.fatal for a in launch.decide(facts(bal=bal, answering=False)))
    # a start, or a notice that is not about bringing the daemon up, is never fatal
    assert not any(a.fatal for a in launch.decide(facts(dmn=daemon(active=False),
                                                        answering=False)))
    assert not any(a.fatal for a in launch.decide(facts(repo=OTHER)))


def a_masked_unit_says_so():
    actions = launch.decide(facts(dmn=daemon(active=False, loaded=False, load_state="masked"),
                                  answering=False))
    assert kinds(actions) == [("missing-unit", "igorlm.service")], actions
    assert "LoadState=masked" in actions[0].detail, actions[0].detail
    assert "is not installed" not in actions[0].detail, actions[0].detail


# ---- the failure page and the headless rule (FR-11, EC-12) -----------------------------------
def t45_the_failure_page_names_the_step_and_the_commands():
    with tempfile.TemporaryDirectory(prefix="igorlm-launch-") as state:
        path = launch.write_error_page(state, "start igorlm.service <b>",
                                       "exit 1: <script>alert(1)</script>",
                                       "http://127.0.0.1:1236/dashboard#home")
        assert os.path.dirname(path) == state
        assert os.path.basename(path) == launch.ERROR_PAGE_NAME
        with open(path, encoding="utf-8") as f:
            page = f.read()
    assert "<script>" not in page and "&lt;script&gt;" in page, page
    assert "start igorlm.service &lt;b&gt;" in page, page
    # the way to the daemon's log is the service manager's: systemd's journal, the page's
    # words since it exists; under any other manager, which has no journalctl, igorlmctl's
    assert launch.log_command("systemd") == "journalctl --user -u igorlm -n 50 --no-pager"
    assert launch.log_command("task-scheduler") == "igorlmctl logs" == launch.log_command(None)
    here = launch.log_command(sc.manager())
    assert f"<pre>{here}\nigorlmctl status</pre>" in page, page
    assert ("journalctl" in page) == (sc.manager() == "systemd"), page
    assert "http://127.0.0.1:1236/dashboard#home" in page
    assert "<title>IgorLM" in page


def t45_headless_failure_opens_nothing():
    """TM-3 (APPROVED 2026-11-18, U-6): `opened` records what the opener was given."""
    opened, out = [], io.StringIO()
    with tempfile.TemporaryDirectory(prefix="igorlm-launch-") as state:
        base = closed_base()
        code = launch.execute([], base=base, opener=opened.append, state=state,
                              deadline_s=0.3, headless="no display here", out=out,
                              poll_s=0.05)
        with open(os.path.join(state, launch.ERROR_PAGE_NAME), encoding="utf-8") as f:
            body = f.read()
    # T-66: with no repo given, the page named is this checkout's (launch.repo_root())
    assert html.escape(launch.page_url(base, launch.repo_root())) in body, body
    assert "/dashboard?checkout=" in body, body
    text = out.getvalue()
    assert code == 1 and opened == [], (code, opened)
    assert launch.headless_hint(base) in text and "did not answer" in text, text
    assert f"ssh -L {base.rsplit(':', 1)[1]}:127.0.0.1:" in text and "igorlmctl status" in text
    assert "no display here" in text, text


# ---- T-66 (FR-24): the opened page names the checkout --------------------------------------
def t66_the_page_url_carries_the_checkout_url_encoded():
    base = "http://127.0.0.1:1236"
    assert launch.page_url(base, REPO) == \
        base + "/dashboard?checkout=%2Fhome%2Fu%2FIgorLM#home"
    for odd in ("/home/u/my tools&x=1#y?z", "/home/u/naïve/ünï", "C:\\Users\\u\\IgorLM",
                "/" + "a" * 4095):
        parts = urllib.parse.urlsplit(launch.page_url(base, odd))
        assert parts.path == "/dashboard" and parts.fragment == "home", (odd, parts)
        assert urllib.parse.parse_qs(parts.query) == {"checkout": [odd]}, (odd, parts)
        assert not set(" &#?") & set(parts.query.split("=", 1)[1]), parts.query


def t66_a_path_the_page_would_refuse_is_left_out():
    """home.html's expectedCheckout() takes only an absolute, single-line path of at most 4096
    characters (UTF-16 units, JavaScript's length); the launcher sends nothing else."""
    base = "http://127.0.0.1:1236"
    plain = base + "/dashboard#home"
    for refused in ("relative/IgorLM", "", "/home/u/two\nlines", "/home/u/tab\there",
                    "/home/u/del\x7f", "/" + "a" * 4096, "/" + "\U0001F600" * 2048,
                    "/home/u/../IgorLM", "/home/u/./IgorLM", "/home/u/IgorLM/..",
                    "C:\\x\\..\\y", "C:/x/./y"):
        assert launch.page_url(base, refused) == plain, repr(refused[:40])
    assert launch.page_url(base, "/" + "\U0001F600" * 2047) != plain, "4095 UTF-16 units"
    page = open(os.path.join(ROOT, "igorlm", "settings_panels", "home.html"),
                encoding="utf-8").read()
    assert "MAX_PATH = 4096" in page and launch.CHECKOUT_MAX == 4096, "one limit, both sides"
    assert launch.page_url(base, "/home/u/..IgorLM/.hidden") != plain, "dots inside a name"
    assert "!DOT_SEGMENT.test(p)" in page, "L1: one dot-segment rule, both sides"
    assert f"var DOT_SEGMENT = /{launch._DOT_SEGMENT.pattern}/;" in page, "the same pattern"
    assert launch.page_url(base, "C:\\x\\..y\\z") != plain, "dots inside a Windows name"


def m1_a_daemon_unit_that_cannot_start_fails_at_once_with_its_cause():
    """TM-3 (APPROVED 2026-11-18, U-6): `opened` records what the opener was given."""
    notice = launch.Action(launch.MISSING_UNIT, sc.daemon_unit(),
                           f"{sc.daemon_unit()} is not installed: run igorlmctl install",
                           fatal=True)
    opened, out = [], io.StringIO()
    with tempfile.TemporaryDirectory(prefix="igorlm-launch-") as state:
        t0 = time.monotonic()
        code = launch.execute([notice], base=closed_base(), opener=opened.append, state=state,
                              deadline_s=30.0, out=out)
        elapsed = time.monotonic() - t0
        page = os.path.join(state, launch.ERROR_PAGE_NAME)
        with open(page, encoding="utf-8") as f:
            body = f.read()
    assert code == 1 and opened == [page], (code, opened, out.getvalue())
    assert elapsed < 5.0, elapsed                       # no 30 s wait for a unit nothing starts
    assert "is not installed: run igorlmctl install" in body, body
    # L10: the failed step is a phrase, not the action's code word
    assert "<strong>find the daemon&#x27;s unit</strong>" in body, body
    assert "<strong>missing-unit</strong>" not in body, body


def h2_a_notice_that_is_not_fatal_waits_for_the_answer():
    """With the same notice not fatal (the daemon answered when the facts were read), the
    launch waits for the answer as usual instead of failing at once."""
    notice = launch.Action(launch.FOREIGN_UNIT, sc.daemon_unit(), "runs another checkout")
    opened, out = [], io.StringIO()
    with tempfile.TemporaryDirectory(prefix="igorlm-launch-") as state:
        t0 = time.monotonic()
        code = launch.execute([notice], base=closed_base(), opener=opened.append, state=state,
                              deadline_s=0.6, out=out, poll_s=0.05)
        elapsed = time.monotonic() - t0
        with open(os.path.join(state, launch.ERROR_PAGE_NAME), encoding="utf-8") as f:
            body = f.read()
    assert code == 1 and elapsed >= 0.6, (code, elapsed)
    assert "wait for the daemon to answer" in body, body


# ---- the CLI on the system python3 (NFR-4) ----------------------------------------------------
def _system_python():
    """The interpreter without a venv: this one when it is not a venv, else /usr/bin/python3."""
    if sys.prefix == sys.base_prefix:
        return sys.executable
    return "/usr/bin/python3"


def _clean_env(home, **extra):
    """The environment of a real launcher process a test starts. IGORLM_NO_OPEN=1
    (desktop_stage.closed): its page, or its failure page, must never reach a real browser.
    On Windows this test process is on the desktop, and without the switch it did."""
    env = {k: v for k, v in desktop_stage.closed().items()
           if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
    env.update({"HOME": home, "USERPROFILE": home,     # "~" on Linux and on Windows
                "IGORLM_DAEMON_UNIT": STAGED_DAEMON,
                "IGORLM_BALANCER_UNIT": STAGED_BALANCER,
                "IGORLM_DAEMON_PORT": closed_base().rsplit(":", 1)[1]}, **extra)
    env.pop("XDG_STATE_HOME", None)
    return env


def t06_help_runs_on_the_system_python_in_isolated_mode():
    py = _system_python()
    with tempfile.TemporaryDirectory(prefix="igorlm-launch-home-") as home:
        for argv, cwd in (([py, "-I", LAUNCH_PY, "--help"], home),
                          ([py, "-m", "igorlm.launch", "--help"], ROOT)):
            r = subprocess.run(argv, cwd=cwd, env=_clean_env(home), capture_output=True,
                               text=True, timeout=60)
            assert r.returncode == 0, (argv, r.stdout, r.stderr)
            assert "usage:" in r.stdout and "/dashboard" in r.stdout, r.stdout
            assert not os.listdir(home), os.listdir(home)          # --help writes nothing


def t47_a_second_launcher_waits_then_only_opens():
    """This test process holds the launch lock (a real flock on the staged state dir), as a
    first launcher would; a real launcher process then waits for it, and once it is released
    only waits for the page: it starts nothing and prints no unit notice (it only looks for a
    stop still in progress)."""
    from igorlm import statefile
    py = _system_python()
    with tempfile.TemporaryDirectory(prefix="igorlm-launch-home-") as home:
        state = os.path.join(home, ".local", "state", "igorlm")
        with statefile.state_lock(os.path.join(state, launch.LOCK_NAME), timeout=5) as held:
            assert held
            second = subprocess.Popen([py, "-I", LAUNCH_PY, "--deadline", "1"], cwd=home,
                                      env=_clean_env(home), stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True)
            head = second.stdout.readline()
            assert "holds the launch lock" in head, head
            time.sleep(1.5)
            assert second.poll() is None, "the second launcher did not wait for the lock"
            released = time.monotonic()
        out = head + second.communicate(timeout=60)[0]
        finished = time.monotonic()
        assert second.returncode == 1, out
        assert finished - released >= 0.9, finished - released   # its 1 s wait came after
        # the open-only path: facts are gathered only to look for a stop, and no unit notice
        # is printed
        assert "is not installed" not in out and "service control" not in out, out
        assert "did not answer" in out, out
        assert os.path.isfile(os.path.join(state, launch.ERROR_PAGE_NAME))


def h1_an_unusable_state_dir_still_decides_and_shows_the_failure():
    py = _system_python()
    with tempfile.TemporaryDirectory(prefix="igorlm-launch-home-") as home, \
            tempfile.TemporaryDirectory(prefix="igorlm-launch-tmp-") as tmp:
        os.makedirs(os.path.join(home, ".local"))
        with open(os.path.join(home, ".local", "state"), "w") as f:
            f.write("a file where the state directory belongs\n")
        r = subprocess.run([py, "-I", LAUNCH_PY, "--deadline", "0.5"], cwd=home,
                           env=_clean_env(home, TMPDIR=tmp, TEMP=tmp, TMP=tmp),
                           capture_output=True, text=True, timeout=60)
        out = r.stdout + r.stderr
        assert r.returncode == 1, out
        assert "Traceback" not in out and "holds the launch lock" not in out, out
        assert "is not installed" in out or "service control" in out, out   # it decided
        assert "without the launch lock" in out, out
        page = os.path.join(tmp, f"igorlm-{hostprocs.me()}-" + launch.ERROR_PAGE_NAME)   # L9
        assert os.path.isfile(page) and page in out, (out, os.listdir(tmp))


# ---- NFR-5: nothing platform-bound at module level --------------------------------------------
POSIX_ONLY = {"fcntl", "termios", "pwd", "grp", "resource", "posix", "tty", "pty"}
WINDOWS_ONLY = {"msvcrt", "winreg", "_winapi", "winsound"}


def _top_level_imports(path):
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), path)
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.update(f"{node.module}.{a.name}" if node.module == "igorlm" else node.module
                         for a in node.names)
        elif isinstance(node, ast.If):              # the run-as-a-file sys.path bootstrap
            continue
    return names


# ---- bug_release_install_fresh_findings D1 (FR-3, FR-15, NFR-2): resolved forms -----------------
APP = "/home/u/.local/share/igorlm/app"
REAL_APP = "/data/u/igorlm/app"                # what APP resolves to, as gather() would say


def resolved(raw_repo, served=None, unit_repo=APP + "/current", active=False, fix="FIX"):
    """Facts as gather() records them: the raw strings, and beside them each path's resolved
    form (written here by hand: decide() reads the map and never the disk)."""
    bal, dmn = balancer(active=active, repo=unit_repo), daemon(active=active, repo=unit_repo)
    paths = [raw_repo, *(w for u in (bal, dmn) for w in u.exec_argv if w.startswith("/")),
             *([served] if served else [])]
    # normcase(normpath()): the spelling layout.canonical() gives a resolved path on this
    # system (the system's own separator, and one letter case where it ignores case); both
    # are pure, so nothing here reads the disk either
    canon = {p: os.path.normcase(os.path.normpath(
        p.replace(APP + "/current", REAL_APP + "/versions/0.9.0")
        .replace(APP + "/versions", REAL_APP + "/versions"))) for p in paths}
    return launch.Facts(repo=raw_repo, balancer=bal, daemon=dmn,
                        answer=launch.Answer(served is not None, served), canon=canon, fix=fix)


def rt03_decide_compares_the_resolved_forms_and_shows_the_raw_ones():
    # The launcher's tree spelled versions/0.9.0, the units and the daemon spelled <app>/current:
    # one tree, so both down units are started, the balancer first, and no notice is given.
    actions = launch.decide(resolved(APP + "/versions/0.9.0"))
    assert kinds(actions) == [("start", "igorlm-balancer.service"),
                              ("start", "igorlm.service")], actions
    assert launch.decide(resolved(APP + "/current", served=APP + "/current", active=True)) == []
    assert launch.decide(resolved(APP + "/versions/0.9.0", served=APP + "/current",
                                  active=True)) == []
    # another tree is still foreign; the notice shows the raw spellings and the facts' advice
    actions = launch.decide(resolved(APP + "/current", unit_repo=OTHER))
    assert kinds(actions)[0] == ("foreign-unit", "igorlm-balancer.service"), actions
    assert OTHER + "/igorlm/balancer.py" in actions[0].detail, actions[0].detail
    assert f"({APP}/current)" in actions[0].detail and "run: FIX" in actions[0].detail
    actions = launch.decide(resolved(APP + "/current", served=OTHER, active=True))
    assert kinds(actions) == [("foreign-daemon", None)], actions
    assert OTHER in actions[0].detail and actions[0].detail.endswith("run: FIX")


def nfr2_decide_makes_no_filesystem_call():
    banned = {"realpath", "canonical", "same_root", "inside_root", "stable_root", "install_kind",
              "lexists", "exists", "isdir", "isfile", "islink", "stat", "lstat", "listdir",
              "readlink", "open", "abspath", "getcwd"}
    with open(LAUNCH_PY, encoding="utf-8") as f:
        tree = ast.parse(f.read(), LAUNCH_PY)
    pure = {"decide", "_unit_action", "_points_into", "_same_repo", "_canon",
            "_start_the_balancer_with_the_daemon", "stop_in_progress", "answer_from",
            "_field", "still_stopping", "for_lock_waiter"}
    found = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in pure}
    assert {"decide", "_unit_action", "stop_in_progress", "answer_from"} <= set(found), \
        sorted(found)
    for name, fn in found.items():
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                f = node.func
                called = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                assert called not in banned, f"{name} calls {called}: decide() must stay pure"


def _release_app(app, *versions, current):
    """A release layout at `app`: versions/<v>/RELEASE.json for each of `versions`, and
    `current` naming versions/<current> the way a link to a directory is made on this system
    (hostlinks.directory: a symbolic link | a junction)."""
    for v in versions:
        os.makedirs(os.path.join(app, "versions", v))
        with open(os.path.join(app, "versions", v, "RELEASE.json"), "w") as f:
            f.write("{}")
    hostlinks.directory(os.path.join(app, "versions", current), os.path.join(app, "current"))


def fr15_the_fix_advice_names_the_command_for_the_install_kind():
    with tempfile.TemporaryDirectory(prefix="igorlm-launch-") as tmp:
        checkout = os.path.join(tmp, "checkout")
        os.makedirs(os.path.join(checkout, ".git"))
        assert launch.install_fix(checkout) == "igorlmctl install --force"
        app = os.path.join(tmp, "app")
        _release_app(app, "0.9.0", "0.9.2", current="0.9.2")
        # the installer's launcher on this system (install.sh | install.cmd), under <app>/current
        installer = hostlaunchers.script(os.path.join(os.path.realpath(app), "current",
                                                      "install.sh"))
        assert " " not in installer, "the temp folder's own path is a plain one"
        want = installer + " --refresh --force"
        for root in (os.path.join(app, "current"), os.path.join(app, "versions", "0.9.2"),
                     os.path.join(app, "versions", "0.9.0")):
            assert launch.install_fix(root) == want, (root, launch.install_fix(root))
        neither = os.path.join(tmp, "neither")
        os.makedirs(neither)
        assert launch.install_fix(neither) == launch.INSTALL_FIX
        # a path with a space is written so that the advice pastes as one command (macOS's
        # default; a Windows user name with a space): hostlaunchers.typed, which
        # tests/test_hostos_launchers.py runs through this system's real shells
        spaced = os.path.join(tmp, "Application Support", "app")
        _release_app(spaced, "0.9.0", current="0.9.0")
        fix = launch.install_fix(os.path.join(spaced, "current"))
        path = os.path.join(os.path.realpath(spaced), "current", "install.sh")
        assert fix == hostlaunchers.typed(path, "--refresh", "--force"), fix
        launcher = hostlaunchers.script(path)
        assert launcher in fix and not fix.startswith(launcher), "written as one word"
        # EC-7: `current` dangles (its version was pruned): no advice naming a missing file
        hostlinks.remove(os.path.join(app, "current"))
        os.makedirs(os.path.join(app, "versions", "9.9.9"))
        hostlinks.directory(os.path.join(app, "versions", "9.9.9"), os.path.join(app, "current"))
        os.rmdir(os.path.join(app, "versions", "9.9.9"))
        assert not os.path.isdir(os.path.join(app, "current")), "the link dangles"
        assert launch.install_fix(os.path.join(app, "versions", "0.9.0")) == launch.INSTALL_FIX
        for link in (os.path.join(app, "current"), os.path.join(spaced, "current")):
            hostlinks.remove(link)             # before the temp folder is deleted


def t48_launch_and_service_control_import_on_every_os():
    # launch also imports igorlm.release.layout: stdlib only, OS-neutral (test_release_layout
    # imports it on the system python3), and the one path-identity helper (FR-1, NFR-3).
    # igorlm.favicon (feature_rename_project FR-17) is stdlib only too (base64, functools, os):
    # the failure page's tab icon costs the launcher no platform module.
    # igorlm.hostos is the host layer: it imports on every OS by contract (its platform
    # modules sit behind hostos.WINDOWS), and gives the launcher its bounded port probe and
    # this user's identity.
    launch_local = {"igorlm.service_control", "igorlm.release", "igorlm.favicon",
                    "igorlm.hostos"}
    assert "igorlm.favicon" in _top_level_imports(LAUNCH_PY), "the tab icon's one helper"
    # service_control reaches Task Scheduler through igorlm.hostos (services), the host layer
    # that imports on every OS by contract: stdlib only, its platform modules behind WINDOWS.
    for path, allowed_local in ((SC_PY, {"igorlm.hostos"}), (LAUNCH_PY, launch_local)):
        names = _top_level_imports(path)
        assert not names & (POSIX_ONLY | WINDOWS_ONLY), (path, names)
        local = {n for n in names if n.startswith("igorlm")}
        assert local <= allowed_local, (path, local)
    with open(LAUNCH_PY, encoding="utf-8") as f:
        assert "systemctl" not in f.read(), "systemctl belongs in service_control.py only"
    code = ("import sys; import igorlm.launch, igorlm.service_control; "
            "print(sorted(m for m in sys.modules if m.startswith('igorlm')))")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    assert "igorlm.statefile" not in r.stdout, r.stdout     # it imports fcntl at module level


TESTS = [t40_everything_current_is_open_only, t41_a_down_daemon_is_started_and_the_balancer_first,
         rt7_starting_the_daemon_always_starts_the_balancer_first,
         rt_a2_a_relaunch_during_the_stop_starts_both_units_balancer_first,
         rt01_a_stop_in_progress_with_both_units_active_waits,
         rt02_a_deactivating_unit_while_the_daemon_answers_waits,
         rt03_a_deactivating_unit_with_nothing_answering_is_started,
         rt04_answer_from_reads_the_stop_flag_of_the_home_payload,
         rt05_the_lock_wait_outlasts_a_stop_wait_and_a_whole_launch,
         ec7_a_stop_that_outlasts_the_wait_fails_with_nothing_started,
         q6_a_launch_that_worked_removes_a_stale_failure_page,
         n1_a_lock_waiter_that_waited_for_the_stop_starts_igorlm,
         run_waits_for_the_stop_before_execute,
         t42_a_stale_daemon_is_not_restarted_by_the_launcher,
         t43_a_foreign_unit_or_daemon_is_never_started_or_restarted,
         rt03_decide_compares_the_resolved_forms_and_shows_the_raw_ones,
         nfr2_decide_makes_no_filesystem_call,
         fr15_the_fix_advice_names_the_command_for_the_install_kind,
         ec10_a_daemon_run_by_hand_is_not_started_again,
         missing_units_and_no_service_control_start_nothing,
         h2_nothing_able_to_start_the_daemon_is_fatal_only_when_nothing_answers,
         a_masked_unit_says_so,
         t45_the_failure_page_names_the_step_and_the_commands, t45_headless_failure_opens_nothing,
         t66_the_page_url_carries_the_checkout_url_encoded,
         t66_a_path_the_page_would_refuse_is_left_out,
         m1_a_daemon_unit_that_cannot_start_fails_at_once_with_its_cause,
         h2_a_notice_that_is_not_fatal_waits_for_the_answer,
         t06_help_runs_on_the_system_python_in_isolated_mode,
         t47_a_second_launcher_waits_then_only_opens,
         h1_an_unusable_state_dir_still_decides_and_shows_the_failure,
         t48_launch_and_service_control_import_on_every_os]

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
