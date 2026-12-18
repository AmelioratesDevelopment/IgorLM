#!/usr/bin/env python3
"""Tests for igorlm/service_control.py, the one place that knows systemd (feature_dashboard
NFR-5): unit_facts(), managed_self(), restart_self() and start().

Pinned:

  * T-24: managed_self() for a process systemd did not start (this test process) is False with
    a reason; off Linux every function answers "unsupported" and runs nothing,
  * unit_facts() on a unit that does not exist reads as not loaded and not active, and with no
    `systemctl` on PATH it says so instead of raising,
  * parse_show() reads `systemctl show`'s properties: the states that count as active, the
    ExecStart argv, MainPID, and the start time from ActiveEnterTimestampMonotonic,
  * the exact argv of start() and restart_self() (Phase 2's TM-1 checks the call itself),
  * the unit names honour IGORLM_DAEMON_UNIT and IGORLM_BALANCER_UNIT,
  * T-64 (feature_dashboard FR-23, start at login): the argv of is-enabled, enable and disable
    (never --now, so a toggle never stops the running daemon), parse_is_enabled() reading the
    state on any exit code, start at login being on only when every unit is enabled, and
    nothing run off Linux or without systemctl. The real toggle round trip is
    tests/test_dashboard_autostart.py (TM-5),
  * RT-6 (bug_daemon_slow_stop FR-4, RTM-1): stop_self() stops the balancer first and the
    daemon's own unit last, one call each; a SIGTERM exit (-15) of that last call is "queued"
    (the cgroup kill of a daemon stopping itself), so the Outcome is ok; a -15 of the balancer
    call, or of a unit that is not the caller's own, is a failure, and the daemon's own stop
    still runs after a failed balancer call (EC-3, EC-10); restart_self()'s -15 is "queued" too,
  * T-91 (feature_dashboard Phase 9, FR-51): the transient unit Home's Update button starts runs
    OUTSIDE the daemon's cgroup: `systemd-run --user --unit=<name> --collect --description=...
    --property=StandardOutput=append:<log> --property=StandardError=append:<log>
    --property=... --setenv=... -- <command>`; under TM-9 the call runs exactly that argv;
    off Linux, or with no systemd-run on PATH, nothing runs. parse_transient_show() reads
    LoadState, ActiveState, Result and ExecMainStatus from recorded `systemctl show` output,
    and transient_status() of a unit that does not exist (as --collect leaves an ended one)
    reads as not loaded.

HERMETIC: the only real `systemctl` calls are the read-only `systemctl --user show` and
`systemctl --user is-enabled` of a unit name that does not exist (STAGED). No unit is started,
stopped, restarted, enabled or disabled: the "no systemctl" cases run with PATH set to an empty
directory, and the off-Linux cases pass the platform name as an argument.

MOCKING (RULE 5): RTM-1 only, APPROVED by the user 2026-11-19 (bug_daemon_slow_stop "User
decisions"), exactly as the plan describes it: a fake `systemctl`, an `sh` script first on PATH
(resolved through service_control's own SYSTEMCTL lookup), that records its argv and, when the
call's last word is the unit the test names, kills itself with SIGTERM (`kill -TERM $$`). It
stands in for systemd's cgroup kill, which only happens when the caller is inside the unit it
stops; tests/test_stop_self_systemd.py (RT-2, opt-in) covers that on real systemd. Every other
call exits 0. TM-9, APPROVED by the user 2026-11-19 (feature_dashboard Phase 9 addendum): a fake
`systemd-run`, an `sh` script first on PATH, that only records its argv and exits 0; the real
one would start a unit that runs `igorlmctl update`, which the hard rules forbid in tests.
Nothing else is doubled.

Run: python3 tests/test_service_control.py
"""
import contextlib
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import service_control as sc  # noqa: E402

STAGED = "igorlm-test-no-such-unit-sc.service"
HAVE_SYSTEMCTL = shutil.which("systemctl") is not None
BALANCER_SHOW = """\
MainPID=4242
LoadState=loaded
ActiveState=active
ActiveEnterTimestampMonotonic=5000000
ExecStart={ path=/usr/bin/python3 ; argv[]=/usr/bin/python3 /home/u/IgorLM/igorlm/balancer.py \
--port 1235 ; ignore_errors=no ; start_time=[Wed 2026-11-18 09:00:00 PST] ; stop_time=[n/a] ; \
pid=4242 ; code=(null) ; status=0/0 }
"""


# RTM-1's fake systemctl: records each call's argv, and dies by SIGTERM on the named unit.
RTM1_SOURCE = """#!/bin/sh
printf '%s\\n' "$*" >> "$RTM1_LOG"
for word in "$@"; do last="$word"; done
if [ "$last" = "$RTM1_DIES_ON" ]; then
    kill -TERM $$
fi
exit 0
"""


@contextlib.contextmanager
def rtm1_systemctl(dies_on):
    """RTM-1 first on PATH for the duration; yields a function returning the logged argvs."""
    old_path = os.environ.get("PATH", "")
    with tempfile.TemporaryDirectory(prefix="igorlm-sc-rtm1-") as d:
        fake, log = os.path.join(d, "systemctl"), os.path.join(d, "argv.log")
        with open(fake, "w") as f:
            f.write(RTM1_SOURCE)
        os.chmod(fake, 0o755)

        def logged():
            try:
                with open(log) as f:
                    return [line.split() for line in f.read().splitlines()]
            except FileNotFoundError:
                return []
        with env(PATH=d + os.pathsep + old_path, RTM1_LOG=log, RTM1_DIES_ON=dies_on):
            assert shutil.which("systemctl") == fake, shutil.which("systemctl")
            yield logged


@contextlib.contextmanager
def no_systemctl_on_path():
    """PATH is an empty directory for the duration: shutil.which finds no systemctl."""
    old = os.environ.get("PATH")
    with tempfile.TemporaryDirectory(prefix="igorlm-sc-path-") as empty:
        os.environ["PATH"] = empty
        try:
            yield
        finally:
            if old is None:
                os.environ.pop("PATH", None)
            else:
                os.environ["PATH"] = old


@contextlib.contextmanager
def env(**values):
    """Set (or, with None, unset) environment variables for the duration."""
    old = {k: os.environ.get(k) for k in values}
    for k, v in values.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def t24_managed_self_is_false_for_a_process_systemd_did_not_start():
    m = sc.managed_self(pid=os.getpid(), unit=STAGED)
    assert m.managed is False, m
    assert m.reason, m
    if HAVE_SYSTEMCTL:
        assert "not started by " + STAGED in m.reason, m.reason


def t24_off_linux_everything_is_unsupported_and_runs_nothing():
    for platform in ("win32", "darwin"):
        assert sc.unsupported_reason(platform).startswith("unsupported"), platform
        m = sc.managed_self(pid=os.getpid(), unit=STAGED, platform=platform)
        assert m.managed is False and m.reason.startswith("unsupported"), m
        f = sc.unit_facts(STAGED, platform=platform)
        assert f.error.startswith("unsupported") and not f.loaded and not f.active, f
        for outcome in (sc.start(STAGED, platform=platform),
                        sc.restart_self(STAGED, platform=platform)):
            assert outcome.ok is False and outcome.message.startswith("unsupported"), outcome
    assert sc.unsupported_reason("linux") is None or not HAVE_SYSTEMCTL


def unit_facts_of_a_unit_that_does_not_exist():
    if not HAVE_SYSTEMCTL:
        print("  (no systemctl on this host: the not-found read is not exercised)")
        return
    f = sc.unit_facts(STAGED)
    assert f.error is None, f
    assert f.unit == STAGED and not f.loaded and not f.active, f
    assert f.state == "inactive" and f.main_pid is None and f.started is None, f
    assert f.exec_argv == (), f


def no_systemctl_on_path_is_a_reason_not_an_exception():
    with no_systemctl_on_path():
        assert "systemctl not found" in sc.unsupported_reason("linux")
        f = sc.unit_facts(STAGED, platform="linux")
        assert "systemctl not found" in f.error and not f.active, f
        m = sc.managed_self(pid=os.getpid(), unit=STAGED, platform="linux")
        assert m.managed is False and "systemctl not found" in m.reason, m
        for outcome in (sc.start(STAGED, platform="linux"),
                        sc.restart_self(STAGED, platform="linux")):
            assert outcome.ok is False and "systemctl not found" in outcome.message, outcome


def parse_show_reads_an_active_unit():
    f = sc.parse_show("igorlm-balancer.service", BALANCER_SHOW, now=1000.0, mono_now=105.0)
    assert f.loaded and f.active and f.state == "active", f
    assert f.load_state == "loaded", f
    assert f.exec_argv == ("/usr/bin/python3", "/home/u/IgorLM/igorlm/balancer.py",
                           "--port", "1235"), f.exec_argv
    assert f.main_pid == 4242, f
    # entered active at monotonic 5 s; it is monotonic 105 s now, wall clock 1000 s
    assert abs(f.started - 900.0) < 1e-6, f.started
    assert f.error is None


def parse_show_states_and_empty_values():
    for state, active in (("active", True), ("activating", True), ("reloading", True),
                          ("inactive", False), ("failed", False), ("deactivating", False)):
        text = f"LoadState=loaded\nActiveState={state}\nMainPID=0\n" \
               "ActiveEnterTimestampMonotonic=0\n"
        f = sc.parse_show("u.service", text, now=1.0, mono_now=1.0)
        assert f.active is active, (state, f)
        assert f.main_pid is None and f.started is None and f.exec_argv == (), f
    f = sc.parse_show("u.service", "LoadState=not-found\nActiveState=inactive\n", 1.0, 1.0)
    assert not f.loaded and not f.active, f
    f = sc.parse_show("u.service", "LoadState=masked\nActiveState=inactive\n", 1.0, 1.0)
    assert not f.loaded and f.load_state == "masked", f
    f = sc.parse_show("u.service", "garbage without equals\nMainPID=x\n", 1.0, 1.0)
    assert f.main_pid is None and not f.loaded, f


def the_argv_of_start_and_restart_self():
    assert sc.start_argv("igorlm.service") == ["systemctl", "--user", "start",
                                                 "igorlm.service"]
    with env(IGORLM_DAEMON_UNIT=None):
        assert sc.restart_self_argv() == ["systemctl", "--user", "--no-block", "restart",
                                          "igorlm.service"]


def unit_names_honour_the_environment():
    with env(IGORLM_DAEMON_UNIT=None, IGORLM_BALANCER_UNIT=None):
        assert sc.daemon_unit() == sc.DAEMON_UNIT == "igorlm.service"
        assert sc.balancer_unit() == sc.BALANCER_UNIT == "igorlm-balancer.service"
    with env(IGORLM_DAEMON_UNIT="a.service", IGORLM_BALANCER_UNIT="b.service"):
        assert sc.daemon_unit() == "a.service" and sc.balancer_unit() == "b.service"
        assert sc.restart_self_argv()[-1] == "a.service"


# ---- T-64 (FR-23): start at login, `systemctl --user is-enabled|enable|disable` --------------
def t64_the_argv_of_set_enabled_never_has_now():
    assert sc.is_enabled_argv("a.service") == ["systemctl", "--user", "is-enabled", "a.service"]
    assert sc.set_enabled_argv("a.service", True) == ["systemctl", "--user", "enable",
                                                      "a.service"]
    assert sc.set_enabled_argv("a.service", False) == ["systemctl", "--user", "disable",
                                                       "a.service"]
    for on in (True, False):
        argv = sc.set_enabled_argv("a.service", on)
        assert "--now" not in argv and not {"start", "stop", "restart"} & set(argv), argv
    with env(IGORLM_DAEMON_UNIT="d.service", IGORLM_BALANCER_UNIT="b.service"):
        assert sc.login_units() == ("b.service", "d.service"), "the balancer first, as launch"


def t64_parse_is_enabled_reads_the_state_whatever_the_exit_code():
    on = sc.parse_is_enabled("a.service", 0, "enabled\n", "")
    assert on.enabled is True and on.state == "enabled" and on.error is None, on
    off = sc.parse_is_enabled("a.service", 1, "disabled\n", "")
    assert off.enabled is False and off.state == "disabled" and off.error is None, off
    for state in ("masked", "static", "not-found", "linked", "enabled-runtime", "indirect"):
        got = sc.parse_is_enabled("a.service", 1, state + "\n", "")
        assert got.enabled is False and got.state == state and got.error is None, got
    broken = sc.parse_is_enabled("a.service", 1, "", "Failed to connect to bus: No medium\n")
    assert broken.enabled is False and broken.state == "", broken
    assert "Failed to connect to bus" in broken.error, broken
    silent = sc.parse_is_enabled("a.service", 3, "", "")
    assert "exit 3" in silent.error, silent


def t64_off_linux_and_without_systemctl_nothing_runs():
    for platform in ("win32", "darwin"):
        e = sc.is_enabled(STAGED, platform=platform)
        assert e.error.startswith("unsupported") and e.enabled is False, e
        o = sc.set_enabled(STAGED, True, platform=platform)
        assert o.ok is False and o.message.startswith("unsupported"), o
        a = sc.start_at_login(platform=platform)
        assert a.enabled is False and a.error.startswith("unsupported"), a
        o = sc.set_start_at_login(True, platform=platform)
        assert o.ok is False and o.message.startswith("unsupported"), o
    with no_systemctl_on_path():
        e = sc.is_enabled(STAGED, platform="linux")
        assert "systemctl not found" in e.error, e
        o = sc.set_enabled(STAGED, False, platform="linux")
        assert o.ok is False and "systemctl not found" in o.message, o


def t64_is_enabled_of_a_unit_that_does_not_exist():
    """The one real call: read-only `is-enabled` of a staged name no unit has."""
    if not HAVE_SYSTEMCTL:
        print("  (no systemctl on this host: the not-found read is not exercised)")
        return
    e = sc.is_enabled(STAGED)
    assert e.unit == STAGED and e.enabled is False, e
    assert e.state == "not-found" or e.error, e


def t64_start_at_login_is_on_only_when_every_unit_is_enabled():
    both = (sc.Enabled("b", "enabled", True), sc.Enabled("d", "enabled", True))
    assert sc.at_login_of(both).enabled is True and sc.at_login_of(both).error is None
    mixed = (sc.Enabled("b", "enabled", True), sc.Enabled("d", "disabled", False))
    assert sc.at_login_of(mixed).enabled is False, sc.at_login_of(mixed)
    broken = (sc.Enabled("b", "enabled", True), sc.Enabled("d", "", False, "no bus"))
    got = sc.at_login_of(broken)
    assert got.enabled is False and got.error == "no bus" and got.units == broken, got


# ---- RT-6 (bug_daemon_slow_stop FR-4, RTM-1): the caller's own unit last; its -15 is queued ----
STOP = ["--user", "--no-block", "stop"]


def rt6_stop_self_queues_the_balancer_first_and_its_own_sigterm_is_queued():
    with env(IGORLM_DAEMON_UNIT="d-rt6.service", IGORLM_BALANCER_UNIT="b-rt6.service"), \
            rtm1_systemctl("d-rt6.service") as logged:
        out = sc.stop_self(platform="linux")
        assert logged() == [STOP + ["b-rt6.service"], STOP + ["d-rt6.service"]], logged()
    assert out.ok is True, out
    assert out.message == sc.SELF_STOP_QUEUED, out
    assert out.argv == ("systemctl", *STOP, "d-rt6.service"), out


def rt6_a_sigterm_on_the_balancer_call_is_a_failure_and_the_own_stop_still_runs():
    with env(IGORLM_DAEMON_UNIT="d-rt6.service", IGORLM_BALANCER_UNIT="b-rt6.service"), \
            rtm1_systemctl("b-rt6.service") as logged:
        out = sc.stop_self(platform="linux")
        assert logged() == [STOP + ["b-rt6.service"], STOP + ["d-rt6.service"]], logged()
    assert out.ok is False, out
    assert "b-rt6.service" in out.message and "-15" in out.message, out
    assert out.argv == ("systemctl", *STOP, "b-rt6.service"), out


def rt6_a_sigterm_of_a_unit_that_is_not_the_callers_own_is_a_failure():
    with env(IGORLM_DAEMON_UNIT="d-rt6.service"), rtm1_systemctl("x-rt6.service") as logged:
        out = sc.stop_units(["x-rt6.service"], platform="linux")
        assert logged() == [STOP + ["x-rt6.service"]], logged()
    assert out.ok is False and "-15" in out.message, out


def rt6_restart_self_sigterm_is_queued():
    with env(IGORLM_DAEMON_UNIT="d-rt6.service"), rtm1_systemctl("d-rt6.service") as logged:
        out = sc.restart_self(platform="linux")
        assert logged() == [["--user", "--no-block", "restart", "d-rt6.service"]], logged()
    assert out.ok is True and out.message == sc.SELF_STOP_QUEUED, out


# ---- T-91 (feature_dashboard Phase 9, FR-51): the transient unit -----------------------------
TM9_SOURCE = """#!/bin/sh
printf '%s\\0' "$@" >> "$TM9_LOG"
printf '\\n' >> "$TM9_LOG"
echo "Running as unit: $2.service; invocation ID: 0" >&2
exit 0
"""
UPDATE_UNIT = "igorlm-update-20261119-101500"
LOG = "/home/u/.local/state/igorlm/update.log"
COMMAND = ["/home/u/IgorLM/bin/igorlmctl", "update", "--stash"]
DESCRIPTION = "IgorLM update (Home's Update button)"


@contextlib.contextmanager
def tm9_systemd_run():
    """TM-9 first on PATH for the duration; yields a function returning the logged argvs."""
    old_path = os.environ.get("PATH", "")
    with tempfile.TemporaryDirectory(prefix="igorlm-sc-tm9-") as d:
        fake, log = os.path.join(d, "systemd-run"), os.path.join(d, "argv.log")
        with open(fake, "w") as f:
            f.write(TM9_SOURCE)
        os.chmod(fake, 0o755)

        def logged():
            try:
                with open(log) as f:
                    return [line.split("\0")[:-1] for line in f.read().splitlines()]
            except FileNotFoundError:
                return []
        with env(PATH=d + os.pathsep + old_path, TM9_LOG=log):
            assert shutil.which("systemd-run") == fake, shutil.which("systemd-run")
            yield logged


def t91_the_transient_argv_runs_the_command_outside_the_callers_cgroup():
    argv = sc.transient_argv(UPDATE_UNIT, COMMAND, log_path=LOG, description=DESCRIPTION,
                             properties=("RuntimeMaxSec=1800",),
                             env={"PATH": "/home/u/.local/bin:/usr/bin"})
    assert argv == ["systemd-run", "--user", f"--unit={UPDATE_UNIT}", "--collect",
                    f"--description={DESCRIPTION}",
                    f"--property=StandardOutput=append:{LOG}",
                    f"--property=StandardError=append:{LOG}",
                    "--property=RuntimeMaxSec=1800",
                    "--setenv=PATH=/home/u/.local/bin:/usr/bin",
                    "--", *COMMAND], argv
    assert sc.transient_show_argv(UPDATE_UNIT + ".service") == [
        "systemctl", "--user", "show", UPDATE_UNIT + ".service", "-p", "LoadState",
        "-p", "ActiveState", "-p", "Result", "-p", "ExecMainStatus"]


def tm9_run_transient_runs_exactly_that_argv():
    with tm9_systemd_run() as logged:
        out = sc.run_transient(UPDATE_UNIT, COMMAND, log_path=LOG, description=DESCRIPTION,
                               properties=("RuntimeMaxSec=1800",), env={"PATH": "/usr/bin"},
                               platform="linux")
        want = sc.transient_argv(UPDATE_UNIT, COMMAND, log_path=LOG, description=DESCRIPTION,
                                 properties=("RuntimeMaxSec=1800",), env={"PATH": "/usr/bin"})
        assert logged() == [want[1:]], logged()
    assert out.ok is True and out.argv == tuple(want), out


def t91_off_linux_or_without_systemd_run_nothing_runs():
    with tm9_systemd_run() as logged:
        for platform in ("win32", "darwin"):
            out = sc.run_transient(UPDATE_UNIT, COMMAND, log_path=LOG, description=DESCRIPTION,
                                   platform=platform)
            assert out.ok is False and out.message.startswith("unsupported"), out
            st = sc.transient_status(UPDATE_UNIT + ".service", platform=platform)
            assert st.error.startswith("unsupported") and not st.loaded, st
        assert logged() == [], "nothing ran"
    with no_systemctl_on_path():
        out = sc.run_transient(UPDATE_UNIT, COMMAND, log_path=LOG, description=DESCRIPTION,
                               platform="linux")
        assert out.ok is False and "not found" in out.message, out


def t91_parse_transient_show_reads_the_outcome():
    running = sc.parse_transient_show("u.service", "LoadState=loaded\nActiveState=active\n"
                                                   "Result=success\nExecMainStatus=0\n")
    assert running.loaded and running.active and running.state == "active", running
    assert running.result == "success" and running.exit_status == 0 and running.error is None
    failed = sc.parse_transient_show("u.service", "LoadState=loaded\nActiveState=failed\n"
                                                  "Result=exit-code\nExecMainStatus=2\n")
    assert failed.loaded and not failed.active and failed.exit_status == 2, failed
    assert failed.result == "exit-code", failed
    stopping = sc.parse_transient_show("u.service", "LoadState=loaded\n"
                                                    "ActiveState=deactivating\n")
    assert stopping.active and stopping.exit_status is None, "still running while it stops"
    gone = sc.parse_transient_show("u.service", "LoadState=not-found\nActiveState=inactive\n"
                                                "Result=success\nExecMainStatus=0\n")
    assert not gone.loaded and gone.load_state == "not-found" and not gone.active, gone
    junk = sc.parse_transient_show("u.service", "ExecMainStatus=x\n")
    assert junk.exit_status is None and not junk.loaded, junk


def t91_transient_status_of_a_unit_that_does_not_exist():
    if not HAVE_SYSTEMCTL:
        print("  (no systemctl on this host: the not-found read is not exercised)")
        return
    st = sc.transient_status("igorlm-update-00000000-000000-no-such-sc.service")
    if st.error:                     # no user manager in this session: a reason, not a crash
        print(f"  (no user manager: {st.error})")
        return
    assert not st.loaded and st.load_state == "not-found" and not st.active, st


# ---- the user manager's environment (the update's SSH agent) -----------------------------------
SHOW_ENVIRONMENT = """\
HOME=/home/u
LANG=en_US.UTF-8
PATH=/usr/local/bin:/usr/bin:/bin
SSH_AUTH_SOCK=/run/user/1000/keyring/ssh
XDG_RUNTIME_DIR=/run/user/1000
WEIRD=$'a b\\tc'
"""


def the_manager_environment_is_parsed_from_show_environment():
    got = sc.parse_environment(SHOW_ENVIRONMENT)
    assert got["SSH_AUTH_SOCK"] == "/run/user/1000/keyring/ssh", got
    assert got["PATH"] == "/usr/local/bin:/usr/bin:/bin" and got["HOME"] == "/home/u", got
    assert got["WEIRD"] == "a b\tc", "systemd's $'...' quoting is undone"
    assert sc.parse_environment("") == {} and sc.parse_environment("junk\n") == {}
    assert sc.manager_environment_argv() == ["systemctl", "--user", "show-environment"]


def the_manager_environment_off_linux_or_without_systemctl_is_a_reason():
    env, why = sc.manager_environment(platform="win32")
    assert env == {} and why.startswith("unsupported"), (env, why)
    with no_systemctl_on_path():
        env, why = sc.manager_environment(platform="linux")
        assert env == {} and "systemctl not found" in why, (env, why)
    if HAVE_SYSTEMCTL:                 # read only: the user manager's own environment
        env, why = sc.manager_environment()
        assert (why is None and isinstance(env, dict)) or (env == {} and why), (env, why)


TESTS = [t24_managed_self_is_false_for_a_process_systemd_did_not_start,
         t24_off_linux_everything_is_unsupported_and_runs_nothing,
         unit_facts_of_a_unit_that_does_not_exist,
         no_systemctl_on_path_is_a_reason_not_an_exception,
         parse_show_reads_an_active_unit, parse_show_states_and_empty_values,
         the_argv_of_start_and_restart_self, unit_names_honour_the_environment,
         t64_the_argv_of_set_enabled_never_has_now,
         t64_parse_is_enabled_reads_the_state_whatever_the_exit_code,
         t64_off_linux_and_without_systemctl_nothing_runs,
         t64_is_enabled_of_a_unit_that_does_not_exist,
         t64_start_at_login_is_on_only_when_every_unit_is_enabled,
         rt6_stop_self_queues_the_balancer_first_and_its_own_sigterm_is_queued,
         rt6_a_sigterm_on_the_balancer_call_is_a_failure_and_the_own_stop_still_runs,
         rt6_a_sigterm_of_a_unit_that_is_not_the_callers_own_is_a_failure,
         rt6_restart_self_sigterm_is_queued,
         t91_the_transient_argv_runs_the_command_outside_the_callers_cgroup,
         tm9_run_transient_runs_exactly_that_argv,
         t91_off_linux_or_without_systemd_run_nothing_runs,
         t91_parse_transient_show_reads_the_outcome,
         t91_transient_status_of_a_unit_that_does_not_exist,
         the_manager_environment_is_parsed_from_show_environment,
         the_manager_environment_off_linux_or_without_systemctl_is_a_reason]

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
