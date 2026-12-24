#!/usr/bin/env python3
"""Tests for igorlm/service_control.py, the one place that knows systemd (feature_dashboard
NFR-5) and the one interface to IgorLM's services on Linux (systemd) and on Windows (Task
Scheduler, through igorlm/hostos/services.py): unit_facts(), managed_self(), restart_self(),
start(), stop_self(), start at login, run_transient().

Pinned:

  * T-24: managed_self() for a process its service manager did not start (this test process)
    is False with a reason; on a platform that is not this host's, or that has no service
    manager IgorLM drives, every function answers "unsupported" and runs nothing,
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

On Windows the systemd cases that need the `sh` stand-ins below are skipped, saying why, and
the SAME interface is run against the real Task Scheduler (WS-1..WS-6, on Linux skipped,
saying why; tests/service_fixture.py makes and removes the throwaway units, all named
IgorLM-test-...; tests/test_hostos_services.py covers the supervisor's own promises):

  * WS-1 start at login: start_at_login() is on when both units' tasks have an enabled logon
    trigger; set_start_at_login() switches both, and a change that fails on the second unit
    changes the first one back (EC-32),
  * WS-2 start() runs both units; unit_facts() says loaded, active, the command, the main
    pid and the start time; managed_self() is True for the unit's main process ASKED FROM
    INSIDE IT, False for a child of it and for this test process,
  * WS-3 restart_self() is queued and replaces the main process with its whole tree,
  * WS-4 stop_self() called from INSIDE the daemon unit stops the balancer unit and then
    its own, with every process either started (the Windows twin of RT-2 in
    tests/test_stop_self_systemd.py),
  * WS-5 run_transient() called from INSIDE the daemon unit: the run outlives a restart and
    a stop of that unit, transient_status() says active (with or without `.service`), its
    environment and log are the ones asked for, stop_units() ends it and it then reads
    "not-found"; a run over RuntimeMaxSec is ended; a property that cannot be kept is
    refused,
  * WS-6 manager_environment() is the logon environment,
  * WS-7 a daemon unit whose command is a virtual environment's python.exe (a redirector
    that runs the real interpreter as its child, as IgorLM's daemon is run): managed_self()
    asked from inside is True, MainPID is that interpreter, and run_transient() called by
    it starts its run at once; and the same question asked from inside a daemon behind
    the redirector of Python 3.12 and earlier, whose interpreter's command line starts
    with the base python (py.exe stands in for it; said and passed over where py.exe is
    missing or picks another Python),
  * WS-8 the unit files' restart promises, on real tasks: a unit whose command exits 1 is
    started again after RestartSec, again and again, until stop_units(); a unit whose
    command exits 2 (RestartPreventExitStatus) is not started again and reads "failed".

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
Nothing else is doubled. The Windows cases double nothing: Task Scheduler, schtasks.exe, the
supervisor and every process are the real ones.

Run: python3 tests/test_service_control.py
"""
import contextlib
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
import service_fixture as sf  # noqa: E402
from igorlm import service_control as sc  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402

STAGED = "igorlm-test-no-such-unit-sc.service"
HAVE_SYSTEMCTL = shutil.which("systemctl") is not None
# A manager that answers here: systemd's systemctl, or Task Scheduler on Windows.
HAVE_MANAGER = HAVE_SYSTEMCTL or WINDOWS
# Platforms whose service manager is not this host's: nothing may run for them.
FOREIGN = ("darwin",) if WINDOWS else ("win32", "darwin")
NO_SH = ("this case drives the systemd calls with an `sh` script standing in for systemctl "
         "or systemd-run, found by name on PATH; Windows runs no such script, and its own "
         "manager is Task Scheduler (the WS cases)")


def _needs_sh():
    if WINDOWS:
        raise fx.Skip(NO_SH)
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
    _needs_sh()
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
    if HAVE_MANAGER:
        assert "not started by " + STAGED in m.reason, m.reason


def the_manager_is_this_hosts_or_none():
    assert sc.manager("linux") == "systemd", "whether or not systemctl answers right now"
    assert sc.manager("darwin") is None
    assert sc.manager("win32") == ("task-scheduler" if WINDOWS else None), \
        "Windows named from another host has no manager this code can drive"
    assert sc.manager() == ("task-scheduler" if WINDOWS else sc.manager(sys.platform))


def t24_off_linux_everything_is_unsupported_and_runs_nothing():
    for platform in FOREIGN:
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
    if not HAVE_MANAGER:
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
    for platform in FOREIGN:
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
    if not HAVE_MANAGER:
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
    _needs_sh()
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
    # a working directory is one more option, before the `--`; without one nothing changes
    there = sc.transient_argv(UPDATE_UNIT, COMMAND, log_path=LOG, description=DESCRIPTION,
                              cwd="/opt/app")
    plain = sc.transient_argv(UPDATE_UNIT, COMMAND, log_path=LOG, description=DESCRIPTION)
    assert there == plain[:7] + ["--working-directory=/opt/app"] + plain[7:], there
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


def _foreign_transients_are_unsupported():
    for platform in FOREIGN:
        out = sc.run_transient(UPDATE_UNIT, COMMAND, log_path=LOG, description=DESCRIPTION,
                               platform=platform)
        assert out.ok is False and out.message.startswith("unsupported"), out
        st = sc.transient_status(UPDATE_UNIT + ".service", platform=platform)
        assert st.error.startswith("unsupported") and not st.loaded, st


def t91_off_linux_or_without_systemd_run_nothing_runs():
    if WINDOWS:                         # no `sh` stand-in to see a call that must not come
        _foreign_transients_are_unsupported()
    else:
        with tm9_systemd_run() as logged:
            _foreign_transients_are_unsupported()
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
    if not HAVE_MANAGER:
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
    env, why = sc.manager_environment(platform=FOREIGN[0])
    assert env == {} and why.startswith("unsupported"), (env, why)
    with no_systemctl_on_path():
        env, why = sc.manager_environment(platform="linux")
        assert env == {} and "systemctl not found" in why, (env, why)
    if HAVE_SYSTEMCTL:                 # read only: the user manager's own environment
        env, why = sc.manager_environment()
        assert (why is None and isinstance(env, dict)) or (env == {} and why), (env, why)


# ---- Windows: the same interface against the real Task Scheduler --------------------------------
STAGE = None                    # the throwaway services (sf.Stage), made at the first WS case


def _stage():
    global STAGE
    if not WINDOWS:
        raise fx.Skip(sf.NOT_HERE)
    if STAGE is None:
        STAGE = sf.Stage()
    return STAGE


def _close_stage():
    if STAGE is not None:
        STAGE.close()


def _gone(pids, seconds=10):
    return sf.wait_for(lambda: not any(hostprocs.alive(p) for p in pids), seconds)


def _down(*units, seconds=10):
    """Wait until none of `units` is active (and no supervisor of one is left)."""
    return sf.wait_for(lambda: not any(sc.unit_facts(u).active or STAGE.state(u).live
                                       for u in units), seconds)


def ws1_start_at_login_is_the_tasks_logon_trigger():
    st = _stage()
    bal, dmn = st.register("ws1-bal", "sleep"), st.register("ws1-dmn", "sleep")
    with env(IGORLM_DAEMON_UNIT=dmn, IGORLM_BALANCER_UNIT=bal):
        at = sc.start_at_login()
        assert at.enabled and at.error is None, at
        assert [(u.unit, u.state) for u in at.units] == [(bal, "enabled"), (dmn, "enabled")], at
        off = sc.set_start_at_login(False)
        assert off.ok, off
        at = sc.start_at_login()
        assert not at.enabled and [u.state for u in at.units] == ["disabled"] * 2, at
        assert sc.set_enabled(bal, True).ok
        assert not sc.start_at_login().enabled, "on only when every unit is enabled"
        assert sc.set_start_at_login(True).ok and sc.start_at_login().enabled
        assert not sc.unit_facts(bal).active, "enable never starts a unit (never --now)"
    # EC-32: the second unit cannot be changed (its task is not installed), so the first,
    # already switched on, is switched back
    lone = st.register("ws1-lone", "sleep", at_logon=False)
    with env(IGORLM_DAEMON_UNIT=st.unit("ws1-absent"), IGORLM_BALANCER_UNIT=lone):
        current = sc.start_at_login()
        assert [u.state for u in current.units] == ["disabled", "not-found"], current
        out = sc.set_start_at_login(True, current)
        assert out.ok is False and "the units are as they were" in out.message, out
        assert sc.is_enabled(lone).state == "disabled", "changed back"


def ws2_start_facts_and_who_is_the_main_process():
    st = _stage()
    bal = st.register("ws2-bal", "sleep")
    dmn = st.unit("ws2-dmn")
    made = sf.hostservices.register(sf.hostservices.ServiceSpec(
        unit=dmn, argv=st.command("ws2-dmn", "managed", dmn), restart_sec=1.0,
        description="IgorLM test service ws2-dmn (safe to delete)"), service_dir=st.services)
    assert made.ok, made
    for unit in (bal, dmn):
        facts = sc.unit_facts(unit)
        assert facts.loaded and not facts.active and facts.error is None, facts
    before = time.time()
    for unit in (bal, dmn):                 # launch's order: the balancer first
        out = sc.start(unit)
        assert out.ok, out
    facts = sc.unit_facts(dmn)
    assert facts.loaded and facts.active and facts.state == "active", facts
    assert facts.exec_argv == st.command("ws2-dmn", "managed", dmn), facts.exec_argv
    assert before - 1 <= facts.started <= time.time(), facts
    inside = st.started("ws2-dmn")[0]
    assert facts.main_pid == inside["pid"], (facts, inside)
    assert inside["managed"] is True and inside["reason"] is None, \
        f"the unit's main process, asked from inside: {inside}"
    child = st.started("ws2-dmn-sub")[0]
    assert child["managed"] is False and f"not started by {dmn}" in child["reason"], \
        f"a child of the main process is not the main process: {child}"
    assert sc.managed_self(pid=facts.main_pid, unit=dmn) == sc.Managed(True, None)
    mine = sc.managed_self(unit=dmn)
    assert mine.managed is False and f"(pid {os.getpid()}) was not started by {dmn}" in \
        mine.reason, mine
    assert sc.managed_self(pid=facts.main_pid, unit=bal).managed is False, "another unit's"
    assert sc.start(dmn).ok and sc.unit_facts(dmn).main_pid == inside["pid"], "start: a no-op"
    assert sc.stop_units([dmn, bal]).ok and _down(dmn, bal)
    assert sc.managed_self(pid=inside["pid"], unit=dmn).managed is False


def ws3_restart_self_is_queued_and_replaces_the_whole_tree():
    st = _stage()
    dmn = st.register("ws3", "tree")
    assert sc.start(dmn).ok
    first = st.started("ws3")[0]
    st.started("ws3-sub"), st.started("ws3-loose")
    with env(IGORLM_DAEMON_UNIT=dmn):
        began = time.monotonic()
        out = sc.restart_self()
        assert out.ok and time.monotonic() - began < 2.0, "queued: it returns at once"
    second = st.started("ws3", 2)[1]
    assert _gone([first["pid"], first["child"], first["loose"]]), "the old tree is gone"
    assert sf.wait_for(lambda: sc.unit_facts(dmn).main_pid == second["pid"], 5)
    assert sc.unit_facts(dmn).started >= second["at"] - 2
    assert sc.stop_units([dmn]).ok and _down(dmn)
    assert _gone([second["pid"], second["child"], second["loose"]])


def ws4_stop_self_from_inside_the_daemon_unit_stops_the_balancer_too():
    st = _stage()
    bal = st.register("ws4-bal", "tree")
    dmn = st.unit("ws4-dmn")
    made = sf.hostservices.register(sf.hostservices.ServiceSpec(
        unit=dmn, argv=st.command("ws4-dmn", "selfstop", dmn, bal), restart_sec=1.0,
        description="IgorLM test service ws4-dmn (safe to delete)"), service_dir=st.services)
    assert made.ok and sc.start(bal).ok
    tree = st.started("ws4-bal")[0]
    st.started("ws4-bal-sub"), st.started("ws4-bal-loose")
    began = time.monotonic()
    sc.start(dmn)                           # it stops both units as soon as it runs
    inside = st.started("ws4-dmn")[0]
    assert _down(dmn, bal, seconds=6), (sc.unit_facts(bal), sc.unit_facts(dmn))
    took = time.monotonic() - began
    assert _gone([inside["pid"], tree["pid"], tree["child"], tree["loose"]]), "every process"
    said = st.events("ws4-dmn", "stopping")
    if said:                                # it may be ended before it can write this
        assert said[0]["ok"] is True, said
        assert said[0]["argv"] == ["igorlm-supervise", "stop", dmn[:-len(".service")]], \
            f"the last call is the own unit's: {said}"
    time.sleep(1.5)
    assert len(st.events("ws4-dmn", "start")) == 1, "a stopped unit is not restarted"
    print(f"  both units inactive {took:.1f} s after the daemon unit started")


def ws5_a_transient_run_outlives_the_unit_that_started_it():
    st = _stage()
    run = st.unit("ws5-run")[:-len(".service")]
    log = os.path.join(st.dir, "ws5-run.log")
    dmn = st.unit("ws5-dmn")
    made = sf.hostservices.register(sf.hostservices.ServiceSpec(
        unit=dmn, argv=st.command("ws5-dmn", "transient", run, log), restart_sec=60.0,
        description="IgorLM test service ws5-dmn (safe to delete)"), service_dir=st.services)
    assert made.ok and sc.start(dmn).ok
    caller = st.started("ws5-dmn")[0]
    assert caller["ok"] is True and "Running as unit" in caller["message"], caller
    assert "inside the caller's job" not in caller["message"], \
        f"the run left the daemon unit's job: {caller}"
    inner = st.started("ws5-dmn-run")[0]
    assert inner["extra"] == "from-the-caller", "env= reaches the run"
    for name in (run, run + ".service"):
        status = sc.transient_status(name)
        assert status.loaded and status.active and status.state == "active", status
        assert status.error is None and status.unit == name, status
    again = sc.run_transient(run, ["x"], log_path=log, description="twice")
    assert again.ok is False and "already runs" in again.message, again
    # a restart of the caller's unit, then its stop: the run is still there
    with env(IGORLM_DAEMON_UNIT=dmn):
        assert sc.restart_self().ok
    assert _gone([caller["pid"]]), "the daemon unit's own process was replaced"
    assert sc.stop_units([dmn]).ok and _down(dmn)
    assert hostprocs.alive(inner["pid"]) and sc.transient_status(run).active, \
        "the transient run is outside the unit that started it"
    with open(log, encoding="utf-8") as f:
        assert "standin ws5-dmn-run sleep says hello" in f.read(), "its output is in log_path"
    assert sc.stop_units([run]).ok
    assert _gone([inner["pid"]]) and sf.wait_for(lambda: not sc.transient_status(run).loaded)
    gone = sc.transient_status(run + ".service")
    assert (gone.loaded, gone.load_state, gone.active, gone.error) == \
        (False, "not-found", False, None), gone
    # from this process: a run that ends by itself; one that RuntimeMaxSec ends; a refusal
    short, short_log = st.unit("ws5-short")[:-8], os.path.join(st.dir, "ws5-short.log")
    out = sc.run_transient(short, [sys.executable, "-c", "import os; print(os.getcwd())"],
                           log_path=short_log, description="IgorLM test run", cwd=st.out)
    assert out.ok, out
    assert sf.wait_for(lambda: not sc.transient_status(short).loaded), sc.transient_status(short)
    with open(short_log, encoding="utf-8") as f:
        said = f.read().strip()
    assert os.path.normcase(os.path.realpath(said)) == \
        os.path.normcase(os.path.realpath(st.out)), \
        f"only the command writes to its log, and it ran in cwd: {said!r}"
    late = st.unit("ws5-late")[:-8]
    began = time.monotonic()
    out = sc.run_transient(late, st.command("ws5-late", "sleep"), log_path=short_log,
                           description="IgorLM test run", properties=("RuntimeMaxSec=1",))
    assert out.ok and sc.transient_status(late).active, out
    pid = st.started("ws5-late")[0]["pid"]
    assert _gone([pid], 8) and sf.wait_for(lambda: not sc.transient_status(late).loaded)
    assert time.monotonic() - began >= 1.0, "not before its limit"
    bad = sc.run_transient(st.unit("ws5-bad")[:-8], ["x"], log_path=short_log, description="",
                           properties=("MemoryMax=1G",))
    assert bad.ok is False and "MemoryMax=1G" in bad.message, bad
    missing = sc.run_transient(st.unit("ws5-none")[:-8], [os.path.join(st.dir, "no.exe")],
                               log_path=short_log, description="")
    assert missing.ok is False and "could not start" in missing.message, missing


def ws6_the_manager_environment_is_the_logon_environment():
    _stage()
    got, why = sc.manager_environment()
    assert why is None and {"SYSTEMROOT", "USERPROFILE"} <= {k.upper() for k in got}, why
    assert sc.unsupported_reason() is None


def ws7_a_daemon_run_by_a_virtual_environments_python():
    st = _stage()
    venv = st.venv_python()
    dmn = st.unit("ws7-dmn")
    made = sf.hostservices.register(sf.hostservices.ServiceSpec(
        unit=dmn, argv=st.command("ws7-dmn", "managed", dmn, python=venv), restart_sec=1.0,
        description="IgorLM test service ws7-dmn (safe to delete)"), service_dir=st.services)
    assert made.ok and sc.start(dmn).ok
    inside = st.started("ws7-dmn")[0]
    assert not hostprocs.same_exe(hostprocs.exe(inside["pid"]), venv), "behind a redirector"
    # A failure's LAST line is supervise.account(), written by the daemon itself at the
    # moment it asked: the recorded main pid, its own pid, whether the main is taken for a
    # redirector, the main's children, and its own line of parents with their programs.
    assert inside["managed"] is True, \
        ("the daemon, asked from inside its venv, was told it is not the unit's main "
         f"process: {inside['reason']}\n{inside['facts']}")
    main_pid = sc.unit_facts(dmn).main_pid
    assert main_pid == inside["pid"], \
        (f"unit_facts says MainPID {main_pid}; the daemon is {inside['pid']}\n"
         f"{inside['facts']}")
    child = st.started("ws7-dmn-sub")[0]
    assert child["managed"] is False, \
        f"a child of the daemon was told it is the main process\n{child['facts']}"
    assert sc.stop_units([dmn]).ok and _down(dmn)
    assert _gone([inside["pid"], inside["parent"], child["pid"], child["parent"]])
    fake, why = st.legacy_redirector()
    if fake is None:
        print(f"  (the older redirector's shape is not run here: {why})")
    else:
        old = st.unit("ws7-old")
        made = sf.hostservices.register(sf.hostservices.ServiceSpec(
            unit=old, argv=st.command("ws7-old", "managed", old, python=fake),
            restart_sec=1.0, description="IgorLM test service ws7-old (safe to delete)"),
            service_dir=st.services)
        assert made.ok and sc.start(old).ok
        inside = st.started("ws7-old")[0]
        assert hostprocs.same_exe(hostprocs.exe(inside["parent"]), fake), "behind it"
        assert inside["managed"] is True, \
            ("a daemon behind the older redirector was told it is not the unit's main "
             f"process: {inside['reason']}\n{inside['facts']}")
        assert sc.unit_facts(old).main_pid == inside["pid"], \
            f"unit_facts says MainPID {sc.unit_facts(old).main_pid}\n{inside['facts']}"
        assert st.started("ws7-old-sub")[0]["managed"] is False
        assert sc.stop_units([old]).ok and _down(old)
    run = st.unit("ws7-run")[:-len(".service")]
    caller_unit = st.unit("ws7-caller")
    made = sf.hostservices.register(sf.hostservices.ServiceSpec(
        unit=caller_unit, restart_sec=60.0, description="IgorLM test service (safe to delete)",
        argv=st.command("ws7-caller", "transient", run, os.path.join(st.dir, "ws7-run.log"),
                        python=venv)), service_dir=st.services)
    assert made.ok and sc.start(caller_unit).ok
    began = time.monotonic()
    caller = st.started("ws7-caller")[0]
    assert caller["ok"] is True and "inside the caller's job" not in caller["message"], caller
    assert time.monotonic() - began < 10, "run_transient saw its run start, and said so"
    inner = st.started("ws7-caller-run")[0]
    assert sc.transient_status(run).active
    assert sc.stop_units([caller_unit]).ok and _down(caller_unit)
    assert hostprocs.alive(inner["pid"]) and sc.transient_status(run).active
    assert sc.stop_units([run]).ok and _gone([inner["pid"], inner["parent"]])
    assert sf.wait_for(lambda: not sc.transient_status(run).loaded)


def ws8_a_crash_is_restarted_and_exit_2_is_not():
    st = _stage()
    crash = st.register("ws8-crash", "exit", 1, 0.2, restart_sec=1.0,
                        restart_prevent_exit_status=(2,))
    assert sc.start(crash).ok
    starts = st.started("ws8-crash", 3)
    gaps = [b["at"] - a["at"] for a, b in zip(starts, starts[1:])]
    assert all(1.1 <= g <= 5.0 for g in gaps), f"RestartSec=1 after a 0.2 s run: {gaps}"
    seen = set()
    sf.wait_for(lambda: seen.add(sc.unit_facts(crash).state) or
                {"active", "activating"} <= seen, 8)
    assert {"active", "activating"} <= seen, seen
    assert sc.unit_facts(crash).active, "running or about to: the unit is active either way"
    assert sc.stop_units([crash]).ok and _down(crash)
    count = len(st.events("ws8-crash", "start"))
    time.sleep(2.0)
    assert len(st.events("ws8-crash", "start")) == count, "stopped: not restarted any more"
    assert sc.unit_facts(crash).state == "inactive", sc.unit_facts(crash)
    refused = st.register("ws8-two", "exit", 2, 0.2, restart_sec=0.5,
                          restart_prevent_exit_status=(2,))
    assert sc.start(refused).ok
    assert sf.wait_for(lambda: sc.unit_facts(refused).state == "failed", 10), \
        sc.unit_facts(refused)
    time.sleep(1.5)
    facts = sc.unit_facts(refused)
    assert not facts.active and facts.main_pid is None and facts.loaded, facts
    assert len(st.events("ws8-two", "start")) == 1, "exit 2 is never restarted"
    assert not st.state(refused).live, "nothing of the unit is left running"
    assert sc.start(refused).ok, "a start runs it again, once"
    assert sf.wait_for(lambda: len(st.events("ws8-two", "start")) == 2, 10)
    assert sf.wait_for(lambda: sc.unit_facts(refused).state == "failed", 10)


TESTS = [t24_managed_self_is_false_for_a_process_systemd_did_not_start,
         the_manager_is_this_hosts_or_none,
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
         the_manager_environment_off_linux_or_without_systemctl_is_a_reason,
         ws1_start_at_login_is_the_tasks_logon_trigger,
         ws2_start_facts_and_who_is_the_main_process,
         ws3_restart_self_is_queued_and_replaces_the_whole_tree,
         ws4_stop_self_from_inside_the_daemon_unit_stops_the_balancer_too,
         ws5_a_transient_run_outlives_the_unit_that_started_it,
         ws6_the_manager_environment_is_the_logon_environment,
         ws7_a_daemon_run_by_a_virtual_environments_python,
         ws8_a_crash_is_restarted_and_exit_2_is_not]

if __name__ == "__main__":
    fx.run(TESTS, cleanup=[_close_stage])
