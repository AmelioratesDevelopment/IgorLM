#!/usr/bin/env python3
"""Tests for igorlm/release/service_ops.py: the restart seam over service_control (systemd on
Linux, Task Scheduler on Windows) and the manual one (feature_release_updates FR-18; Task 2.8).

  * T-31  under systemd the ServiceOps builds exactly the argvs service_control runs today
          (stop: balancer then daemon, queued; start: balancer then daemon; the detached job:
          a transient unit), honouring IGORLM_DAEMON_UNIT / IGORLM_BALANCER_UNIT;
          IGORLM_SKIP_SERVICES=1 selects the manual implementation, and so does a platform
          with no service manager this host can drive; on a Windows host the same class is
          selected, named for Task Scheduler;
  * (Windows only, real Task Scheduler; tests/service_fixture.py) stop_all() stops both
    units and returns only when both are down with every process they started;
    start_all() starts both; run_detached() starts a job that job_status() reads, outside
    both units;
  * refresh runs the TARGET tree's own installer with --refresh (what starts it on this
    system: install.sh, or the install.cmd beside it on Windows; a real script in a temporary
    tree) through the stable root, and a failing installer is an OpsError carrying its output;
    the installer of another system's install is never started from here;
  * the manual implementation stops and starts nothing, and refuses to run a detached job
    (there is no second spawn path: run_detached is ServiceBackend's, cross-platform 4.1/4.2).

No systemctl is run: only argvs are compared, and the refresh runs a real script in a temporary
tree. The Windows case runs real throwaway tasks named IgorLM-test-..., removed at the end.

Run: python3 tests/test_release_service_ops.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
import service_fixture as sf  # noqa: E402
from release_fixture import ROOT  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm import service_control as sc  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import links as hostlinks  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.release import service_ops  # noqa: E402

STAGE = None                    # the Windows case's throwaway services (sf.Stage)


def _close_stage():
    if STAGE is not None:
        STAGE.close()


def t31_the_systemd_ops_build_todays_argvs():
    saved = {k: os.environ.pop(k, None) for k in ("IGORLM_DAEMON_UNIT",
                                                  "IGORLM_BALANCER_UNIT")}
    try:
        ops = service_ops.UnitOps(platform="linux")
        assert ops.name == "systemd" and ops.manages_services, ops.name
        assert service_ops.SystemdOps is service_ops.UnitOps, "the older name still works"
        assert ops.stop_argvs() == [
            ["systemctl", "--user", "--no-block", "stop", "igorlm-balancer.service"],
            ["systemctl", "--user", "--no-block", "stop", "igorlm.service"]], ops.stop_argvs()
        assert ops.start_argvs() == [["systemctl", "--user", "start", "igorlm-balancer.service"],
                                     ["systemctl", "--user", "start", "igorlm.service"]]
        argv = ops.detached_argv("igorlm-update-20261123-120000", ["python3", "-m", "x"],
                                 "/s/update.log")
        assert argv == ["systemd-run", "--user", "--unit=igorlm-update-20261123-120000",
                        "--collect", "--description=IgorLM release update",
                        "--property=StandardOutput=append:/s/update.log",
                        "--property=StandardError=append:/s/update.log",
                        f"--property=RuntimeMaxSec={service_ops.JOB_LIMIT_S}",
                        "--", "python3", "-m", "x"], argv
        os.environ["IGORLM_DAEMON_UNIT"] = "t-daemon.service"
        os.environ["IGORLM_BALANCER_UNIT"] = "t-bal.service"
        assert [a[-1] for a in ops.stop_argvs()] == ["t-bal.service", "t-daemon.service"]
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def t31_skip_services_selects_manual():
    assert isinstance(service_ops.select({"IGORLM_SKIP_SERVICES": "1"}, "linux"),
                      service_ops.ManualOps)
    assert isinstance(service_ops.select({}, "linux"), service_ops.UnitOps)
    assert service_ops.select({}, "linux").name == "systemd"
    mac = service_ops.select({}, "darwin")
    assert isinstance(mac, service_ops.ManualOps) and not mac.manages_services
    windows = service_ops.select({}, "win32")
    if WINDOWS:                     # this host has Task Scheduler: its services are driven
        assert isinstance(windows, service_ops.UnitOps) and windows.manages_services
        assert windows.name == "task-scheduler", windows.name
        assert isinstance(service_ops.select({}), service_ops.UnitOps)
        assert isinstance(service_ops.select({"IGORLM_SKIP_SERVICES": "1"}, "win32"),
                          service_ops.ManualOps)
    else:                           # Windows named from another host: nothing to drive
        assert isinstance(windows, service_ops.ManualOps) and not windows.manages_services


# A stand-in for a tree's installer launcher, in the two forms a system starts: it records
# how it was started, or refuses as an installer that does not know --refresh does.
RECORDS = {False: '#!/bin/sh\necho "$0 $*" > "$(dirname "$0")/ran.txt"\n',
           True: '@echo %~f0 %*> "%~dp0ran.txt"\r\n'}
REFUSES = {False: "#!/bin/sh\necho 'unknown flag: --refresh'\nexit 1\n",
           True: "@echo unknown flag: --refresh\r\n@exit /b 1\r\n"}


def _tree(tmp: str, script: str) -> str:
    """A tree whose installer launcher (service_ops.installer_path) is `script`."""
    root = os.path.join(tmp, "versions", "0.9.4")
    os.makedirs(root)
    path = service_ops.installer_path(root)
    with open(path, "w", newline="") as f:
        f.write(script)
    os.chmod(path, 0o755)
    return root


def t_refresh_runs_the_trees_own_installer():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.realpath(tmp)
        root = _tree(tmp, RECORDS[WINDOWS])
        stable = os.path.join(tmp, "current")
        hostlinks.directory(root, stable)
        launcher = service_ops.installer_path(stable)
        assert os.path.dirname(launcher) == stable and os.path.isfile(launcher), launcher
        assert service_ops.refresh_argv(stable) == [launcher, "--refresh"]
        assert service_ops.refresh_argv(stable, force=True) == [launcher, "--refresh", "--force"]
        service_ops.ManualOps().refresh(stable)
        with open(os.path.join(root, "ran.txt")) as f:
            assert f.read().strip() == f"{launcher} --refresh", "run through the stable root"
        bad = _tree(os.path.join(tmp, "b"), REFUSES[WINDOWS])
        try:
            service_ops.ManualOps().refresh(bad)
        except service_ops.OpsError as e:
            assert "unknown flag: --refresh" in str(e) and "exit 1" in str(e), str(e)
        else:
            raise AssertionError("a failing installer was not an OpsError")
        try:
            service_ops.ManualOps().refresh(os.path.join(tmp, "absent"))
        except service_ops.OpsError as e:
            assert os.path.basename(launcher) in str(e), str(e)
        else:
            raise AssertionError("a missing installer was not an OpsError")
        other = "linux" if WINDOWS else "win32"       # another system's install
        try:
            service_ops.refresh_tree(stable, platform=other)
        except service_ops.OpsError as e:
            assert other in str(e) and "cannot be run from this host" in str(e), str(e)
        else:
            raise AssertionError("another system's installer was started from this host")
        os.remove(os.path.join(root, "ran.txt"))
        service_ops.refresh_tree(stable, force=True, platform=sys.platform)
        with open(os.path.join(root, "ran.txt")) as f:
            assert f.read().strip() == f"{launcher} --refresh --force"
        hostlinks.remove(stable)


def t_manual_stops_and_starts_nothing():
    ops = service_ops.ManualOps()
    ops.stop_all()
    ops.start_all()
    assert ops.manages_services is False and "restart" in ops.note
    try:
        ops.run_detached(["python3", "-c", "pass"], "igorlm-update-x")
    except service_ops.OpsError as e:
        assert "terminal" in str(e), str(e)
    else:
        raise AssertionError("manual ops spawned a job")
    assert ops.job_status("igorlm-update-x").error == "no service manager"


def t_windows_the_seam_stops_starts_and_detaches_real_units():
    global STAGE
    if not WINDOWS:
        raise fx.Skip(sf.NOT_HERE)
    STAGE = st = STAGE or sf.Stage()
    bal, dmn = st.register("ops-bal", "tree"), st.register("ops-dmn", "tree")
    saved = {k: os.environ.get(k) for k in ("IGORLM_DAEMON_UNIT", "IGORLM_BALANCER_UNIT")}
    os.environ["IGORLM_DAEMON_UNIT"], os.environ["IGORLM_BALANCER_UNIT"] = dmn, bal
    try:
        ops = service_ops.select({})
        assert ops.name == "task-scheduler" and ops.units() == (bal, dmn), ops.units()
        ops.log_path = os.path.join(st.dir, "ops-job.log")
        ops.start_all()
        firsts = [st.started("ops-bal")[0], st.started("ops-dmn")[0]]
        for tag in ("ops-bal-sub", "ops-bal-loose", "ops-dmn-sub", "ops-dmn-loose"):
            st.started(tag)
        assert sc.unit_facts(bal).active and sc.unit_facts(dmn).active
        job = st.unit("ops-job")[:-len(".service")]
        assert ops.run_detached(st.command("ops-job", "sleep"), job) == job
        run = st.started("ops-job")[0]
        assert ops.job_status(job).active and ops.job_status(job).loaded
        ops.stop_all()                      # returns only when both units are down
        assert not sc.unit_facts(bal).active and not sc.unit_facts(dmn).active
        pids = [p for f in firsts for p in (f["pid"], f["child"], f["loose"])]
        assert sf.wait_for(lambda: not any(hostprocs.alive(p) for p in pids), 5), \
            "stop_all ends every process of both units"
        assert hostprocs.alive(run["pid"]) and ops.job_status(job).active, \
            "the detached job is outside the units stop_all stops"
        ops.start_all()
        assert len(st.started("ops-bal", 2)) == 2 and len(st.started("ops-dmn", 2)) == 2
        ops.stop_all()
        assert sc.stop_units([job]).ok
        assert sf.wait_for(lambda: not ops.job_status(job).loaded, 10)
        try:
            ops.run_detached([os.path.join(st.dir, "no.exe")], st.unit("ops-bad")[:-8])
        except service_ops.OpsError as e:
            assert "starting the update job failed" in str(e), str(e)
        else:
            raise AssertionError("a job that cannot start was reported started")
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


if __name__ == "__main__":
    fx.run([t31_the_systemd_ops_build_todays_argvs, t31_skip_services_selects_manual,
            t_refresh_runs_the_trees_own_installer, t_manual_stops_and_starts_nothing,
            t_windows_the_seam_stops_starts_and_detaches_real_units], cleanup=[_close_stage])
