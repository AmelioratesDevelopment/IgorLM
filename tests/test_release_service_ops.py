#!/usr/bin/env python3
"""Tests for igorlm/release/service_ops.py: the restart seam's Linux implementation and the
manual one (feature_release_updates FR-18; Task 2.8).

  * T-31  the systemd ServiceOps builds exactly the argvs service_control runs today (stop:
          balancer then daemon, queued; start: balancer then daemon; the detached job: a
          transient unit), honouring IGORLM_DAEMON_UNIT / IGORLM_BALANCER_UNIT; and
          IGORLM_SKIP_SERVICES=1 selects the manual implementation;
  * refresh runs the TARGET tree's own `install.sh --refresh` (a real script in a temporary
    tree) through the stable root, and a failing installer is an OpsError carrying its output;
  * the manual implementation stops and starts nothing, and refuses to run a detached job
    (there is no second spawn path: run_detached is ServiceBackend's, cross-platform 4.1/4.2).

No systemctl is run: only argvs are compared, and the refresh runs a real script in a temporary
tree.

Run: python3 tests/test_release_service_ops.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_fixture import ROOT  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm.release import service_ops  # noqa: E402


def t31_the_systemd_ops_build_todays_argvs():
    saved = {k: os.environ.pop(k, None) for k in ("IGORLM_DAEMON_UNIT",
                                                  "IGORLM_BALANCER_UNIT")}
    try:
        ops = service_ops.SystemdOps()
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
    assert isinstance(service_ops.select({}, "linux"), service_ops.SystemdOps)
    manual = service_ops.select({}, "win32")
    assert isinstance(manual, service_ops.ManualOps) and not manual.manages_services


def _tree(tmp: str, script: str) -> str:
    root = os.path.join(tmp, "versions", "0.9.4")
    os.makedirs(root)
    path = os.path.join(root, "install.sh")
    with open(path, "w") as f:
        f.write(script)
    os.chmod(path, 0o755)
    return root


def t_refresh_runs_the_trees_own_installer():
    if os.name == "nt":
        raise fx.Skip("install.sh is the POSIX installer")
    with tempfile.TemporaryDirectory() as tmp:
        root = _tree(tmp, '#!/bin/sh\necho "$0 $*" > "$(dirname "$0")/ran.txt"\n')
        stable = os.path.join(tmp, "current")
        os.symlink(root, stable)
        service_ops.ManualOps().refresh(stable)
        with open(os.path.join(root, "ran.txt")) as f:
            assert f.read() == f"{stable}/install.sh --refresh\n"
        bad = _tree(os.path.join(tmp, "b"), "#!/bin/sh\necho 'unknown flag: --refresh'\nexit 1\n")
        try:
            service_ops.ManualOps().refresh(bad)
        except service_ops.OpsError as e:
            assert "unknown flag: --refresh" in str(e) and "exit 1" in str(e), str(e)
        else:
            raise AssertionError("a failing installer was not an OpsError")
        try:
            service_ops.ManualOps().refresh(os.path.join(tmp, "absent"))
        except service_ops.OpsError as e:
            assert "install.sh" in str(e), str(e)
        else:
            raise AssertionError("a missing installer was not an OpsError")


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


if __name__ == "__main__":
    fx.run([t31_the_systemd_ops_build_todays_argvs, t31_skip_services_selects_manual,
            t_refresh_runs_the_trees_own_installer, t_manual_stops_and_starts_nothing])
