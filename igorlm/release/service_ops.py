"""The restart seam of the activate transaction (feature_release_updates FR-18; Task 2.8).

    stop_all()          stop the balancer, then the daemon, and wait until they are down
    start_all()         start the balancer, then the daemon
    refresh(root)       run the TARGET tree's installer through the stable root, so
                        registrations are refreshed by the version about to run
    run_detached(argv, name)  start the updater outside the services' process tree (a handle
                        back): service_control.run_transient(), on Linux and on Windows
    job_status(handle)  how that detached job is doing

UnitOps wraps igorlm.service_control, which is one interface over the host's service manager:
systemd user units on Linux (the same argvs it runs today: stop queued with --no-block, then
waited for; start; a transient unit for the detached job) and per-user Task Scheduler tasks
on Windows (igorlm/hostos/services.py: the same stop, wait, start and detached run). ManualOps
is for hosts with no service manager this code drives (IGORLM_SKIP_SERVICES=1, as
do_uninstall honours; and macOS): it only refreshes, and the user restarts.

`refresh` runs the installer of the tree at `root` with --refresh (Task 3.1): units rewritten
and daemon-reloaded, the igorlmctl link, desktop entry, report timer, install pointer and hooks,
all naming the stable root; nothing is started (start_all does that). A migration's rehome adds
--force. The installer is ONE program for Linux and Windows (igorlm/installer.py); what is run
is the tree's own launcher of it (install.sh; on Windows install.cmd beside it,
igorlm.hostos.launchers), so an older tree whose install.sh is still the whole installer is
refreshed the same way.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from typing import Protocol

from igorlm import service_control as sc
from igorlm.hostos import launchers
from igorlm.release.channel import without_secrets

SKIP_ENV = "IGORLM_SKIP_SERVICES"
STOP_WAIT_S, STOP_POLL_S = 60.0, 0.5
REFRESH_TIMEOUT_S = 600.0
JOB_LIMIT_S = 1800                   # a detached update that hangs is ended by systemd
JOB_DESCRIPTION = "IgorLM release update"
INSTALLER = "install.sh"
REFRESH_FLAG = "--refresh"
FORCE_FLAG = "--force"
OUTPUT_TAIL = 2000
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


class OpsError(Exception):
    """A service operation failed; the message says which and why."""


class ServiceOps(Protocol):
    """What the activate transaction needs from the host's service manager."""

    name: str
    manages_services: bool
    note: str

    def stop_all(self) -> None: ...

    def start_all(self) -> None: ...

    def refresh(self, root: str) -> None: ...

    def run_detached(self, argv: Sequence[str], name: str) -> str: ...

    def job_status(self, handle: str) -> sc.TransientStatus: ...


def installer_path(root: str) -> str:
    """The file that starts the installer of the tree at `root` on this system: install.sh,
    or the install.cmd beside it where a script starts by its extension. It is also the name
    every message about a tree's installer shows, so the command a person is told to run is
    one that exists where they read it."""
    return launchers.script(os.path.join(root, INSTALLER))


def refresh_argv(root: str, force: bool = False) -> list[str]:
    """The installer call that refreshes registrations from the tree at `root`; `force`
    takes over registrations another root owns (a migration's rehome)."""
    return [installer_path(root), REFRESH_FLAG, *([FORCE_FLAG] if force else [])]


def _installer_argv(root: str, force: bool, platform: str | None) -> list[str]:
    """refresh_argv() once the installer can run here; OpsError when it cannot: the tree has
    none, or `platform` names a system that is not this host's (its installer is started
    there, not from here)."""
    if platform is not None and sc.manager(platform) != sc.manager():
        raise OpsError(f"the installer of a {platform} install cannot be run from this host")
    argv = refresh_argv(root, force)
    if not os.path.isfile(argv[0]):
        raise OpsError(f"{argv[0]} does not exist; cannot refresh the registrations")
    return argv


def refresh_tree(root: str, *, force: bool = False, env: Mapping[str, str] | None = None,
                 platform: str | None = None) -> None:
    """Run the tree's installer with --refresh [--force]; OpsError with its output when it
    fails. `env` defaults to this process's environment; the release token is taken out of
    either (without_secrets), so an installer never sees it."""
    argv = _installer_argv(root, force, platform)
    clean = without_secrets(os.environ if env is None else env)
    try:
        p = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=REFRESH_TIMEOUT_S,
                           stdin=subprocess.DEVNULL, check=False, env=clean)
    except subprocess.TimeoutExpired as e:
        raise OpsError(f"{os.path.basename(argv[0])} {REFRESH_FLAG} took longer than "
                       f"{REFRESH_TIMEOUT_S:g} s") from e
    except OSError as e:
        raise OpsError(f"cannot run {argv[0]}: {e.strerror or e}") from e
    if p.returncode != 0:
        raise OpsError(f"{' '.join(argv[1:])} failed (exit {p.returncode}): "
                       f"{installer_failure((p.stdout or '') + (p.stderr or ''))}")


def installer_failure(output: str) -> str:
    """What an installer run says went wrong: its ✗ lines (colour codes removed), else the end
    of its output."""
    plain = _ANSI.sub("", output)
    bad = [line.strip().lstrip("✗").strip() for line in plain.splitlines() if "✗" in line]
    return "; ".join(bad)[:OUTPUT_TAIL] if bad else plain.strip()[-OUTPUT_TAIL:]


def _refresh(root: str, platform: str | None = None,
             env: Mapping[str, str] | None = None) -> None:
    """The activate transaction's refresh: refresh_tree(root) without --force (a collision
    with another root fails the refresh, and the transaction rolls back)."""
    refresh_tree(root, platform=platform, env=env)


class ManualOps:
    """No service manager driven here: refresh only; the user restarts IgorLM."""

    name = "manual"
    manages_services = False
    note = "no service manager is driven here: restart IgorLM yourself to run the new version"

    def __init__(self, env: Mapping[str, str] | None = None) -> None:
        """`env`: the environment the installer refresh runs in (its HOME decides whose units,
        links and settings.json it writes; the suites pass a scratch HOME); None: this
        process's. The release tokens are taken out of either."""
        self._env = env

    def stop_all(self) -> None:
        """Nothing to stop."""

    def start_all(self) -> None:
        """Nothing to start."""

    def refresh(self, root: str) -> None:
        """Run the installer of the tree at `root` with --refresh."""
        _refresh(root, env=self._env)

    def run_detached(self, argv: Sequence[str], name: str) -> str:
        """No detached-job mechanism here: refused (run the command in a terminal instead)."""
        raise OpsError(f"no service manager to run {name} detached; run "
                       "`python -m igorlm.release update` in a terminal")

    def job_status(self, handle: str) -> sc.TransientStatus:
        """Nothing was ever started here."""
        return sc.TransientStatus(unit=handle, error="no service manager")


class UnitOps:
    """IgorLM's units through igorlm.service_control, under whichever service manager this
    host has: systemd (Linux) or Task Scheduler (Windows)."""

    manages_services = True
    note = ""

    def __init__(self, log_path: str | None = None, platform: str | None = None) -> None:
        """`log_path`: where a detached job's output is appended (default: the state dir's
        update.log, as update_job uses). `platform`: a sys.platform value (default: this
        interpreter's); `name` is its service manager ("systemd", "task-scheduler")."""
        self.name = sc.manager(platform) or "systemd"
        self.log_path = log_path or os.path.join(os.path.expanduser("~"), ".local", "state",
                                                 "igorlm", "update.log")

    @staticmethod
    def units() -> tuple[str, str]:
        """Balancer first, daemon last (service_control.stop_self_units)."""
        return sc.stop_self_units()

    def stop_argvs(self) -> list[list[str]]:
        """The argvs stop_all runs under systemd (queued stops, the daemon's last)."""
        return sc.stop_units_argvs(self.units())

    def start_argvs(self) -> list[list[str]]:
        """The argvs start_all runs under systemd, balancer first."""
        return [sc.start_argv(u) for u in self.units()]

    @staticmethod
    def detached_argv(unit: str, argv: Sequence[str], log_path: str) -> list[str]:
        """The argv run_detached runs under systemd: `argv` in the transient unit `unit`."""
        return sc.transient_argv(unit, list(argv), log_path=log_path,
                                 description=JOB_DESCRIPTION,
                                 properties=(f"RuntimeMaxSec={JOB_LIMIT_S}",))

    def stop_all(self) -> None:
        """Queue both stops, then wait until neither unit is active."""
        out = sc.stop_units(self.units())
        if not out.ok:
            raise OpsError(f"stopping IgorLM failed: {out.message}")
        deadline = time.monotonic() + STOP_WAIT_S
        while True:
            active = [u for u in self.units() if sc.unit_facts(u).active]
            if not active:
                return
            if time.monotonic() >= deadline:
                raise OpsError(f"{', '.join(active)} still running {STOP_WAIT_S:g} s after stop")
            time.sleep(STOP_POLL_S)

    def start_all(self) -> None:
        """Start the balancer, then the daemon."""
        for unit in self.units():
            out = sc.start(unit)
            if not out.ok:
                raise OpsError(f"starting {unit} failed: {out.message}")

    def refresh(self, root: str) -> None:
        """Run the installer of the tree at `root` with --refresh."""
        _refresh(root)

    def run_detached(self, argv: Sequence[str], name: str) -> str:
        """Start `argv` in the transient unit `name`, outside the services' cgroups (their
        Job Objects on Windows), its output appended to `log_path`; the unit name is the
        handle."""
        out = sc.run_transient(name, list(argv), log_path=self.log_path,
                               description=JOB_DESCRIPTION,
                               properties=(f"RuntimeMaxSec={JOB_LIMIT_S}",))
        if not out.ok:
            raise OpsError(f"starting the update job failed: {out.message}")
        return name

    @staticmethod
    def job_status(handle: str) -> sc.TransientStatus:
        """The detached job's status (service_control.transient_status)."""
        return sc.transient_status(handle)


SystemdOps = UnitOps             # the name the Linux-only code gave it


def select(env: Mapping[str, str] | None = None, platform: str | None = None) -> ServiceOps:
    """UnitOps where service_control has a service manager to drive (systemd on Linux, Task
    Scheduler on a Windows host); ManualOps when IGORLM_SKIP_SERVICES=1 or where it has none
    (service_control.manager(): macOS, or a platform that is not this host's)."""
    env = os.environ if env is None else env
    if env.get(SKIP_ENV) == "1" or sc.manager(platform) is None:
        return ManualOps()
    return UnitOps(platform=platform)
