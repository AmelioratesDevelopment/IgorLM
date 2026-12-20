"""The one place that knows systemd (feature_dashboard NFR-5), and the one interface to
IgorLM's services on every system.

Every module asks this one about IgorLM's user units. Two service managers are behind it,
with one contract:

  Linux     systemd's user manager, through the `systemctl --user` and `systemd-run --user`
            calls below. This file is the only one that may name systemctl.
  Windows   per-user Task Scheduler tasks, through igorlm/hostos/services.py: the unit
            `igorlm.service` is the task `igorlm`, whose action runs a supervisor
            (igorlm/hostos/supervise.py) that keeps the unit file's promises (Restart=always,
            RestartSec, RestartPreventExitStatus, the control-group stop, the log).

Which of the two a platform has is igorlm.hostos.services.manager()'s answer, so no function
here tests the operating system itself. Each function's description below gives the systemd
call; "On Windows" at the end of this text gives what the same function does there. Stdlib
only, and it imports on every OS: where neither manager can be driven (another system, no
`systemctl` or no `schtasks.exe` on PATH) each function answers with a reason that starts
"unsupported" or names the missing tool, and runs nothing.

  unit_facts(unit)    what `systemctl --user show` says: loaded, active, ExecStart's argv,
                      MainPID and when the unit last entered active (the launcher's facts)
  managed_self()      whether this process is the daemon unit's MainPID, with the reason when
                      not (Phase 2's restart route refuses a daemon systemd did not start)
  restart_self()      `systemctl --user --no-block restart <daemon unit>`: queued, so the caller
                      can still answer before systemd stops it. A SIGTERM exit of that
                      systemctl is "queued" too: see "The caller inside its own unit" below
  start(unit)         `systemctl --user start <unit>` (the launcher, for a unit that is down)
  is_enabled(unit)    `systemctl --user is-enabled <unit>`: whether the unit starts at login
  set_enabled(unit, on)
                      `systemctl --user enable|disable <unit>`, never --now: the unit's
                      start-at-login link only, so the running daemon is never stopped
  start_at_login()    is_enabled() of login_units() (the balancer, then the daemon): Home's
                      "Start IgorLM at login" switch (feature_dashboard FR-23)
  set_start_at_login(on)
                      set_enabled() on each of login_units(); when one fails, the units it had
                      already changed are changed back, so a failure leaves the state as it was
                      (EC-32)
  stop_units(units)   one `systemctl --user --no-block stop <unit>` per unit, the daemon's own
                      unit last
  stop_self()         stop_units() of the balancer, then the daemon (Stop IgorLM, FR-30)
  run_transient(unit, command)
                      `systemd-run --user --unit=<unit> --collect ... -- <command>`: the command
                      runs in a transient user unit of its own, OUTSIDE the caller's cgroup, so
                      a stop or restart of the caller's unit never reaches it (Home's Update
                      button, feature_dashboard Phase 9 FR-51: `igorlmctl update` restarts
                      igorlm.service, which would kill a child of the daemon mid-install)
  manager_environment()
                      `systemctl --user show-environment` (read only): the environment the user
                      manager gives its units, where a desktop session's SSH agent is found
  transient_status(unit)
                      `systemctl --user show <unit> -p LoadState -p ActiveState -p Result
                      -p ExecMainStatus` (read only): whether it still runs, and how it ended
  run_transient(unit, command, collect=False)
                      the same without --collect: the unit is KEPT once it has ended, so
                      that kept_properties() can still say how (LM Studio's launch: an app
                      that dies a second after its start must be readable). An earlier ended
                      run of that name is cleared first (`systemctl --user reset-failed`).
                      log_path=None leaves its output with the manager (the journal)
  kept_properties(unit)
                      `systemctl --user show -p LoadState,ActiveState,SubState,Result,
                      ExecMainCode,ExecMainStatus <unit>` (read only) as a dict; {} when the
                      manager did not answer
  show_environment()  manager_environment()'s raw form: (exit code, NAME=VALUE text)
  start_text(unit), transient_text(unit), log_text(unit)
                      how start(), a kept transient run and its log read in a journal line
                      or in doctor: the command on Linux, its equivalent on Windows

A caller that has a bounded command runner of its own (the daemon's launcher) passes it as
`run` to show_environment(), run_transient() and kept_properties(): `run(argv, timeout)`
returns (exit code, output) and never raises. The systemd calls then go through it; nothing
is run through it on Windows, where no command is needed.

The caller inside its own unit (bug_daemon_slow_stop H1): the daemon runs systemctl as its child,
so that systemctl is in igorlm.service's cgroup. Once systemd has answered the daemon unit's
StopUnit (or RestartUnit) it starts the job, and the job SIGTERMs every process in the cgroup,
systemctl included. Two rules follow. A call on the daemon's own unit is always the LAST call, in
a call of its own, because nothing after it is sure to be sent (one `stop igorlm.service
igorlm-balancer.service` never stopped the balancer). And a SIGTERM exit (-15) of that last
call means systemd took the job and is now stopping this process: it is reported as queued
(SELF_STOP_QUEUED), not as a failure. A -15 of any other call is a failure.

The unit names are igorlm.service and igorlm-balancer.service, or IGORLM_DAEMON_UNIT and
IGORLM_BALANCER_UNIT (the daemon already reads the latter), so a test can point every call at
a unit that does not exist.

On Windows (igorlm/hostos/services.py has the mechanism; the answers are the same):

  unit_facts(unit)    loaded: the task exists; active, MainPID and the start time: the
                      supervisor's state file; ExecStart's argv: the command the task's
                      supervisor runs
  managed_self()      this process is the main process the unit's live supervisor started,
                      or the interpreter that process runs when it is a virtual
                      environment's python.exe (read from the state file: no process is run)
  restart_self(), stop_units()
                      the supervisor's restart or stop event is set: queued, and the caller
                      can still answer. The stop ends every process of the unit (its Job
                      Object), as the cgroup stop does. No call is killed by its own stop, so
                      SELF_STOP_QUEUED never appears; the own unit is still stopped last
  start(unit)         `schtasks /Run`, then a wait until the supervisor reports the command
                      running; a unit that already runs is left alone
  is_enabled(), set_enabled()
                      the task's logon trigger; switching it registers the task again and
                      never touches the running service
  run_transient()     a supervisor of its own for the command, started outside the caller's
                      Job Object; transient_status() reads its state, and reads "not-found"
                      once it has ended, as a collected systemd unit does. Of `properties`
                      only RuntimeMaxSec is understood; any other is refused, not dropped.
                      With collect=False the supervisor leaves its last state behind, and
                      kept_properties() gives it in systemd's words (ExecMainCode 1 with the
                      exit code as ExecMainStatus; Result "signal" when the supervisor itself
                      was ended); with log_path=None the output goes to the unit's own log
                      under the service directory (log_text() names it)
  manager_environment()
                      the user's logon environment, which is what a task is started with
"""
import dataclasses
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable

from igorlm.hostos import services as hostservices

DAEMON_UNIT = "igorlm.service"
BALANCER_UNIT = "igorlm-balancer.service"
DAEMON_UNIT_ENV = "IGORLM_DAEMON_UNIT"
BALANCER_UNIT_ENV = "IGORLM_BALANCER_UNIT"
SYSTEMCTL = "systemctl"
SYSTEMD_RUN = "systemd-run"
SHOW_TIMEOUT_S = 10.0          # a read of a few properties
START_TIMEOUT_S = 60.0         # Type=simple units: start returns once the process is spawned
RESTART_TIMEOUT_S = 10.0       # --no-block: only queues the job
ENABLE_TIMEOUT_S = 30.0        # enable/disable: writes the unit's symlinks, then reloads
RUN_TIMEOUT_S = 30.0           # systemd-run returns once the transient unit has started
ENABLED = "enabled"            # the one is-enabled state that starts a unit at the next login
ACTIVE_STATES = frozenset({"active", "activating", "reloading"})
SHOW_PROPERTIES = ("LoadState", "ActiveState", "ExecStart", "ActiveEnterTimestampMonotonic",
                   "MainPID")
SELF_STOP_QUEUED = "queued; this process is being stopped"   # the own unit's call died by -15
TRANSIENT_PROPERTIES = ("LoadState", "ActiveState", "Result", "ExecMainStatus")
# A kept transient unit (run_transient(collect=False)), as kept_properties() reads it.
KEPT_PROPERTIES = "LoadState,ActiveState,SubState,Result,ExecMainCode,ExecMainStatus"
KEPT_SHOW_TIMEOUT_S = 5.0      # a read during a launch, under the launch lock
KEPT_RUN_TIMEOUT_S = 15.0      # systemd-run during a launch, under the launch lock
Runner = Callable[[list[str], float], tuple[int, str]]      # (argv, timeout) -> (rc, output)
# A transient unit still runs in these states: "deactivating" is its process being stopped.
TRANSIENT_RUNNING_STATES = ACTIVE_STATES | {"deactivating"}


@dataclasses.dataclass(frozen=True)
class UnitFacts:
    """One user unit as systemd reports it.

    Attributes:
        unit: The unit name.
        loaded: LoadState is "loaded" (False for a unit that is not installed).
        load_state: The raw LoadState ("not-found", "masked", ...; "" when unknown).
        active: ActiveState is active, activating or reloading.
        state: The raw ActiveState ("" when it could not be read).
        exec_argv: ExecStart's argv, () when unknown.
        started: Wall-clock seconds when the unit last entered active, or None.
        main_pid: The unit's MainPID, or None when it has none.
        error: Why the facts could not be read (unsupported platform, no systemctl, a failed
            call), else None.
    """
    unit: str
    loaded: bool = False
    load_state: str = ""
    active: bool = False
    state: str = ""
    exec_argv: tuple[str, ...] = ()
    started: float | None = None
    main_pid: int | None = None
    error: str | None = None


@dataclasses.dataclass(frozen=True)
class Managed:
    """Whether this process is the daemon unit's main process, and why not when it is not."""
    managed: bool
    reason: str | None


@dataclasses.dataclass(frozen=True)
class Outcome:
    """The result of a start or restart: ok, the argv that was (or would have been) run, and
    systemctl's message or the reason nothing ran."""
    ok: bool
    argv: tuple[str, ...]
    message: str


@dataclasses.dataclass(frozen=True)
class TransientStatus:
    """A transient unit (run_transient()) as systemd reports it.

    Attributes:
        unit: The unit name (with its .service suffix).
        loaded: LoadState is "loaded". An ended unit started with --collect is unloaded at
            once, so it reads "not-found": not loaded, not active.
        load_state: The raw LoadState ("" when unknown).
        active: Its process still runs (TRANSIENT_RUNNING_STATES).
        state: The raw ActiveState ("" when unknown).
        result: The raw Result ("success", "exit-code", "timeout", "signal", ...; "" when
            unknown).
        exit_status: ExecMainStatus, the main process's exit code, or None when unknown. Only
            meaningful once the unit is no longer active.
        error: Why the status could not be read, else None.
    """
    unit: str
    loaded: bool = False
    load_state: str = ""
    active: bool = False
    state: str = ""
    result: str = ""
    exit_status: int | None = None
    error: str | None = None


@dataclasses.dataclass(frozen=True)
class Enabled:
    """Whether one user unit starts at login, as `systemctl --user is-enabled` says.

    Attributes:
        unit: The unit name.
        state: is-enabled's word ("enabled", "disabled", "masked", "not-found", ...; "" when it
            could not be read).
        enabled: state is "enabled" ("enabled-runtime" ends with the session, so it is not).
        error: Why the state could not be read, else None.
    """
    unit: str
    state: str = ""
    enabled: bool = False
    error: str | None = None


@dataclasses.dataclass(frozen=True)
class AtLogin:
    """Whether IgorLM starts at login: on only when every one of its units is enabled.

    Attributes:
        units: Each unit's Enabled, in login_units() order.
        enabled: Every unit is enabled (False when any could not be read).
        error: The first unit's read error, else None.
    """
    units: tuple[Enabled, ...]
    enabled: bool
    error: str | None


def daemon_unit() -> str:
    """The daemon's unit name: IGORLM_DAEMON_UNIT, else igorlm.service."""
    return os.environ.get(DAEMON_UNIT_ENV) or DAEMON_UNIT


def balancer_unit() -> str:
    """The balancer's unit name: IGORLM_BALANCER_UNIT, else igorlm-balancer.service."""
    return os.environ.get(BALANCER_UNIT_ENV) or BALANCER_UNIT


def login_units() -> tuple[str, str]:
    """The units start at login covers: the balancer first, then the daemon (launch's order)."""
    return balancer_unit(), daemon_unit()


def _tasks(platform: str | None) -> bool:
    """Whether `platform`'s service manager is Task Scheduler, which igorlm/hostos/services.py
    drives. (systemd's calls are this module's own.)"""
    return hostservices.manager(platform) == hostservices.TASK_SCHEDULER


def _on_tasks(platform: str | None) -> bool:
    """Whether a call for `platform` goes to Task Scheduler: it is that platform's manager
    and it can be driven from this host. When it is the manager but cannot be driven, the
    caller's own unsupported_reason() check answers."""
    return _tasks(platform) and hostservices.unsupported_reason(platform) is None


def manager(platform: str | None = None) -> str | None:
    """The service manager IgorLM's units run under here: "systemd" on Linux (whether or not
    systemctl answers right now), "task-scheduler" on a Windows host that has it, and None
    where this code drives none (another system, or Windows named from a host that is not
    Windows).

    Args:
        platform: A sys.platform value; defaults to this interpreter's.
    """
    kind = hostservices.manager(platform)
    if kind == hostservices.TASK_SCHEDULER and not _on_tasks(platform):
        return None
    return kind


def unsupported_reason(platform: str | None = None) -> str | None:
    """Why this host cannot control IgorLM's units, or None when it can.

    Args:
        platform: A sys.platform value; defaults to this interpreter's.
    """
    platform = sys.platform if platform is None else platform
    if _tasks(platform):
        return hostservices.unsupported_reason(platform)
    if hostservices.manager(platform) != hostservices.SYSTEMD:
        return ("unsupported: service control needs systemd (Linux) or Task Scheduler "
                f"(Windows), and this is {platform}")
    if shutil.which(SYSTEMCTL) is None:
        return "systemctl not found on PATH: service control needs systemd's user manager"
    return None


def _exec(args: list[str], timeout: float) -> subprocess.CompletedProcess[str] | str:
    """Run `args` (args[0], systemctl or systemd-run, resolved on PATH now): the finished
    process, whatever its exit code, or why it could not run."""
    exe = shutil.which(args[0])
    if exe is None:
        return f"{args[0]} not found on PATH"
    try:
        return subprocess.run([exe, *args[1:]], stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"`{' '.join(args)}` did not finish within {timeout:g} s"
    except OSError as e:
        return f"`{' '.join(args)}` could not run: {e}"


def _run(args: list[str], timeout: float, own_unit: bool = False) -> tuple[bool, str]:
    """Run `args` (_exec()). Returns (ok, stdout or the error).

    With `own_unit` (the call acts on the caller's own unit, and is its last call), a SIGTERM
    exit is (True, SELF_STOP_QUEUED): systemd took the job and its cgroup kill reached the
    systemctl child (module docstring).
    """
    r = _exec(args, timeout)
    if isinstance(r, str):
        return False, r
    if own_unit and r.returncode == -signal.SIGTERM:
        return True, SELF_STOP_QUEUED
    if r.returncode != 0:
        detail = (r.stderr or r.stdout).strip() or f"exit {r.returncode}"
        return False, f"`{' '.join(args)}` failed: {detail}"
    return True, r.stdout


def _exec_argv(value: str) -> tuple[str, ...]:
    """ExecStart's `argv[]=...` field ("{ path=... ; argv[]=a b c ; ignore_errors=no ... }")."""
    marker = "argv[]="
    at = value.find(marker)
    if at < 0:
        return ()
    rest = value[at + len(marker):]
    end = rest.find(" ;")
    return tuple((rest if end < 0 else rest[:end]).split())


def _int_or_none(value: str | None) -> int | None:
    """A positive int from `value`, else None (systemd prints 0 for "none")."""
    try:
        n = int(value or "")
    except ValueError:
        return None
    return n if n > 0 else None


def parse_show(unit: str, text: str, now: float, mono_now: float) -> UnitFacts:
    """UnitFacts from `systemctl show`'s Key=Value lines. Pure.

    Args:
        unit: The unit the text describes.
        text: The command's output.
        now: The wall clock (time.time()) when the text was read.
        mono_now: The monotonic clock (time.monotonic(), CLOCK_MONOTONIC like systemd's
            *Monotonic properties) at the same moment.
    """
    props = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            props[key.strip()] = value.strip()
    state = props.get("ActiveState", "")
    entered_us = _int_or_none(props.get("ActiveEnterTimestampMonotonic"))
    started = None if entered_us is None else now - (mono_now - entered_us / 1e6)
    load_state = props.get("LoadState", "")
    return UnitFacts(unit=unit, loaded=load_state == "loaded", load_state=load_state,
                     active=state in ACTIVE_STATES, state=state,
                     exec_argv=_exec_argv(props.get("ExecStart", "")), started=started,
                     main_pid=_int_or_none(props.get("MainPID")))


def unit_facts(unit: str, *, platform: str | None = None) -> UnitFacts:
    """What systemd's user manager says about `unit` (read only).

    Args:
        unit: The unit name.
        platform: A sys.platform value; defaults to this interpreter's.

    Returns:
        The facts; `error` says why they are empty when they could not be read.
    """
    why = unsupported_reason(platform)
    if why:
        return UnitFacts(unit=unit, error=why)
    if _tasks(platform):
        return UnitFacts(unit=unit, **hostservices.facts(unit)._asdict())
    args = [SYSTEMCTL, "--user", "show", unit]
    for prop in SHOW_PROPERTIES:
        args += ["-p", prop]
    ok, out = _run(args, SHOW_TIMEOUT_S)
    if not ok:
        return UnitFacts(unit=unit, error=out)
    return parse_show(unit, out, time.time(), time.monotonic())


def managed_self(pid: int | None = None, unit: str | None = None, *,
                 platform: str | None = None) -> Managed:
    """Whether `pid` (default: this process) is `unit`'s MainPID (default: the daemon unit).

    A daemon run by hand, or by another service manager, is not managed: restarting the unit
    would not restart it (EC-10).
    """
    pid = os.getpid() if pid is None else pid
    unit = unit or daemon_unit()
    if _on_tasks(platform):
        mine, error = hostservices.is_main(unit, pid)
    else:
        facts = unit_facts(unit, platform=platform)
        mine, error = facts.main_pid == pid, facts.error
    if error:
        return Managed(False, error)
    if not mine:
        return Managed(False, f"this IgorLM (pid {pid}) was not started by {unit}; restart it "
                              "where you started it")
    return Managed(True, None)


def start_argv(unit: str) -> list[str]:
    """The argv start() runs."""
    return [SYSTEMCTL, "--user", "start", unit]


def restart_self_argv(unit: str | None = None) -> list[str]:
    """The argv restart_self() runs: queued (--no-block), so the caller answers first."""
    return [SYSTEMCTL, "--user", "--no-block", "restart", unit or daemon_unit()]


def _call(argv: list[str], timeout: float, platform: str | None,
          own_unit: bool = False) -> Outcome:
    """Run `argv` unless this host cannot control units; the Outcome either way. `own_unit`:
    as for _run()."""
    why = unsupported_reason(platform)
    if why:
        return Outcome(False, tuple(argv), why)
    ok, out = _run(argv, timeout, own_unit)
    return Outcome(ok, tuple(argv), out.strip() if ok else out)


def start(unit: str, *, platform: str | None = None) -> Outcome:
    """Start `unit` (`systemctl --user start`). Returns once systemd has started it, or failed."""
    if _on_tasks(platform):
        return Outcome(*hostservices.start(unit))
    return _call(start_argv(unit), START_TIMEOUT_S, platform)


def restart_self(unit: str | None = None, *, platform: str | None = None) -> Outcome:
    """Queue a restart of the daemon unit (or `unit`) and return at once.

    The caller checks managed_self() first: restarting a unit does nothing for a daemon systemd
    did not start. When the unit is the daemon's own, a SIGTERM exit of systemctl is ok with
    SELF_STOP_QUEUED (module docstring).
    """
    if _on_tasks(platform):
        return Outcome(*hostservices.restart(unit or daemon_unit()))
    own = (unit or daemon_unit()) == daemon_unit()
    return _call(restart_self_argv(unit), RESTART_TIMEOUT_S, platform, own_unit=own)


# ---- stop (feature_dashboard Phase 7, FR-30; bug_daemon_slow_stop D-1) -----------------------
def stop_self_units() -> tuple[str, str]:
    """The units Stop IgorLM stops, in call order: the balancer, then the daemon's own unit."""
    return balancer_unit(), daemon_unit()


def stop_unit_argv(unit: str) -> list[str]:
    """The argv that queues (--no-block) the stop of one unit."""
    return [SYSTEMCTL, "--user", "--no-block", "stop", unit]


def stop_units_argvs(units: list[str] | tuple[str, ...]) -> list[list[str]]:
    """The argvs stop_units() runs, in order: one call per unit, with the daemon's own unit
    (daemon_unit()) last whatever its place in `units`, because its stop kills the caller's
    systemctl (module docstring)."""
    return [stop_unit_argv(u) for u in _own_last(units)]


def _own_last(units: list[str] | tuple[str, ...]) -> list[str]:
    """`units` in stop order: the daemon's own unit (daemon_unit()) after every other."""
    own = daemon_unit()
    return [u for u in units if u != own] + [u for u in units if u == own]


def stop_units(units: list[str] | tuple[str, ...], *, platform: str | None = None) -> Outcome:
    """Queue the stop of each of `units` and return at once, one call per unit with the daemon's
    own unit last (stop_units_argvs()). A failed call does not keep the later ones from running:
    the daemon's own stop runs even when the balancer's failed (EC-3).

    A unit's stop ends every process in its cgroup (igorlm.service keeps the default KillMode),
    so the daemon's own CPU vision engine ends with it.

    Returns:
        The last call's Outcome when every call worked (SELF_STOP_QUEUED when the own unit's
        call died by SIGTERM). Otherwise not ok, with the first failed call's argv and every
        failed call's message, so a lost stop is never reported as done (EC-10).
    """
    if not units:
        return Outcome(False, (), "no unit to stop was named; nothing was stopped")
    own = daemon_unit()
    if _on_tasks(platform):
        outcomes = [Outcome(*hostservices.stop(u)) for u in _own_last(units)]
    else:
        outcomes = [_call(argv, RESTART_TIMEOUT_S, platform, own_unit=argv[-1] == own)
                    for argv in stop_units_argvs(units)]
    failed = [o for o in outcomes if not o.ok]
    if not failed:
        return outcomes[-1]
    return Outcome(False, failed[0].argv, "; ".join(o.message for o in failed))


def stop_self(*, platform: str | None = None) -> Outcome:
    """Queue the stop of IgorLM's units (stop_self_units(): the balancer, then the daemon's own
    unit last). The caller checks managed_self() first, as for restart_self()."""
    return stop_units(stop_self_units(), platform=platform)


# ---- transient units (feature_dashboard Phase 9, FR-51, FR-52) ------------------------------
def transient_argv(unit: str, command: list[str] | tuple[str, ...], *, log_path: str | None,
                   description: str, properties: tuple[str, ...] = (),
                   env: dict[str, str] | None = None, cwd: str | None = None,
                   collect: bool = True) -> list[str]:
    """The argv run_transient() runs: `command` as the transient user unit `unit`, collected
    once it ends (--collect: a failed run is not left behind; without `collect` it stays
    readable), its stdout and stderr appended to `log_path` (None: left to the journal), with
    `properties` (Key=Value) and `env` set on it, in the working directory `cwd` when one is
    given. `--` ends the options, so the command is never read as one."""
    argv = [SYSTEMD_RUN, "--user", f"--unit={unit}"]
    argv += ["--collect"] if collect else []
    argv.append(f"--description={description}")
    if log_path:
        argv += [f"--property=StandardOutput=append:{log_path}",
                 f"--property=StandardError=append:{log_path}"]
    argv += [f"--working-directory={cwd}"] if cwd else []
    argv += [f"--property={p}" for p in properties]
    argv += [f"--setenv={k}={v}" for k, v in sorted((env or {}).items())]
    return argv + ["--", *command]


def run_transient(unit: str, command: list[str] | tuple[str, ...], *, log_path: str | None,
                  description: str, properties: tuple[str, ...] = (),
                  env: dict[str, str] | None = None, cwd: str | None = None,
                  collect: bool = True, run: Runner | None = None,
                  platform: str | None = None) -> Outcome:
    """Start `command` in the transient user unit `unit` (transient_argv()) and return once
    systemd has started it. The unit belongs to the user manager, not to the caller's cgroup,
    so it outlives a stop or restart of the caller's own unit.

    Args:
        collect: False keeps the unit once it has ended, so kept_properties() can say how
            it ended; an earlier ended run of the name is cleared first (reset_failed_argv(),
            its result ignored: there is usually none).
        run: The caller's own bounded runner for the systemd calls (module docstring).

    Returns:
        ok with systemd-run's message, or not ok with why nothing runs (off Linux, no
        systemctl or no systemd-run on PATH, a failed call).
    """
    if _on_tasks(platform):
        return Outcome(*hostservices.run_transient(
            unit, command, log_path=log_path, description=description,
            properties=properties, env=env, cwd=cwd, collect=collect))
    argv = transient_argv(unit, command, log_path=log_path, description=description,
                          properties=properties, env=env, cwd=cwd, collect=collect)
    why = _not_systemd(platform) if run is not None else unsupported_reason(platform)
    if why:
        return Outcome(False, tuple(argv), why)
    if run is not None:
        if not collect:
            run(reset_failed_argv(unit), KEPT_SHOW_TIMEOUT_S)
        rc, out = run(argv, KEPT_RUN_TIMEOUT_S)
        text = out.strip()
        return Outcome(rc == 0, tuple(argv),
                       text if rc == 0 else f"{SYSTEMD_RUN} failed (rc={rc}): {text[-200:]}")
    if not collect:
        _run(reset_failed_argv(unit), SHOW_TIMEOUT_S)
    ok, out = _run(argv, RUN_TIMEOUT_S)
    return Outcome(ok, tuple(argv), out.strip() if ok else out)


# ---- a kept transient unit, and how these calls read (LM Studio's launch) -------------------
def service_name(unit: str) -> str:
    """`unit` with systemd's .service suffix (systemd-run adds it to a bare name)."""
    return unit if unit.endswith((".service", ".timer")) else f"{unit}.service"


def _not_systemd(platform: str | None) -> str | None:
    """Why `platform` has no systemd to run a command for, or None when it has. Whether
    systemctl is on PATH is the runner's to find out (a caller's own runner included)."""
    if hostservices.manager(platform) == hostservices.SYSTEMD:
        return None
    return unsupported_reason(platform) or "unsupported: no service manager is driven here"


def reset_failed_argv(unit: str) -> list[str]:
    """The argv that clears an ended kept run of `unit`, so its name can be used again."""
    return [SYSTEMCTL, "--user", "reset-failed", service_name(unit)]


def kept_show_argv(unit: str) -> list[str]:
    """The argv kept_properties() runs (read only)."""
    return [SYSTEMCTL, "--user", "show", "-p", KEPT_PROPERTIES, service_name(unit)]


def _plain_runner(argv: list[str], timeout: float) -> tuple[int, str]:
    """The default Runner: (exit code, stdout and stderr), 127 when the program is missing,
    124 when it did not finish in time. Never raises."""
    r = _exec(argv, timeout)
    if isinstance(r, str):
        return (127 if "not found" in r else 124), r
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def parse_properties(text: str) -> dict[str, str]:
    """Key=Value lines of `systemctl show` as a dict. Pure."""
    props = {}
    for line in (text or "").splitlines():
        key, sep, value = line.partition("=")
        if sep and _ENV_NAME.fullmatch(key.strip()):
            props[key.strip()] = value.strip()
    return props


def kept_from_status(status: TransientStatus) -> dict[str, str]:
    """A TransientStatus in the words of KEPT_PROPERTIES (the Windows half of
    kept_properties()); {} when the status could not be read. Pure. A run that has ended
    left an exit code: ExecMainCode 1 (CLD_EXITED) with it as ExecMainStatus; one that still
    runs, or whose supervisor went without recording an end, has ExecMainCode 0."""
    if status.error:
        return {}
    ended = status.loaded and not status.active and status.exit_status is not None \
        and status.result != "signal"
    sub = "running" if status.active else ("failed" if status.state == "failed" else "dead")
    return {"LoadState": status.load_state, "ActiveState": status.state, "SubState": sub,
            "Result": status.result, "ExecMainCode": "1" if ended else "0",
            "ExecMainStatus": str(status.exit_status or 0)}


def kept_properties(unit: str, *, run: Runner | None = None,
                    platform: str | None = None) -> dict[str, str]:
    """What the manager says about the kept transient unit `unit` (run_transient() with
    collect=False), as KEPT_PROPERTIES in systemd's words (read only). {} when the manager
    did not answer, which a caller reads as "not known", never as "ended"."""
    if _tasks(platform):
        return kept_from_status(transient_status(unit, platform=platform))
    if _not_systemd(platform):
        return {}
    rc, out = (run or _plain_runner)(kept_show_argv(unit), KEPT_SHOW_TIMEOUT_S)
    return parse_properties(out) if rc == 0 else {}


def show_environment(*, run: Runner | None = None,
                     platform: str | None = None) -> tuple[int, str]:
    """manager_environment() as (exit code, NAME=VALUE lines): 0 with the environment the
    manager gives its units, else a non-zero code with why it could not be read (no manager
    in this session: the caller then starts nothing through it)."""
    if _tasks(platform):
        env, why = manager_environment(platform=platform)
        if why:
            return 1, why
        return 0, "".join(f"{k}={v}\n" for k, v in sorted(env.items()))
    why = _not_systemd(platform)
    if why:
        return 1, why
    return (run or _plain_runner)(manager_environment_argv(), KEPT_SHOW_TIMEOUT_S)


def start_text(unit: str, *, platform: str | None = None) -> str:
    """How start(unit) reads in a journal line: the command it runs."""
    if _tasks(platform):
        return f"{hostservices.SCHTASKS} /Run /TN {hostservices.task_name(unit)}"
    return " ".join(start_argv(unit))


def transient_text(unit: str, *, platform: str | None = None) -> str:
    """How a transient run of `unit` reads in a journal line, doctor and the launch state."""
    if _tasks(platform):
        return f"a supervised run named {hostservices.task_name(unit)}"
    return f"{SYSTEMD_RUN} --user --unit={unit}"


def log_text(unit: str, *, platform: str | None = None) -> str:
    """Where the output of a transient run of `unit` with no log file of its own is read."""
    if _tasks(platform):
        return hostservices.log_path(unit)
    return f"journalctl --user -u {unit}"


_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def manager_environment_argv() -> list[str]:
    """The argv manager_environment() runs (read only)."""
    return [SYSTEMCTL, "--user", "show-environment"]


def parse_environment(text: str) -> dict[str, str]:
    """NAME=VALUE lines of `systemctl show-environment` as a dict (pure). systemd writes a
    value with special characters as $'...' with C escapes; that quoting is undone."""
    env = {}
    for line in text.splitlines():
        name, sep, value = line.partition("=")
        if not sep or not _ENV_NAME.fullmatch(name):
            continue
        if len(value) >= 3 and value.startswith("$'") and value.endswith("'"):
            value = value[2:-1].encode("latin-1", "backslashreplace").decode("unicode_escape")
        env[name] = value
    return env


def manager_environment(*, platform: str | None = None) -> tuple[dict[str, str], str | None]:
    """The user manager's environment, the one its units start with, and None; or ({}, why)
    when it could not be read (read only)."""
    why = unsupported_reason(platform)
    if why:
        return {}, why
    if _tasks(platform):
        return hostservices.environment()
    ok, out = _run(manager_environment_argv(), SHOW_TIMEOUT_S)
    return (parse_environment(out), None) if ok else ({}, out)


def transient_show_argv(unit: str) -> list[str]:
    """The argv transient_status() runs (read only)."""
    argv = [SYSTEMCTL, "--user", "show", unit]
    for prop in TRANSIENT_PROPERTIES:
        argv += ["-p", prop]
    return argv


def parse_transient_show(unit: str, text: str) -> TransientStatus:
    """TransientStatus from `systemctl show`'s Key=Value lines. Pure."""
    props = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            props[key.strip()] = value.strip()
    try:
        exit_status: int | None = int(props.get("ExecMainStatus", ""))
    except ValueError:
        exit_status = None
    state, load_state = props.get("ActiveState", ""), props.get("LoadState", "")
    return TransientStatus(unit=unit, loaded=load_state == "loaded", load_state=load_state,
                           active=state in TRANSIENT_RUNNING_STATES, state=state,
                           result=props.get("Result", ""), exit_status=exit_status)


def transient_status(unit: str, *, platform: str | None = None) -> TransientStatus:
    """What systemd's user manager says about the transient unit `unit` (read only); `error`
    says why it could not be read."""
    why = unsupported_reason(platform)
    if why:
        return TransientStatus(unit=unit, error=why)
    if _tasks(platform):
        return TransientStatus(unit=unit, **hostservices.transient_status(unit)._asdict())
    ok, out = _run(transient_show_argv(unit), SHOW_TIMEOUT_S)
    if not ok:
        return TransientStatus(unit=unit, error=out)
    return parse_transient_show(unit, out)


# ---- start at login (feature_dashboard FR-23) ----------------------------------------------
def is_enabled_argv(unit: str) -> list[str]:
    """The argv is_enabled() runs."""
    return [SYSTEMCTL, "--user", "is-enabled", unit]


def set_enabled_argv(unit: str, on: bool) -> list[str]:
    """The argv set_enabled() runs: enable or disable, never with --now, so the unit's running
    process is left alone."""
    return [SYSTEMCTL, "--user", "enable" if on else "disable", unit]


def parse_is_enabled(unit: str, returncode: int, stdout: str, stderr: str) -> Enabled:
    """Enabled from `systemctl is-enabled`'s answer. Pure.

    is-enabled exits non-zero for every state but the enabled ones ("disabled", "masked",
    "not-found" ...), so the state is its first output line whatever the exit code; only no
    output at all is an error.
    """
    lines = stdout.strip().splitlines()
    state = lines[0].strip() if lines else ""
    if not state:
        detail = stderr.strip() or f"exit {returncode}"
        return Enabled(unit=unit, error=f"`systemctl --user is-enabled {unit}` failed: {detail}")
    return Enabled(unit=unit, state=state, enabled=state == ENABLED)


def is_enabled(unit: str, *, platform: str | None = None) -> Enabled:
    """Whether `unit` starts at login (`systemctl --user is-enabled`; read only)."""
    why = unsupported_reason(platform)
    if why:
        return Enabled(unit=unit, error=why)
    if _tasks(platform):
        return Enabled(unit=unit, **hostservices.enabled(unit)._asdict())
    r = _exec(is_enabled_argv(unit), SHOW_TIMEOUT_S)
    if isinstance(r, str):
        return Enabled(unit=unit, error=r)
    return parse_is_enabled(unit, r.returncode, r.stdout, r.stderr)


def set_enabled(unit: str, on: bool, *, platform: str | None = None) -> Outcome:
    """Enable or disable `unit` at login (`systemctl --user enable|disable`, never --now)."""
    if _on_tasks(platform):
        return Outcome(*hostservices.set_enabled(unit, on))
    return _call(set_enabled_argv(unit, on), ENABLE_TIMEOUT_S, platform)


def at_login_of(units: tuple[Enabled, ...]) -> AtLogin:
    """AtLogin over each unit's Enabled. Pure."""
    error = next((u.error for u in units if u.error), None)
    return AtLogin(units=units, enabled=bool(units) and error is None
                   and all(u.enabled for u in units), error=error)


def start_at_login(*, platform: str | None = None) -> AtLogin:
    """Whether IgorLM's units (login_units()) start at login (off Linux: each unit's error is
    the "unsupported" reason, and nothing runs)."""
    return at_login_of(tuple(is_enabled(u, platform=platform) for u in login_units()))


def set_start_at_login(on: bool, current: AtLogin | None = None, *,
                       platform: str | None = None) -> Outcome:
    """Enable (or disable) the units `current` lists: login_units(), the balancer first,
    when it is read here.

    Args:
        on: Enable (True) or disable (False).
        current: start_at_login()'s answer the caller already read (read here when None);
            the units it lists are the ones changed, and what is changed back on a failure.
            One with no units changes nothing and fails.
        platform: A sys.platform value; defaults to this interpreter's.

    Returns:
        The last call's Outcome. When a unit's state could not be read, nothing is changed.
        When a change fails (a masked unit, no user manager), each unit already changed is
        changed back, so the state is as it was (EC-32); the Outcome then carries the failed
        call's argv and message, and names a unit that could not be changed back.
    """
    why = unsupported_reason(platform)
    if why:
        return Outcome(False, tuple(set_enabled_argv(login_units()[0], on)), why)
    current = start_at_login(platform=platform) if current is None else current
    if not current.units:
        return Outcome(False, (), "no unit to change was named; nothing was changed")
    if current.error:
        unread = next(u.unit for u in current.units if u.error)
        return Outcome(False, tuple(is_enabled_argv(unread)), f"{current.error}; nothing was "
                                                                "changed")
    changed: list[str] = []
    last = Outcome(True, (), "")
    for unit in current.units:
        last = set_enabled(unit.unit, on, platform=platform)
        if not last.ok:
            return _undo(changed, on, last, platform)
        if unit.enabled != on:
            changed.append(unit.unit)
    return last


def _undo(changed: list[str], on: bool, failed: Outcome, platform: str | None) -> Outcome:
    """Change `changed` back after `failed`; the failure, naming any unit left changed."""
    stuck = [u for u in reversed(changed) if not set_enabled(u, not on, platform=platform).ok]
    if not stuck:
        return Outcome(False, failed.argv, f"{failed.message}; the units are as they were")
    now = "enabled" if on else "disabled"
    return Outcome(False, failed.argv, f"{failed.message}; and {', '.join(stuck)} could not be "
                                       f"changed back, so it is now {now}")


# ---- the control command (`igorlmctl`: status, start|stop|restart, logs, update, uninstall) ---
# What a person at a terminal asks of the units, as against what the daemon asks of them
# above: these calls wait for the manager, and its own words go to the terminal.
#
#   active_text(unit)       `systemctl --user is-active <unit>`: the unit's state, in a word
#   enabled_text(unit)      `systemctl --user is-enabled <unit>`: its start at login, in a word
#   control(verb, units)    `systemctl --user start|stop|restart <units...>`, waited for
#   retire(unit)            `systemctl --user disable --now <unit>`: stopped, and no longer
#                           started at login (uninstall)
#   reload_units()          `systemctl --user daemon-reload` after unit files went
#   unit_path(unit, home)   the unit's file under <home>/.config/systemd/user, or None where
#                           a unit is no file
#   masked(path)            whether the user masked that unit (a link to /dev/null)
#   unmask_text(unit)       how they undo it
#   follow_log(unit)        `journalctl --user -u <unit> -f` in the foreground
#
# On Windows: active_text() and enabled_text() are the task's state and logon trigger in the
# same words; control() starts through start(), and for stop and restart tells the unit's
# supervisor and waits until it has done it, as systemctl waits; retire() stops the unit and
# deletes its task (the task IS the unit file, so unit_path() is None and masked() never
# true); reload_units() has nothing to do; follow_log() prints the end of the unit's log
# file and then what is added to it, until interrupted.
UNIT_DIR = (".config", "systemd", "user")
JOURNALCTL = "journalctl"
MASK_TARGET = "/dev/null"
CONTROL_VERBS = ("start", "stop", "restart")
CONTROL_TIMEOUT_S = 120.0      # a waited stop: the unit's own stop timeout, then the kill
SETTLE_S = 30.0                # Windows: how long a queued stop or restart may take
SETTLE_POLL_S = 0.05
SETTLE_READS = 10              # how often a state file that cannot be read is read again
FOLLOW_TAIL_LINES = 10         # what `journalctl -f` shows before it follows
FOLLOW_POLL_S = 0.25
MISSING_TOOL = 127             # a shell's exit code for a command that is not there


def is_active_argv(unit: str) -> list[str]:
    """The argv active_text() runs."""
    return [SYSTEMCTL, "--user", "is-active", unit]


def control_argv(verb: str, units: list[str] | tuple[str, ...]) -> list[str]:
    """The argv control() runs: one call for all `units`, waited for (no --no-block)."""
    return [SYSTEMCTL, "--user", verb, *units]


def retire_argv(unit: str) -> list[str]:
    """The argv retire() runs."""
    return [SYSTEMCTL, "--user", "disable", "--now", unit]


def follow_log_argv(unit: str) -> list[str]:
    """The argv follow_log() runs."""
    return [JOURNALCTL, "--user", "-u", unit, "-f"]


def _said(argv: list[str], timeout: float) -> str:
    """Everything `argv` printed, stdout and stderr together, without its trailing line
    breaks (a shell's `$(command 2>&1)`); the reason when it could not run."""
    exe = shutil.which(argv[0])
    if exe is None:
        return f"{argv[0]} not found on PATH"
    try:
        r = subprocess.run([exe, *argv[1:]], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, errors="replace",
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"`{' '.join(argv)}` did not finish within {timeout:g} s"
    except OSError as e:
        return f"`{' '.join(argv)}` could not run: {e}"
    return r.stdout.rstrip("\n")


def active_text(unit: str, *, platform: str | None = None) -> str:
    """The unit's state in the manager's word ("active", "inactive", "failed", ...), or the
    reason it could not be read. Read only."""
    if _on_tasks(platform):
        facts = hostservices.facts(unit)
        return facts.error or facts.state or "unknown"
    return unsupported_reason(platform) or _said(is_active_argv(unit), SHOW_TIMEOUT_S)


def enabled_text(unit: str, *, platform: str | None = None) -> str:
    """Whether the unit starts at login, in the manager's word ("enabled", "disabled",
    "not-found", ...), or the reason it could not be read. Read only."""
    if _on_tasks(platform):
        login = hostservices.enabled(unit)
        return login.error or login.state or "unknown"
    return unsupported_reason(platform) or _said(is_enabled_argv(unit), SHOW_TIMEOUT_S)


def _task_view(unit: str):
    """The supervisor's own account of the task `unit` right now (hostservices.supervise's
    view of its state file). A file that could not be read this instant (the supervisor was
    just replacing it) reads as "no record": found is False, which is never an answer."""
    supervise = hostservices.supervise
    return supervise.view(supervise.read(hostservices.directory(),
                                         hostservices.task_name(unit)))


def _settled(unit: str, verb: str, before: tuple | None) -> bool:
    """Whether the task `unit` has done what `verb` asked. A stop: its record says the
    supervisor has gone (a record must be there: "no record" is a read that failed, since
    the stop was heard by a supervisor that keeps one). A restart: its command runs as a
    main process other than the one it had (`before`: that one's pid and start, or None
    when it could not be read)."""
    view = _task_view(unit)
    if verb == "stop":
        return view.found and not view.live
    return view.live and view.state == hostservices.supervise.ACTIVE and bool(view.main_pid) \
        and (view.main_pid, view.since) != before


def _running_main(unit: str) -> tuple | None:
    """(pid, start) of the main process the task `unit` runs now, or None when it runs none
    (read a few times: one read may fall on the moment the state file is replaced)."""
    for _ in range(SETTLE_READS):
        view = _task_view(unit)
        if view.found:
            return (view.main_pid, view.since) if view.live and view.main_pid else None
        time.sleep(SETTLE_POLL_S)
    return None


def _control_task(verb: str, unit: str) -> hostservices.Result:
    """One task's start, stop or restart, waited for (SETTLE_S at most)."""
    if verb == "start":
        return hostservices.start(unit)
    before = _running_main(unit)
    result = hostservices.stop(unit) if verb == "stop" else hostservices.restart(unit)
    if not result.ok or result.message != hostservices.QUEUED:
        return result
    deadline = time.monotonic() + SETTLE_S
    while not _settled(unit, verb, before):
        if time.monotonic() >= deadline:
            done = "stopped" if verb == "stop" else "running again"
            return hostservices.Result(False, result.argv,
                                       f"{unit} was told to {verb}, but was not {done} "
                                       f"within {SETTLE_S:g} s")
        time.sleep(SETTLE_POLL_S)
    return result


def control(verb: str, units: list[str] | tuple[str, ...], *, capture: bool = False,
            platform: str | None = None) -> tuple[int, str]:
    """Start, stop or restart `units` and wait for it (`systemctl --user <verb> <units...>`,
    one call for all of them).

    Returns (exit code, text). With `capture` the text is everything the manager said; without
    it the manager writes to this process's own stdout and stderr, as a command typed at a
    terminal does, and the text is "" unless nothing could be run, when it is the reason
    (exit code MISSING_TOOL).

    Raises:
        ValueError: `verb` is not one of CONTROL_VERBS.
    """
    if verb not in CONTROL_VERBS:
        raise ValueError(f"not a unit control verb: {verb!r}")
    if _on_tasks(platform):
        failed = [f"{unit}: {r.message}" for unit, r in
                  ((u, _control_task(verb, u)) for u in units) if not r.ok]
        return (1 if failed else 0), "\n".join(failed)
    why = unsupported_reason(platform)
    if why:
        return MISSING_TOOL, why
    argv = control_argv(verb, units)
    exe = shutil.which(argv[0])
    try:
        if capture:
            r = subprocess.run([exe, *argv[1:]], stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               errors="replace", timeout=CONTROL_TIMEOUT_S)
            return r.returncode, r.stdout
        return subprocess.run([exe, *argv[1:]], timeout=CONTROL_TIMEOUT_S).returncode, ""
    except subprocess.TimeoutExpired:
        return 1, f"`{' '.join(argv)}` did not finish within {CONTROL_TIMEOUT_S:g} s"
    except OSError as e:
        return MISSING_TOOL, f"`{' '.join(argv)}` could not run: {e}"


def retire(unit: str, *, platform: str | None = None) -> Outcome:
    """Stop `unit` and take it out of the login start (`systemctl --user disable --now`). On
    Windows its task is deleted too, which is that system's unit file. A unit that is not
    installed is done already there; systemd's complaint about one is in the message."""
    if _on_tasks(platform):
        stopped = _control_task("stop", unit)
        gone = hostservices.unregister(unit)
        if not stopped.ok and gone.ok:
            return Outcome(False, tuple(gone.argv), stopped.message)
        return Outcome(*gone)
    return _call(retire_argv(unit), CONTROL_TIMEOUT_S, platform)


def reload_units(*, platform: str | None = None) -> Outcome:
    """Make the manager read the unit files again (`systemctl --user daemon-reload`). Task
    Scheduler holds each task's definition itself: nothing to read again."""
    argv = [SYSTEMCTL, "--user", "daemon-reload"]
    if _on_tasks(platform):
        return Outcome(True, (), "")
    return _call(argv, ENABLE_TIMEOUT_S, platform)


def unit_path(unit: str, home: str | None = None, *, platform: str | None = None) -> str | None:
    """The file of the user unit `unit` under `home` (default: this user's), whether or not
    it exists; None where a unit is no file of IgorLM's (Windows: a scheduled task)."""
    if _tasks(platform):
        return None
    return os.path.join(home or os.path.expanduser("~"), *UNIT_DIR, unit)


def masked(path: str) -> bool:
    """Whether the unit file `path` is a mask: the link to /dev/null `systemctl --user mask`
    makes. A mask is the user's decision and is never written through or removed."""
    try:
        return os.path.islink(path) and os.readlink(path) == MASK_TARGET
    except OSError:
        return False


def unmask_text(unit: str) -> str:
    """The command that undoes a mask of `unit`, for a message."""
    return f"{SYSTEMCTL} --user unmask {unit}"


def _follow_file(path: str, out) -> int:
    """Print the last FOLLOW_TAIL_LINES lines of the log file `path` and then what is added
    to it, until interrupted (exit code 130, a shell's for Ctrl-C). A file that is replaced
    by a new one (the supervisor moves a full log aside) is followed from its start."""
    def opened():
        try:
            return open(path, "rb")
        except OSError:
            return None

    f = opened()
    try:
        if f is not None:
            tail = f.read().splitlines(keepends=True)[-FOLLOW_TAIL_LINES:]
            out.write(b"".join(tail).decode("utf-8", "replace"))
            out.flush()
        while True:
            chunk = f.read() if f is not None else b""
            if chunk:
                out.write(chunk.decode("utf-8", "replace"))
                out.flush()
                continue
            time.sleep(FOLLOW_POLL_S)
            try:
                size = os.path.getsize(path)
            except OSError:
                size = None
            if f is None or size is None or size < f.tell():
                if f is not None:
                    f.close()
                f = opened()
    except KeyboardInterrupt:
        return 130
    finally:
        if f is not None:
            f.close()


def follow_log(unit: str, *, platform: str | None = None, out=None) -> int:
    """Show the unit's log and keep showing what it adds, in the foreground, until the user
    interrupts (`journalctl --user -u <unit> -f`). Returns the exit code; when nothing could
    be run, MISSING_TOOL after the reason went to stderr."""
    if _on_tasks(platform):
        return _follow_file(hostservices.log_path(unit), sys.stdout if out is None else out)
    argv = follow_log_argv(unit)
    exe = shutil.which(argv[0])
    if exe is None:
        print(f"{argv[0]} not found on PATH: {' '.join(argv)}", file=sys.stderr)
        return MISSING_TOOL
    try:
        return subprocess.run([exe, *argv[1:]]).returncode
    except KeyboardInterrupt:
        return 130
    except OSError as e:
        print(f"`{' '.join(argv)}` could not run: {e}", file=sys.stderr)
        return MISSING_TOOL
# ---- the installer's calls (igorlm/installer.py, igorlm/hostos/install.py) ------------------
# What an install asks of the service manager besides the calls above. Each is one systemd
# call on Linux, written here because this file is the one place a systemctl call may be,
# and its Task Scheduler counterpart on Windows.
#
#   session_reason()        `systemctl --user status`: is there a user session to install into
#   enable_now(unit)        `systemctl --user enable --now <unit>`
#   restart_installed(unit) `systemctl --user restart <unit>`: run the definition installed NOW
#   exec_start(unit)        `systemctl --user show -p ExecStart --value <unit>`: what runs
#   start_queued(unit)      `systemctl --user start --no-block <unit>`
#   linger(user)            `loginctl show-user <user> -p Linger --value`
LINGER_TIMEOUT_S = 10.0
LOGINCTL = "loginctl"
ACTIVE = "active"              # active_text()'s word for a unit that runs now


def session_reason(*, platform: str | None = None) -> str | None:
    """Why this user's service manager cannot be used right now, or None when it can:
    `systemctl --user status` answers (a user session exists) | Task Scheduler can be driven."""
    why = unsupported_reason(platform)
    if why or _tasks(platform):
        return why
    ok, out = _run([SYSTEMCTL, "--user", "status"], SHOW_TIMEOUT_S)
    return None if ok else out


def enable_now(unit: str, *, platform: str | None = None) -> Outcome:
    """`systemctl --user enable --now <unit>`: start at login from now on, and start it if
    it is down (a unit that runs is left running). On Windows: the task's logon trigger is
    switched on, then start()."""
    if _on_tasks(platform):
        out = Outcome(*hostservices.set_enabled(unit, True))
        return Outcome(*hostservices.start(unit)) if out.ok else out
    return _call([SYSTEMCTL, "--user", "enable", "--now", unit], START_TIMEOUT_S, platform)


def restart_installed(unit: str, *, platform: str | None = None) -> Outcome:
    """`systemctl --user restart <unit>`: stop it if it runs, start it as it is defined NOW,
    and return once it has started (the installer's call after it rewrote the definition;
    never for the caller's own unit: restart_self() queues that). On Windows:
    hostservices.restart_fresh(), because a restart told to a running supervisor keeps the
    command line that supervisor was started with, whatever is registered since."""
    if _on_tasks(platform):
        return Outcome(*hostservices.restart_fresh(unit))
    return _call([SYSTEMCTL, "--user", "restart", unit], START_TIMEOUT_S, platform)


def exec_start(unit: str, *, platform: str | None = None) -> str:
    """What the manager says `unit` runs, as one text (`systemctl --user show -p ExecStart
    --value`: the definition it has LOADED, which is not the file's while a reload is
    owed); "" when it cannot be read. On Windows: the command the unit's task supervises."""
    if unsupported_reason(platform):
        return ""
    if _tasks(platform):
        return subprocess.list2cmdline(hostservices.facts(unit).exec_argv)
    ok, out = _run([SYSTEMCTL, "--user", "show", "-p", "ExecStart", "--value", unit],
                   SHOW_TIMEOUT_S)
    return out if ok else ""


def start_queued(unit: str, *, platform: str | None = None) -> Outcome:
    """`systemctl --user start --no-block <unit>`: queue a start and return at once (a
    oneshot that runs for minutes: the report timer's catch-up run). On Windows a timer's
    task starts its first run when it is registered: nothing to queue."""
    if _on_tasks(platform):
        return Outcome(True, (), "")
    return _call([SYSTEMCTL, "--user", "--no-block", "start", unit], RESTART_TIMEOUT_S,
                 platform)


def linger(user: str, *, platform: str | None = None) -> bool | None:
    """Whether the user's services keep running after logout (`loginctl show-user <user> -p
    Linger --value`); None when it cannot be told, and on Windows, where a per-user task
    runs only while its user is logged on and no setting changes that."""
    if _tasks(platform) or shutil.which(LOGINCTL) is None:
        return None
    ok, out = _run([LOGINCTL, "show-user", user, "-p", "Linger", "--value"], LINGER_TIMEOUT_S)
    answer = out.strip() if ok else ""
    return {"yes": True, "no": False}.get(answer)
