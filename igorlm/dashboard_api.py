"""The dashboard routes' handlers (feature_dashboard Tasks 2.2-2.4; FR-1..FR-8, FR-13).

settings_page.py owns the routes and the guard (one ROUTES table, `_denied()` first in every
handler); this module owns what the dashboard's routes answer, over injected ports, so the
route layer stays thin:

  GET  /settings/api/home                 home(): dashboard_state's Home payload, plus whether a
                                          restart is pending and whether a stop is
                                          (power.stop.pending, which the launcher reads)
  POST /settings/api/mode                 set_mode(): routing_mode.write_mode(), the one mode
                                          writer; 409 with SAVED_REFUSAL while a list is saved
  POST /settings/api/footer               set_footer(): capacity.mode_setting().write()
  POST /settings/api/restart              restart(): 409 unless systemd's daemon unit runs this
                                          process; else 202 now and the unit restart queued
                                          RESTART_DELAY_S later, so the answer leaves first
  POST /settings/api/stop                 stop(): Stop IgorLM (Phase 7 FR-30): 409 unless
                                          systemd's daemon unit runs this process and nothing
                                          is pending; else 202 now and both units' stop queued
                                          RESTART_DELAY_S later, as restart() does
  POST /settings/api/lmstudio/unload      unload(): this machine's models (FR-31; lmstudio_power)
  POST /settings/api/lmstudio/quit        quit_lmstudio(): LM Studio itself (FR-32)
  POST /settings/api/stop-all             stop_all(): Quit LM Studio, then Stop IgorLM (FR-33)
  POST /settings/api/autostart            set_autostart(): {"enabled": bool} -> enable or
                                          disable both user units at login (Phase 6 FR-23;
                                          never --now: the daemon keeps running); 200 Home,
                                          400, 409 when the switch is unavailable, 503 when
                                          systemctl failed (EC-32: the state is unchanged)
  GET  /settings/api/update               update_state(): Home's Update button (Phase 9 FR-52):
                                          {"state": idle|running|done|refused|failed,
                                          "log_tail", "refused_reason", "changed_files", "unit",
                                          "pending": [{"sha", "subject"}], "fetched_at",
                                          "fetch_note", "failed_reason", "fetch_error"};
                                          update_job owns the run's record, log and
                                          outcome
  POST /settings/api/update               update(): {"stash": bool} (FR-51): 202 {"unit"} once
                                          `igorlmctl update [--stash]` runs in a transient
                                          user unit, outside this daemon's cgroup; 409 when
                                          the daemon is not unit-managed, a restart, a stop or
                                          an update is pending, or the checkout is not behind
                                          its upstream; 400 for another body; 503 when it
                                          could not be started
  POST /settings/api/update/check         check_updates(): `git fetch origin` now (30 s at
                                          most), then 200 {"pending", "behind", "fetched_at"};
                                          503 with git's reason (remembered as GET's
                                          "fetch_error"); 409 while an update runs
  POST /settings/api/update/rollback      rollback(): {"restore_state": bool}: a release install
                                          goes back to its kept previous version, run as
                                          update() runs; 409 on a git install or with no
                                          previous version (feature_release_updates FR-13)
  POST /settings/api/release/channel      release_channel(): {"channel": "pilot"|"stable"}
  POST /settings/api/release/token        release_token(): {"token": "..."} | {"clear": true};
                                          answers only {"token": "set"|"not set"}

On a release install (update_source.for_root(): the tree has RELEASE.json, no .git) the update
routes keep their shapes but their source is the release channel: Home's freshness and pending
list come from the last release check, Check for updates runs the release check in-process, and
Update runs `python -m igorlm.release update` on the resolved current version. GET's answer
also carries "release" (update_source.ReleaseSource.facts()). On a git install nothing changes.
  GET  /settings/api/performance          performance(): the stamped report's facts and the job
  POST /settings/api/performance/refresh  refresh(): one build at a time (perf_job.Runner)
  GET  /settings/api/performance/report   stamped_report(): the report's bytes, only when it
                                          carries the finished-report stamp
  GET  /settings/api/performance/data     performance_data(): the report's data file (Phase 10
                                          FR-60) with "built_at" and "boot_id", or 404; it
                                          only reads the file, never builds (NFR-60, U-5)

Home also carries "power" (Phase 7): whether Stop and the LM Studio buttons are available, and
why not. Home and Performance also carry "history_scan", history_scan_api.state() (Phase 6: the
cadence, and Off's warning on both tabs, FR-21); that module owns the history scan's routes.

While an update runs, Restart and Stop (and Stop everything) are refused with UPDATE_RUNNING
(EC-51): the update restarts IgorLM itself, and a stop in the middle would leave the install
half done. The check is part of the pending logic (_pending_refusal()), so Home's Stop shows it
too.

Every method here blocks (git, a balancer HTTP call, `systemctl show`, file reads), so the
routes run them in a worker thread (anyio.to_thread), never on the event loop. The report
build itself is a child process (perf_job, NFR-1). The Runner is made on first use, so a stdio
session that imports the server never touches the job file.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from igorlm import capacity
from igorlm import dashboard_state
from igorlm import history_scan_api
from igorlm import launch
from igorlm import lmstudio_jobs
from igorlm import lmstudio_power
from igorlm import perf_job
from igorlm import performance as perf_report
from igorlm import routing_mode
from igorlm import service_control
from igorlm import update_job
from igorlm import update_source
from igorlm.hostos import files as hostfiles
from igorlm.release import layout

RESTART_DELAY_S = 0.5          # the 202 is flushed before the unit's stop reaches us (Task 2.3)
ALREADY_RESTARTING = "IgorLM is already restarting: this page reconnects when it is back"
ALREADY_STOPPING = "IgorLM is already stopping"
NOT_MANAGED = "this IgorLM is not managed"        # when systemd gave no reason of its own
NO_POWER = "the LM Studio actions are not available in this process"
UPDATE_RUNNING = update_job.UPDATE_RUNNING        # EC-51: Restart and Stop while it runs
NO_UPSTREAM = ("this checkout has no upstream branch, so there is nothing to update from: set "
               "one with git branch -u origin/main")
UP_TO_DATE = "IgorLM is up to date with {upstream} (as of the last fetch)"
LAST_FETCH_FAILED = "; the last fetch failed: {error}"   # EC-9, after UP_TO_DATE
# GET's "fetch_error" when FETCH_HEAD is empty (a failed fetch from any process) and this daemon
# has no check of its own to say why (bug_update_fetch_failure FR-6, EC-10).
FETCH_FAILED_TEXT = "the last fetch of origin failed"
CHECK_RUNNING = "a check for updates is already running"
NOT_RELEASE = "this IgorLM is a git checkout: it has no release channel (igorlmctl migrate)"
NO_STASH = "a release install has no local changes to set aside: update without stash"
RELEASE_CURRENT = "IgorLM {version} is current on the {channel} channel (as of the last check)"
_AUTO = object()                                  # Dashboard(release=...): ask update_source
RESTART, STOP = "restart", "stop"                 # what a pending service action is
Reply = tuple[int, dict]


class Identity(NamedTuple):
    """This daemon process, as the Home payload's daemon block names it.

    Attributes:
        boot_id: a new one per process; the page reloads when it changes (FR-4).
        pid: this process.
        repo: the checkout the daemon runs from (launch.probe() compares it).
        commit: the commit read once at daemon start (the About commit).
        started: the epoch time the routes were registered (the daemon's start).
    """
    boot_id: str
    pid: int
    repo: str
    commit: str
    started: float


class Control(NamedTuple):
    """The service-control port: whether systemd's daemon unit runs this process, the queued
    restart of that unit, the queued stop of the balancer and then the daemon unit (Phase 7;
    one call each, the daemon's own last: bug_daemon_slow_stop D-1), and whether the units start
    at login (read, and set), and the transient unit an update runs in (Phase 9: start it,
    read its status). service_control's functions in the daemon (NFR-5's seam)."""
    managed: Callable[[], service_control.Managed]
    restart: Callable[[], service_control.Outcome]
    stop: Callable[[], service_control.Outcome] = service_control.stop_self
    at_login: Callable[[], service_control.AtLogin] = service_control.start_at_login
    set_at_login: Callable[[bool, service_control.AtLogin], service_control.Outcome] = \
        service_control.set_start_at_login
    run_transient: Callable[..., service_control.Outcome] = service_control.run_transient
    transient_status: Callable[[str], service_control.TransientStatus] = \
        service_control.transient_status
    manager_env: Callable[[], tuple[dict[str, str], str | None]] = \
        service_control.manager_environment


SYSTEMD = Control(managed=service_control.managed_self, restart=service_control.restart_self)


def stamped_report(path: str) -> bytes | None:
    """The report at `path` when it is a finished report (performance.read_stamp), else None:
    a progress or an error page is never framed (Task 2.4). The bytes and the stamp come from
    the same file: the report is replaced atomically, so the inode read is checked again after
    the stamp is."""
    try:
        with open(path, "rb") as f:
            data = f.read()
            inode = os.fstat(f.fileno()).st_ino
    except OSError:
        return None
    if perf_report.read_stamp(path) is None:
        return None
    try:
        same = os.stat(path).st_ino == inode
    except OSError:
        return None
    return data if same else None


NO_DATA_TEXT = "no report data yet: press Refresh"


def report_data(path: str) -> tuple[dict, float] | None:
    """The report's data file at `path` (a JSON object) and its mtime, or None when it is
    absent, unreadable, not UTF-8 JSON or not an object. The mtime is the open file's, so it
    belongs to the content read (the build replaces the file atomically)."""
    def read():
        with open(path, encoding="utf-8") as f:
            return json.load(f), os.fstat(f.fileno()).st_mtime
    try:
        doc, mtime = hostfiles.retry_refused(read)
    except (OSError, ValueError):               # ValueError: bad JSON, or bytes not UTF-8
        return None
    return (doc, mtime) if isinstance(doc, dict) else None


def _mode_of(body: Mapping) -> str | None:
    mode = body.get("mode")
    return mode if isinstance(mode, str) else None


def stop_block(pending_kind: str | None, refusal: str | None,
               managed: service_control.Managed, stop_error: str | None) -> dict[str, Any]:
    """Home's power.stop, from the daemon's pending action and its refusal (pure).

    Args:
        pending_kind: RESTART or STOP once claimed, else None (also after a failed stop or
            restart, which clears the mark).
        refusal: why a new stop is refused now (Dashboard._pending_refusal()), or None.
        managed: whether this process is the daemon unit's main process.
        stop_error: the last queued stop that failed, or None.

    Returns:
        {"available", "reason", "pending", "error"}: available unless the daemon is not
        unit-managed, or a restart or stop is pending, or an update runs (EC-51); "pending" is
        True from the Stop or Stop everything click until the process dies, and False after a
        failed stop, mirroring restart.pending. The launcher reads `power.stop.pending` to wait
        for a stop in progress before it starts IgorLM again (bug_stop_everything_relaunch_race
        Phase B)."""
    reason = refusal or (None if managed.managed else managed.reason or NOT_MANAGED)
    return {"available": reason is None, "reason": reason, "pending": pending_kind == STOP,
            "error": stop_error}


def bench_block(hold: Mapping | None) -> dict | None:
    """Home's "bench" (feature_igorlm_bench FR-C16): {"line", "entry", "ends_by", "others"}
    of the live benchmark session's hold, the line from lmstudio_jobs.bench_line() and, on a
    shared host, the other-callers notice (lmstudio_jobs.others_line, feature_shared_lmstudio_
    keeper FR-K20; None otherwise); None without a session."""
    if hold is None:
        return None
    return {"line": lmstudio_jobs.bench_line(hold), "entry": hold.get("entry"),
            "ends_by": lmstudio_jobs.session_ends(hold),
            "others": lmstudio_jobs.others_line(hold)}


class Dashboard:
    """The dashboard routes' state and handlers for one daemon process.

    Args:
        identity: this process (Identity).
        jobs: () -> perf_job.Runner, called once, on first use.
        control: the service-control port (SYSTEMD in the daemon).
        setup: () -> the last setup checklist (setup_check.evaluate()'s result) this process
            built, or None: Home never runs the checklist itself (NFR-2: no `lms`, no
            discovery).
        delay_s: how long after the 202 the restart (or stop) is queued.
        power: Unload and Quit LM Studio (lmstudio_power.Power over the daemon's ports), or
            None where this process has none (those routes then answer 503).
        update_dir: where the update's record and log are (update_job); the state dir
            (briefing_log.state_dir()) when None.
        profiles: () -> profiles_api.block() for Home's Model configuration card, or None.
        release: the release install's update_source.ReleaseSource, None for a git checkout;
            update_source.for_root(identity.repo) when not given.
        benching: () -> the live bench session's hold, or None.
        keeper: () -> the model keeper's {"lines"} (feature_shared_lmstudio_keeper FR-K16), or
            None where no keeper runs or it has nothing to say.
    """

    def __init__(self, identity: Identity, jobs: Callable[[], perf_job.Runner],
                 control: Control, setup: Callable[[], Mapping | None],
                 delay_s: float = RESTART_DELAY_S, *,
                 power: lmstudio_power.Power | None = None,
                 update_dir: str | None = None,
                 profiles: Callable[[], dict] | None = None,
                 release: update_source.ReleaseSource | None | object = _AUTO,
                 benching: Callable[[], Mapping | None] | None = None,
                 keeper: Callable[[], dict | None] | None = None) -> None:
        self.identity = identity
        # The release install's update source, or None on a git checkout (update_source).
        self._release: update_source.ReleaseSource | None = (
            update_source.for_root(identity.repo) if release is _AUTO else
            release if isinstance(release, update_source.ReleaseSource) else None)
        self._jobs, self._control, self._setup, self._delay_s = jobs, control, setup, delay_s
        self._power = power
        self._profiles = profiles
        self._benching = benching
        self._keeper = keeper
        self._check_lock = threading.Lock()      # one Check for updates at a time
        # The last Check for updates: (when, its error or None). Written under _check_lock,
        # read as one tuple (a single reference, so a reader never sees half of it).
        self._last_check: tuple[float, str | None] | None = None
        self._updater = update_job.Updater(run=control.run_transient,
                                           status=control.transient_status,
                                           state_dir=update_dir)
        self._savings = dashboard_state.SavingsCache()
        self._runner_lock = threading.Lock()     # the Runner is made once
        self._restart_lock = threading.Lock()    # the pending action and the last failures
        self._autostart_lock = threading.Lock()  # one start-at-login change at a time
        self._runner: perf_job.Runner | None = None
        self._pending: str | None = None         # RESTART or STOP, once queued
        self._restart_error: str | None = None
        self._stop_error: str | None = None

    # ---- Home ----
    def home(self) -> dict:
        """GET /settings/api/home: dashboard_state.home() plus {"restart": {"pending",
        "error"}} (the last queued restart that failed, or None), "history_scan"
        (history_scan_api.state()), {"autostart": ...} (dashboard_state.autostart(): the
        start-at-login switch, FR-23), {"power": {"stop": stop_block()'s {"available",
        "reason", "pending", "error"}, "lmstudio": {"available", "reason", "kind",
        "running"}}} (Phase 7) and "profiles" (profiles_api.block(), feature_model_profiles
        Task 4.2; None without the port), and "bench" (bench_block(): the live benchmark
        session's line, feature_igorlm_bench FR-C16; None without one), and "keeper" (the
        model keeper's lines, feature_shared_lmstudio_keeper FR-K16; None without). The daemon
        block's "advice" is install_advice() of this tree (FR-15)."""
        managed = self._control.managed()
        ident = self.identity
        daemon = {"pid": ident.pid, "repo": ident.repo, "commit": ident.commit,
                  "started": ident.started, "managed": managed.managed,
                  "managed_reason": managed.reason, "advice": install_advice(ident.repo)}
        release = self._release.facts() if self._release else None
        fresh = self._release.freshness(ident.commit, release) if self._release else None
        facts = dashboard_state.gather_home(boot_id=ident.boot_id, daemon=daemon,
                                            savings=self._savings, setup=self._setup(),
                                            job=self.runner().job(), repo=ident.repo,
                                            freshness=fresh)
        with self._restart_lock:
            restart = {"pending": self._pending == RESTART, "error": self._restart_error}
            stop = stop_block(self._pending, self._pending_refusal(), managed, self._stop_error)
        extra = {"release": release} if release is not None else {}
        return dict(dashboard_state.home(facts), restart=restart,
                    history_scan=history_scan_api.state(),
                    autostart=dashboard_state.autostart(managed.managed,
                                                        self._control.at_login()),
                    power={"stop": stop, "lmstudio": self._lmstudio_block()},
                    profiles=self._profiles() if self._profiles else None,
                    bench=bench_block(self._benching() if self._benching else None),
                    keeper=self._keeper() if self._keeper else None, **extra)

    def _lmstudio_block(self) -> dict:
        if self._power is None:
            return lmstudio_power.status_block(False, None, False) | {"reason": NO_POWER}
        return self._power.status()

    def set_mode(self, body: Mapping) -> Reply:
        """POST /settings/api/mode {"mode"}: 200 and the Home payload; 400 for an unknown or
        unavailable mode (routing_mode's own reason); 409 with SAVED_REFUSAL while a model
        list is saved (FR-2)."""
        mode = _mode_of(body)
        if mode is None:
            return 400, {"error": "the body must be {\"mode\": str}"}
        try:
            routing_mode.write_mode(mode)      # checks a saved list first, then the mode
        except ValueError as e:
            saved = str(e) == routing_mode.SAVED_REFUSAL
            return (409 if saved else 400), {"error": str(e)}
        except OSError as e:
            return 503, {"error": f"the routing mode could not be written: {e}"}
        return 200, self.home()

    def set_footer(self, body: Mapping) -> Reply:
        """POST /settings/api/footer {"mode"}: 200 and the Home payload; 400 for a mode that is
        not one of capacity.MODES (FR-3)."""
        mode = _mode_of(body)
        if mode not in capacity.MODES:
            return 400, {"error": f"the footer mode must be one of: {', '.join(capacity.MODES)}"}
        try:
            capacity.mode_setting().write(mode)
        except OSError as e:
            return 503, {"error": f"the footer mode could not be written: {e}"}
        return 200, self.home()

    # ---- Start at login (Phase 6 FR-23) ----
    def set_autostart(self, body: Mapping) -> Reply:
        """POST /settings/api/autostart {"enabled": bool}: 200 and the Home payload once both
        units are enabled (or disabled); 400 for another body; 409 with the reason when the
        switch is unavailable (off Linux, a daemon systemd did not start, units that cannot be
        read), checked again here, not only on the page; 503 with systemctl's error when a
        change failed, after service_control changed back what it had changed (EC-32)."""
        on = body.get("enabled")
        if not isinstance(on, bool):
            return 400, {"error": "the body must be {\"enabled\": true or false}"}
        with self._autostart_lock:          # two clicks never interleave their enables
            current = self._control.at_login()
            block = dashboard_state.autostart(self._control.managed().managed, current)
            if not block["available"]:
                return 409, {"error": block["reason"]}
            outcome = self._control.set_at_login(on, current)
        if not outcome.ok:
            print(f"igorlm: the dashboard's start-at-login change failed: {outcome.message}",
                  file=sys.stderr)
            return 503, {"error": f"start at login could not be turned {'on' if on else 'off'}: "
                                  f"{outcome.message}"}
        return 200, self.home()

    # ---- Restart (Task 2.3) and Stop (Phase 7 FR-30, FR-33) ----
    def _pending_refusal(self) -> str | None:
        """Why a new restart, stop or update is refused now (called under _restart_lock), or
        None: a restart or stop already queued, or an update being started or running
        (EC-51; update_job.Updater.running() reads its record, and asks systemd only while
        the run's outcome is not yet known)."""
        return self._service_pending() or (UPDATE_RUNNING if self._updater.running() else None)

    def _service_pending(self) -> str | None:
        """Why: a restart or a stop already queued (called under _restart_lock), or None."""
        if self._pending == RESTART:
            return ALREADY_RESTARTING
        return ALREADY_STOPPING if self._pending == STOP else None

    def _claim(self, kind: str) -> Reply | None:
        """Mark `kind` pending, or the 409 that refuses it: one already pending (two POSTs
        queue one action), or this process is not the daemon unit's MainPID (restart_self()
        and stop_self() do not check that, so this does, freshly, every time; FR-5, EC-10)."""
        with self._restart_lock:          # held across the check
            refusal = self._pending_refusal()
            if refusal:
                return 409, {"error": refusal}
            managed = self._control.managed()
            if not managed.managed:
                return 409, {"error": managed.reason or NOT_MANAGED}
            self._pending = kind
            if kind == RESTART:
                self._restart_error = None
            else:
                self._stop_error = None
        return None

    def _queue(self, kind: str) -> None:
        """Run the claimed `kind` `delay_s` from now on a timer thread, so the answer leaves
        first."""
        timer = threading.Timer(self._delay_s, self._run_queued, args=(kind,))
        timer.daemon = True
        timer.start()

    def restart(self) -> Reply:
        """POST /settings/api/restart: 409 when a restart or stop is already pending, or when
        this process is not unit-managed; else 202 {"boot_id": this process's}, with the
        restart queued `delay_s` later on a timer thread."""
        refused = self._claim(RESTART)
        if refused:
            return refused
        self._queue(RESTART)
        return 202, {"boot_id": self.identity.boot_id}

    def stop(self) -> Reply:
        """POST /settings/api/stop: as restart(), but the queued action is the stop of the
        balancer and then the daemon unit (FR-30; service_control.stop_self()). The page shows
        its fixed stopped message and stops polling; nothing restarts IgorLM but the app
        launcher."""
        refused = self._claim(STOP)
        if refused:
            return refused
        self._queue(STOP)
        return 202, {"boot_id": self.identity.boot_id}

    def stop_all(self) -> Reply:
        """POST /settings/api/stop-all (FR-33): the stop is claimed first, so a daemon that
        cannot be stopped (409) quits no LM Studio; then Quit LM Studio runs (it may take
        lmstudio_power.QUIT_WAIT_S), then the stop is queued. 202 {"lmstudio": the quit's
        answer, "boot_id", "text"}; the stop is queued whatever the quit answered."""
        refused = self._claim(STOP)
        if refused:
            return refused
        try:
            _status, quit_answer = self.quit_lmstudio()
        finally:
            self._queue(STOP)
        said = quit_answer.get("text") or quit_answer.get("error") or ""
        return 202, {"lmstudio": quit_answer, "boot_id": self.identity.boot_id,
                     "text": f"LM Studio: {said}. IgorLM stops in a moment."}

    def _run_queued(self, kind: str) -> None:
        """The timer thread: queue the unit restart or stop. Success ends this process soon
        (service_control reports the cgroup kill of its own systemctl as queued, never as a
        failure: FR-4); a failure clears the pending mark, so Home shows the error and it can
        be tried again, and is printed to the journal."""
        outcome = (self._control.restart if kind == RESTART else self._control.stop)()
        if outcome.ok:
            return
        print(f"igorlm: the dashboard's {kind} failed: {outcome.message}", file=sys.stderr)
        with self._restart_lock:
            self._pending = None
            if kind == RESTART:
                self._restart_error = outcome.message
            else:
                self._stop_error = outcome.message

    # ---- Update (Phase 9 FR-51, FR-52, EC-51) ----
    def _ssh(self) -> dict[str, str]:
        """The SSH agent a fetch of origin can use: the user manager's, else this daemon's
        (update_job.ssh_environment())."""
        manager, _why = self._control.manager_env()
        return update_job.ssh_environment(manager, os.environ)

    def _fetch_note(self, fetched: float | None,
                    ssh: Mapping[str, str] | None = None) -> str | None:
        """update_job.fetch_note() for this checkout, last fetched at `fetched`: set only for
        an ssh origin with no agent. The user manager is asked only for an ssh origin, when
        `ssh` is not given."""
        origin = dashboard_state.origin_url(self.identity.repo)
        if not update_job.is_ssh_url(origin):
            return None
        return update_job.fetch_note(self._ssh() if ssh is None else ssh, origin, fetched)

    def update_state(self) -> dict:
        """GET /settings/api/update: update_job.answer() for the last run (idle with none),
        with "pending", the commits an update would pull (dashboard_state.pending_commits():
        as of the last fetch; nothing is fetched), "fetched_at" (when this checkout last
        fetched, dashboard_state.fetched_at(), or None), "fetch_note" (why an update's
        fetch cannot reach origin, or None) and "fetch_error" (_fetch_error()). On a release
        install: the release source's fields instead (ReleaseSource.state_extra())."""
        if self._release:
            facts = self._release.facts()
            return dict(self._updater.status(self._release.pending(facts)),
                        **self._release.state_extra(facts))
        repo = self.identity.repo
        fetched, failed = dashboard_state.fetch_head_state(repo)
        return dict(self._updater.status(dashboard_state.pending_commits(repo)),
                    fetched_at=fetched, fetch_note=self._fetch_note(fetched),
                    fetch_error=self._fetch_error(fetched, failed))

    def _fetch_error(self, fetched: float | None, failed: bool) -> str | None:
        """Why the last fetch of origin failed, or None (bug_update_fetch_failure FR-6, D-3 (a)):
        this daemon's last Check for updates' error while no fetch has worked since it, else
        FETCH_FAILED_TEXT when the newest FETCH_HEAD is empty (`failed`: a failed fetch from any
        process, and what is left after a daemon restart), else None. `fetched` and `failed`
        are dashboard_state.fetch_head_state()'s."""
        last = self._last_check
        if last is not None and last[1] and (fetched is None or fetched <= last[0]):
            return last[1]
        if failed:
            return FETCH_FAILED_TEXT
        return None

    def check_updates(self, _body: Mapping) -> Reply:
        """POST /settings/api/update/check {}: `git fetch --quiet origin` for this checkout,
        from the daemon itself (it restarts nothing), with the SSH agent an update would get,
        at most dashboard_state.FETCH_TIMEOUT_S. 200 {"pending", "behind", "fetched_at"};
        503 {"error": git's reason}, which GET keeps as "fetch_error" until a fetch works
        (_last_check); 409 while an update is being started or runs
        (its own fetch and pull hold the checkout) or another check does. The check holds
        _check_lock throughout, and its look at the update is under _restart_lock, where
        update() looks at _check_lock, so a check and an update never overlap."""
        if not self._check_lock.acquire(blocking=False):
            return 409, {"error": CHECK_RUNNING}
        try:
            with self._restart_lock:
                if self._updater.running():
                    return 409, {"error": UPDATE_RUNNING}
            if self._release:
                return self._release.check()
            repo = self.identity.repo
            env = dashboard_state.fetch_env(self._ssh(), os.environ)
            why = dashboard_state.fetch_origin(repo, env)
            self._last_check = (time.time(), why)
            if why:
                return 503, {"error": why}
            fresh = dashboard_state.freshness_facts(self.identity.commit, repo)
            return 200, {"pending": dashboard_state.pending_commits(repo),
                         "behind": fresh["behind"],
                         "fetched_at": dashboard_state.fetched_at(repo)}
        finally:
            self._check_lock.release()

    def update(self, body: Mapping) -> Reply:
        """POST /settings/api/update {"stash": bool}: start `igorlmctl update` (`--stash`
        when asked) in a transient unit (update_job.Updater.launch()).

        Refused with 409, in this order and before anything runs: a restart or stop pending
        (_service_pending()); a daemon systemd did not start (the update restarts the units,
        which would not restart this process); an update being started or running
        (Updater.claim()) or a Check for updates fetching; a checkout with no upstream, or not
        behind it as of the last fetch.
        The unit gets the SSH agent (_ssh()); with none for an ssh origin, the log says so.
        400 when "stash" is there and not a bool; 503 when the run could not be started.
        202 {"unit"} otherwise."""
        stash = body.get("stash", False)
        if not isinstance(stash, bool):
            return 400, {"error": "the body must be {\"stash\": true or false}"}
        if self._release:
            return self._release_update(stash)
        refused = self._claim_run()
        if refused:
            return refused
        try:
            fresh = dashboard_state.freshness_facts(self.identity.commit, self.identity.repo)
            if not fresh["upstream"]:
                return 409, {"error": NO_UPSTREAM}
            if fresh["behind"] <= 0:
                error = self._fetch_error(*dashboard_state.fetch_head_state(self.identity.repo))
                return 409, {"error": UP_TO_DATE.format(upstream=fresh["upstream"]) +
                             (LAST_FETCH_FAILED.format(error=error) if error else "")}
            ssh = self._ssh()
            note = self._fetch_note(dashboard_state.fetched_at(self.identity.repo), ssh)
            return self._updater.launch(self.identity.repo, stash, ssh, note)
        finally:
            self._updater.release()

    def _claim_run(self) -> Reply | None:
        """update()'s refusals, in order, then Updater.claim(): a 409 Reply, or None once the
        run is claimed (the caller releases it)."""
        with self._restart_lock:              # a restart or stop cannot be claimed meanwhile
            refusal = self._service_pending()
            if refusal:
                return 409, {"error": refusal}
            managed = self._control.managed()
            if not managed.managed:
                return 409, {"error": managed.reason or NOT_MANAGED}
            if self._check_lock.locked():     # a Check for updates is fetching right now
                return 409, {"error": CHECK_RUNNING}
            if not self._updater.claim():     # one starting or running: the same refusal
                return 409, {"error": UPDATE_RUNNING}
        return None

    def _release_update(self, stash: bool) -> Reply:
        """update() on a release install: the release client's update in a transient unit,
        when the last check found a newer version (as the git path needs commits to pull)."""
        release = self._release
        if release is None or stash:
            return 400, {"error": NO_STASH}
        refused = self._claim_run()
        if refused:
            return refused
        try:
            facts = release.facts()
            if not facts["available"]:
                return 409, {"error": RELEASE_CURRENT.format(version=facts["version"],
                                                             channel=facts["channel"])}
            return self._updater.launch(self.identity.repo, False, argv=release.update_argv())
        finally:
            self._updater.release()

    def rollback(self, body: Mapping) -> Reply:
        """POST /settings/api/update/rollback {"restore_state": bool}: run `python -m
        igorlm.release rollback [--restore-state]` as update() runs an update (the same
        refusals, record, log and outcome). 409 on a git checkout or with no complete previous
        version; 400 for another body."""
        restore = body.get("restore_state", False)
        if not isinstance(restore, bool):
            return 400, {"error": "the body must be {\"restore_state\": true or false}"}
        release = self._release
        if release is None:
            return 409, {"error": NOT_RELEASE}
        why = release.rollback_refusal()
        if why:
            return 409, {"error": why}
        refused = self._claim_run()
        if refused:
            return refused
        try:
            return self._updater.launch(self.identity.repo, False,
                                        argv=release.rollback_argv(restore))
        finally:
            self._updater.release()

    def release_channel(self, body: Mapping) -> Reply:
        """POST /settings/api/release/channel (update_source.ReleaseSource.set_channel)."""
        if self._release is None:
            return 409, {"error": NOT_RELEASE}
        return self._release.set_channel(body)

    def release_token(self, body: Mapping) -> Reply:
        """POST /settings/api/release/token (update_source.ReleaseSource.set_token): the reply is
        only {"token": "set"|"built in"|"not set"|"not used (public channel)"}."""
        if self._release is None:
            return 409, {"error": NOT_RELEASE}
        return self._release.set_token(body)

    # ---- LM Studio (Phase 7 FR-31, FR-32) ----
    def unload(self) -> Reply:
        """POST /settings/api/lmstudio/unload: lmstudio_power.Power.unload()."""
        if self._power is None:
            return 503, {"error": NO_POWER}
        return self._power.unload()

    def quit_lmstudio(self) -> Reply:
        """POST /settings/api/lmstudio/quit: lmstudio_power.Power.quit()."""
        if self._power is None:
            return 503, {"error": NO_POWER}
        return self._power.quit()

    # ---- Performance (Tasks 2.2, 2.4) ----
    def runner(self) -> perf_job.Runner:
        """The process's one report job runner, made on first use."""
        with self._runner_lock:
            if self._runner is None:
                self._runner = self._jobs()
            return self._runner

    def _performance(self, job: Mapping | None) -> dict[str, Any]:
        """dashboard_state.performance() over the report now and `job`, with this process's
        boot_id (the page notices a restart from any poll) and "history_scan" (its Off
        warning shows on this tab too, FR-21)."""
        doc = dashboard_state.performance(dashboard_state.report_facts(), job)
        return dict(doc, boot_id=self.identity.boot_id, history_scan=history_scan_api.state())

    def performance(self) -> dict:
        """GET /settings/api/performance: {"boot_id", "report", "job"}."""
        return self._performance(self.runner().job())

    def refresh(self) -> Reply:
        """POST /settings/api/performance/refresh: 202 {"boot_id", "report", "job", "already":
        False} when a build started; 200 with "already": True and the running job when one
        runs (FR-7: a second click, from any tab, starts nothing)."""
        started = self.runner().start()
        return (200 if started.already else 202), dict(self._performance(started.job),
                                                       already=started.already)

    def performance_data(self) -> Reply:
        """GET /settings/api/performance/data: 200 with the data file beside the report and
        {"built_at": its mtime, "boot_id"} at the top level, or 404 {"error"} before any build.
        The path is the report's own (performance.data_path_for); no request names a file,
        and nothing here starts a build (NFR-60: only Refresh does, U-5)."""
        found = report_data(perf_report.data_path_for(dashboard_state.report_path()))
        if found is None:
            return 404, {"error": NO_DATA_TEXT}
        doc, mtime = found
        return 200, dict(doc, built_at=mtime, boot_id=self.identity.boot_id)

    @staticmethod
    def report() -> bytes | None:
        """GET /settings/api/performance/report: the stamped report's bytes, or None (404).
        The path is dashboard_state.report_path() only; no request names a file."""
        return stamped_report(dashboard_state.report_path())


def install_advice(repo: str, env: Mapping[str, str] | None = None) -> dict:
    """FR-15 for Home (bug_release_install_fresh_findings): what home.html advises for a tree
    the daemon does not serve. This host's release install is the daemon's own app when it runs
    from one, else the configured app root; its stable root, its versions/ dir and
    launch.install_fix() of it let the page pick the release's installer for that root or any
    of its versions, and launch.INSTALL_FIX for anything else (all three None with no
    release); "noun" is what this daemon's own tree is called ("install" or "checkout")."""
    try:
        app = layout.release_app_dir(repo) or layout.app_root(env)
    except layout.LayoutError:
        app = None
    noun = launch.install_noun(repo)
    current = os.path.join(app, layout.CURRENT) if app else None
    if current is None or not os.path.isdir(current):
        return {"release_root": None, "release_versions": None, "release": None, "noun": noun}
    root = layout.stable_root(current)
    return {"release_root": root,
            "release_versions": os.path.join(os.path.dirname(root), layout.VERSIONS),
            "release": launch.install_fix(root), "noun": noun}


def identity(boot_id: str, repo: str, commit: str) -> Identity:
    """This process's Identity, started now."""
    return Identity(boot_id=boot_id, pid=os.getpid(), repo=repo, commit=commit,
                    started=time.time())
