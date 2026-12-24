"""Home's Update button: one `igorlmctl update` run, its record and its outcome
(feature_dashboard Phase 9: FR-51, FR-52, EC-50, EC-51).

The update runs OUTSIDE the daemon's cgroup, as a transient user unit
(service_control.run_transient(): `systemd-run --user --unit=igorlm-update-<local time>
--collect ...`). `igorlmctl update` re-runs the installer and restarts igorlm.service, and
that restart ends every process in the daemon's cgroup, so a child of the daemon would be killed
mid-install (the self-kill bug_daemon_slow_stop fixed for Stop). In a unit of its own it lives
on while the daemon is restarted under it.

So the daemon that started a run is usually not the one that sees it end. Everything a later
daemon needs is in the state directory (briefing_log.state_dir(), the same for every daemon of
this user):

  update-job.json   the record: {"unit", "started", "stash", "command", "final"}; "final" is
                    None until the run's outcome is known, then {"state": done|refused|failed},
                    so a settled run is never asked about again
  update.log        the run's stdout and stderr (the unit appends to it), truncated by each new
                    run; GET /settings/api/update shows its last LOG_TAIL_LINES lines

The outcome comes from two facts: the transient unit's status (service_control
.transient_status(): LoadState, ActiveState, Result, ExecMainStatus) and the log's own lines.
--collect unloads the unit as soon as it ends, so after the run a status read usually says
"not-found"; the log then decides (it holds this run only: each run truncates it): do_update's
last line, "updated (was ...)" or "already current", is done, its "REFUSING: you have local
changes" is refused (with the files it lists), and anything else (a run killed before its last
line, or one whose fetch failed: "fetch FAILED: <git's reason>", exit 1, nothing pulled) is
failed (EC-50; bug_update_fetch_failure FR-7, whose reason the answer's "failed_reason"
carries). A loaded unit that has
ended is judged by its exit status (0 done, 2 with the refusal refused, else failed). A status
that cannot be read leaves a run "running" until its log ends, or until it is older than
STALE_S, the unit's own time limit plus a margin, so nothing is "running" forever.

A release install (feature_release_updates FR-13, Task 3.3) runs the same way: the unit runs
release_command() (`python -m igorlm.release update|rollback` on the resolved versions/<v>
interpreter) instead of `igorlmctl update`, and the outcome is read from the same record and
log with the vocabulary both updaters share (igorlm/update_result.py): "updated to <v> (was
<v>)", "already current at <v>" and a requested rollback are done, "REFUSING: <code>: <why>" is
refused, "FAILED: <why>" and an automatic "rolled back to <v>: <why>" are failed, with the reason
as "failed_reason". The unit gets IGORLM_APP_DIR from the daemon when it is set, never the
release token: a detached update reads <config>/release-token (0600) itself.

The pure functions (parse_refusal, derive, current, answer, ...) take plain data; Updater
reads and writes the files and asks service_control, under one lock.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

from igorlm import briefing_log
from igorlm import service_control
from igorlm import statefile
from igorlm import update_result as ur
from igorlm.hostos import files as hostfiles
from igorlm.hostos import launchers as hostlaunchers

IDLE, RUNNING, DONE, REFUSED, FAILED = "idle", "running", "done", "refused", "failed"
FINAL_STATES = frozenset({DONE, REFUSED, FAILED})
RECORD_FILE = "update-job.json"
LOG_FILE = "update.log"
UNIT_PREFIX = "igorlm-update-"
_UNIT_RE = re.compile(r"igorlm-update-\d{8}-\d{6}")
DESCRIPTION = "IgorLM update (Home's Update button)"
LIMIT_S = 1800                    # the unit's RuntimeMaxSec: systemd ends a run that hangs
STALE_S = LIMIT_S + 120           # an unreadable unit older than this has ended
LOG_TAIL_LINES = 40
LOG_READ_BYTES = 64 * 1024        # the log's end is read, never the whole file
CHANGED_FILES_MAX = 200
UPDATE_RUNNING = ur.UPDATE_RUNNING
# do_update's own lines, owned by update_result (tests/test_update_job.py and
# tests/test_update_result.py pin them to the script).
REFUSAL_MARK = ur.GIT_REFUSAL_MARK
REFUSAL_REASON = ur.GIT_REFUSAL_REASON
# A fetch that fails stops the run with exit 1 (bug_update_fetch_failure FR-1):
# "  fetch FAILED: <git's reason> — nothing changed, still at <sha>".
FETCH_FAIL_MARK = ur.FETCH_FAIL_MARK
_FETCH_FAIL_RE = re.compile(r"^  " + re.escape(FETCH_FAIL_MARK) + r" (.*?) — nothing changed",
                            re.MULTILINE)
_CHANGED_INDENT = "    "          # do_update indents `git status --short` by four spaces
_DONE_RE = ur.DONE_RE                 # both updaters' done lines (update_result)
RELEASE_ACTIONS = ("update", "rollback")
Reply = tuple[int, dict]


# ---- pure: names, the command, the unit's settings -----------------------------------------
def unit_name(now: float) -> str:
    """igorlm-update-YYYYmmdd-HHMMSS (local time): one run per second at most, and the
    single-flight check makes it one at a time."""
    return UNIT_PREFIX + time.strftime("%Y%m%d-%H%M%S", time.localtime(now))


def valid_unit(unit: Any) -> bool:
    """Whether `unit` is a name unit_name() makes: a record's unit is passed to systemctl only
    then."""
    return isinstance(unit, str) and _UNIT_RE.fullmatch(unit) is not None


def command(repo: str, stash: bool) -> list[str]:
    """<repo>/bin/igorlmctl update [--stash]: a git checkout's update, through the checkout's
    own launcher of the control command on this system (bin/igorlmctl, or bin\\igorlmctl.cmd
    where no file starts by its `#!` line: igorlm.hostos.launchers.command). Both start
    igorlm/ctl.py, the one implementation of `update`."""
    launcher = os.path.join(repo, "bin", hostlaunchers.command("igorlmctl"))
    return [launcher, "update", *(["--stash"] if stash else [])]


def release_command(app_root: str, action: str, restore_state: bool = False) -> list[str]:
    """A release install's update or rollback: `python -m igorlm.release <action>` on the
    RESOLVED versions/<v> interpreter and tree (updater.detached_argv, EC-25), because the run
    switches `current` under itself. ValueError for another action; LayoutError when nothing
    is current."""
    if action not in RELEASE_ACTIONS:
        raise ValueError(f"not a release action: {action!r}")
    from igorlm.release import layout, updater     # the release client, only when it runs
    extra = ["--restore-state"] if action == "rollback" and restore_state else []
    return updater.detached_argv(layout.Layout(app_root), [action, *extra])


def properties() -> tuple[str, ...]:
    """The transient unit's extra properties: a time limit, so a hung run (a fetch that never
    answers) ends, and Restart and Stop are not refused forever."""
    return (f"RuntimeMaxSec={LIMIT_S}",)


def environment(path: str, home: str, ssh: Mapping[str, str] | None = None) -> dict[str, str]:
    """The unit's environment: PATH, the daemon's with ~/.local/bin first when it is missing;
    the SSH agent `ssh` (ssh_environment()); and no_prompt(), so update's own fetch never
    waits on a prompt nobody can answer. A user unit gets the user manager's PATH, which
    usually lacks ~/.local/bin, where the installer looks for the `claude` CLI (its steps
    9-11); a terminal's `igorlmctl update` has it."""
    local_bin = os.path.join(home, ".local", "bin")
    parts = [p for p in path.split(os.pathsep) if p]
    if local_bin not in parts:
        parts.insert(0, local_bin)
    return {"PATH": os.pathsep.join(parts), **(ssh or {}), **no_prompt(), **_app_dir()}


def _app_dir() -> dict[str, str]:
    """IGORLM_APP_DIR when the daemon has one (a release install outside the default app
    root): a transient unit gets the user manager's environment, not the daemon's, so the
    release updater would otherwise look for the install in the default place. The release
    token is never passed: a detached update reads <config>/release-token (0600) itself."""
    value = os.environ.get("IGORLM_APP_DIR", "")
    return {"IGORLM_APP_DIR": value} if value else {}


def no_prompt() -> dict[str, str]:
    """The variables that keep a background `git fetch` from prompting: no terminal prompt
    (GIT_TERMINAL_PROMPT=0); an empty GIT_ASKPASS, which skips git's whole askpass chain
    (core.askPass and a desktop's SSH_ASKPASS too; git tries askpass BEFORE it looks at
    GIT_TERMINAL_PROMPT); and no ssh askpass (SSH_ASKPASS_REQUIRE=never). ssh itself then has
    no way to ask: the fetch has no terminal (a session of its own, or a systemd unit) and its
    stdin is /dev/null, so a passphrase or host-key question fails at once. GIT_SSH_COMMAND is
    deliberately left alone: setting it would override core.sshCommand and GIT_SSH (a deploy
    key, another ssh)."""
    return {"GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", "SSH_ASKPASS_REQUIRE": "never"}


# ---- pure: the SSH agent update's fetch needs ------------------------------------------------
SSH_KEYS = ("SSH_AUTH_SOCK", "SSH_AGENT_PID")
# A possibility, not an observed failure: a key with no passphrase fetches with no agent. An
# update whose fetch fails stops (bug_update_fetch_failure D-1): it never deploys the commits
# fetched last.
NO_AGENT_NOTE = ("may not reach origin (no SSH agent in IgorLM's environment): the update "
                 "stops if its fetch cannot reach origin (last fetched {when})")


def ssh_environment(manager: Mapping[str, str], daemon: Mapping[str, str]) -> dict[str, str]:
    """SSH_AUTH_SOCK and SSH_AGENT_PID for a fetch over ssh: the user manager's (where a desktop
    session puts its agent), else the daemon's own; {} when neither has a socket. The two keys
    always come from the same place."""
    for source in (manager, daemon):
        if source.get("SSH_AUTH_SOCK"):
            return {k: source[k] for k in SSH_KEYS if source.get(k)}
    return {}


def is_ssh_url(url: Any) -> bool:
    """Whether git reaches `url` over ssh: ssh://, git+ssh://, ssh+git://, or the scp form
    [user@]host:path (a colon before any slash). A path or another scheme is not."""
    if not isinstance(url, str) or not url:
        return False
    if "://" in url:
        return url.split("://", 1)[0].lower() in ("ssh", "git+ssh", "ssh+git")
    if url.startswith(("/", ".", "~")):
        return False
    colon, slash = url.find(":"), url.find("/")
    return colon > 0 and (slash < 0 or colon < slash)


def fetch_note(ssh: Mapping[str, str], origin: str | None, fetched: float | None) -> str | None:
    """NO_AGENT_NOTE with the last fetch's local time ("never" when there was none), when
    origin is reached over ssh and there is no agent to reach it with; else None."""
    if not is_ssh_url(origin) or ssh.get("SSH_AUTH_SOCK"):
        return None
    when = "never" if fetched is None else \
        _dt.datetime.fromtimestamp(fetched).strftime("%Y-%m-%d %H:%M")
    return NO_AGENT_NOTE.format(when=when)


# ---- pure: reading update's output ----------------------------------------------------------
def parse_refusal(text: str) -> tuple[str | None, list[str]]:
    """(REFUSAL_REASON, the changed files) when `text` holds do_update's refusal, else
    (None, []). The files are the `git status --short` lines that follow the refusal, each
    without its four-space indent and its two status letters; a rename ("a -> b") and a quoted
    path are kept whole."""
    lines = text.splitlines()
    marks = [i for i, line in enumerate(lines) if line.strip() == REFUSAL_MARK]
    if not marks:
        return None, []
    files = []
    for line in lines[marks[-1] + 1:]:
        if not line.startswith(_CHANGED_INDENT) or len(files) >= CHANGED_FILES_MAX:
            break
        entry = line[len(_CHANGED_INDENT):]
        path = entry[3:] if len(entry) > 3 and entry[2] == " " else entry.strip()
        if path:
            files.append(path)
    return REFUSAL_REASON, files


def parse_fetch_failure(text: str) -> str | None:
    """git's reason on do_update's last "fetch FAILED:" line (without " — nothing changed,
    still at <sha>"), or None when `text` has no such line."""
    reasons = _FETCH_FAIL_RE.findall(text)      # do_update's own indent, as _DONE_RE
    return reasons[-1].strip() if reasons else None


def _refused(text: str) -> bool:
    """Whether the log holds either updater's refusal (git's local changes, or a release
    refusal: update_result)."""
    return bool(parse_refusal(text)[0] or ur.release_refusal(text))


def _from_log(text: str) -> str | None:
    """The outcome update's own last lines show, or None when they show none yet. A release
    run's failure line (an automatic rollback included) is failed at once."""
    if _refused(text):
        return REFUSED
    if ur.release_failure(text):
        return FAILED
    return DONE if _DONE_RE.search(text) else None


def _from_exit(text: str, status: service_control.TransientStatus) -> str:
    """The outcome of a unit that has ended and is still loaded: its exit status and Result."""
    if status.exit_status == 0 and status.result in ("success", ""):
        return DONE
    if status.exit_status == 2 and _refused(text):
        return REFUSED
    return FAILED


def derive(record: Mapping, status: service_control.TransientStatus, text: str,
           now: float) -> str:
    """The state of the run `record` names, from its unit's `status` and its log `text`
    (module docstring). Pure."""
    if status.error is None and status.loaded:
        return RUNNING if status.active else _from_exit(text, status)
    ended = _from_log(text)
    if ended:
        return ended
    if status.error is None:          # not loaded: collected, so ended without its last line
        return FAILED
    started = record.get("started")
    if not isinstance(started, (int, float)) or now - started > STALE_S:
        return FAILED
    return RUNNING


def ask_about(record: Mapping | None) -> str | None:
    """The unit (with .service) whose status decides `record`'s outcome, or None when nothing
    needs asking: no record, an outcome already kept, or a unit name unit_name() did not make
    (never passed to systemctl)."""
    if not record or _kept(record) or not valid_unit(record.get("unit")):
        return None
    return record["unit"] + ".service"


def _kept(record: Mapping) -> str | None:
    final = record.get("final")
    state = final.get("state") if isinstance(final, Mapping) else None
    return state if state in FINAL_STATES else None


def current(record: Mapping | None, status: service_control.TransientStatus | None,
            text: str, now: float) -> str:
    """The run's state: idle with no record, the kept outcome when there is one, failed for a
    record whose unit name is not one of ours, else derive() over `status` (None: not asked,
    which ask_about() says only for those cases). Pure."""
    if not record:
        return IDLE
    kept = _kept(record)
    if kept:
        return kept
    if not valid_unit(record.get("unit")) or status is None:
        return FAILED
    return derive(record, status, text, now)


def settled(record: Mapping, state: str) -> dict | None:
    """`record` with `state` kept as its outcome, or None while it runs (nothing to keep)."""
    if state not in FINAL_STATES:
        return None
    return dict(record, final={"state": state})


def log_tail(text: str, lines: int = LOG_TAIL_LINES) -> str:
    """The last `lines` lines of `text`, without the trailing newline."""
    return "\n".join(text.splitlines()[-lines:])


def answer(state: str, text: str, unit: str | None, pending: list[dict]) -> dict:
    """GET /settings/api/update's answer: {"state", "log_tail", "refused_reason",
    "changed_files", "unit", "pending", "failed_reason"}; the refusal's fields only for a
    refused run, "failed_reason" (git's reason, parse_fetch_failure()) only for a failed run
    whose fetch failed."""
    reason, files = parse_refusal(text) if state == REFUSED else (None, [])
    if state == REFUSED and reason is None:
        reason = ur.release_refusal(text)          # "<code>: <why>" (update_result)
    failed = (parse_fetch_failure(text) or ur.release_failure(text)) if state == FAILED else None
    return {"state": state, "log_tail": log_tail(text), "refused_reason": reason,
            "changed_files": files, "unit": unit, "pending": list(pending),
            "failed_reason": failed}


# ---- the files -----------------------------------------------------------------------------
def record_path(state_dir: str | None = None) -> str:
    """<state>/update-job.json (briefing_log.state_dir() under the current HOME by default)."""
    return os.path.join(state_dir or briefing_log.state_dir(), RECORD_FILE)


def log_path(state_dir: str | None = None) -> str:
    """<state>/update.log, the file the transient unit appends its output to."""
    return os.path.join(state_dir or briefing_log.state_dir(), LOG_FILE)


def read_record(state_dir: str | None = None) -> dict | None:
    """The record, or None when it is absent, unreadable or not a JSON object."""
    try:
        doc = json.loads(hostfiles.read_replaced(record_path(state_dir)).decode("utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def write_record(state_dir: str | None, record: Mapping) -> None:
    """Persist `record` atomically (statefile.save_state). Raises OSError."""
    statefile.save_state(record_path(state_dir), dict(record))


def read_log(state_dir: str | None = None) -> str:
    """The log's last LOG_READ_BYTES (from a line start), or "" when there is none. Every line
    ends with "\n" in the text returned, however the file ends them: a program whose output
    goes to a file ends its lines "\r\n" on Windows, and the outcome is read from whole lines
    (update_result's patterns end at the line's end)."""
    try:
        with open(log_path(state_dir), "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - LOG_READ_BYTES))
            data = f.read(LOG_READ_BYTES)
    except OSError:
        return ""
    if len(data) == LOG_READ_BYTES and size > LOG_READ_BYTES:
        data = data[data.find(b"\n") + 1:] if b"\n" in data else b""
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n")


def _start_log(state_dir: str | None, unit: str, argv: list[str], now: float) -> None:
    """Create the state dir and truncate the log to one header line. Raises OSError."""
    path = log_path(state_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    when = _dt.datetime.fromtimestamp(now).isoformat(timespec="seconds")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"igorlm: the dashboard's Update started {unit} at {when}: {' '.join(argv)}\n")


def _append_log(state_dir: str | None, line: str) -> None:
    try:
        with open(log_path(state_dir), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as e:
        print(f"igorlm: the update log could not be written: {e}", file=sys.stderr)


# ---- the runner ----------------------------------------------------------------------------
class Updater:
    """The daemon's one Update run at a time, over the state directory's record and log.

    Args:
        run: service_control.run_transient (the TM-9 seam: a fake systemd-run on PATH).
        status: service_control.transient_status (read only).
        state_dir: where the record and the log are; briefing_log.state_dir() at each call
            when None.
        clock: the wall clock.
    """

    def __init__(self,
                 run: Callable[..., service_control.Outcome] = service_control.run_transient,
                 status: Callable[[str], service_control.TransientStatus] =
                 service_control.transient_status,
                 state_dir: str | None = None, clock: Callable[[], float] = time.time) -> None:
        self._run, self._status, self._dir, self._clock = run, status, state_dir, clock
        self._lock = threading.Lock()     # the record, the log and the launching flag
        self._launching = False

    def _state(self, record: dict | None, text: str) -> str:
        """The run's state now (called under _lock); a newly known outcome is kept."""
        if self._launching:
            return RUNNING
        unit = ask_about(record)
        status = self._status(unit) if unit else None
        state = current(record, status, text, self._clock())
        keep = settled(record, state) if unit and record else None
        if keep:
            try:
                write_record(self._dir, keep)
            except OSError as e:          # asked again next time; never fatal
                print(f"igorlm: the update record could not be written: {e}",
                      file=sys.stderr)
        return state

    def running(self) -> bool:
        """Whether a run is being started or runs now (EC-51: Restart and Stop wait for it).
        A settled run costs one small file read: its log is read only while it is not."""
        with self._lock:
            record = read_record(self._dir)
            return self._state(record, read_log(self._dir) if ask_about(record) else "") \
                == RUNNING

    def status(self, pending: list[dict]) -> dict:
        """GET /settings/api/update's answer (answer()), with `pending` as given."""
        with self._lock:
            if self._launching:           # the record and the log may still be the last run's
                return answer(RUNNING, "", None, pending)
            record = read_record(self._dir)
            text = read_log(self._dir) if record else ""
            state = self._state(record, text)
            unit = record.get("unit") if record and valid_unit(record.get("unit")) else None
        return answer(state, text, unit, pending)

    def claim(self) -> bool:
        """Mark a run as being started; False when one is already starting or running."""
        with self._lock:
            if self._launching:
                return False
            record = read_record(self._dir)
            if self._state(record, read_log(self._dir) if ask_about(record) else "") == RUNNING:
                return False
            self._launching = True
            return True

    def release(self) -> None:
        """End a claim(): the run started (its record now says so) or was not started."""
        with self._lock:
            self._launching = False

    def _started_anyway(self, unit: str, outcome: service_control.Outcome) -> bool:
        """Whether `unit` runs although systemd-run reported a failure (it timed out, or its
        answer was lost, after systemd had started the unit). Then the record stays unsettled,
        so the run is followed, and Restart and Stop stay refused while it runs (EC-51)."""
        status = self._status(unit + ".service")
        if not (status.error is None and status.loaded and status.active):
            return False
        print(f"igorlm: systemd-run reported {outcome.message!r}, but {unit} runs",
              file=sys.stderr)
        with self._lock:
            _append_log(self._dir, f"igorlm: systemd-run reported a failure, but {unit} "
                                   f"runs: {outcome.message}")
        return True

    def launch(self, repo: str, stash: bool, ssh: Mapping[str, str] | None = None,
               note: str | None = None, argv: list[str] | None = None) -> Reply:
        """Start `igorlmctl update [--stash]` for `repo` in a transient unit (the caller holds
        a claim()), or `argv` when given (a release install's release_command()). 202 {"unit"},
        also when systemd-run failed but the unit runs; 503 when the
        log or the record cannot be written, or the unit could not be started (the record then
        keeps "failed" and the log says why). `ssh` is the SSH agent the unit gets; `note`,
        when there is none for an ssh origin (fetch_note()), is written to the log."""
        now = self._clock()
        unit = unit_name(now)
        argv = list(argv) if argv is not None else command(repo, stash)
        record = {"unit": unit, "started": now, "stash": stash, "command": argv, "final": None}
        try:
            with self._lock:
                _start_log(self._dir, unit, argv, now)
                if note:
                    _append_log(self._dir, f"igorlm: {note}")
                write_record(self._dir, record)
        except OSError as e:
            return 503, {"error": f"the update could not be started: its log or record could "
                                  f"not be written: {e}"}
        outcome = self._run(unit, argv, log_path=log_path(self._dir), description=DESCRIPTION,
                            properties=properties(),
                            env=environment(os.environ.get("PATH", ""),
                                            os.path.expanduser("~"), ssh))
        if outcome.ok or self._started_anyway(unit, outcome):
            return 202, {"unit": unit}
        print(f"igorlm: the dashboard's update could not be started: {outcome.message}",
              file=sys.stderr)
        with self._lock:
            _append_log(self._dir, f"igorlm: the update could not be started: "
                                   f"{outcome.message}")
            try:
                write_record(self._dir, settled(record, FAILED))
            except OSError as e:
                print(f"igorlm: the update record could not be written: {e}",
                      file=sys.stderr)
        return 503, {"error": f"the update could not be started: {outcome.message}"}
