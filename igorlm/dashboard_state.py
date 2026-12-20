"""The dashboard's Home and Performance payloads (feature_dashboard Task 1.3; FR-1..FR-3,
FR-6, FR-14, FR-15, NFR-2).

Two layers, so every payload rule is a plain-function test:

  * the BUILDERS are pure functions over plain fact dicts: home(facts) and
    performance(report_facts, job). They read no file and call nothing that does;
  * the GATHERERS read the facts: balancer_status(), routing_facts(), footer_facts(),
    freshness_facts(), pending_commits(), report_facts(), the SavingsCache, and
    gather_home(), which puts the Home facts together. None of them runs `lms` or discovery
    (NFR-2): the balancer's /status, the mode and footer files, git (time-limited, never a
    fetch), the ledger behind a (size, mtime) cache, and the report's stamp.

The facts other modules provide arrive as arguments: the daemon's identity and whether
its service manager (systemd; Task Scheduler on Windows) manages it (`daemon`), the setup
checklist's result (`setup`, setup_check.evaluate()'s dict, whose numbers
setup_check.summary() is the one definition of), and the report job's snapshot (`job`,
perf_job.Runner.job()). Until this process has built a checklist, Home's setup is the summary
file every checklist build writes (setup_check.read_summary()), marked cached with its time
(Phase 2 M1): a Home poll never runs the checklist.

autostart() builds Home's "Start IgorLM at login" block (Phase 6 FR-23) from whether
the service manager manages this daemon and service_control.start_at_login()'s answer; the
route layer (dashboard_api) adds it to the payload, as it adds the restart block. The reason
it gives for an unmanaged daemon names this host's manager (autostart_unmanaged()).

"Engines answering" is the balancer's own view (capacity.is_answering): an engine counts as
answering while the balancer has not marked it down after a failed call (`healthy`) and its
budget probe, which runs at most every 2 s while anything polls /status, did not find it
refused or unreachable (`reachable`; null, from a timeout, no reading or one over 30 s old,
counts as answering). When the oldest reading behind the line is over CHECKED_NOTE_AFTER_S
old, the line says so: "(checked Ns ago)" (bug_dashboard_followups FR-C3, D-C2).

The routing rules are the ones `igorlmctl status` and `mode` follow: with a saved model
list the list's summary and no modes; otherwise the mode and each mode's availability, with
the reason an unavailable mode cannot be used.
"""
from __future__ import annotations

import datetime as _dt
import http.client
import json
import os
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any

from igorlm import backends
from igorlm import capacity
from igorlm import catalog_panel
from igorlm import ledger_stats
from igorlm import lmstudio
from igorlm import model_select
from igorlm import perf_job
from igorlm import performance as perf_report   # the stamp; the name performance() is ours
from igorlm import routing_mode
from igorlm import service_control
from igorlm import setup_check
from igorlm import update_job
from igorlm.hostos import net as hostnet
from igorlm.hostos import procs as hostprocs

REPO = catalog_panel.REPO
GIT_TIMEOUT_S = 2.0              # each git call; a Home poll's four take two waits: 4 s stuck
FETCH_TIMEOUT_S = 30             # Check for updates: one `git fetch origin` (Phase 9)
PENDING_MAX = 50                 # the commits Home's Update dialog lists (Phase 9 FR-50)
STATUS_TIMEOUT_S = 0.5           # the balancer's /status, as the capacity footer's read
NO_REPORT_TEXT = "No report yet. Press Refresh"
STALE_TEXT = "IgorLM runs older code than this checkout. Restart to update"
CODE_CHANGED_TEXT = "the code changed since this build"
BALANCER_DOWN_TEXT = "balancer not answering"
NO_ENGINE_TEXT = "the balancer reports no engine"
_ROW_FIELDS = ("name", "model", "healthy", "inflight", "limit", "location", "reachable",
               "reach_age_s")
CHECKED_NOTE_AFTER_S = 10        # the engines line names a reading's age only past this
_UNMANAGED_SYSTEMD = ("this IgorLM was not started by its systemd service, so whether the "
                      "service starts at login does not apply to it")
_UNMANAGED_TASKS = ("this IgorLM was not started by its Task Scheduler task, so whether the "
                    "task starts at login does not apply to it")


def autostart_unmanaged(manager: str | None) -> str:
    """Why the start-at-login switch does not apply to a daemon its service manager did not
    start, in that manager's words. Pure.

    Args:
        manager: service_control.manager()'s answer: "systemd", "task-scheduler" (Windows:
            IgorLM's services are Task Scheduler tasks) or None. None reads as systemd's
            wording; there service_control's "unsupported" reason is shown instead.
    """
    return _UNMANAGED_TASKS if manager == "task-scheduler" else _UNMANAGED_SYSTEMD


AUTOSTART_UNMANAGED = autostart_unmanaged(service_control.manager())   # this host's wording
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # loopback: no proxy


# ---- the Home builder (pure) --------------------------------------------------------------
def home(facts: Mapping) -> dict:
    """The Home payload (GET /settings/api/home) from gather_home()'s facts.

    Args:
        facts: {"now", "boot_id", "daemon", "freshness", "status", "setup", "setup_file",
            "routing", "footer", "savings", "job"}; see gather_home().

    Returns:
        {"boot_id", "daemon", "freshness", "engines", "setup", "routing", "footer",
        "savings", "job"}, plain JSON data. "daemon" carries the caller's "advice"
        (dashboard_api.install_advice(), FR-15) unchanged.
    """
    return {"boot_id": facts["boot_id"],
            "daemon": _daemon(facts["daemon"], facts.get("now")),
            "freshness": _freshness(facts["freshness"]),
            "engines": _engines(facts.get("status")),
            "setup": _setup(facts.get("setup"), facts.get("setup_file")),
            "routing": _routing(facts["routing"]),
            "footer": _footer(facts["footer"]),
            "savings": dict(facts["savings"]),
            "job": None if facts.get("job") is None else dict(facts["job"])}


def _setup(result: Mapping | None, file_doc: Mapping | None) -> dict | None:
    """The checklist this process built (setup_check.summary()); else the summary file's,
    marked cached (setup_check.summary_of_file()); else None."""
    if result is not None:
        return setup_check.summary(result)
    return None if file_doc is None else setup_check.summary_of_file(file_doc)


def autostart(managed: bool, at_login: service_control.AtLogin) -> dict:
    """Home's "Start IgorLM at login" block (FR-23). Pure.

    Args:
        managed: the service manager's daemon unit runs this process
            (service_control.managed_self()).
        at_login: service_control.start_at_login()'s answer.

    Returns:
        {"available", "reason", "enabled", "units": [{"unit", "state"}]}. The switch can be
        used only for a unit-managed daemon whose units could be read; otherwise "reason"
        says why (a host with no service manager IgorLM drives: service_control's
        "unsupported" reason). "enabled" is None when the units could not be read.
    """
    reason = at_login.error or (None if managed else AUTOSTART_UNMANAGED)
    return {"available": reason is None, "reason": reason,
            "enabled": None if at_login.error else at_login.enabled,
            "units": [{"unit": u.unit, "state": u.state} for u in at_login.units]}


def _daemon(d: Mapping, now: float | None) -> dict:
    """Home's daemon block: the caller's facts plus the uptime, its "advice" passed through."""
    started = d.get("started")
    uptime = None if started is None or now is None else max(now - started, 0.0)
    return {"pid": d.get("pid"), "repo": d.get("repo"), "commit": d.get("commit"),
            "started": started, "uptime_s": uptime, "managed": bool(d.get("managed")),
            "managed_reason": d.get("managed_reason"), "advice": d.get("advice")}


def _known(commit: str | None) -> bool:
    return bool(commit) and commit != catalog_panel.UNKNOWN_COMMIT


def _same_commit(a: str, b: str) -> bool:
    """Two abbreviations of one commit (git may abbreviate a hash longer as the repo grows)."""
    return a.startswith(b) or b.startswith(a)


def _freshness(f: Mapping) -> dict:
    """FR-15 and U-1: what the checkout is against the running code and its upstream. Home
    only SHOWS it: nothing is restarted or pulled for it."""
    boot, head = f.get("boot_commit"), f.get("head")
    stale = _known(boot) and _known(head) and not _same_commit(boot, head)
    behind = f.get("behind") or 0
    notes = [STALE_TEXT] if stale else []
    if behind:
        noun = "update" if behind == 1 else "updates"
        notes.append(f"{behind} {noun} available: run `igorlmctl update`")
    return {"head": head, "dirty": bool(f.get("dirty")), "ahead": f.get("ahead") or 0,
            "behind": behind, "upstream": f.get("upstream"), "stale": stale, "notes": notes}


def _engines(status: Any) -> dict:
    """The engines card from the balancer's /status payload (None: it did not answer)."""
    if not isinstance(status, dict):
        return {"balancer": "down", "total": 0, "idle": 0, "waiting": None, "answering": 0,
                "rows": [], "line": BALANCER_DOWN_TEXT}
    raw = status.get("backends")
    rows = [{k: b.get(k) for k in _ROW_FIELDS}
            for b in (raw if isinstance(raw, list) else []) if isinstance(b, dict)]
    cap = capacity.snapshot(status)
    counted = capacity._engines(status)                 # the engines with slots, as cap counts
    answering = sum(1 for b in counted if capacity.is_answering(b))
    if not cap.known:
        line = NO_ENGINE_TEXT
    else:
        line = f"{answering} of {cap.total} engines answering, {cap.idle} idle"
        if cap.waiting is not None:
            line += f" · {cap.waiting} waiting"
        line += _checked_note(counted)
    return {"balancer": "up", "total": cap.total, "idle": cap.idle, "waiting": cap.waiting,
            "answering": answering, "rows": rows, "line": line}


def _checked_note(engines: list[dict]) -> str:
    """The engines line's suffix: " (checked Ns ago)" when the oldest reachability reading
    among `engines` is over CHECKED_NOTE_AFTER_S old; "" otherwise, or with no ages (an older
    balancer)."""
    ages = [age for age in (b.get("reach_age_s") for b in engines)
            if isinstance(age, (int, float)) and not isinstance(age, bool)]
    oldest = max(ages, default=None)
    if oldest is None or oldest <= CHECKED_NOTE_AFTER_S:
        return ""
    return f" (checked {round(oldest)}s ago)"


def _routing(r: Mapping) -> dict:
    """The routing rules: a saved list shows its summary and no modes (the selector is
    replaced by a link to Models); otherwise the mode and each mode's reason (None: usable)."""
    if r["source"] == "saved":
        return {"source": "saved", "mode": None, "available": {}, "labels": {},
                "summary": r.get("summary") or "models.json", "note": None}
    avail, reasons = r.get("available") or {}, r.get("reasons") or {}
    return {"source": r["source"], "mode": r["mode"],
            "available": {m: None if avail.get(m) else reasons.get(m) or "unavailable"
                          for m in routing_mode.MODES},
            "labels": {m: routing_mode.label(m) for m in routing_mode.MODES},
            "summary": routing_mode.label(r["mode"]) if r["mode"] in routing_mode.MODES
            else r["mode"],
            "note": r.get("note")}


def _footer(f: Mapping) -> dict:
    return {"mode": f["mode"], "modes": list(capacity.MODES),
            "labels": dict(capacity.MODE_LABELS)}


# ---- the Performance builder (pure) ---------------------------------------------------------
def performance(report_facts: Mapping, job: Mapping | None) -> dict:
    """The Performance payload (GET /settings/api/performance).

    Args:
        report_facts: report_facts()'s dict.
        job: perf_job.Runner.job()'s snapshot, or None.

    Returns:
        {"report": {"exists", "built_at", "age_s", "days", "code_current", "text"},
        "job": the job plus "text" (a line for its state), or None}. U-5: a shown report
        always says when it was built.
    """
    return {"report": _report(report_facts),
            "job": None if job is None else dict(job, text=_job_text(job))}


def _report(f: Mapping) -> dict:
    stamp = f.get("stamp")
    if not stamp:
        return {"exists": False, "built_at": None, "age_s": None, "days": None,
                "code_current": None, "text": NO_REPORT_TEXT}
    days = "all" if stamp[0] == "all" else int(stamp[0])
    fingerprint = f.get("fingerprint")
    current = None if fingerprint is None else stamp[1] == fingerprint   # None: unknown now
    built = _dt.datetime.fromtimestamp(f["mtime"]).strftime("%Y-%m-%d %H:%M")
    window = "all time" if days == "all" else f"{days} days"
    text = f"built {built} ({_ago(f['age_s'])} ago), window {window}"
    if current is False:
        text += f"; {CODE_CHANGED_TEXT}"
    return {"exists": True, "built_at": f["mtime"], "age_s": f["age_s"], "days": days,
            "code_current": current, "text": text}


def _ago(age_s: float) -> str:
    minutes = int(age_s // 60)
    if minutes < 1:
        return "under a minute"
    if minutes < 120:
        return f"{minutes} min"
    hours = minutes // 60
    return f"{hours} h" if hours < 48 else f"{hours // 24} days"


def _job_text(job: Mapping) -> str | None:
    """A line for the job's state; None where the report itself says it (idle, done)."""
    state = job.get("state")
    if state == perf_job.RUNNING:
        if not job.get("step"):
            return "building: starting"
        return f"building: step {job['step']} of {job.get('steps')}, {job.get('label')}"
    if state == perf_job.BUSY:
        return perf_job.BUSY_TEXT
    if state == perf_job.FAILED:
        return f"the build failed: {job.get('message')}"
    if state in (perf_job.TIMED_OUT, perf_job.INTERRUPTED):
        return job.get("message")
    return None


# ---- the gatherers --------------------------------------------------------------------------
def report_path() -> str:
    """The report `igorlmctl performance --html` writes, under the current HOME: the same
    absolute path the writer makes of it (one separator throughout on Windows too)."""
    return os.path.abspath(os.path.expanduser(perf_report.DEFAULT_HTML))


def report_facts(path: str | None = None, now: float | None = None) -> dict:
    """The stamped report at `path` (report_path() by default): {"stamp": (days, code) or
    None, "mtime", "age_s", "fingerprint"}. An unstamped file (a progress or an error page),
    a missing one or one dated far in the future is no report (stamp None)."""
    path = path or report_path()
    stamp = perf_report.read_stamp(path)
    age = perf_report._stamped_age_s(path, now) if stamp else None
    mtime = fingerprint = None
    if age is not None:
        try:
            mtime = os.stat(path).st_mtime
            fingerprint = perf_report.code_fingerprint()     # ~9 source files: only for a report
        except OSError:              # the report went, or a source file is mid-checkout
            age = None if mtime is None else age
    return {"stamp": stamp if age is not None else None, "mtime": mtime, "age_s": age,
            "fingerprint": fingerprint}


def balancer_status(base: str | None = None, timeout: float = STATUS_TIMEOUT_S) -> dict | None:
    """The balancer's /status (model_select.balancer_base() by default), or None when it does
    not answer with a JSON object within `timeout`. A balancer on this machine whose port
    accepts no connection is None as soon as hostnet.port_open() says so (_closed_here)."""
    base = base or model_select.balancer_base()
    if _closed_here(base, timeout):
        return None
    url = base + "/status"
    try:
        with _OPENER.open(urllib.request.Request(url), timeout=timeout) as r:
            doc = json.load(r)
    except (OSError, ValueError, http.client.HTTPException):
        return None                              # refused, timed out, cut off mid-reply, junk
    return doc if isinstance(doc, dict) else None


def _closed_here(base: str, timeout: float) -> bool:
    """Whether `base` names a port of this machine (lmstudio.is_loopback_url) that accepts no
    connection within the host layer's bounded probe (hostnet.port_open, at most `timeout`).
    Windows takes two seconds to refuse a closed loopback port, so without the probe every
    Home poll would wait the whole read timeout while the balancer is down; an open port is
    accepted at once on both systems, and the read that follows keeps its full `timeout`.
    False for any other host and for a URL that names no usable port: the read answers those."""
    if not lmstudio.is_loopback_url(base):
        return False
    try:
        parts = urllib.parse.urlsplit(base)
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return False
    return not hostnet.port_open(port, parts.hostname, min(timeout, hostnet.PROBE_TIMEOUT_S))


def routing_facts() -> dict:
    """{"source", "mode", "note", "available", "reasons", "summary"}: what the Home tab
    reads, re-read on every call (an edit of backends.toml or models.json shows on the next poll)."""
    source = backends.selection_source()
    if source == "saved":
        return {"source": source, "mode": None, "note": None, "available": {}, "reasons": {},
                "summary": model_select.summary()}
    mode, note = routing_mode.read_mode()
    avail = routing_mode.available()
    reasons = {m: routing_mode.unavailable_reason(m)[0] for m, ok in avail.items() if not ok}
    return {"source": source, "mode": mode, "note": note, "available": avail,
            "reasons": reasons, "summary": None}


def footer_facts(state: str | None = None) -> dict:
    """{"mode"}: the capacity footer mode in force (capacity.footer_mode(); never raises)."""
    return {"mode": capacity.footer_mode(state)}


class _Aside:
    """`function()` run on a thread of its own, started now; result() waits for it and gives
    its value, or raises what it raised.

    A Home poll's facts are waits on something else: git's processes, which take some 60 ms
    each to start on Windows (a few on Linux), and the balancer's answer, or the quarter
    second it takes to know that a balancer is down there (_closed_here). One after the
    other they pass NFR-2's 300 ms on Windows. gather_home() and freshness_facts() ask the
    ones that do not depend on each other at the same time, so a poll costs the longest
    wait and not their sum.
    """

    def __init__(self, function) -> None:
        self._value: Any = None
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, args=(function,), daemon=True,
                                        name="igorlm-home-aside")
        self._thread.start()

    def _run(self, function) -> None:
        try:
            self._value = function()
        except BaseException as e:           # handed to result()'s caller, whatever it is
            self._error = e

    def result(self) -> Any:
        self._thread.join()
        if self._error is not None:
            raise self._error
        return self._value


def _git(repo: str, *args: str, timeout: float) -> str | None:
    """`git -C repo ARGS`'s stdout, stripped; None when git fails, is missing or hangs. Read
    as UTF-8, which is what git writes (a commit's subject), whatever this system's locale."""
    try:
        r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=timeout, check=False, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def freshness_facts(boot_commit: str, repo: str = REPO,
                    timeout: float = GIT_TIMEOUT_S) -> dict:
    """The checkout against the code the daemon runs, `igorlmctl version`'s semantics:
    HEAD, a dirty tree (`git status --porcelain`), and ahead/behind the upstream as of the
    last fetch. Offline: nothing is fetched. The tree's status and the upstream's name are
    asked while HEAD is (_Aside); the counts need the upstream, so they follow it.

    Args:
        boot_commit: the commit the daemon read at start (settings_page's About commit).
        repo: the checkout.
        timeout: each git call's limit.

    Returns:
        {"boot_commit", "head", "dirty", "ahead", "behind", "upstream"}; "head" is
        catalog_panel.UNKNOWN_COMMIT and "upstream" None where git cannot say.
    """
    dirty = _Aside(lambda: _git(repo, "status", "--porcelain", timeout=timeout))
    tracked = _Aside(lambda: _git(repo, "rev-parse", "--abbrev-ref", "--symbolic-full-name",
                                  "@{u}", timeout=timeout))
    head = _git(repo, "rev-parse", "--short", "HEAD", timeout=timeout)
    upstream = tracked.result() or None
    ahead = behind = 0
    if upstream:
        counts = (_git(repo, "rev-list", "--left-right", "--count", f"HEAD...{upstream}",
                       timeout=timeout) or "").split()
        if len(counts) == 2 and all(c.isdigit() for c in counts):
            ahead, behind = int(counts[0]), int(counts[1])
    return {"boot_commit": boot_commit, "head": head or catalog_panel.UNKNOWN_COMMIT,
            "dirty": bool(dirty.result()), "ahead": ahead, "behind": behind,
            "upstream": upstream}


def parse_pending(text: str) -> list[dict]:
    """[{"sha", "subject"}, ...] from `git log --format=%h%x09%s` lines (pure); a line with no
    tab is a subject-less commit."""
    out = []
    for line in text.splitlines():
        sha, _tab, subject = line.partition("\t")
        if sha.strip():
            out.append({"sha": sha.strip(), "subject": subject})
    return out


def pending_commits(repo: str = REPO, limit: int = PENDING_MAX,
                    timeout: float = GIT_TIMEOUT_S) -> list[dict]:
    """The commits an update would pull (Home's Update dialog, Phase 9 FR-50): `git log
    --format=%h%x09%s HEAD..@{u}`, newest first, at most `limit`, as of the last fetch (nothing
    is fetched). [] with no upstream, or where git cannot say."""
    out = _git(repo, "log", f"--max-count={limit}", "--format=%h%x09%s", "HEAD..@{u}",
               timeout=timeout)
    return parse_pending(out or "")


def origin_url(repo: str = REPO, timeout: float = GIT_TIMEOUT_S) -> str | None:
    """`git remote get-url origin`, or None when there is no origin or git cannot say."""
    return _git(repo, "remote", "get-url", "origin", timeout=timeout) or None


def _fetch_heads(repo: str, timeout: float) -> list[os.stat_result]:
    """The stat of this checkout's FETCH_HEAD and, for a linked worktree, the main checkout's
    (a fetch there updates the refs every worktree shares); the ones that exist."""
    found = []
    for args in (("--git-path", "FETCH_HEAD"), ("--git-common-dir",)):
        out = _git(repo, "rev-parse", *args, timeout=timeout)
        if not out:
            continue
        path = os.path.join(repo, out) if not os.path.isabs(out) else out
        path = path if args[0] == "--git-path" else os.path.join(path, "FETCH_HEAD")
        try:
            found.append(os.stat(path))
        except OSError:
            continue
    return found


def fetched_at(repo: str = REPO, timeout: float = GIT_TIMEOUT_S) -> float | None:
    """When this checkout last fetched: the newest mtime of a non-empty FETCH_HEAD (_fetch_heads).
    A failed fetch truncates FETCH_HEAD to 0 bytes and stamps it, so an empty one is never a
    fetch (bug_update_fetch_failure DB-3). None when it never fetched, the last fetch failed
    and no other FETCH_HEAD holds one, or git cannot say. Approximate: a fetch from a third
    worktree writes only that worktree's FETCH_HEAD, and a fetch of another remote or a pull
    stamps it too."""
    return fetch_head_state(repo, timeout)[0]


def fetch_head_state(repo: str = REPO,
                     timeout: float = GIT_TIMEOUT_S) -> tuple[float | None, bool]:
    """(fetched_at(), last_fetch_failed()) from one look at the FETCH_HEADs, for a caller that
    needs both (GET /settings/api/update, polled by Home)."""
    heads = _fetch_heads(repo, timeout)
    stamps = [st.st_mtime for st in heads if st.st_size > 0]
    failed = bool(heads) and max(heads, key=lambda st: st.st_mtime).st_size == 0
    return (max(stamps) if stamps else None), failed


def last_fetch_failed(repo: str = REPO, timeout: float = GIT_TIMEOUT_S) -> bool:
    """Whether the newest FETCH_HEAD (_fetch_heads) is empty: git truncates it to 0 bytes when a
    fetch fails, from any process (the dashboard's check, `igorlmctl update`, a manual
    fetch). False when there is none. A fetch of a remote with no refs at all also leaves it
    empty (EC-12): IgorLM's origin always has branches, so that reads as a failure here. A
    partial fetch (some refs not updated) leaves it non-empty, so it is not seen here."""
    return fetch_head_state(repo, timeout)[1]


def fetch_env(ssh: Mapping[str, str], base: Mapping[str, str]) -> dict[str, str]:
    """The environment `git fetch` runs with: `base` (the daemon's), the SSH agent `ssh`
    (update_job.ssh_environment()), and update_job.no_prompt(): no prompt of any kind, no
    terminal to answer one and no graphical askpass popping up from a background daemon."""
    return {**base, **ssh, **update_job.no_prompt()}


DANGLING_HINT = "; try running"     # how git leads into a hint on its next line


def git_failure_reason(text: str) -> str | None:
    """The reason in a failed git command's output: its first non-empty line that is not a
    warning or a hint (any case, so ssh's "Warning: Permanently added ..." too), trimmed; None
    when there is none. Never git's last line, which is boilerplate ("and the repository
    exists.", the `git remote prune origin` hint). bin/igorlmctl's fetch_reason() is the
    same rule (it prints "git fetch failed" for None); tests/test_dashboard_state.py feeds
    both the same samples.

    A reason that git ends with "; try running" loses that tail. Git 2.5x reports a partial
    fetch with nothing but "error: some local refs could not be updated; try running" and,
    on the next line, the prune hint (older gits printed "error: cannot lock ref ..." first),
    so the reason would otherwise stop in mid-sentence."""
    for line in text.split("\n"):              # lines as awk sees them (fetch_reason)
        line = line.strip()
        if line and not line.lower().startswith(("warning:", "hint:")):
            return line.removesuffix(DANGLING_HINT).rstrip() or None
    return None


def fetch_origin(repo: str, env: Mapping[str, str],
                 timeout: float = FETCH_TIMEOUT_S) -> str | None:
    """`git -C repo fetch --quiet origin` (Check for updates): None when it worked, else why
    not: git's reason (git_failure_reason()), or that it did not finish within `timeout`. Any
    non-zero exit is a failure, a partial fetch (some refs not updated) included. Git Credential
    Manager is told not to ask (credential.interactive=false; other helpers ignore the key).
    git runs as a process tree of its own (hostprocs.start_tree), and on a timeout the whole
    tree (git, its ssh or remote helper, whatever they started) is ended, so nothing outlives
    the fetch. On Linux the tree is a session of its own: no controlling terminal for ssh to
    prompt on. Windows has no such terminal to take away: `env` (fetch_env()) and the closed
    stdin are what keep git and ssh from asking there, and the timeout ends a fetch that
    waits all the same. git's words are read as UTF-8."""
    argv = ["git", "-c", "credential.interactive=false", "-C", repo, "fetch", "--quiet",
            "origin"]
    try:
        p = hostprocs.start_tree(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                 errors="replace", env=dict(env))
    except OSError as e:
        return f"git fetch could not run: {e}"
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(p)
        return f"git fetch did not finish within {timeout:g} s"
    if p.returncode == 0:
        return None
    both = "\n".join(part for part in (err, out) if part)     # as fetch_reason's 2>&1
    return git_failure_reason(both) or f"git fetch failed (exit {p.returncode})"


def _kill_group(p: subprocess.Popen) -> None:
    """End `p`, which hostprocs.start_tree() started, now and with every process it started
    (hostprocs.stop_tree: its process group on Linux, its Job Object on Windows), then reap
    `p`."""
    hostprocs.stop_tree(p)
    p.communicate()


class SavingsCache:
    """Savings today and all time (`igorlmctl savings`' numbers, ledger_stats) and the last
    14 local days (ledger_stats.savings_series(), Home's sparkline: Phase 8 FR-43), all from
    one read, re-read only when the ledger's size or mtime changed, or the local day did
    (NFR-2: a 10 s poll costs one stat). Thread-safe; `reads` counts the ledger reads.

    Args:
        path: the ledger; ledger_stats.ledger_path() (IGORLM_LEDGER, else the default) at
            each call when None.
    """

    def __init__(self, path: str | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._key: tuple | None = None
        self._value: dict | None = None
        self.reads = 0

    def get(self, now: float | None = None) -> dict:
        """{"today": [calls, tokens], "alltime": [calls, tokens], "series": [{"day",
        "calls", "tokens"}, ...] (14 local days, oldest first)}; zeros for a missing ledger,
        and zeros plus "error" for one that cannot be read (Home still renders). The caller's
        copy is its own: changing it never changes the cache."""
        now = time.time() if now is None else now
        path = ledger_stats.ledger_path(self._path)
        try:
            st = os.stat(path)
        except FileNotFoundError:
            return _no_savings(now)
        except OSError as e:
            return dict(_no_savings(now), error=str(e))
        key = (path, st.st_size, st.st_mtime_ns, ledger_stats.local_day(now))
        with self._lock:
            if key != self._key:
                self._value = self._read(path, now)
                self._key = key if "error" not in self._value else None
            value = self._value
        return dict(value, today=list(value["today"]), alltime=list(value["alltime"]),
                    series=[dict(d) for d in value["series"]])

    def _read(self, path: str, now: float) -> dict:
        self.reads += 1
        try:
            rows = ledger_stats.read_rows(path)
        except OSError as e:
            return dict(_no_savings(now), error=str(e))
        today, _week, alltime = ledger_stats.savings_windows(rows, now)
        return {"today": list(today), "alltime": list(alltime),
                "series": ledger_stats.savings_series(rows, now)}


def _no_savings(now: float) -> dict:
    """SavingsCache's answer when there is no ledger to read: zeros, and 14 zero days."""
    return {"today": [0, 0], "alltime": [0, 0], "series": ledger_stats.savings_series([], now)}


def gather_home(*, boot_id: str, daemon: Mapping, savings: SavingsCache,
                setup: Mapping | None = None, job: Mapping | None = None,
                repo: str = REPO, now: float | None = None,
                freshness: Mapping | None = None) -> dict:
    """The facts home() builds the Home payload from.

    Args:
        boot_id: this daemon process's identity (a new one after a restart).
        daemon: {"pid", "repo", "commit" (read at start), "started" (epoch s), "managed",
            "managed_reason", "advice" (dashboard_api.install_advice(): what Home advises for
            a tree this daemon does not serve)}; whether the service manager manages this
            process is the caller's fact.
        savings: the daemon's one SavingsCache.
        setup: setup_check.evaluate()'s result (the catalog panel's cached checklist), or
            None when there is none; then the summary file is read instead (a file read:
            never the checklist, never discovery).
        job: perf_job.Runner.job()'s snapshot, or None.
        repo: the checkout whose freshness is shown.
        now: the time (time.time() by default).
        freshness: freshness_facts()'s answer from elsewhere (a release install's,
            update_source.ReleaseSource.freshness()); git is asked when None.
    """
    now = time.time() if now is None else now
    status = _Aside(balancer_status)         # asked while git answers: see _Aside
    return {"now": now, "boot_id": boot_id, "daemon": dict(daemon),
            "freshness": dict(freshness) if freshness is not None else
            freshness_facts(daemon.get("commit") or "", repo),
            "status": status.result(), "setup": setup,
            "setup_file": setup_check.read_summary() if setup is None else None,
            "routing": routing_facts(),
            "footer": footer_facts(), "savings": savings.get(now), "job": job}
