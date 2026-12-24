"""
The catalog's install job: download through LM Studio, then verify by sha256
(feature_lmstudio_model_catalog Phase 3, Tasks 3.1 and 3.2; slice 3a).

One job per host, persisted in <state>/catalog-job.json and resumable. The job is GPU-free
I/O: it ends at `verified` and never loads anything (the healer is the only loader). It runs
no `lms` and takes no GPU lock BY CONSTRUCTION: its only ports are the ones below.

  step()           the pure transition function of the plan's state machine
  watch_verdict()  the pure judge of a running download: it decides by the bytes on disk and
                   never by LM Studio's status word (spike D-C4: `failed` while bytes move,
                   `already_downloaded` at 95%, never `completed`)
  verify_file()    one pinned file's sha256 check, with the hash cache (FR-7)
  lmstudio_gate()  the FR-10 gate as the job asks it: applies() plus a plain bounded HTTP
                   probe of the job's own base URL (never the panel's discovery, which runs lms)
  Runner           the one slot: start / dismiss / stop / resume over a worker thread

States: checking, downloading, verifying (non-terminal); verified, failed, interrupted
(terminal); idle is "no job". A verified job carries "projector": the reason the one catalog
load refuses with when an undeclared projector sits beside the verified GGUF (shown as the
install state "verified, projector beside", bug_mmproj_beside_chat_entry OD-3), else None.
The Runner is the only writer of catalog-job.json and of the hash cache
catalog-verified.json, and of the screening marks catalog-screening.json (feature_vram_tiers,
user decision 2026-11-26: a screening install skips only the catalog's test-record gate, so
`bench --profile` can measure a candidate before its first record; the job marks the entry
when it starts and again before it verifies, and a normal job that reaches verified clears
that entry's mark). Two locks (the plan's Data model): the LIFETIME lock, an
flock on catalog-job.lock taken non-blocking by start()/resume() and held by the worker as an
open fd until the job is terminal (one job per host across processes); and the WRITE lock, a
threading.Lock serialising every read-check-write of the job file in this process.

A Runner built read-only (enabled=False: stdio servers, --doctor, tests importing the daemon)
reads the job for display and never starts, resumes or steps one; the http daemon enables it
and calls resume() once. Stdlib only (NFR-1): it imports on system python3.
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import http.client
import json
import os
import secrets
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from igorlm import briefing_log
from igorlm import catalog
from igorlm import lmstudio_locate
from igorlm import statefile
from igorlm.hostos import files as hostfiles
from igorlm.hostos import locks
from igorlm.hostos import net as hostnet

IDLE, CHECKING, DOWNLOADING, VERIFYING = "idle", "checking", "downloading", "verifying"
VERIFIED, FAILED, INTERRUPTED = "verified", "failed", "interrupted"
NON_TERMINAL = (CHECKING, DOWNLOADING, VERIFYING)
TERMINAL = (VERIFIED, FAILED, INTERRUPTED)
JOB_FILE, LOCK_FILE, JOB_SCHEMA, FILE_MODE = "catalog-job.json", "catalog-job.lock", 1, 0o600
# A verify-only job's record is schema 2 (L7): a reader without that mode (v0.9.0 reads schema 1
# only) refuses it as failed(internal) instead of resuming it as a plain install, a download.
# A plain install's record stays schema 1, so such a reader still shows and resumes it. The
# number thus carries the job's mode: a later format change takes 3 and up and keeps the split.
VERIFY_ONLY_SCHEMA = 2
JOB_SCHEMAS = (JOB_SCHEMA, VERIFY_ONLY_SCHEMA)
POLL_S = 2.0                # the watcher's interval
STALL_S = 15 * 60.0         # no byte movement this long: interrupted
DOWN_S = 10 * 60.0          # LM Studio not answering this long: interrupted
MISSING_S = 15 * 60.0       # already_downloaded and nothing on disk this long: failed(missing)
GAP_S = 30.0                # a gap between two polls this long (a suspend) restarts the windows
CHUNK = 8 * 1024 ** 2       # sha256 read size
PROGRESS_SAVE_S = 2.0       # bytes_hashed is persisted at most this often (wall clock)
HTTP_TIMEOUT_S = 10.0
PROBE_TIMEOUT_S = 2.0
RESUME_TRIES, RESUME_RETRY_S = 5, 0.2   # resume() retries a lock a display probe holds briefly
HTTP_BODY_MAX = 1024 * 1024
_GB = 1000 ** 3

# watch_verdict() kinds
KEEP, VERIFY, WRONG_SIZE, STALLED, DOWN, MISSING = (
    "keep", "verify", "wrong_size", "stalled", "down", "missing")
STILL_DOWNLOADING = "LM Studio reported a failure but is still downloading"
STOPPED_WATCHING = "stopped watching; LM Studio keeps downloading"
NOT_ANSWERING = "LM Studio is not answering"
CONTINUE = "press Install to continue: LM Studio keeps the partial file"
# feature_model_profiles scope (user, 2026-11-22): a non-chat entry (the approved vision entry)
# may be verified when its files are on disk, but the catalog never downloads it.
VERIFY_ONLY = ("only chat models are downloaded from the catalog; this entry is verified once "
               "every file is in LM Studio's models folder")
# A verify-only start (setup's Verify now, bug_release_install_fresh_findings D3 and the
# follow-up approved 2026-11-23): what is not on disk as pinned ends the job; it never downloads.
VERIFY_NOW_ONLY = ("Verify now never downloads: press Install in the Model catalog tab to "
                   "download it")
VERIFY_NOW_AGAIN = ("Verify now never downloads: press Verify now again once nothing is "
                    "writing the file")
READ_ONLY = ("install jobs run only in the IgorLM daemon (this process shows them but does "
             "not start them)")


# ---- the state machine (pure) ---------------------------------------------------------------
class Step(NamedTuple):
    """step()'s answer: the next state, the job's error text (None: no error), and a note,
    non-empty only for an illegal event, which leaves the state unchanged."""
    state: str
    error: str | None
    note: str


def _arrows() -> dict[tuple[str, str], tuple[str, str | None]]:
    """(state, event) -> (next state, error template or None): the plan's diagram."""
    a: dict[tuple[str, str], tuple[str, str | None]] = {}
    for s in (IDLE, *TERMINAL):
        a[(s, "install")] = (CHECKING, None)             # terminal: an implicit dismiss (T-11)
    for s in TERMINAL:
        a[(s, "dismiss")] = (IDLE, None)
    for s in NON_TERMINAL:
        a[(s, "error")] = (FAILED, "internal: {}")
    a.update({
        (CHECKING, "gate_closed"): (FAILED, "gate: {}"),
        (CHECKING, "wrong_size"): (FAILED, "wrong size: {}"),
        (CHECKING, "disk_short"): (FAILED, "disk: {}"),
        (CHECKING, "verify_only"): (FAILED, "verify only: {}"),
        (DOWNLOADING, "verify_only"): (FAILED, "verify only: {}"),
        (CHECKING, "download"): (DOWNLOADING, None),
        (CHECKING, "files_ready"): (VERIFYING, None),
        (DOWNLOADING, "gate_closed"): (FAILED, "gate: {}"),
        (DOWNLOADING, "request_failed"): (INTERRUPTED, "download request: {}"),
        (DOWNLOADING, "verify"): (VERIFYING, None),
        (DOWNLOADING, "wrong_size"): (FAILED, "wrong size: {}"),
        (DOWNLOADING, "stalled"): (INTERRUPTED, "{}"),
        (DOWNLOADING, "down"): (INTERRUPTED, NOT_ANSWERING + ": {}"),
        (DOWNLOADING, "missing"): (FAILED, "missing: {}"),
        (DOWNLOADING, "stop"): (INTERRUPTED, STOPPED_WATCHING),
        (VERIFYING, "hash_ok"): (VERIFIED, None),
        (VERIFYING, "hash_mismatch"): (FAILED, "hash mismatch: {}"),
        (VERIFYING, "missing"): (FAILED, "missing: {}"),
        (VERIFYING, "wrong_size"): (FAILED, "wrong size: {}"),
        (VERIFYING, "verify_only"): (FAILED, "verify only: {}"),
        (VERIFYING, "part_back"): (DOWNLOADING, None),   # a .part reappeared
        (VERIFYING, "changed"): (DOWNLOADING, None),     # the file changed while it was hashed
    })
    return a


_ARROWS = _arrows()


def step(state: str, event: str, detail: str = "") -> Step:
    """The next state of a job in `state` on `event` (T-11). `detail` fills the error text
    (the reason, path or sizes). An event the diagram has no arrow for leaves the state as it
    is, with a note saying so."""
    arrow = _ARROWS.get((state, event))
    if arrow is None:
        return Step(state, None, f"illegal: {event!r} in state {state!r}")
    nxt, template = arrow
    return Step(nxt, None if template is None else template.format(detail), "")


def running_text(job: Mapping) -> str:
    """The one wording of "a job holds the slot" (the Runner's Busy, the card, the route)."""
    return f"an install job is running: {job.get('entry')} ({job.get('state')})"


def wrong_size_text(path: str, size: int, pinned: int) -> str:
    """The detail of a final file at the wrong size (spike G6; D-C21)."""
    return (f"{path}, {size} of {pinned} bytes; LM Studio reports it as downloaded, so remove "
            f"it in LM Studio (My Models) and press Install again")


# ---- the watcher (pure) ---------------------------------------------------------------------
class FileObs(NamedTuple):
    """One pinned file as the watcher saw it: the final file's and the .part's sizes (None:
    absent), the pinned size, and the final path (for the texts)."""
    final: int | None
    part: int | None
    pinned: int
    path: str = ""


class Obs(NamedTuple):
    """One poll: LM Studio's status word and downloaded_bytes for the stored job id (None when
    there is no id or no answer), the files, whether LM Studio answered (None: not asked), and
    what was checked (named by a `missing` verdict)."""
    status: str | None
    downloaded: int | None
    files: tuple[FileObs, ...]
    reachable: bool | None
    checked: str = ""


class Watch(NamedTuple):
    """The watcher's memory between polls (monotonic times)."""
    last_t: float
    last_bytes: int
    moved_at: float
    down_since: float | None
    gone_since: float | None
    steady: tuple | None
    already: bool
    status: str | None


class Verdict(NamedTuple):
    """watch_verdict()'s answer: a kind (KEEP, VERIFY, WRONG_SIZE, STALLED, DOWN, MISSING), its
    detail, the next Watch, and the byte count (the larger of downloaded_bytes and the size on
    disk)."""
    kind: str
    detail: str
    watch: Watch
    bytes_done: int


def watch_start(now: float, already: bool = False) -> Watch:
    """A watcher whose windows start now (at start or resume: never from a persisted time).
    `already`: the download POST answered already_downloaded."""
    return Watch(now, -1, now, None, None, None, already, None)


def _on_disk(files: tuple[FileObs, ...]) -> int:
    return sum(f.part if f.part is not None else (f.final or 0) for f in files)


def _window(since: float | None, now: float) -> float:
    return now if since is None else since


def _wrong_size(obs: Obs) -> str | None:
    """The detail of the first final file at another size with no .part, or None."""
    for f in obs.files:
        if f.part is None and f.final is not None and f.final != f.pinned:
            return wrong_size_text(f.path or obs.checked, f.final, f.pinned)
    return None


def _complete(prev: Watch, w: Watch, obs: Obs, done: int) -> Verdict | None:
    """VERIFY when every final file is at its pinned size with no .part and its size held
    since the previous poll; KEEP (remembering the sizes) on the first such poll; else None."""
    if not all(f.part is None and f.final == f.pinned for f in obs.files):
        return None
    sizes = tuple(f.final for f in obs.files)
    if prev.steady == sizes:
        return Verdict(VERIFY, "", w, done)
    return Verdict(KEEP, "the download is complete; checking that the file is steady",
                   w._replace(steady=sizes), done)


def _down_window(w: Watch, now: float, reachable: bool | None) -> tuple[Watch, str | None]:
    """(watch, DOWN detail once LM Studio has not answered for DOWN_S, else None)."""
    if reachable is None:
        return w, None
    if reachable:
        return w._replace(down_since=None), None
    w = w._replace(down_since=_window(w.down_since, now))
    if now - w.down_since < DOWN_S:
        return w, None
    return w, f"no answer for {int((now - w.down_since) // 60)} minutes; {CONTINUE}"


def _gone_window(w: Watch, now: float, obs: Obs) -> tuple[Watch, bool]:
    """(watch, True once already_downloaded has had nothing on disk for MISSING_S)."""
    if not (w.already and all(f.part is None and f.final is None for f in obs.files)):
        return w._replace(gone_since=None), False
    w = w._replace(gone_since=_window(w.gone_since, now))
    return w, now - w.gone_since >= MISSING_S


def watch_verdict(prev: Watch, now: float, obs: Obs) -> Verdict:
    """Judge one poll (T-44). Only the files decide completion: every final file at its pinned
    size with no .part, steady over two polls, is VERIFY; a final file at another size with no
    .part is WRONG_SIZE. LM Studio not answering for DOWN_S is DOWN; already_downloaded with
    nothing on disk for MISSING_S is MISSING; no byte movement (status or disk) for STALL_S is
    STALLED. Everything else, whatever the status word says, is KEEP."""
    if now - prev.last_t > GAP_S:                  # a suspend or a stopped daemon
        prev = prev._replace(moved_at=now, down_since=None, gone_since=None)
    done = max(_on_disk(obs.files), obs.downloaded or 0)
    moved = done > prev.last_bytes
    status = obs.status if obs.status is not None else prev.status
    w = prev._replace(last_t=now, last_bytes=max(done, prev.last_bytes),
                      moved_at=now if moved else prev.moved_at, status=status,
                      already=prev.already or obs.status == "already_downloaded")
    wrong = _wrong_size(obs)
    if wrong:
        return Verdict(WRONG_SIZE, wrong, w, done)
    complete = _complete(prev, w, obs, done)
    if complete:
        return complete
    w, down = _down_window(w._replace(steady=None), now, obs.reachable)
    if down:
        return Verdict(DOWN, down, w, done)
    w, gone = _gone_window(w, now, obs)
    if gone:
        return Verdict(MISSING, obs.checked, w, done)
    if now - w.moved_at >= STALL_S:
        return Verdict(STALLED, f"LM Studio stopped downloading (last status: {status or 'none'}"
                                f"); {CONTINUE}", w, done)
    still = status == "failed" and (moved or any(f.part is not None for f in obs.files))
    return Verdict(KEEP, STILL_DOWNLOADING if still else "", w, done)


# ---- verify (FR-7) --------------------------------------------------------------------------
def sha256_file(path: str, on_chunk: Callable[[int], None] | None = None) -> str:
    """The sha256 of `path` (through any symlink), read in CHUNK pieces; `on_chunk(n)` after
    each piece."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for piece in iter(lambda: f.read(CHUNK), b""):
            h.update(piece)
            if on_chunk:
                on_chunk(len(piece))
    return h.hexdigest()


def _stat(path: str) -> os.stat_result | None:
    try:
        return os.stat(path)
    except (OSError, ValueError):
        return None


def _same_file(a: os.stat_result, b: os.stat_result | None) -> bool:
    return b is not None and (a.st_size, a.st_mtime_ns, a.st_ino) == (
        b.st_size, b.st_mtime_ns, b.st_ino)


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def verify_file(path: str, pin: Mapping, cache: Mapping,
                hasher: Callable[..., str] = sha256_file,
                on_chunk: Callable[[int], None] | None = None) -> tuple[str, dict | None]:
    """(status, cache row) of one pinned file: ok | mismatch | wrong_size | missing | changed.
    A trusted cache row (same size and mtime) answers without reading the file (T-13). A
    hashed file's row is returned only when its stat before and after hashing agree
    ("changed" otherwise); the file is never deleted (D-C6)."""
    before = _stat(path)
    if before is None:
        return "missing", None
    if before.st_size != pin["size"]:
        return "wrong_size", None
    row = cache.get(path) or {}
    if catalog.cache_row_trusted(row, before):
        return ("ok" if row["sha256"] == pin["sha256"] else "mismatch"), dict(row)
    digest = hasher(path, on_chunk)
    if not _same_file(before, _stat(path)):
        return "changed", None
    row = catalog.cache_row(before, digest, _now_iso())
    return ("ok" if digest == pin["sha256"] else "mismatch"), row


# ---- LM Studio over HTTP --------------------------------------------------------------------
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(method: str, url: str, body: Any = None,
              timeout: float = HTTP_TIMEOUT_S) -> tuple[int, Any]:
    """(HTTP status, parsed JSON or None) of one request, never through a proxy. An HTTP error
    status is an answer; no answer at all raises OSError. A loopback port nothing listens on
    is refused at once (hostnet.loopback_down, the host layer's one answer to "is this local
    service down"), with the error the refused connection itself ends in: Windows spends two
    seconds refusing one, at every poll of an LM Studio that is down."""
    if hostnet.loopback_down(url):
        raise urllib.error.URLError(hostnet.refusal())
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with _NO_PROXY.open(req, timeout=timeout) as resp:
            code, raw = resp.status, resp.read(HTTP_BODY_MAX)
    except urllib.error.HTTPError as e:
        with e:
            code, raw = e.code, e.read(HTTP_BODY_MAX)
    except http.client.HTTPException as e:         # a malformed answer: not OSError itself
        raise OSError(f"bad HTTP answer from {url}: {e!r}") from e
    try:
        return code, json.loads(raw)
    except ValueError:
        return code, None


def api_base(api: str) -> str:
    """LM Studio's base URL from an OpenAI-compatible one (".../v1" stripped)."""
    base = api.rstrip("/")
    return base[:-3] if base.endswith("/v1") else base


def default_base_url() -> str:
    """The loopback LM Studio the daemon talks to (server.LMSTUDIO's own env), as a base URL."""
    return api_base(os.environ.get("IGORLM_LMSTUDIO") or lmstudio_locate.DEFAULT_API)


def default_models_dir() -> str | None:
    """H4's models folder (no lms runs), or None on an OS the locator does not cover."""
    try:
        return lmstudio_locate.models_dir(lmstudio_locate.locate_lmstudio()["home"])
    except NotImplementedError:
        return None


def lmstudio_gate(applies: Callable[[], bool], http: Callable[..., tuple[int, Any]] = http_json,
                  timeout: float = PROBE_TIMEOUT_S) -> Callable[[str], tuple[bool, str]]:
    """The job's FR-10 gate port: catalog_actions_allowed(applies(), the base URL answers GET
    /api/v1/models, url). Nothing is probed on a host IgorLM does not manage."""
    def gate(url: str) -> tuple[bool, str]:
        if not applies():
            return catalog.catalog_actions_allowed(False, False, url)
        try:
            code, _data = http("GET", url + "/api/v1/models", None, timeout)
        except OSError:
            code = 0
        return catalog.catalog_actions_allowed(True, 200 <= code < 300, url)
    return gate


def _nearest_existing(path: str) -> str:
    """`path` or its nearest existing parent: a models folder a fresh LM Studio has not made
    yet is measured on the disk it will be made on (EC-21)."""
    while not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    return path


def _gb(n: float) -> str:
    return f"{n / _GB:.1f} GB"


def _log(text: str) -> None:
    print(f"igorlm: catalog job: {text}", file=sys.stderr, flush=True)


# ---- the Runner -----------------------------------------------------------------------------
class JobError(Exception):
    """A refusal the Settings API answers with its text."""


class Busy(JobError):
    """A job is running (here or in another process), or an orphan is being resumed: 409."""


class NotAllowed(JobError):
    """The event does not apply to the job as it is (dismiss while running, stop outside
    downloading, an unknown entry): 409."""


class ReadOnly(JobError):
    """This process only displays jobs (stdio, --doctor): 503."""


class Unwritable(JobError):
    """The state directory cannot hold the job (never reported as Busy): 503."""


class Runner:
    """The one install-job slot.

    Ports (Task 3.1): `statedir` () -> the state directory; `http` (method, url, body,
    timeout) -> (status, json); `gate` (base url) -> (ok, reason); `base_url` () -> LM
    Studio's base URL; `models_dir` () -> H4's folder; `entries` () -> catalog.load()'s
    (entries, problems); `hasher` (path, on_chunk) -> sha256; `clock` monotonic seconds;
    `wall` epoch seconds (display only); `on_verified` (entry id) called once after a job
    writes `verified` (its failure is logged, never changes the job). `poll_s` is the watcher's
    interval. `enabled` False builds the read-only Runner.
    """

    def __init__(self, *, statedir: Callable[[], str] = briefing_log.state_dir,
                 http: Callable[..., tuple[int, Any]] = http_json,
                 gate: Callable[[str], tuple[bool, str]] | None = None,
                 base_url: Callable[[], str] = default_base_url,
                 models_dir: Callable[[], str | None] = default_models_dir,
                 entries: Callable[[], tuple[list, list]] = catalog.load,
                 hasher: Callable[..., str] = sha256_file,
                 clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time, poll_s: float = POLL_S,
                 on_verified: Callable[[str], Any] | None = None,
                 enabled: bool = False) -> None:
        self._statedir, self._http = statedir, http
        self._gate = gate or lmstudio_gate(lambda: False, http)
        self._base_url, self._models_dir, self._entries = base_url, models_dir, entries
        self._hasher, self._clock, self._wall, self._poll_s = hasher, clock, wall, poll_s
        self._on_verified = on_verified
        self._enabled = enabled
        self._write = threading.Lock()
        self._stop = threading.Event()
        self._workers = threading.Condition()
        self._active = 0                        # workers running in this process
        self._owned: str | None = None          # the id of the job this process's worker runs

    # ---- configuration ----
    def enable(self) -> None:
        """Let this process start and resume jobs (the http daemon only)."""
        self._enabled = True

    def set_on_verified(self, fn: Callable[[str], Any] | None) -> None:
        """Wire the on_verified port (settings_page.wire_catalog_jobs)."""
        self._on_verified = fn

    # ---- the public surface ----
    def job(self) -> dict | None:
        """The current (or last, until dismissed) job for display, or None. A non-terminal job
        no worker holds carries "resuming": True (start() or resume() takes it over)."""
        job, _problem = self._read()
        if job is None:
            return None
        out = dict(job)
        if job["state"] in NON_TERMINAL:
            out["resuming"] = self._owned != job.get("id") and self._lock_free()
        return out

    def start(self, entry_id: str, verify_only: bool = False,
              screening: bool = False) -> dict:
        """Start a job for catalog entry `entry_id` and return it (state checking). With
        `verify_only` (setup's Verify now) the job only hashes the files already on disk: a
        missing or wrong-size file, or LM Studio's .part beside one, ends it failed ("verify
        only: ...") at checking, and a file that changes while it is hashed ends it failed
        instead of going back to downloading. It never downloads. The job records the mode
        ("verify_only"), so a resumed job keeps it, and is saved under VERIFY_ONLY_SCHEMA, so
        a release without the mode refuses it rather than resuming it as a download.

        With `screening` the job is a plain install (same download, same sha256 verify; the
        caller has already applied the screening gate) that records the mode ("screening")
        and marks the entry in catalog-screening.json before the job is saved, so a copy is
        never verified without its mark. It never adds the model to a list or loads it: no
        job does.

        Raises:
            ReadOnly: this Runner only displays jobs.
            Busy: a job is running anywhere, or an orphaned one is taken over and resumed.
            Unwritable: the state directory cannot hold the job.
            NotAllowed: `entry_id` names no catalog entry.
        """
        if not self._enabled:
            raise ReadOnly(READ_ONLY)
        entry = self._entry(entry_id)
        with self._write:
            fd = self._take_lock()
            if fd is None:
                raise Busy(self._running_text())
            try:
                old, _problem = self._read()
                if old is not None and old["state"] in NON_TERMINAL:
                    self._spawn(old, fd)          # the orphan's worker owns the lock now
                    fd = None
                    raise Busy(f"resuming the earlier {old['entry']} job")
                job = self._new_job(entry, old, verify_only, screening)
                if screening:
                    self._set_mark(entry, job)
                self._save(job)
            except OSError as e:
                os.close(fd)
                raise Unwritable(f"the state directory is not writable: {self._statedir()} "
                                 f"({e.strerror or e})") from e
            except BaseException:
                if fd is not None:
                    os.close(fd)                  # refused before any worker took the lock
                raise
            self._spawn(job, fd)
        return dict(job)

    def dismiss(self) -> None:
        """Clear a finished job (verified, failed or interrupted); nothing on disk changes.

        Raises:
            NotAllowed: the job is still running.
            ReadOnly: there is a job to clear and this Runner only displays jobs.
        """
        with self._write:
            job, problem = self._read()
            if job is None and problem is None:
                return
            if job is not None and job["state"] in NON_TERMINAL:
                raise NotAllowed(f"only a finished job can be dismissed; this one is "
                                 f"{job['state']}")
            if not self._enabled:
                raise ReadOnly(READ_ONLY)
            self._save(None)

    def stop(self) -> None:
        """Stop watching a download (D-C5): the worker writes interrupted; LM Studio keeps
        downloading, and nothing is sent to it.

        Raises:
            NotAllowed: no download is being watched by this process.
        """
        with self._write:
            job, _problem = self._read()
            state = job["state"] if job else IDLE
            if state != DOWNLOADING:
                raise NotAllowed(f"there is no download to stop watching (the job is {state}; "
                                 f"stop applies while downloading)")
            if self._owned != job.get("id"):
                raise NotAllowed("no worker watches this download here: press Install to "
                                 "resume watching it" if self._lock_free() else
                                 "this download is watched by another IgorLM process")
            self._stop.set()

    def resume(self) -> None:
        """Take over a persisted non-terminal job (once, at daemon start). Never raises: a
        corrupt job file, or an entry the catalog no longer has, becomes failed(internal)."""
        if not self._enabled:
            return
        try:
            for _attempt in range(RESUME_TRIES):
                if self._resume():
                    return
                time.sleep(RESUME_RETRY_S)     # a display probe may hold the lock an instant
            _log("resume: another process holds the install job; it stays with that process")
        except Exception as e:  # noqa: BLE001 - resume runs in a boot thread and must not die
            _log(f"resume failed: {e!r}")

    def wait(self, timeout: float | None = None) -> bool:
        """Block until no worker runs here (at most `timeout` s); True when none does."""
        with self._workers:
            return self._workers.wait_for(lambda: self._active == 0, timeout)

    # ---- locks and the job file ----
    def _job_path(self) -> str:
        return os.path.join(self._statedir(), JOB_FILE)

    def _take_lock(self) -> int | None:
        """The lifetime lock's fd, taken non-blocking; None when anyone holds it."""
        folder = self._statedir()
        try:
            os.makedirs(folder, exist_ok=True)
            if not os.access(folder, os.W_OK):
                raise PermissionError(13, "Permission denied")
            fd = os.open(os.path.join(folder, LOCK_FILE), os.O_RDWR | os.O_CREAT, FILE_MODE)
        except OSError as e:
            raise Unwritable(f"the state directory is not writable: {folder} "
                             f"({e.strerror or e})") from e
        try:
            locks.acquire(fd)
        except OSError:
            os.close(fd)
            return None
        return fd

    def _lock_free(self) -> bool:
        """Whether nobody holds the lifetime lock. A display probe: it creates nothing (no
        lock file: nobody holds it) and holds the lock only for the instant of the check."""
        try:
            fd = os.open(os.path.join(self._statedir(), LOCK_FILE), os.O_RDWR)
        except FileNotFoundError:
            return True
        except OSError:
            return False
        try:
            locks.acquire(fd)
        except OSError:
            return False
        finally:
            os.close(fd)
        return True

    def _read(self) -> tuple[dict | None, str | None]:
        """(job, None), (None, None) when there is none, or (None, why) for a bad file."""
        path = self._job_path()
        try:
            doc = json.loads(hostfiles.read_replaced(path).decode("utf-8"))
        except FileNotFoundError:
            return None, None
        except (OSError, ValueError) as e:
            return None, f"the job file {path} is unreadable: {e}"
        if not isinstance(doc, dict) or doc.get("schema") not in JOB_SCHEMAS:
            return None, f"the job file {path} is not schema {JOB_SCHEMA} or {VERIFY_ONLY_SCHEMA}"
        job = doc.get("job")
        if job is None:
            return None, None
        states = (IDLE, *NON_TERMINAL, *TERMINAL)
        if not isinstance(job, dict) or job.get("state") not in states:
            return None, f"the job file {path} holds no job"
        return job, None

    def _save(self, job: dict | None) -> None:
        """Write the job file: a verify-only job under VERIFY_ONLY_SCHEMA, anything else
        (a plain install, a refused record, no job) under JOB_SCHEMA."""
        schema = VERIFY_ONLY_SCHEMA if job and job.get("verify_only") else JOB_SCHEMA
        statefile.save_state(self._job_path(), {"schema": schema, "job": job}, FILE_MODE)

    def _running_text(self) -> str:
        job, _problem = self._read()
        if job is not None and job["state"] in NON_TERMINAL:
            return running_text(job)
        return "an install job is running in another IgorLM process"

    def _entry(self, entry_id: Any) -> dict:
        entries, problems = self._entries()
        if problems:
            raise NotAllowed("the catalog is invalid: " + "; ".join(problems))
        found = catalog.entry(entry_id, entries) if isinstance(entry_id, str) else None
        if found is None:
            raise NotAllowed(f"the catalog has no entry {entry_id!r}")
        return found

    def _new_job(self, entry: Mapping, old: dict | None, verify_only: bool = False,
                 screening: bool = False) -> dict:
        nxt = step(old["state"] if old else IDLE, "install")
        now = self._wall()
        return {"id": secrets.token_hex(6), "entry": entry["id"], "state": nxt.state,
                "step_detail": "", "lmstudio_job_id": None, "lmstudio_url": self._base_url(),
                "lm_status": None, "bytes_done": 0,
                "bytes_total": sum(f["size"] for f in entry["files"]), "bytes_hashed": 0,
                "last_progress_at": None, "started_at": now, "updated_at": now, "error": None,
                "verify": {}, "verify_only": verify_only, "screening": screening,
                "projector": None}

    def _set_mark(self, entry: Mapping, job: Mapping | None) -> None:
        """Mark `entry` as a screening copy (`job`: the screening job), with its pinned files
        (catalog.screening_copy() also judges every entry pinning the same files), or clear
        its mark (None). Callers hold the write lock; OSError propagates."""
        rows = catalog.read_screening(self._statedir())
        if job is None:
            if rows.pop(entry["id"], None) is None:
                return
        else:
            rows[entry["id"]] = {"job": job.get("id"), "marked_at": self._wall(),
                                 "files": catalog.pinned_files(entry)}
        statefile.save_state(os.path.join(self._statedir(), catalog.SCREENING_FILE),
                             {"schema": catalog.SCREENING_SCHEMA, "entries": rows}, FILE_MODE)

    def _clear_mark(self, entry: Mapping) -> None:
        """A normal install verified `entry` (the route applied D-C7: it passes here), so its
        screening mark, if any, no longer applies. A mark that cannot be cleared is logged;
        it never changes the job (screening_copy() ignores a mark once the entry passes
        here)."""
        try:
            with self._write:
                self._set_mark(entry, None)
        except OSError as e:
            _log(f"could not clear the screening mark of {entry['id']}: {e!r}")

    def _resume(self) -> bool:
        """One resume attempt: False only when another holder had the lifetime lock."""
        with self._write:
            job, problem = self._read()
            if problem is None and (job is None or job["state"] not in NON_TERMINAL):
                return True                    # nothing to resume (terminal stays, EC-13)
            fd = self._take_lock()
            if fd is None:
                return False
            if problem is not None:
                try:
                    now = self._wall()
                    self._save({"id": "unreadable", "entry": None, "state": FAILED,
                                "error": f"internal: {problem}", "started_at": now,
                                "updated_at": now, "verify": {}})
                finally:
                    os.close(fd)
                _log(problem)
                return True
            self._spawn(job, fd)
            return True

    # ---- the worker ----
    def _spawn(self, job: dict, fd: int) -> None:
        """Start the worker for `job`, handing it the lifetime lock's fd (callers hold the
        write lock)."""
        self._stop.clear()
        self._owned = job.get("id")
        worker = threading.Thread(target=self._run, args=(dict(job), fd), name="catalog-job",
                                  daemon=True)
        with self._workers:
            # Counted only once the thread started (a thread that fails to start is never
            # counted, so wait() still answers); under the Condition, so the worker's own
            # decrement, which takes it too, always comes after this.
            try:
                worker.start()
            except BaseException as e:
                # No worker owns the lock or the job: release the one, end the other, so the
                # slot never sticks (callers hold the write lock, so _save is direct).
                self._owned = None
                os.close(fd)
                with contextlib.suppress(OSError):
                    self._save(dict(job, state=FAILED, updated_at=self._wall(),
                                    error=f"internal: the job's worker did not start ({e!r})"))
                raise
            self._active += 1

    def _run(self, job: dict, fd: int) -> None:
        """Drive `job` to a terminal state; any exception ends it failed(internal), so the one
        slot never sticks. Then on_verified, once, after a `verified` write."""
        try:
            try:
                entry = self._entry(job["entry"])
                while job["state"] in NON_TERMINAL:
                    job = self._advance(job, entry)
            except Exception as e:  # noqa: BLE001 - Task 3.1: never leave the slot stuck
                job = self._fail_internal(job, e)
            finally:
                with self._write:
                    self._owned = None
                    os.close(fd)
            if job["state"] == VERIFIED and self._on_verified is not None:
                try:
                    self._on_verified(job["entry"])
                except Exception as e:  # noqa: BLE001 - a refresh never changes the job
                    _log(f"on_verified failed after {job['entry']} was verified: {e!r}")
        finally:
            with self._workers:
                self._active -= 1
                self._workers.notify_all()

    def _fail_internal(self, job: dict, exc: Exception) -> dict:
        if job.get("state") not in NON_TERMINAL:
            _log(f"error after the job ended: {exc!r}")
            return job
        try:
            return self._transition(job, "error", str(exc) or type(exc).__name__)
        except Exception as e:  # noqa: BLE001 - the job file itself failed; say so and stop
            _log(f"could not record failed(internal: {exc}): {e!r}")
            return dict(job, state=FAILED, error=f"internal: {exc}")

    def _transition(self, job: dict, event: str, detail: str = "", **fields: Any) -> dict:
        """Apply `event` and persist the job (the Runner is the only writer)."""
        nxt = step(job["state"], event, detail)
        if nxt.note:
            raise RuntimeError(nxt.note)
        job = dict(job, **fields, state=nxt.state, updated_at=self._wall())
        if nxt.error is not None or event == "install":
            job["error"] = nxt.error
        if nxt.state != DOWNLOADING:
            job["step_detail"] = ""
        self._persist(job)
        return job

    def _persist(self, job: dict) -> None:
        with self._write:
            self._save(job)

    def _advance(self, job: dict, entry: dict) -> dict:
        if job["state"] == CHECKING:
            return self._check(job, entry)
        if job["state"] == DOWNLOADING:
            return self._download(job, entry)
        return self._verify(job, entry)

    def _gate_for(self, job: Mapping) -> tuple[bool, str]:
        """The gate at the job's own base URL, which must still be the one IgorLM uses."""
        url, current = job.get("lmstudio_url"), self._base_url()
        if url != current:
            return False, (f"this job was started for LM Studio at {url}, but IgorLM now "
                           f"uses {current}")
        return self._gate(url)

    def _models(self) -> str:
        models = self._models_dir()
        if not models:
            raise RuntimeError("LM Studio's models folder is not known on this machine")
        return models

    def _check(self, job: dict, entry: dict) -> dict:
        ok, why = self._gate_for(job)
        if not ok:
            return self._transition(job, "gate_closed", why)
        models = self._models()
        complete = True
        for pin in entry["files"]:
            final = catalog.pinned_path(models, pin)
            size = catalog.size_of(final)
            part = catalog.size_of(catalog.partial_path(models, pin))
            if size is not None and size != pin["size"] and part is None:
                return self._transition(job, "wrong_size",
                                        wrong_size_text(final, size, pin["size"]))
            complete = complete and size == pin["size"] and part is None
        if complete:
            return self._transition(job, "files_ready")
        if job.get("verify_only"):                     # Verify now: never a download
            return self._transition(job, "verify_only",
                                    f"{_not_on_disk(models, entry)}; {VERIFY_NOW_ONLY}")
        if entry["role"] != "chat":                    # verify only: never a download
            return self._transition(job, "verify_only", VERIFY_ONLY)
        need = catalog.disk_need_bytes(entry, models)
        free = shutil.disk_usage(_nearest_existing(models)).free
        if free < need:
            return self._transition(job, "disk_short", f"{_gb(need)} needed in {models}, "
                                                       f"{_gb(free)} free"
                                                       f"{catalog.disk_note(entry)}")
        return self._transition(job, "download")

    def _download(self, job: dict, entry: dict) -> dict:
        if entry["role"] != "chat":      # e.g. a .part came back during a verify-only job
            return self._transition(job, "verify_only", VERIFY_ONLY)
        if job.get("verify_only"):       # Verify now's job never downloads, even resumed
            return self._transition(job, "verify_only", f"a verify-only job never reaches "
                                                        f"downloading; {VERIFY_NOW_ONLY}")
        ok, why = self._gate_for(job)
        if not ok:
            return self._transition(job, "gate_closed", why)
        url, src = job["lmstudio_url"], entry["source"]
        body = {"model": src["url"], "quantization": src["quantization"]}
        try:
            code, data = self._http("POST", url + "/api/v1/models/download", body,
                                    HTTP_TIMEOUT_S)
        except OSError as e:
            return self._transition(job, "request_failed", f"LM Studio at {url} did not "
                                                           f"answer ({e})")
        answer = data.get("status") if isinstance(data, dict) else None
        if not 200 <= code < 300 or answer not in ("downloading", "already_downloaded"):
            return self._transition(job, "request_failed", _refusal_text(code, data))
        job_id = data.get("job_id") if answer == "downloading" else None
        job = dict(job, lmstudio_job_id=job_id if isinstance(job_id, str) and job_id else None,
                   lm_status=answer, updated_at=self._wall())
        self._persist(job)
        return self._watch(job, entry, answer == "already_downloaded")

    def _observe(self, job: Mapping, entry: Mapping, models: str) -> Obs:
        status = downloaded = reachable = None
        job_id = job.get("lmstudio_job_id")
        if job_id:
            url = (f"{job['lmstudio_url']}/api/v1/models/download/status/"
                   f"{urllib.parse.quote(job_id, safe='')}")
            try:
                code, data = self._http("GET", url, None, HTTP_TIMEOUT_S)
                reachable = True
            except OSError:
                code, data, reachable = 0, None, False
            if code == 200 and isinstance(data, dict):
                status = data.get("status") if isinstance(data.get("status"), str) else None
                n = data.get("downloaded_bytes")
                downloaded = n if isinstance(n, int) and not isinstance(n, bool) else None
        files = tuple(FileObs(catalog.size_of(catalog.pinned_path(models, p)),
                              catalog.size_of(catalog.partial_path(models, p)), p["size"],
                              catalog.pinned_path(models, p)) for p in entry["files"])
        checked = (", ".join(f.path for f in files)
                   + f" (LM Studio's models folder: {models})")
        return Obs(status, downloaded, files, reachable, checked)

    def _watch(self, job: dict, entry: dict, already: bool) -> dict:
        """Poll every poll_s until watch_verdict() decides, or the user stops watching."""
        events = {VERIFY: "verify", WRONG_SIZE: "wrong_size", STALLED: "stalled",
                  DOWN: "down", MISSING: "missing"}
        models = self._models()
        w = watch_start(self._clock(), already)
        while True:
            if self._stop.wait(self._poll_s):
                return self._transition(job, "stop")
            obs = self._observe(job, entry, models)
            v = watch_verdict(w, self._clock(), obs)
            moved = v.bytes_done > max(w.last_bytes, 0)
            w = v.watch
            if v.kind != KEEP:
                return self._transition(job, events[v.kind], v.detail, bytes_done=v.bytes_done)
            update = {"bytes_done": v.bytes_done, "step_detail": v.detail,
                      "lm_status": obs.status or job.get("lm_status")}
            if moved:
                update["last_progress_at"] = self._wall()
            if any(job.get(k) != val for k, val in update.items()):
                job = dict(job, **update, updated_at=self._wall())
                self._persist(job)

    def _verify(self, job: dict, entry: dict) -> dict:
        models = self._models()
        if job.get("screening"):                # (re)marked before any file is proven
            with self._write:
                self._set_mark(entry, job)
        cache = catalog.read_hash_cache(self._statedir())
        progress = _Progress(dict(job, bytes_hashed=0), self._wall, self._persist)
        verify: dict[str, str] = {}
        for pin in entry["files"]:
            path, part = catalog.pinned_path(models, pin), catalog.partial_path(models, pin)
            status = "part_back"
            if catalog.size_of(part) is None:
                status, row = verify_file(path, pin, cache, self._hasher, progress.add)
                if catalog.size_of(part) is not None:    # a .part reappeared while hashing
                    status = "part_back"
                elif row is not None and row != cache.get(path) and \
                        not self._write_cache(path, row):
                    status = "changed"
            verify[pin["path"]] = status
            never_download = entry["role"] != "chat" or job.get("verify_only")
            if status in ("part_back", "changed") and never_download:
                why = (f"LM Studio's partial file {part} appeared" if status == "part_back"
                       else f"{path} changed")
                rule = VERIFY_ONLY if not job.get("verify_only") else (
                    VERIFY_NOW_AGAIN if status == "changed" else VERIFY_NOW_ONLY)
                return self._transition(progress.job, "verify_only",
                                        f"{why} while it was checked; {rule}", verify=verify)
            if status != "ok":
                event, detail = _verify_event(status, path, pin)
                return self._transition(progress.job, event, detail, verify=verify)
        if not job.get("screening") and not job.get("verify_only"):
            self._clear_mark(entry)              # setup's Verify now never applied D-C7
        # bug_mmproj_beside_chat_entry FR-4 / OD-3: a projector the entry does not declare
        # (placed by LM Studio's downloader, or still being written) is named at install
        # time with the reason the one catalog load refuses with; the job stays `verified`.
        projector = catalog.projector_reason(entry, models) or None
        return self._transition(progress.job, "hash_ok", verify=verify, projector=projector)

    def _write_cache(self, path: str, row: Mapping) -> bool:
        """Add `row` to the hash cache when the file is still as it was hashed; False when it
        is not (then nothing is written)."""
        st = _stat(path)
        if st is None or (st.st_size, st.st_mtime_ns) != (row["size"], row["mtime_ns"]):
            return False
        file = os.path.join(self._statedir(), catalog.HASH_CACHE_FILE)
        with self._write:
            rows = catalog.read_hash_cache(self._statedir())
            rows[path] = dict(row)
            statefile.save_state(file, {"schema": catalog.HASH_CACHE_SCHEMA, "files": rows},
                                 FILE_MODE)
        return True


class _Progress:
    """bytes_hashed for a verify, persisted at most every PROGRESS_SAVE_S (wall clock)."""

    def __init__(self, job: dict, wall: Callable[[], float],
                 persist: Callable[[dict], None]) -> None:
        self.job, self._wall, self._persist = job, wall, persist
        self._saved = wall()

    def add(self, n: int) -> None:
        self.job["bytes_hashed"] = self.job.get("bytes_hashed", 0) + n
        now = self._wall()
        if now - self._saved >= PROGRESS_SAVE_S:
            self._saved = now
            self.job["updated_at"] = now
            self._persist(dict(self.job))


def _not_on_disk(models: str, entry: Mapping) -> str:
    """Why a verify-only job cannot verify: the first pinned file that is not on disk as
    pinned (missing, LM Studio's .part beside it, or another size)."""
    for pin in entry["files"]:
        final, part = catalog.pinned_path(models, pin), catalog.partial_path(models, pin)
        size = catalog.size_of(final)
        if catalog.size_of(part) is not None:
            return f"LM Studio's partial file {part} is beside {final}"
        if size is None:
            return f"{final} is not in the models folder"
        if size != pin["size"]:
            return f"{final} is {size} of {pin['size']} bytes"
    return "the files changed since they were checked"


def _verify_event(status: str, path: str, pin: Mapping) -> tuple[str, str]:
    """The step() event (and detail) for a verify status other than ok."""
    if status == "mismatch":
        return "hash_mismatch", path
    if status == "missing":
        return "missing", path
    if status == "wrong_size":
        return "wrong_size", wrong_size_text(path, catalog.size_of(path) or 0, pin["size"])
    return status, ""                              # part_back, changed: back to downloading


def _refusal_text(code: int, data: Any) -> str:
    """Why LM Studio's answer to the download POST is not one the job can follow."""
    if not isinstance(data, dict):
        return f"malformed answer (HTTP {code}, not JSON)"
    why = data.get("error")
    if isinstance(why, dict):
        why = why.get("message")
    if why:
        return f"LM Studio refused it (HTTP {code}): {why}"
    return f"unexpected answer (HTTP {code}, status {data.get('status')!r})"


