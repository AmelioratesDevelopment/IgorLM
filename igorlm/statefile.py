"""Durable JSON state for IgorLM's incremental indexes: one enforcement site (FR-16).

WHY THIS EXISTS. The cost usage index and the effectiveness index both keep history that
Claude Code's 30-day transcript deletion makes irreplaceable, and both are written by
several processes (the daemon, its scan child, the CLI). They need the same guarantees:
  * one writer at a time for a whole load-scan-save (`state_lock`, an flock on
    `<path>.lock` that gives up after a timeout instead of stalling a caller),
  * a save that cannot leave a half-written file and keeps the previous version
    (`save_state`: unique tmp in the same dir, fsync, `.bak`, os.replace, dir fsync),
  * a corrupt file kept aside, never overwritten, with `.bak` restored when good, an
    older schema copied before its one rebuild, a newer schema never touched
    (`open_state`),
  * a day-bucketed set of 8-byte id hashes that dedupes replayed transcripts and prunes
    itself to the live-transcript horizon (`SeenSet`).
The cost fix built these inside cost.py and transcripts.py; they live here so the
effectiveness index gets the same behaviour from the same code. Warnings name the index by
its `StateSpec.label`, so each consumer's wording is its own.

Stdlib only (`igorlmctl` runs it on the system python3).
"""
import collections
import contextlib
import datetime as _dt
import hashlib
import json
import os
import shutil
import time

from igorlm.hostos import files as hostfiles
from igorlm.hostos import locks

# How long a consumer waits for another process's lock before running unsaved instead.
LOCK_TIMEOUT_S = 30.0

# label: how warnings name the index; schema: the current schema number; tables: the keys
# a current-schema file must hold as JSON objects; fresh(roots): a new, empty state; mode:
# the permission bits of the file AND of every copy of it (.bak, .v<N>.bak), or None to
# leave them to the umask.
StateSpec = collections.namedtuple("StateSpec", "label schema tables fresh mode",
                                   defaults=(None,))


# ---- locking and saving --------------------------------------------------------------
def _acquire(f, timeout):
    deadline = time.monotonic() + timeout
    while True:
        try:
            locks.acquire(f.fileno())
            return True
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)


@contextlib.contextmanager
def state_lock(path, timeout=LOCK_TIMEOUT_S):
    """Exclusive flock on `<path>.lock` for a whole load-scan-save. Yields True when held;
    False when it is not (no writable directory, or another holder for longer than
    `timeout` seconds), in which case the caller must not save."""
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        f = open(path + ".lock", "a")
    except OSError:
        yield False
        return
    with f:
        yield _acquire(f, timeout)


def _fsync_dir(d):
    with contextlib.suppress(OSError):
        dfd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)


def _copy(src, dst, mode=None):
    """Copy src to dst. With a mode, the copy is written as a private tmp first and moved
    into place, so it never exists with wider permissions than `mode`."""
    if mode is None:
        shutil.copyfile(src, dst)
        return
    d = os.path.dirname(dst) or "."
    fd, tmp = hostfiles.create_temp(d, prefix=os.path.basename(dst) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
            hostfiles.private(out.fileno(), mode)
            shutil.copyfileobj(inp, out)
        hostfiles.replace(tmp, dst)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _atomic_write(path, write, mode=None, keep_bak=True, makedirs=True):
    """write(f) into a unique tmp in the same directory (chmod `mode` first, when given),
    fsync, the previous version kept as `<path>.bak` when `keep_bak` (only when there is a
    current file to keep; with the same mode), then os.replace and a directory fsync. The
    directory is created when missing, unless `makedirs` is False (then a missing one is
    the caller's FileNotFoundError). A directory that refuses the tmp is a PermissionError
    at once on both systems (hostfiles.create_temp). The text is UTF-8 with "\n" line ends
    on both, so a file reads the same wherever it was written."""
    d = os.path.dirname(path) or "."
    if makedirs:
        os.makedirs(d, exist_ok=True)
    fd, tmp = hostfiles.create_temp(d, prefix=os.path.basename(path) + ".", suffix=".tmp")
    done = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            hostfiles.private(f.fileno(), mode)
            write(f)
            f.flush()
            os.fsync(f.fileno())
        if keep_bak and os.path.exists(path):
            _copy(path, path + ".bak", mode)
        hostfiles.replace(tmp, path)
        done = True
    finally:
        if not done:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
    _fsync_dir(d)


def save_state(path, obj, mode=None):
    """Write JSON atomically: a unique tmp in the same directory (chmod `mode` first, when
    given), fsync, the previous version kept as `<path>.bak` (only when there is a current
    file to keep; with the same mode), then os.replace and a directory fsync. A crash
    leaves the old file or the new one, never a mix."""
    _atomic_write(path, lambda f: json.dump(obj, f, separators=(",", ":")), mode)


def save_text(path, text, mode=None, makedirs=True):
    """Write text atomically, by save_state's machinery but without a `.bak`: a reader
    (a browser reloading a report) sees the old file or the complete new one. `makedirs`
    False: a missing directory is an error, never created (the keeper lease)."""
    _atomic_write(path, lambda f: f.write(text), mode, keep_bak=False, makedirs=makedirs)


# ---- opening -------------------------------------------------------------------------
def _read_text(path):
    """The UTF-8 text of a state file another process may be replacing right now
    (hostfiles.read_replaced); raises OSError, and UnicodeDecodeError for bytes that are
    not text, as open(path, encoding="utf-8").read() did."""
    return hostfiles.read_replaced(path).decode("utf-8")


def _parsed(raw):
    try:
        return json.loads(raw)
    except ValueError:
        return None


def _is_state(d, spec):
    """A JSON object, and when it claims the current schema, one with all its tables."""
    if not isinstance(d, dict):
        return False
    return d.get("schema") != spec.schema or all(isinstance(d.get(k), dict)
                                                 for k in spec.tables)


def read_state(path, spec):
    """A readable, well-formed current-schema state at `path`, else None."""
    try:
        d = _parsed(_read_text(path))
    except OSError:
        return None
    return d if _is_state(d, spec) and d.get("schema") == spec.schema else None


def move_aside(path):
    """Rename a corrupt file to .corrupt-<ts>. The new path, or None if it would not move."""
    dest = f"{path}.corrupt-{_dt.datetime.now().strftime('%Y%m%dT%H%M%S')}"
    try:
        hostfiles.replace(path, dest)
    except OSError:
        return None
    return dest


def _recover(path, spec, roots):
    """A corrupt file: keep it as .corrupt-<ts>, then restore .bak when that is good, else
    start empty. Restored offsets are older, so the walker re-reads the tails and the
    seen-set dedupes the overlap. The recovery never overwrites a good .bak: the next save
    finds no current file to rotate into it."""
    label, dest = spec.label, move_aside(path)
    if dest is None:
        return (spec.fresh(roots), f"{label} {path} is corrupt and could not be moved aside; "
                "figures are rebuilt from live transcripts and not saved", False)
    kept, bak = os.path.basename(dest), read_state(path + ".bak", spec)
    if bak is not None:
        return (bak, f"{label} was corrupt; kept as {kept} and restored from .bak (rows "
                "since then are re-read once)", True)
    return (spec.fresh(roots), f"{label} was corrupt; kept as {kept} and rebuilt from "
            "live transcripts. History of transcripts already deleted is lost", True)


def _upgrade(path, old, spec, roots):
    """An older schema: keep a copy as .v<N>.bak, then rebuild once. If the copy cannot be
    made, the old file is not overwritten and this run works in memory."""
    old_schema = old.get("schema", 1)
    bak = f"{path}.v{old_schema}.bak"
    state = spec.fresh(roots)
    state["rebuilt"] = {"from_schema": old_schema,
                        "at": _dt.datetime.now().isoformat(timespec="seconds")}
    try:
        _copy(path, bak, spec.mode)
    except OSError as e:
        return state, (f"{spec.label} has schema {old_schema} and no copy of it could be "
                       f"kept ({e}), so it is not overwritten: this run is in memory"), False
    return state, (f"{spec.label} upgraded from schema {old_schema} to {spec.schema}: "
                   f"rebuilt once from live transcripts (old file kept as "
                   f"{os.path.basename(bak)})"), True


def open_state(path, spec, roots):
    """(state, warning, writable) for whatever is at `path`: missing -> empty; unreadable
    -> empty, in memory; corrupt -> _recover; older schema -> one rebuild; NEWER schema ->
    never overwritten (in memory)."""
    try:
        d = _parsed(_read_text(path))
    except FileNotFoundError:
        return spec.fresh(roots), None, True
    except OSError as e:
        return spec.fresh(roots), f"{spec.label} unreadable ({e}); this run only", False
    if not _is_state(d, spec):
        return _recover(path, spec, roots)
    schema = d.get("schema", 1)
    if isinstance(schema, int) and schema > spec.schema:
        return spec.fresh(roots), (f"{spec.label} has schema {schema}, newer than this "
                                   f"code ({spec.schema}); not overwritten"), False
    if schema != spec.schema:
        return _upgrade(path, d, spec, roots)
    return d, None, True


def same_roots(stored, roots):
    """True when an index recorded for `stored` roots may be used for `roots`: the same
    directories after ~ and normalization, or nothing recorded yet. An index scanned with
    other roots would see every file of its own roots as deleted (settling it, pruning its
    seen ids), and counting those roots again later would count them twice."""
    def norm(rs):
        return [os.path.abspath(os.path.expanduser(r)) for r in rs]
    return not stored or norm(stored) == norm(roots)


# ---- full rebuilds (feature_performance_report, Phase 2) ------------------------------
# A rebuild waits this long for another scanner before giving up as "busy" (never unsaved).
REBUILD_LOCK_S = 120.0
SHRINK_TOLERANCE = 0.01          # a rebuilt day this far below the old one is named


def probe_state(path, spec, roots):
    """What is at `path`, read-only (nothing is moved aside or rebuilt): {"status": "ok" |
    "missing" | "unreadable" | "corrupt" | "older schema" | "newer schema" | "other roots",
    "rebuilt": the index's `rebuilt` record or None}. The rebuild policy reads this."""
    try:
        d = _parsed(_read_text(path))
    except FileNotFoundError:
        return {"status": "missing", "rebuilt": None}
    except OSError:
        return {"status": "unreadable", "rebuilt": None}
    status = _probe_status(d, spec, roots)
    rebuilt = d.get("rebuilt") if status == "ok" else None
    return {"status": status, "rebuilt": rebuilt if isinstance(rebuilt, dict) else None}


def _probe_status(d, spec, roots):
    if not _is_state(d, spec):
        return "corrupt"
    schema = d.get("schema", 1)
    if schema != spec.schema:
        return "newer schema" if isinstance(schema, int) and schema > spec.schema \
            else "older schema"
    return "ok" if same_roots(d.get("roots"), roots) else "other roots"


def splice_source(path, spec, roots):
    """The old state a rebuild keeps days from: the file, else its `.bak` (a corrupt file's
    previous version), when it is a current-schema state for the same roots; else None."""
    for p in (path, path + ".bak"):
        d = read_state(p, spec)
        if d is not None and same_roots(d.get("roots"), roots):
            return d
    return None


def retention_horizon(retention_days, today=None):
    """The first day a rebuild recomputes: today - retention - 2 days (Claude Code deletes
    transcripts older than its retention, so every later day is still complete on disk).
    None when there is no deletion horizon (retention None)."""
    if retention_days is None:
        return None
    today = today or _dt.date.today()
    return (today - _dt.timedelta(days=retention_days + 2)).isoformat()


def code_fingerprint(paths):
    """sha1 over the name and bytes of every file in `paths`, in order: it changes when
    the code that computes an index changes, which is when a rebuild can differ."""
    h = hashlib.sha1()
    for p in paths:
        with open(p, "rb") as f:
            data = f.read()
        h.update(os.path.basename(p).encode() + b"\0" + str(len(data)).encode() + b"\0")
        h.update(data)
    return h.hexdigest()


def _size(v):
    """The sum of every number in a day's (nested) buckets; what the shrink guard compares."""
    if isinstance(v, bool):
        return 0
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, dict):
        return sum(_size(x) for x in v.values())
    if isinstance(v, list):
        return sum(_size(x) for x in v)
    return 0


def splice_days(old_days, fresh_days, horizon):
    """(days, notes) for a rebuild. A day before `horizon` comes from the old index when it
    has it (its transcripts may be deleted), else from the fresh build; a day at or after it
    comes from the fresh build, else from the old index (flagged `old_only_in_window`).
    `shrunk` names in-window days the fresh build put more than 1% below the old index (the
    fresh value is used). horizon None: no day is "before"."""
    days, notes = {}, {"kept_old": [], "old_only_in_window": [], "shrunk": []}
    for day in sorted(set(old_days) | set(fresh_days)):
        before = horizon is not None and day < horizon
        if before and day in old_days:
            days[day] = old_days[day]
            notes["kept_old"].append(day)
        elif day in fresh_days:
            days[day] = fresh_days[day]
            if day in old_days and _size(fresh_days[day]) < \
                    _size(old_days[day]) * (1 - SHRINK_TOLERANCE):
                notes["shrunk"].append(day)
        else:
            days[day] = old_days[day]
            notes["old_only_in_window"].append(day)
    return days, notes


def _splice_warnings(label, notes):
    out = [f"{label} rebuild: {d} shrank more than 1% below the previous index; the "
           "rebuilt figures are used" for d in notes["shrunk"]]
    if notes["old_only_in_window"]:
        days = notes["old_only_in_window"]
        out.append(f"{label} rebuild: {len(days)} day(s) ({days[0]} to {days[-1]}) are no "
                   "longer on disk inside the retention window; kept from the previous index")
    return out


def _refusal(spec, probe, old, job):
    """Why a rebuild must not replace what is at the path, or None."""
    if probe["status"] in ("newer schema", "other roots"):
        return f"{spec.label} not rebuilt: it has {probe['status']} and is not overwritten"
    days = sorted((old or {}).get(job["table"]) or {})
    if job["empty"] and days:
        return (f"{spec.label} not rebuilt: the transcript roots hold no transcripts, and a "
                f"rebuild would replace {len(days)} day(s) ({days[0]} to {days[-1]}) with "
                "nothing")
    return None


def _swap(path, state, spec):
    """Keep the current file as `.pre-rebuild.bak` (D-10: one copy, overwritten by the next
    rebuild), then save atomically. (status, warnings)."""
    try:
        if os.path.exists(path):
            _copy(path, path + ".pre-rebuild.bak", spec.mode)
        save_state(path, state, spec.mode)
    except OSError as e:
        return "not saved", [f"{spec.label} not saved ({e}); figures are from this run only"]
    return "ok", []


def rebuild_state(path, spec, roots, job, lock_timeout=REBUILD_LOCK_S):
    """Rebuild one index from scratch under its lock (FR-4). `job`: build(roots) ->
    (fresh state, walk stats), table (the per-day key), horizon, empty (no transcripts on
    disk), reason, fingerprint, and optionally adjust(fresh, old) after the splice.

    Returns {"status": ok | not saved | busy | refused, "state", "notes", "warnings",
    "walk"}. Busy and refused touch nothing and build nothing; "not saved" still returns
    the fresh state, so the figures come from this run."""
    t0 = time.monotonic()
    with state_lock(path, lock_timeout) as held:
        if not held:
            return _outcome("busy", [f"{spec.label} is locked by another scan (or its "
                                     "directory is not writable); not rebuilt"])
        old = splice_source(path, spec, roots)
        refusal = _refusal(spec, probe_state(path, spec, roots), old, job)
        if refusal:
            return _outcome("refused", [refusal])
        fresh, walk = job["build"](roots)
        fresh[job["table"]], notes = splice_days((old or {}).get(job["table"]) or {},
                                                 fresh[job["table"]], job["horizon"])
        if job.get("adjust"):
            job["adjust"](fresh, old)
        fresh["rebuilt"] = dict(
            kind="full", reason=job["reason"], fingerprint=job["fingerprint"],
            at=_dt.datetime.now().isoformat(timespec="seconds"),
            files=walk.get("files_read", 0), bytes=walk.get("bytes_read", 0),
            secs=round(time.monotonic() - t0, 2), horizon=job["horizon"], **notes)
        status, failed = _swap(path, fresh, spec)
    return _outcome(status, _splice_warnings(spec.label, notes) + failed, fresh, notes, walk)


def _outcome(status, warnings, state=None, notes=None, walk=None):
    return {"status": status, "state": state, "warnings": warnings, "walk": walk or {},
            "notes": notes or {"kept_old": [], "old_only_in_window": [], "shrunk": []}}


# ---- the seen-set --------------------------------------------------------------------
def id_hash(key):
    """The 16-hex (8-byte blake2b) hash a seen-set stores for an id."""
    return hashlib.blake2b(str(key).encode(), digest_size=8).hexdigest()


class SeenSet:
    """Ids already counted, as 16-hex hashes, each kept under a local day.

    Persisted packed, {day: concatenated hashes}, about 8 bytes per id. The day is what
    pruning reads: a replayed transcript keeps its rows' original timestamps and needs a
    live source file, so an id older than the earliest day of every LIVE transcript can
    never come back and is dropped. "unknown" sorts after every date, so it is kept."""

    def __init__(self, days=None):
        self._day = dict(days or {})

    @classmethod
    def unpack(cls, packed):
        """A SeenSet from its persisted {day: concatenated 16-hex hashes} form."""
        return cls({s[i:i + 16]: day for day, s in (packed or {}).items()
                    for i in range(0, len(s), 16)})

    def pack(self):
        """The persisted form, days in order, hashes sorted within each day."""
        by_day = {}
        for h, day in self._day.items():
            by_day.setdefault(day, []).append(h)
        return {day: "".join(sorted(hs)) for day, hs in sorted(by_day.items())}

    def __contains__(self, h):
        return h in self._day

    def __len__(self):
        return len(self._day)

    def day(self, h):
        """The day an id is kept under."""
        return self._day[h]

    def mark(self, h, day):
        """Add an id, or move it to a LATER day (a replay seen later must not be pruned by
        the earlier day). "unknown" never moves an id that has a day."""
        if h not in self._day or (day != "unknown" and day > self._day[h]):
            self._day[h] = day

    def prune(self, horizon):
        """Forget ids kept under a day before `horizon`; None (no live files) prunes
        nothing. Returns how many were forgotten."""
        if not horizon:
            return 0
        stale = [h for h, day in self._day.items() if day < horizon]
        for h in stale:
            del self._day[h]
        return len(stale)
