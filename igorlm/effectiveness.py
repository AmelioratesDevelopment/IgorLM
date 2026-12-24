#!/usr/bin/env python3
"""Continuous IgorLM effectiveness tracking: what Claude did after each IgorLM call.

WHY THIS EXISTS. The 2026-10-09 investigation measured once that Claude re-reads the cited
file after about a third of IgorLM answers and routes around the gates at scale, from
scratch scripts over transcripts that Claude Code deletes after 30 days. This module makes
that measurement continuous and durable (feature_igorlm_effectiveness, Phases 3–4):

  * a second consumer of the shared transcript walker (transcripts.scan) keeps, per file,
    a compact log of tool-call summaries (eff_events) for the segment read since the file
    last settled;
  * a file SETTLES once it has been idle for `settle_s` (default 6 h), or is deleted or
    truncated: its log is classified once (eff_classify), tool_use ids already counted are
    dropped (statefile.SeenSet), calls are joined to the ledger, and the records become
    additive day buckets under the metric series (eff_classify.series_version). Buckets are
    never pruned, so history outlives the transcripts;
  * report_data() folds the buckets, plus the still-unsettled logs classified on the fly
    and labelled provisional, into the metrics, the scorecard and the views.

A cold build (the first scan of the whole history) runs only when the caller allows it:
`--build` on the CLI, and the background history scan. The cost report never builds
one; it shows "not built" instead.

State: IGORLM_EFF_INDEX (default ~/.local/state/igorlm/effectiveness-index.json), mode
0600, holding only counters, dimension values and normalized error signatures once files
settle. Stdlib only: `igorlmctl effectiveness` runs it on the system python3.
"""
import collections
import datetime as _dt
import html as _html
import json
import os
import re
import sys
import textwrap
import time
import traceback

# `igorlmctl effectiveness` runs this file as a SCRIPT (sys.path[0] is igorlm/), so the
# package imports below need the repo root on the path (the same shim as cost.py).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import briefing_log as bl
from igorlm import capacity
from igorlm import eff_classify as cl
from igorlm import eff_events as ev
from igorlm import evidence as evp
from igorlm import gate_kinds as gk
from igorlm import ledger_stats as ls
from igorlm import scan_cadence
from igorlm import statefile as sf
from igorlm import transcripts as tx
from igorlm.hostos import files as hostfiles
from igorlm.hostos import paths as hostpaths
from igorlm.hostos import spelling

SCHEMA = 1
STATE_DIR = "~/.local/state/igorlm"
INDEX_NAME = "effectiveness-index.json"
DEFAULT_SETTLE_S = 6 * 3600                  # FR-7: a file idle this long is settled
# FR-17, feature_dashboard U-8: the history scan's default cadence, 4 h (scan_cadence.DEFAULT;
# the cadence in force is a setting, FR-20).
SCAN_INTERVAL_S = int(scan_cadence.interval_s(scan_cadence.DEFAULT))
# U-8: the views warn when no scan ran this long, a day; scan_cadence.stale_scan_s scales it
# with the cadence (FR-20).
STALE_SCAN_S = scan_cadence.STALE_FLOOR_S
COST_LOCK_TIMEOUT_S = 2.0                    # the cost path never waits longer than this
STATE_MODE = 0o600                           # FR-18
NEEDLES = (b'"tool_use"', b'"tool_result"')
PROJECT_TOP = 10
_DED_KEYS = ("ded_rr_any_ch", "ded_fbs_k_ch", "ded_rfe_any_ch")
_MISS_KEYS = ("a_k_rd_full_ch", "a_k_rd_ranged_ch", "a_k_bs_full_ch", "a_k_bs_ranged_ch")
NOT_BUILT_HINT = "not built — run `igorlmctl effectiveness --build`"
STATUS_NOTE_LINES = 3                        # a non-ok status note wraps to at most this
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
CAVEATS = (
    "Reads made by a subagent Claude spawns after a call are not linked to that call (they "
    "live in a separate transcript).",
    "A re-read or fallback more than 10 tool calls after the answer counts as 'acted "
    "directly' in the @10 view; reads through python -c, git show or an editor are missed.",
    "Claude Code deletes transcripts after 30 days: anything older than the first build "
    "cannot be measured, and the history kept is what the index has settled since.",
    "The ledger's avoided-token claim assumes Claude would have read every source byte, so "
    "it is an upper bound; the capped view applies the harness's output limits.",
    "A call joins its ledger row exactly by the answer's [ms:<id>] footer (written since "
    "Phase 5); older calls join by time and note (about 94% did). Unjoined calls are left "
    "out of NET.",
    "The per-tool table has two sub-rows, each a subset of the row above it and found from "
    "the ledger row a call joins, so an unjoined call is only in the plain row: locate "
    "(excerpt), the locate calls that asked for the verified text, and run_and_digest "
    "(passthrough), small output returned verbatim with no model call (it counts in Calls "
    "and as 0 in NET).",
)

# The day the Bash gate's bare-`# direct` fix-it went live (feature_igorlm_share_boost C.5,
# merged 2026-10-19): a bare marker before it ran, from it the gate refuses it (a fix-it).
FIXIT_DEPLOY_DAY = "2026-10-19"
BY_DAY_SHOWN = 14                            # days the by-day table lists; older ones total up
_DAY_KEYS = ("bash", "direct", "bare", "fixits")
TOOLS_NOTE = (
    "ALL leaves locate out: it has its own L1 and L2 and stays out of A1, A2 and re-read @10. "
    "For locate, a Read inside a cited range is its designed outcome (L1), not a re-read. "
    "Indented rows are subsets of the row above, not extra calls: locate (excerpt) is locate "
    "asked for the verified text; run_and_digest (passthrough) is small output returned "
    "verbatim with no model call, so it counts in Calls and as 0 in NET.")


def series():
    """The bucket series new settles go to (METRIC_VERSION and the edit horizon)."""
    return cl.series_version()


# ---- paths and settings ---------------------------------------------------------------
def _env_path(name, default):
    return os.path.expanduser(os.environ.get(name) or default)


def index_path_for(index_path=None, usage_index_path=None):
    """The effectiveness index, by one rule for every caller (cost path, CLI, scan): the
    argument; else beside an explicitly given usage index (a cost run on temp state stays on
    temp state); else IGORLM_EFF_INDEX; else beside the usage index IGORLM_USAGE_INDEX
    names; else the default."""
    if index_path:
        return index_path
    usage = usage_index_path
    if not usage and os.environ.get("IGORLM_EFF_INDEX"):
        return os.path.expanduser(os.environ["IGORLM_EFF_INDEX"])
    usage = usage or os.environ.get("IGORLM_USAGE_INDEX")
    if usage:
        usage = os.path.abspath(os.path.expanduser(usage))
        return os.path.join(os.path.dirname(usage), INDEX_NAME)
    return os.path.join(os.path.expanduser(STATE_DIR), INDEX_NAME)


def _roots(roots):
    return list(roots or [_env_path("IGORLM_CLAUDE_PROJECTS", "~/.claude/projects")])


def _ledger_path(path):
    return path or _env_path("IGORLM_LEDGER", STATE_DIR + "/ledger.jsonl")


def _settle_s(settle_s):
    if settle_s is not None:
        return float(settle_s)
    try:
        return float(os.environ.get("IGORLM_EFF_SETTLE_S", DEFAULT_SETTLE_S))
    except ValueError:
        return float(DEFAULT_SETTLE_S)


def _fresh(roots):
    return {"schema": SCHEMA, "roots": list(roots), "files": {}, "days": {}, "seen": {},
            "ledger_used": {}, "stats": {}, "last_scan": None}


_SPEC = sf.StateSpec(label="effectiveness index", schema=SCHEMA,
                     tables=("files", "days", "seen", "ledger_used"), fresh=_fresh,
                     mode=STATE_MODE)


def _row(line):
    try:
        row = json.loads(line)
    except ValueError:
        return None
    return row if isinstance(row, dict) else None


def ledger_rows(path=None):
    """Every well-formed row of the append-only ledger (a malformed line is skipped)."""
    try:
        with open(_ledger_path(path), encoding="utf-8", errors="replace") as f:
            return [r for r in map(_row, f) if r is not None]
    except OSError:
        return []


# ---- the walker consumer ----------------------------------------------------------------
def _eff(entry):
    return entry.setdefault("eff", {"log": [], "segments": 0})


def _note_first_day(eff, day):
    """The earliest use day in a live file: the seen-set prune horizon."""
    if day != "unknown" and (not eff.get("first_day") or day < eff["first_day"]):
        eff["first_day"] = day


class _Consumer:
    """transcripts.scan callbacks: append each new tool_use summary to its file's segment
    log (an id already in the segment is ignored, D1) and attach each tool_result summary
    to its use. Deletion and truncation settle the segment (FR-4, EC-03)."""

    def __init__(self, store):
        self.store, self._ids = store, {}

    def _ids_of(self, path, eff):
        """{tool_use id: position} for the file's current log. Rebuilt whenever the log
        list is replaced (a settle), so a stale position can never index a cleared log."""
        cached = self._ids.get(path)
        if cached is None or cached[0] is not eff["log"]:
            cached = self._ids[path] = (eff["log"],
                                        {u.get("id"): k for k, u in enumerate(eff["log"])})
        return cached[1]

    def on_row(self, tf, entry, row):
        """A complete transcript row that mentions a tool_use or a tool_result."""
        msg = row.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            return
        eff = _eff(entry)
        ids = self._ids_of(tf.path, eff)
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                self._use(eff, ids, block, row)
            elif isinstance(block, dict) and block.get("type") == "tool_result":
                self._result(eff, ids, block, row)

    def _use(self, eff, ids, block, row):
        u = self.store.isolated(ev.use_summary, block, row)
        if u is None:                                   # skipped and counted (D-3)
            return
        uid = u.get("id")
        if uid is not None and uid in ids:
            self.store.bump("dup_uses")
            return
        self._note_resume(eff)
        if uid is not None:
            ids[uid] = len(eff["log"])
        eff["log"].append(u)
        _note_first_day(eff, u.get("day", "unknown"))

    def _note_resume(self, eff):
        """A settled file continued in place starts a resumed segment (EC-04); a segment
        that follows a truncation does not. The truncation mark is spent on the first use."""
        after_reset = eff.pop("after_reset", False)
        if not eff["log"] and eff.get("segments") and not after_reset:
            self.store.bump("resumed_segments")

    def _result(self, eff, ids, block, row):
        tid = block.get("tool_use_id")
        k = ids.get(tid) if isinstance(tid, str) else None
        if k is None:
            self.store.bump("orphan_results")
            return
        use = eff["log"][k]
        if "res" not in use:
            res = self.store.isolated(ev.result_summary, block, row, use)
            if res is not None:                         # else skipped and counted (D-3)
                use["res"] = res

    def on_gone(self, path, entry):
        """The file was deleted: settle what it still holds."""
        self.store.settle(entry)

    def on_reset(self, tf, entry):
        """The file was truncated: settle the old segment, then start a new one."""
        self.store.settle(entry)
        _eff(entry)["after_reset"] = True


# ---- settle -----------------------------------------------------------------------------
class _Hashed:
    """A SeenSet of hashed ledger-row identities, as the `used` set join_ledger expects."""

    def __init__(self, seen):
        self.seen = seen

    def __contains__(self, rid):
        return sf.id_hash(rid) in self.seen


def _ids(recs):
    """(id, day) of every record with a string tool_use id."""
    return [(r["id"], r.get("day", "unknown")) for fam in recs.values() for r in fam
            if isinstance(r.get("id"), str)]


def _unseen(recs, seen):
    """Drop every record of a tool_use id counted before (FR-5), then mark the rest seen."""
    old = {rid for rid, _ in _ids(recs) if sf.id_hash(rid) in seen}
    kept = {fam: [r for r in rs if r.get("id") not in old] for fam, rs in recs.items()}
    for rid, day in _ids(kept):
        seen.mark(sf.id_hash(rid), day)
    return kept


def _dims(entry):
    """A file's bucket dimensions. "agent" is its agent TYPE (the walker's agent_type); an
    entry written before the walker recorded one reads as main or unknown."""
    kind = entry.get("kind") or "unknown"
    agent = entry.get("agent_type") or (tx.MAIN_AGENT if kind == "main" else tx.UNKNOWN_AGENT)
    return {"kind": kind, "project": entry.get("project") or "unknown", "agent": agent}


def _tag_briefed(intake, entry, briefing):
    """Each intake record's briefed state, judged on its own day: the deploy can fall in
    the middle of a file's segment."""
    kind, agent = entry.get("kind"), entry.get("agent")
    for rec in intake:
        rec["briefed"] = bl.briefed_state(kind, agent, rec.get("day", "unknown"), briefing)


def _classified(entry, seen, used, ledger, briefing=bl.EMPTY):
    """A segment's bucket increments: classify, dedupe, join, tag, bucket. Marks seen/used."""
    recs = _unseen(cl.classify_segment(entry["eff"]["log"]), seen)
    for rid, day in cl.join_ledger(recs["calls"], ledger, _Hashed(used)).items():
        used.mark(sf.id_hash(rid), day)
    _tag_briefed(recs["intake"], entry, briefing)
    return cl.bucket_increments(recs, _dims(entry)), len(recs["calls"])


def _frame_at(frame):
    return f"{os.path.basename(frame.filename)}:{frame.lineno}"


def _failure_signature(exc):
    """`Type at file.py:line` of the innermost frame, plus `via` the innermost frame of this
    package when that is another one (the 10-16 crash was innermost in genericpath.py, but
    eff_events.py:237 is where it needs fixing). Never the exception's text: a KeyError or
    ValueError message can quote the transcript row. The first traceback entry is the
    catching frame (`_Store.isolated`), which says nothing about the failure."""
    frames = traceback.extract_tb(exc.__traceback__)
    frames = frames[1:] or frames
    if not frames:
        return type(exc).__name__
    sig = f"{type(exc).__name__} at {_frame_at(frames[-1])}"
    ours = [f for f in frames if os.path.dirname(os.path.abspath(f.filename)) == _PKG_DIR]
    if ours and ours[-1] is not frames[-1]:
        sig += f" via {_frame_at(ours[-1])}"
    return sig


class _Store:
    """The index being updated: settles segments into its day buckets (FR-7)."""

    def __init__(self, idx, ledger, briefing=bl.EMPTY):
        self.idx, self.ledger, self.series, self.settled = idx, ledger, series(), 0
        self.briefing = briefing
        self.seen = sf.SeenSet.unpack(idx["seen"])
        self.used = sf.SeenSet.unpack(idx["ledger_used"])
        self.stats = idx.setdefault("stats", {})
        self.skipped = 0                                # this pass's unclassifiable blocks

    def bump(self, key, n=1):
        self.stats[key] = self.stats.get(key, 0) + n

    def isolated(self, summarise, *args):
        """summarise(*args), or None when it raises (D-3, FR-14): the block is skipped and
        counted in stats["unclassifiable"], the first failure's signature is kept in
        stats["unclassifiable_first"], and the scan goes on. Before this, one row the
        summary could not read froze the whole index until a code fix (2026-10-16)."""
        try:
            return summarise(*args)
        except MemoryError:
            raise                                       # not a property of the row
        except Exception as e:                          # any summary bug: skipped, counted, shown
            self.bump("unclassifiable")
            self.stats.setdefault("unclassifiable_first", _failure_signature(e))
            self.skipped += 1
            return None

    def settle(self, entry):
        """Classify a segment once, fold it into the persisted buckets, clear its log."""
        eff = entry.get("eff") or {}
        if not eff.get("log"):
            return
        inc, _ = _classified(entry, self.seen, self.used, self.ledger, self.briefing)
        for day, fams in inc.items():
            target = self.idx["days"].setdefault(day, {}).setdefault(self.series, {})
            cl.merge_buckets({day: target}, {day: fams})
        eff["log"] = []
        eff["segments"] = eff.get("segments", 0) + 1
        self.settled += 1
        self.bump("segments_settled")

    def settle_idle(self, files, now, settle_s):
        """Settle every file idle for `settle_s`. A file's idle time is never negative: a
        modification time ahead of `now` (a file written since the clock's last tick, which
        on Windows before Python 3.13 is up to 16 ms ago; a clock that was set back) is idle
        for 0 s, so `settle_s` 0 settles every file, as it says."""
        for entry in files.values():
            eff = entry.get("eff") or {}
            if eff.get("log") and max(0.0, now - entry.get("mtime", now)) >= settle_s:
                self.settle(entry)

    def close(self, files):
        """Prune the seen-sets to the live horizon (never with no live files), pack them.
        Returns how many ids were pruned."""
        days = [e["eff"]["first_day"] for e in files.values()
                if (e.get("eff") or {}).get("first_day")]
        horizon = min(days, default=None)
        pruned = self.seen.prune(horizon)
        if horizon:      # a row is a day older than its call at most (midnight, 2 s window)
            day = _dt.date.fromisoformat(horizon) - _dt.timedelta(days=1)
            pruned += self.used.prune(day.isoformat())
        self.idx["seen"], self.idx["ledger_used"] = self.seen.pack(), self.used.pack()
        return pruned


# ---- the index lifecycle ----------------------------------------------------------------
def _walk(idx, roots, run):
    """One incremental pass and the settles it triggers. (walk stats, changed)."""
    store = _Store(idx, run["ledger"], run["briefing"])
    consumer = _Consumer(store)
    stats = tx.scan(idx["files"], roots, tx.TRANSCRIPT_KINDS, NEEDLES, consumer.on_row,
                    consumer.on_gone, consumer.on_reset)
    store.settle_idle(idx["files"], run["now"], run["settle_s"])
    pruned = store.close(idx["files"])
    idx["roots"] = list(roots)
    changed = bool(stats["files_read"] or stats["gone"] or stats["resets"] or store.settled
                   or pruned)
    return dict(stats, settled=store.settled, pruned=pruned,
                unclassifiable=store.skipped), changed


def _skip_warnings(idx):
    """The D-3 warning while the index holds skipped blocks: how many, and the first
    failure's signature. [] when none was ever skipped."""
    stats = idx.get("stats") or {}
    n = stats.get("unclassifiable") or 0
    if not n:
        return []
    first = stats.get("unclassifiable_first") or "unknown"
    blocks, verb = ("block", "is") if n == 1 else ("blocks", "are")
    return [f"{n:,} transcript {blocks} could not be summarised and {verb} left out of these "
            f"figures (first failure: {first})"]


def _persist(path, idx, held, wanted):
    if not held:
        return ["effectiveness index lock not acquired (another scan is running, or the state "
                "dir is not writable); this run is not saved"]
    if not wanted:
        return []
    try:
        sf.save_state(path, idx, mode=STATE_MODE)
    except OSError as e:
        return [f"effectiveness index not saved ({e}); figures are from this run only"]
    return []


def _needs_build(idx, warning, writable, run):
    """An index that opened empty with a warning (unreadable, unrecoverable, newer schema,
    other roots): the cost path reports an error instead of cold-building in memory, and the
    background scan does too when it could not save the result anyway."""
    if not warning or idx["files"] or idx["days"]:
        return False
    return not run["allow_cold"] or (run["stamp"] and not writable)


def _error_info(path, warning):
    return {"status": "error", "path": path,
            "warnings": [f"{warning} — nothing was rebuilt on this path"],
            "scan": {"bytes_read": 0, "files_read": 0}}


def _not_built(path):
    return None, {"status": "not built", "path": path, "warnings": [], "hint": NOT_BUILT_HINT,
                  "scan": {"bytes_read": 0, "files_read": 0}}


def update_index(roots=None, index_path=None, ledger_path=None, settle_s=None, now=None,
                 allow_cold=True, stamp=False, lock_timeout=sf.LOCK_TIMEOUT_S, ledger=None,
                 briefing=None):
    """Lock, load, walk the transcripts incrementally, settle, save. Returns (index, info).

    Without allow_cold (the cost report path, FR-13): a missing index is "not built" and no
    transcript is read; a busy lock is waited for at most COST_LOCK_TIMEOUT_S, then the last
    saved figures are shown. An index built for other roots is scanned fresh in memory and
    never saved. stamp=True records this pass as the last background scan (FR-17).
    `briefing` (briefing_log.load(), read once per pass when not given) tags each settled
    intake record briefed yes / no / pre / unknown / n/a (R4)."""
    path, roots = index_path_for(index_path), _roots(roots)
    if not allow_cold and not os.path.exists(path):
        return _not_built(path)
    run = {"ledger": ledger_rows(ledger_path) if ledger is None else ledger,
           "settle_s": _settle_s(settle_s), "now": time.time() if now is None else now,
           "allow_cold": allow_cold, "stamp": stamp,
           "briefing": bl.load() if briefing is None else briefing}
    timeout = lock_timeout if allow_cold else min(lock_timeout, COST_LOCK_TIMEOUT_S)
    with sf.state_lock(path, timeout) as held:
        if not held and not allow_cold:
            return _busy(path)
        return _locked_update(path, roots, held, run)


def _open(path, roots):
    """(index, warning, writable); an index built for other roots is replaced by a fresh,
    unsaved one (decision 2026-10-09, as the cost index does)."""
    idx, warning, writable = sf.open_state(path, _SPEC, roots)
    if sf.same_roots(idx.get("roots"), roots):
        return idx, warning, writable
    return _fresh(roots), (f"effectiveness index {path} was built for {idx['roots']}; "
                           f"{list(roots)} is scanned in memory only (not saved). Point "
                           "IGORLM_EFF_INDEX at a separate file for those roots"), False


def _locked_update(path, roots, held, run):
    """update_index's load-walk-settle-save, with the lock (maybe) held."""
    idx, warning, writable = _open(path, roots)
    if _needs_build(idx, warning, writable, run):
        return None, _error_info(path, warning)
    created = not os.path.exists(path)
    walk, changed = _walk(idx, roots, run)
    _stamp(idx, created, run)
    wanted = writable and (changed or created or run["stamp"])
    warnings = [w for w in [warning] if w] + _persist(path, idx, held, wanted)
    return idx, {"status": "ok", "path": path, "warnings": warnings + _skip_warnings(idx),
                 "scan": walk}


def _stamp(idx, created, run):
    """Record when the index was first built and when the last background scan ran."""
    if created:
        idx["built_at"] = run["now"]
    if run["stamp"]:
        idx["last_scan"] = run["now"]


def _busy(path):
    """The cost path's view while another scan holds the lock: the figures last saved."""
    idx, info = _read_only(path)
    info["warnings"] = info.get("warnings", []) + [
        "effectiveness index busy (another scan holds its lock); showing the figures last "
        "saved"]
    info["busy"] = True
    return idx, info


# ---- the full rebuild (feature_performance_report, Phase 2) -----------------------------
# The modules whose code decides what the index holds: a change to any of them makes the
# next performance run rebuild it (its fingerprint, recorded in `rebuilt`, no longer matches).
CODE_FILES = [os.path.join(_PKG_DIR, n) for n in (
    "transcripts.py", "effectiveness.py", "eff_classify.py", "eff_events.py",
    "answer_signals.py", "briefing_log.py", "evidence.py", "gate_kinds.py",
    # eff_events reads a PowerShell tool call with the gate's own parser
    os.path.join("gates", "pwsh_grammar.py"),
    # the one text a summary keeps for a path, and the shell's spelling it reads it from
    os.path.join("hostos", "spelling.py"), os.path.join("hostos", "shell.py"))]


def code_fingerprint():
    """The effectiveness index's code fingerprint (statefile.code_fingerprint)."""
    return sf.code_fingerprint(CODE_FILES)


def _keep_history(run):
    """The rebuild's adjust step: the first-build time and the last background scan are the
    old index's (a rebuild is not a background scan, FR-17)."""
    def adjust(fresh, old):
        old = old or {}
        fresh["built_at"] = old.get("built_at") or run["now"]
        fresh["last_scan"] = old.get("last_scan")
    return adjust


def rebuild_index(roots=None, index_path=None, reason="forced", ledger=None, briefing=None,
                  settle_s=None, now=None, lock_timeout=sf.REBUILD_LOCK_S, ledger_path=None):
    """Rebuild the index from scratch (statefile.rebuild_state): a cold walk that settles
    idle files, days before the retention horizon kept from the old index (each day whole,
    its series sub-keys as they were), the old file kept as `.pre-rebuild.bak`. Returns
    (index or None, info); info["rebuild"] is ok | not saved | busy | refused."""
    path, roots = index_path_for(index_path), _roots(roots)
    run = {"ledger": ledger_rows(ledger_path) if ledger is None else ledger,
           "settle_s": _settle_s(settle_s), "now": time.time() if now is None else now,
           "allow_cold": True, "stamp": False,
           "briefing": bl.load() if briefing is None else briefing}

    def build(rs):
        idx = _fresh(rs)
        walk, _changed = _walk(idx, rs, run)
        return idx, walk

    from igorlm import cost as _cost                  # lazy: cost imports this module lazily
    job = {"build": build, "table": "days", "adjust": _keep_history(run), "reason": reason,
           "horizon": sf.retention_horizon(_cost._retention_days()),
           "empty": not tx.discover(roots), "fingerprint": code_fingerprint()}
    out = sf.rebuild_state(path, _SPEC, roots, job, lock_timeout)
    idx, status = out["state"], out["status"]
    info = {"status": "ok" if idx is not None else status, "rebuild": status, "path": path,
            "warnings": out["warnings"] + (_skip_warnings(idx) if idx else []),
            "scan": out["walk"], "rebuilt": (idx or {}).get("rebuilt")}
    return idx, info


def _read_only(path):
    """The index as saved, without scanning (--no-scan)."""
    if not os.path.exists(path):
        return _not_built(path)
    idx = sf.read_state(path, _SPEC)
    if idx is None:
        return None, {"status": "error", "path": path, "hint": "run a scan to recover it",
                      "warnings": [f"effectiveness index {path} is unreadable or corrupt"],
                      "scan": {"bytes_read": 0, "files_read": 0}}
    return idx, {"status": "ok", "path": path, "warnings": _skip_warnings(idx), "scan": {}}


# ---- the report view ---------------------------------------------------------------------
def _provisional(idx, ledger, briefing=bl.EMPTY):
    """Buckets for the unsettled logs, classified now and never saved (FR-7): ids already
    settled are skipped, and an id in two unsettled files counts once."""
    seen = sf.SeenSet.unpack(idx["seen"])
    used = sf.SeenSet.unpack(idx["ledger_used"])
    out, calls, files = {}, 0, 0
    for entry in idx["files"].values():
        if (entry.get("eff") or {}).get("log"):
            inc, n = _classified(entry, seen, used, ledger, briefing)
            cl.merge_buckets(out, inc)
            calls, files = calls + n, files + 1
    return out, calls, files


def _current_view(idx, provisional):
    """{day: families} for the current series, plus the provisional buckets (a copy)."""
    view, current = {}, series()
    for day, by_series in idx["days"].items():
        if current in by_series:
            cl.merge_buckets(view, {day: by_series[current]})
    return cl.merge_buckets(view, provisional)


def cutoff(days):
    """The first local day inside a `days` window (days=1 is today); None for all time."""
    if not days:
        return None
    return (_dt.date.today() - _dt.timedelta(days=int(days) - 1)).isoformat()


def _in_window(day, cut):
    return cut is None or (day != "unknown" and day >= cut)


def _window(view, days):
    cut = cutoff(days)
    return {day: fams for day, fams in view.items() if _in_window(day, cut)}


def _pct(num, den):
    return round(100.0 * num / den, 2) if den else None


def _net(c):
    """M4 NET (tokens): claim, NET-2 and the capped view, deductions chars // 4 (D14)."""
    ded = sum(c.get(k, 0) // 4 for k in _DED_KEYS)
    claim, capped = c.get("claim", 0), c.get("capped", 0)
    return {"n": c.get("net_n", 0), "claim": claim, "net2": claim - ded, "capped": capped,
            "capped_net2": capped - ded, "net2_pct": _pct(claim - ded, claim),
            "capped_pct": _pct(capped - ded, claim)}


def _rate_block(c, ok):
    keys = {"rr_k": "rr_k", "rr_any": "rr_any", "rr_full_k": "rr_full_k",
            "rr_read_k": "rr_rd_k", "rr_bash_k": "rr_bs_k", "rfe_k": "rfe_k",
            "rfe_any": "rfe_any", "sf_k": "fbs_k", "loose_fallback_k": "lfb_k",
            "requery_strict_k": "rqs_k", "requery_loose_k": "rql_k",
            "acted_directly": "x_direct"}
    return {name: _pct(c.get(key, 0), ok) for name, key in keys.items()}


def _call_row(c):
    """Every per-tool figure from one rolled-up calls counter (rates in %, of ok calls)."""
    ok, err = c.get("ok", 0), c.get("err", 0)
    row = {"calls": c.get("calls", 0), "ok": ok, "err": err,
           "no_result": c.get("no_result", 0), "err_rate": _pct(err, ok + err)}
    row.update(_rate_block(c, ok))
    row["outcomes"] = {cls: _pct(c.get("x_" + cls, 0), ok) for cls in cl.OUTCOME_CLASSES}
    row.update(m2_hit=_pct(c.get("m2_hit", 0), c.get("m2_cmp", 0)), m2_n=c.get("m2_cmp", 0),
               miss_tokens=sum(c.get(k, 0) for k in _MISS_KEYS) // 4
               + c.get("miss_ans_ch", 0) // 4,
               edit_read_tokens=c.get("a_any_rfe_ch", 0) // 4, net=_net(c),
               joined=c.get("joined", 0), join_pct=_pct(c.get("joined", 0), c.get("calls", 0)),
               err_unlogged=c.get("err_unlogged", 0))
    return row


def _per_tool(win):
    """One row per tool. ALL is the `calls` family only; locate's row comes from its own
    family (it stays out of A1, A2 and re-read @10) once it has a call."""
    rows = {tool: _call_row(c) for tool, c in cl.rollup(win, "calls", by="tool").items()}
    rows["ALL"] = _call_row(cl.rollup(win, "calls"))
    located = cl.rollup(win, "locate")
    if located.get("calls"):
        rows[cl.LOCATE_TOOL] = _call_row(located)
    return rows


def _sub_rows(win):
    """FR-4.2: the per-tool table's sub-rows, {label: row + "parent"}: each is a subset of
    its parent row (cl.SUB_ROWS), from the `variant` family. locate (excerpt) adds the
    re-read of an excerpted range: `excerpt_n` calls that returned a range, `excerpt_reread`
    the % of them followed within K by a Read overlapping one."""
    groups = cl.rollup(win, "variant", by=("tool", "variant"))
    out = {}
    for tool, variant, label in cl.SUB_ROWS:
        c = groups.get((tool, variant))
        if not c or not c.get("calls"):
            continue
        row = dict(_call_row(c), parent=tool)
        if variant == cl.EXCERPT:
            row.update(excerpt_n=c.get("ex_n", 0),
                       excerpt_reread=_pct(c.get("ex_rr", 0), c.get("ex_n", 0)))
        out[label] = row
    return out


def _brief(c):
    ok = c.get("ok", 0)
    return {"calls": c.get("calls", 0), "ok": ok, "rr_k": _pct(c.get("rr_k", 0), ok),
            "acted_directly": _pct(c.get("x_direct", 0), ok)}


_NOT_IN_A_PROJECT_DIR = re.compile(r"[^A-Za-z0-9]")


def project_dir(path):
    """The name Claude Code gives the transcript directory of the project at `path`: the
    path with every character that is no ASCII letter or digit turned into `-`
    (`/home/me/proj.x` is `-home-me-proj-x`, `C:\\Users\\me\\proj` is `C--Users-me-proj`).
    The path is used as it is spelled: Claude Code keeps the letter case it was started with
    (a session VS Code starts on Windows has a lower-case drive, `c--Projects-x`)."""
    return _NOT_IN_A_PROJECT_DIR.sub("-", path)


def project_display(name):
    """A transcript project dir without the prefix the home directory gives it
    (`-home-<user>-` on Linux, `C--Users-<user>-` on Windows), compared as this system
    compares names (spelling.folded: the drive's letter case varies on Windows)."""
    prefix = project_dir(os.path.expanduser("~")) + "-"
    under_home = spelling.folded(name).startswith(spelling.folded(prefix))
    return name[len(prefix):] if under_home and len(name) > len(prefix) else name


def _projects(win):
    """Per project (display name), the top PROJECT_TOP by calls plus "other"."""
    rows = sorted(cl.rollup(win, "calls", by="project").items(), key=lambda kv: -kv[1]["calls"])
    out = {}
    for raw, c in rows[:PROJECT_TOP]:
        out[project_display(raw)] = dict(_brief(c), dir=raw)
    rest = collections.Counter()
    for _, c in rows[PROJECT_TOP:]:
        rest.update(c)
    if rest:
        out["other"] = _brief(rest)
    return out


def iso_week(day):
    """"YYYY-Www" of a local day string, or None for "unknown"."""
    try:
        y, w, _ = _dt.date.fromisoformat(day).isocalendar()
    except ValueError:
        return None
    return f"{y}-W{w:02d}"


def _weekly(win, where=None):
    """{ISO week: rolled-up calls counter}, oldest first."""
    weeks = collections.defaultdict(collections.Counter)
    for day, c in cl.rollup(win, "calls", by="day", where=where).items():
        week = iso_week(day)
        if week:
            weeks[week].update(c)
    return dict(sorted(weeks.items()))


def _breakdowns(win):
    out = {dim: {k: _brief(c) for k, c in cl.rollup(win, "calls", by=dim).items()}
           for dim in ("kind", "model", "ms_model", "origin", "gate", "join")}
    out["project"] = _projects(win)
    out["week"] = {w: _brief(c) for w, c in _weekly(win).items()}
    return out


def _flag_block(c):
    seen = c.get("ok", 0) + c.get("err", 0)
    nf, flagged = c.get("nf", 0), c.get("ok", 0) - c.get("nf", 0)
    lift = {}
    for name, key, nf_key in (("rr_k", "rr_k", "nf_rr_k"), ("sf_k", "fbs_k", "nf_fbs_k"),
                              ("requery_strict_k", "rqs_k", "nf_rqs_k"),
                              ("acted_directly", "x_direct", "nf_direct")):
        lift[name] = {"no_flag": _pct(c.get(nf_key, 0), nf),
                      "flagged": _pct(c.get(key, 0) - c.get(nf_key, 0), flagged)}
    return {"incidence": {k[2:]: _pct(v, seen) for k, v in c.items() if k.startswith("f_")},
            "no_flag_n": nf, "flagged_n": flagged, "lift": lift}


def _flags(win):
    """M11: flag incidence, and re-read/fallback/re-ask/direct for flagged vs no-flag ok
    calls — overall and per tool."""
    out = _flag_block(cl.rollup(win, "calls"))
    out["per_tool"] = {t: _flag_block(c) for t, c in cl.rollup(win, "calls", by="tool").items()}
    return out


def _gate(win):
    """M8: denials per gate kind, response class shares, complied and bypass shares."""
    total = cl.rollup(win, "gate")
    n = total.get("denials", 0)
    resp = {k[5:]: v for k, v in total.items() if k.startswith("resp:")}
    complied = sum(v for k, v in resp.items() if k.startswith("complied:"))
    return {"denials": n, "by_gate": _by_gate(win), "fixits": total.get("fixits", 0),
            "responses": {k: _pct(v, n) for k, v in sorted(resp.items(), key=lambda kv: -kv[1])},
            "complied": _pct(complied, n), "bypass": _pct(resp.get("direct", 0), n)}


def _by_gate(win):
    """Redirect denials per gate kind (a kind with only bare-direct fix-its has none)."""
    groups = cl.rollup(win, "gate", by="gate")
    return {k: c["denials"] for k, c in groups.items() if c.get("denials")}


def _locate(win):
    """feature_igorlm_share_boost FR-12: locate's own family. L1, the share of ok locate
    calls followed within K by a Read inside a located range; L2, by a Read of a located
    file outside every range."""
    c = cl.rollup(win, "locate")
    ok = c.get("ok", 0)
    return {"calls": c.get("calls", 0), "ok": ok, "err": c.get("err", 0),
            "L1": _pct(c.get("l1", 0), ok), "L2": _pct(c.get("l2", 0), ok)}


def locate_line(loc):
    """locate's terminal line, or None before its first call."""
    if not loc or not loc.get("calls"):
        return None
    return (f"  locate: L1 located-read {_pct_text(loc['L1'])} · L2 read elsewhere "
            f"{_pct_text(loc['L2'])} (n={loc['ok']:,}, {loc['err']:,} failed)")


def _bash(win):
    """M9a: the `# direct` census, with its reasons table (C.6) and its by-day view (HTML only:
    the terminal block is at its line cap)."""
    b = cl.rollup(win, "bash")
    n, direct = b.get("bash", 0), b.get("direct", 0)
    return {"bash": n, "direct": direct, "direct_share": _pct(direct, n),
            "pre_emptive_of_direct": _pct(b.get("direct_pre", 0), direct),
            "pre_emptive_of_bash": _pct(b.get("direct_pre", 0), n),
            "after_redirect": b.get("direct_after", 0),
            "with_reason": _pct(b.get("direct_reason", 0), direct),
            "direct_reasons": _direct_reasons(win, b),
            "direct_by_day": _direct_by_day(win)}


def _day_figs(bash, gate):
    """One day's (or one group of days') figures from its bash and gate counters."""
    return {"bash": bash.get("bash", 0), "direct": bash.get("direct", 0),
            "bare": bash.get("direct_bare", 0), "fixits": gate.get("fixits", 0)}


def _sum_figs(figs):
    """The element-wise total of day figures (zeros for none)."""
    return {k: sum(f[k] for f in figs) for k in _DAY_KEYS}


def _figs_by_day(win):
    """{day: figures} for every day with a Bash call or a fix-it: a day of other gates'
    redirects alone is no Bash row."""
    bash, gate = cl.rollup(win, "bash", by="day"), cl.rollup(win, "gate", by="day")
    figs = {day: _day_figs(bash.get(day, {}), gate.get(day, {})) for day in set(bash) | set(gate)}
    return {day: f for day, f in figs.items() if f["bash"] or f["fixits"]}


def _deploy_split(figs):
    """Totals of the dated days before FIXIT_DEPLOY_DAY and of those from it; undated days
    are in neither."""
    dated = [day for day in figs if day != "unknown"]
    return {"before": _sum_figs([figs[d] for d in dated if d < FIXIT_DEPLOY_DAY]),
            "from": _sum_figs([figs[d] for d in dated if d >= FIXIT_DEPLOY_DAY])}


def _direct_by_day(win):
    """FR-4.1: bare `# direct` (a counted use with no reason, which ran) and the fix-its
    that refused one, by day: the BY_DAY_SHOWN most recent days with data (oldest first), one
    "earlier" total for every older day and an undated one, and the split at the fix-it's
    deploy day. {} with no Bash call."""
    figs = _figs_by_day(win)
    if not figs:
        return {}
    shown = sorted(day for day in figs if day != "unknown")[-BY_DAY_SHOWN:]
    return {"deploy_day": FIXIT_DEPLOY_DAY,
            "rows": [dict(day=day, **figs[day]) for day in shown],
            "earlier": _sum_figs([f for d, f in figs.items() if d not in shown]),
            "split": _deploy_split(figs)}


REASON_EXAMPLES, REASON_EXAMPLE_CHARS = 5, 60
_REASON_ORDER = {c: i for i, c in enumerate(gk.REASON_CATEGORIES)}


def _clip(text, n):
    return text if len(text) <= n else text[:n - 1] + "\u2026"


def _direct_reasons(win, b):
    """FR-26: one row per reason category (count, share of the `# direct` uses, pre-emptive
    vs after a redirect), largest first, and the most frequent reason texts."""
    counts = {k[3:]: v for k, v in b.items() if k.startswith("rc:")}
    n = sum(counts.values())
    order = sorted(counts, key=lambda c: (-counts[c], _REASON_ORDER.get(c, len(_REASON_ORDER))))
    rows = [{"category": c, "count": counts[c], "share": _pct(counts[c], n),
             "pre_emptive": counts[c] - b.get("rca:" + c, 0),
             "after_redirect": b.get("rca:" + c, 0)} for c in order]
    return {"n": n, "rows": rows, "examples": _reason_examples(win)}


def _reason_examples(win):
    """The REASON_EXAMPLES most frequent reason texts, each at most REASON_EXAMPLE_CHARS
    (the pooled overflow, with no text, is never an example)."""
    texts = cl.rollup(win, "dreason", by=("rc", "rt"))
    top = sorted(((c.get("n", 0), rt, rc) for (rc, rt), c in texts.items() if rt),
                 key=lambda t: (-t[0], t[1]))[:REASON_EXAMPLES]
    return [{"text": _clip(rt, REASON_EXAMPLE_CHARS), "category": rc, "count": n}
            for n, rt, rc in top]


def reasons_lines(reasons, width=100):
    """The `# direct` reasons table as terminal lines; none before the first `# direct`."""
    if not (reasons or {}).get("rows"):
        return []
    head = (f"  # direct reasons (n={reasons['n']:,}): count, share, pre-emptive / after a "
            f"redirect")
    lines = [head, *map(_reason_row_text, reasons["rows"]),
             *map(_reason_example_text, reasons.get("examples", ()))]
    return [line[:width] for line in lines]


def _reason_row_text(r):
    return (f"    {r['category']:<15}{r['count']:>7,}  {_pct_text(r['share']):>6}  "
            f"{r['pre_emptive']:,} / {r['after_redirect']:,}")


def _reason_example_text(e):
    return f'    e.g. "{e["text"]}" x{e["count"]:,} ({e["category"]})'


def _controls(win, per_tool):
    """M9b sweep ratio and the M10 grep / Read controls."""
    c = cl.rollup(win, "ctrl")
    searches = per_tool.get("search", {}).get("calls", 0)
    sweeps = c.get("dgrep_calls", 0)
    return {"sweeps": sweeps, "searches": searches,
            "sweep_ratio": round(sweeps / searches, 2) if searches else None,
            "sweep_direct": _pct(c.get("dgrep_direct", 0), sweeps),
            "grep_calls": c.get("grep_calls", 0),
            "grep_cited_rr": _pct(c.get("grep_cited", 0), c.get("grep_calls", 0)),
            "grep_loose_rr": _pct(c.get("grep_loose", 0), c.get("grep_calls", 0)),
            "sweep_cited_rr": _pct(c.get("dgrep_cited", 0), sweeps),
            "read_full_rr": _pct(c.get("read_full_rr", 0), c.get("read_full_noedit", 0)),
            "read_ranged_rr": _pct(c.get("read_ranged_rr", 0), c.get("read_ranged_noedit", 0))}


def _style(c, ok):
    out = {}
    for trait in ("q_long", "q_short", "q_parts4", "q_cite", "q_exact", "a_code"):
        n = c.get(trait, 0)
        out[trait] = {"share": _pct(n, ok), "rr_k": _pct(c.get(trait + "_rr", 0), n)}
    return out


def _doctrine(win):
    """M12: joined digests by source size, edited-later digests, joined searches that a
    plain grep would have beaten, and question style with its RR@10."""
    tools = cl.rollup(win, "calls", by="tool")
    dg, se = tools.get("digest", {}), tools.get("search", {})
    j = dg.get("j_ok", 0)
    return {"digest_joined": j, "le_8k": _pct(dg.get("j_src_le8k", 0), j),
            "le_32k": _pct(dg.get("j_src_le32k", 0), j),
            "read_cheaper": _pct(dg.get("j_read_cheaper", 0), j),
            "edited_later": _pct(dg.get("ed_any", 0), dg.get("ok", 0)),
            "search_joined": se.get("j_ok", 0),
            "grep_cheaper": _pct(se.get("j_grep_cheaper", 0), se.get("j_ok", 0)),
            "digest_style": _style(dg, dg.get("ok", 0))}


def _intake(win):
    """M15: tool_result chars entering context, per category."""
    by = cl.rollup(win, "intake", by="cat")
    total = sum(c.get("chars", 0) for c in by.values())
    return {cat: {"n": c.get("n", 0), "tokens": c.get("chars", 0) // 4,
                  "share": _pct(c.get("chars", 0), total)}
            for cat, c in sorted(by.items(), key=lambda kv: -kv[1].get("chars", 0))}


def _signatures(win, top=5):
    """M14: the top error signatures per tool."""
    out = collections.defaultdict(list)
    cells = cl.rollup(win, "errsig", by=("tool", "sig"))
    for (tool, sig), c in sorted(cells.items(), key=lambda kv: -kv[1].get("n", 0)):
        if len(out[tool]) < top:
            out[tool].append({"signature": sig, "n": c.get("n", 0)})
    return dict(out)


def _ledger_window(ledger, days):
    cut = cutoff(days)
    rows = []
    for row in ledger:
        ts = row.get("ts")
        if isinstance(ts, (int, float)) and not isinstance(ts, bool) \
                and isinstance(row.get("tool"), str) and _in_window(ev.local_day(ts), cut):
            rows.append(row)
    return rows


def _num(row, key):
    v = row.get(key)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0


_LATENCY_EDGES = ((2_000, "<=2s"), (5_000, "<=5s"), (15_000, "<=15s"), (60_000, "<=60s"),
                  (300_000, "<=300s"))


def _latency_bin(ms):
    return next((label for edge, label in _LATENCY_EDGES if ms <= edge), ">300s")


def _local(rows):
    """M16: local model tokens and latency per tool, from the ledger (report time)."""
    out = {}
    for row in rows:
        t = out.setdefault(row["tool"], {"rows": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                         "avoided": 0, "latency": {}})
        t["rows"] += 1
        t["prompt_tokens"] += _num(row, "prompt_tokens")
        t["completion_tokens"] += _num(row, "completion_tokens")
        if row.get("ok", True) is not False:
            t["avoided"] += _num(row, "est_claude_tokens_avoided")
        b = _latency_bin(_num(row, "ms"))
        t["latency"][b] = t["latency"].get(b, 0) + 1
    for t in out.values():
        local = t["prompt_tokens"] + t["completion_tokens"]
        t["local_per_avoided"] = round(local / t["avoided"], 4) if t["avoided"] > 0 else None
    return out


ENGINE_PRE = "pre"      # a row with no `engine`: written before the field, or no balancer call


def _fast_reasoned(rows):
    """Fast rows whose reasoning_tokens > 0: a reasoning suppression that failed."""
    return sum(1 for r in rows if r.get("model") == "fast" and _num(r, "reasoning_tokens") > 0)


def _engines(rows):
    """FR-7 (feature_fast_overflow_remote): the engine mix, from the ledger at report time, a
    sibling of _local. Per `engine` value (the balancer backend(s) that served the call,
    e.g. "local", "remote", "local+remote"; ENGINE_PRE for a row without one), largest
    first: rows, share of rows (%), failed rows, latency p50/p90 (ms) of the ok rows (a
    fast failure must not flatter an engine), bins of every row, and `fast_reasoned`
    (_fast_reasoned). The same count over every row is the top-level `fast_reasoned`."""
    groups = {}
    for row in rows:
        engine = row.get("engine")
        groups.setdefault(engine if isinstance(engine, str) and engine else ENGINE_PRE,
                          []).append(row)
    by = {}
    for engine, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        ok = sorted(_num(r, "ms") for r in rs if r.get("ok", True) is not False)
        by[engine] = {"rows": len(rs), "share": _pct(len(rs), len(rows)),
                      "failed": len(rs) - len(ok),
                      "p50_ms": ls.percentile(ok, 0.5), "p90_ms": ls.percentile(ok, 0.9),
                      "latency": dict(collections.Counter(_latency_bin(_num(r, "ms"))
                                                          for r in rs)),
                      "fast_reasoned": _fast_reasoned(rs)}
    return {"rows": len(rows), "by_engine": by, "fast_reasoned": _fast_reasoned(rows)}


def _secs(ms):
    return "?" if ms is None else f"{ms / 1000:.1f}s"


def _engine_lines(mix, width):
    """The engine mix as one terminal line, or none while no row names an engine (before the
    deploy there is nothing to compare)."""
    by = (mix or {}).get("by_engine") or {}
    if not any(engine != ENGINE_PRE for engine in by):
        return []
    parts = [f"{engine} {c['rows']} ({c['share'] or 0:.0f}%) p50 {_secs(c['p50_ms'])} "
             f"p90 {_secs(c['p90_ms'])}" for engine, c in by.items()]
    parts.append(f"fast rows that reasoned: {mix['fast_reasoned']}")
    return [_fit("  engines: ", parts, width)]


def _join(win, rows, per_tool):
    """M13: calls joined (and by method), ledger rows matched, errors with no row. The exact
    and by-time shares are of the calls with a result (ok + err): only an answer can carry
    the [ms:<id>] footer the exact join matches, and FR-21 grades that share."""
    methods = {k: c.get("calls", 0) for k, c in cl.rollup(win, "calls", by="join").items()}
    matched = cl.rollup(win, "ledger").get("matched", 0)
    total = per_tool["ALL"]
    answered = total["ok"] + total["err"]
    return {"calls": total["calls"], "joined": total["joined"], "join_pct": total["join_pct"],
            "exact_pct": _pct(methods.get("exact", 0), answered),
            "ts_pct": _pct(methods.get("ts", 0), answered),
            "by_method": methods, "ledger_rows": len(rows), "ledger_matched": matched,
            "ledger_matched_pct": _pct(matched, len(rows)),
            "err_unlogged": total["err_unlogged"]}


def _errors(win, rows, per_tool):
    """M14: error rate and no-result count per tool, top signatures, ledger failures."""
    failed = collections.Counter(str(r.get("kind") or "unknown") for r in rows
                                 if r.get("ok", True) is False)
    tools = {t: {"calls": r["ok"] + r["err"], "err": r["err"], "err_rate": r["err_rate"],
                 "no_result": r["no_result"]} for t, r in per_tool.items() if t != "ALL"}
    return {"per_tool": tools, "signatures": _signatures(win),
            "ledger_failed_by_kind": dict(failed.most_common())}


# ---- feature_evidence_pack's A/B --------------------------------------------------------
# 20% of eligible calls get no evidence for 14 days (user decision 2026-10-12); each call's
# arm comes from its joined ledger row (eff_classify's "arm" dimension). on and holdout are
# compared inside the holdout window's dates once it is known; pre (rows without the field)
# is the baseline: the report window, before the holdout window's start once that is known,
# so a no-field row written after deploy (search's ok early return) is not counted as one.
EVIDENCE_TOOLS = ("digest", "search", "clew_digest", "clew_explore")


def _arm_row(c):
    """One arm's figures (rates in %, of ok calls; the cited-line hit of compared reads)."""
    ok = c.get("ok", 0)
    return {"n": ok, "rr_k": _pct(c.get("rr_k", 0), ok), "rr_edit_k": _pct(c.get("rfe_k", 0), ok),
            "m2_hit": _pct(c.get("m2_hit", 0), c.get("m2_cmp", 0)), "m2_n": c.get("m2_cmp", 0),
            "acted_directly": _pct(c.get("x_direct", 0), ok),
            "net_kept": _net(c)["capped_pct"], "bare_line_refs": c.get("blr", 0)}


def _holdout_dates(ledger_path, experiment=evp.EXPERIMENT):
    """(the holdout window's local start and end dates or None, its status), read from the
    stamp the daemon keeps beside the ledger (the evidence pack's, or another holdout.Experiment's:
    the capacity footer's). The stamp holds the daemon's effective window, so this process's
    environment plays no part, and nothing here ever stamps one. Status: "ok", "no stamp"
    (before the first eligible call) or "unreadable"."""
    state = os.path.dirname(_ledger_path(ledger_path))
    window = experiment.read_window(state)
    if window is None:
        there = os.path.exists(experiment.path(state))
        return None, "unreadable" if there else "no stamp"
    try:                     # the end is exclusive: a window closing at 00:00 ends the day before
        return {"start": _dt.date.fromtimestamp(window[0]).isoformat(),
                "end": _dt.date.fromtimestamp(window[1] - 1).isoformat()}, "ok"
    except (OverflowError, OSError, ValueError):
        return None, "unreadable"


def _ab_days(win, window):
    """(days inside the holdout window, days before it) of the report window; (None, None)
    while no window is known, meaning every day."""
    if window is None:
        return None, None
    return ({d for d in win if window["start"] <= d <= window["end"]},
            {d for d in win if d < window["start"]})


def _evidence_ab(win, window, window_status="ok"):
    """The Evidence A/B: per arm (on, holdout, pre) over the eligible tools, the on-minus-
    holdout re-read @10 difference, and "too early" until both arms reach MIN_SAMPLES."""
    where = {"tool": set(EVIDENCE_TOOLS)}
    days, before = _ab_days(win, window)
    inside = cl.rollup(win, "calls", by="arm", where=where, days=days)
    rows = {arm: _arm_row(inside.get(arm, {})) for arm in ("on", "holdout")}
    rows[cl.ARM_PRE] = dict(_arm_row(cl.rollup(win, "calls", days=before, where=dict(
        where, arm=cl.ARM_PRE))), bare_line_refs=None)    # unmeasured: it predates the counter
    ready = min(rows["on"]["n"], rows["holdout"]["n"]) >= MIN_SAMPLES["AB"]
    return {"tools": list(EVIDENCE_TOOLS), "arms": rows,
            "rr_k_diff_pp": _diff(rows["on"]["rr_k"], rows["holdout"]["rr_k"]),
            "status": "ok" if ready else "too early", "min_n": MIN_SAMPLES["AB"],
            "window": window, "window_status": window_status}


# ---- the gate retune block (feature_offset_gaps_phase5 FR-3) ----------------------------------
# Everything the view-gate threshold decision reads, in one block: the Read tool's reads by span
# band, split by whether the file is edited later; the excerpt re-read rate; the flip rule
# (excerpt re-read <= 25% over >= 200 excerpts AND the 61-120 band's edited-later share <= 35%,
# the conditions for a separate PR that lowers the default to 60 lines / 3,072 bytes); and the
# tripwires over the trailing 7 days that say the flip (or the excerpt redirect) is hurting.
TRIPWIRE_DAYS = 7
TRIPWIRES = {"insist": 20.0, "r1": 25.0, "direct_edit_verbatim": 1.5}   # %, %, x its baseline
TRIPWIRE_MIN = {"insist": 50, "r1": 50, "direct_edit_verbatim": 20}     # denials / directs
FLIP = {"excerpts": 200, "excerpt_reread_pct": 25.0, "band_edited_pct": 35.0}
BAND_LABELS = {"le60": "<=60", "61-120": "61-120", "gt120": ">120", "whole": "whole"}
FLIP_BAND = "61-120"


def _band_cell(c):
    reads, edited = c.get("reads", 0), c.get("edited", 0)
    return {"reads": reads, "edited": edited, "edited_pct": _pct(edited, reads)}


def _trailing(win, today, days=TRIPWIRE_DAYS):
    """The window's days within the last `days` days up to `today` (a date), and the others."""
    recent, older = set(), set()
    for day in win:
        try:
            age = (today - _dt.date.fromisoformat(day)).days
        except ValueError:                      # "unknown", or a key that is no date
            continue
        (recent if 0 <= age < days else older).add(day)
    return recent, older


def _tripwire(pct, limit, n, floor, **extra):
    """One tripwire: its figure, limit and sample, `tripped` None under the sample floor."""
    tripped = None if pct is None or n < floor else pct > limit
    return dict(pct=pct, limit=limit, n=n, tripped=tripped, **extra)


def _direct_share(c):
    """(% of counted `# direct` uses whose reason is verbatim or edit, those uses)."""
    n = c.get("direct", 0)
    return _pct(c.get("rc:verbatim", 0) + c.get("rc:edit", 0), n), n


def _tripwires(win, today):
    recent, older = _trailing(win, today)
    gate = cl.rollup(win, "gate", days=recent)
    denials = gate.get("denials", 0)
    now_pct, now_n = _direct_share(cl.rollup(win, "bash", days=recent))
    base_pct, _ = _direct_share(cl.rollup(win, "bash", days=older))
    ratio = None if now_pct is None or not base_pct else round(now_pct / base_pct, 2)
    return {"days": TRIPWIRE_DAYS, "denials": denials,
            "insist": _tripwire(_pct(gate.get("resp:insist", 0), denials), TRIPWIRES["insist"],
                                denials, TRIPWIRE_MIN["insist"]),
            "r1": _tripwire(_pct(gate.get("resp:direct", 0), denials), TRIPWIRES["r1"],
                            denials, TRIPWIRE_MIN["r1"]),
            "direct_edit_verbatim": _tripwire(ratio, TRIPWIRES["direct_edit_verbatim"], now_n,
                                              TRIPWIRE_MIN["direct_edit_verbatim"],
                                              share=now_pct, baseline=base_pct)}


def _flip(bands, excerpts, reread):
    """The flip rule's state: met (True/False) once there are FLIP["excerpts"] excerpts and a
    61-120 band figure, else None."""
    band = bands[FLIP_BAND]["edited_pct"]
    known = excerpts >= FLIP["excerpts"] and reread is not None and band is not None
    met = (reread <= FLIP["excerpt_reread_pct"] and band <= FLIP["band_edited_pct"]) if known \
        else None
    return {"met": met, "excerpts": excerpts, "needs": FLIP["excerpts"], "reread_pct": reread,
            "band_edited_pct": band}


def _gate_retune(win, today):
    """The gate retune block for one window of buckets, `today` a date (the tripwires' end)."""
    by = cl.rollup(win, "band", by="band")
    bands = {b: _band_cell(by.get(b, {})) for b in cl.BANDS}
    ex = cl.rollup(win, "variant", where={"tool": cl.LOCATE_TOOL, "variant": cl.EXCERPT})
    n, reread = ex.get("ex_n", 0), _pct(ex.get("ex_rr", 0), ex.get("ex_n", 0))
    return {"bands": bands, "reads": sum(c["reads"] for c in bands.values()),
            "excerpt": {"n": n, "reread_pct": reread}, "flip": _flip(bands, n, reread),
            "tripwires": _tripwires(win, today)}


def _band_parts(g):
    parts = []
    for band, cell in g["bands"].items():
        text = f"{BAND_LABELS[band]} {cell['reads']:,}"
        if band == FLIP_BAND and cell["reads"]:
            text += f" ({_pct_text(cell['edited_pct'])} edited later)"
        parts.append(text)
    return parts


def _tripwire_text(name, label, t):
    state = "" if t["tripped"] is None else " TRIPPED" if t["tripped"] else " ok"
    unit = "x" if name == "direct_edit_verbatim" else "%"
    return f"{label} {_fmt(t['pct'])}{unit} (limit {t['limit']:g}{unit}){state}"


def _tripped(g):
    """The tripwires that are tripped, as short names."""
    return [name for name in ("insist", "r1", "direct_edit_verbatim")
            if g["tripwires"][name]["tripped"]]


def gate_retune_line(g):
    """The terminal's line for the gate retune block: reads by span band, the excerpt re-read
    with its sample, the flip rule's state and any tripped tripwire (the full figures and limits
    are in gate_retune_summary, the JSON and the HTML)."""
    flip, ex, tw = g["flip"], g["excerpt"], g["tripwires"]
    state = ("not enough excerpts yet" if flip["met"] is None
             else "MET" if flip["met"] else "not met")
    tripped = _tripped(g)
    return ("Gate retune · reads " + " · ".join(_band_parts(g))
            + f" · excerpt re-read {_pct_text(ex['reread_pct'])} (n={ex['n']:,}/{flip['needs']})"
            f" · flip to 60 lines: {state} · {tw['days']}-day tripwires: "
            + (("TRIPPED " + ", ".join(tripped)) if tripped else
               f"none (insist {_pct_text(tw['insist']['pct'])}, R1 {_pct_text(tw['r1']['pct'])})"))


def gate_retune_summary(g):
    """The gate retune block as one line of text with every limit (the HTML's subtitle)."""
    flip, ex, tw = g["flip"], g["excerpt"], g["tripwires"]
    state = ("not enough excerpts yet" if flip["met"] is None
             else "MET" if flip["met"] else "not met")
    return ("Gate retune · reads by span " + " · ".join(_band_parts(g))
            + f" · excerpt re-read {_pct_text(ex['reread_pct'])} (n={ex['n']:,}, needs "
            f"{flip['needs']:,}) · flip to 60 lines: {state} (re-read <= "
            f"{FLIP['excerpt_reread_pct']:g}%, band edited later <= {FLIP['band_edited_pct']:g}%)"
            f" · {tw['days']}-day tripwires: "
            + _tripwire_text("insist", "insist", tw["insist"]) + ", "
            + _tripwire_text("r1", "R1", tw["r1"]) + ", "
            + _tripwire_text("direct_edit_verbatim", "verbatim/edit # direct",
                             tw["direct_edit_verbatim"]))


def _html_gate_retune(data):
    g = data.get("gate_retune")
    if not g:
        return ""
    rows = [[_esc(BAND_LABELS[b]), _esc(f"{c['reads']:,}"), _esc(f"{c['edited']:,}"),
             _cell_pct(c["edited_pct"])] for b, c in g["bands"].items()]
    return ('<h2>Gate retune</h2><p class="sub">' + _esc(gate_retune_summary(g)) + "</p>"
            + _table(("Read span (lines)", "Reads", "File edited later", "Edited later"), rows))


# ---- the capacity footer A/B (feature_offset_gaps_phase5 FR-7) --------------------------------
FOOTER_MIN_EXPOSURES = 100            # exposures in EACH arm before the A/B is read
FOOTER_MIN_DAYS = 7                   # days of the window before it is read
FOOTER_EXIT = {"r4_ratio": 1.2, "par_pp": 5.0, "a1_pp": 2.0}
FOOTER_EXIT_RULE = (
    "exit rule (day 14, both arms >= 100 exposures): keep `auto` as the default if the on "
    "arm's R4 is >= 1.2x the holdout's OR its PAR is >= 5 points above it, with A1 no more than "
    "2 points worse; otherwise the default becomes `off` (`igorlmctl footer off`; the note "
    "stays available through `on`)")
FOOTER_EXPOSURE_NOTE = (
    "exposure = every event after a footer-bearing IgorLM result until the next IgorLM "
    "result in the same transcript segment; R4 = IgorLM calls per 100 direct reads inside it; "
    "PAR = share of the next call-bearing messages with 2+ calls; A1 = acted directly / ok calls")


def _footer_cell(c):
    """One arm's figures from its footer-family counters."""
    reads, calls, msgs = c.get("fx_reads", 0), c.get("fx_calls", 0), c.get("fx_msg", 0)
    return {"exposures": c.get("fx_n", 0), "calls": c.get("ok", 0), "reads": reads,
            "next_calls": calls, "r4": round(100.0 * calls / reads, 2) if reads else None,
            "par": _pct(c.get("fx_msg2", 0), msgs), "par_msgs": msgs,
            "a1": _pct(c.get("x_direct", 0), c.get("ok", 0))}


def _footer_days(window, today):
    """{"elapsed": days of the window so far (inclusive), "of": its length} or None."""
    if not window:
        return None
    start, end = (_dt.date.fromisoformat(window[k]) for k in ("start", "end"))
    length = max(1, (end - start).days)          # the window's last date is its end less a second
    return {"elapsed": min((today - start).days + 1, length), "of": length}


def _r4_gain(on, hold, ratio):
    """Is the on arm's R4 up by the exit rule's factor? A holdout R4 of 0 is beaten by any
    positive on R4; a missing figure is no gain."""
    if ratio is not None:
        return ratio >= FOOTER_EXIT["r4_ratio"]
    return on is not None and hold == 0 and on > 0


def _footer_verdict(on, hold):
    """The exit rule on two cells: keep `auto` when R4 is up by 1.2x OR PAR by 5 points, and A1
    is not worse by more than 2 points; else `off`. Figures that cannot be compared are None
    and count as no gain (and no loss, for A1)."""
    ratio = None if on["r4"] is None or not hold["r4"] else round(on["r4"] / hold["r4"], 2)
    r4_gain = _r4_gain(on["r4"], hold["r4"], ratio)
    par_diff, a1_diff = _diff(on["par"], hold["par"]), _diff(on["a1"], hold["a1"])
    par_gain = par_diff is not None and par_diff >= FOOTER_EXIT["par_pp"]
    a1_ok = a1_diff is None or a1_diff >= -FOOTER_EXIT["a1_pp"]
    return {"keep": bool((r4_gain or par_gain) and a1_ok), "r4_ratio": ratio,
            "par_diff_pp": par_diff, "a1_diff_pp": a1_diff}


def _footer_status(arms, days, closed):
    """("too early" | "interim" | "final", why a "too early" is): both arms at the exposure
    floor and 7 days gone make it readable; the closed window makes the reading final."""
    short = min(arms["on"]["exposures"], arms["holdout"]["exposures"]) < FOOTER_MIN_EXPOSURES
    young = days is None or days["elapsed"] < FOOTER_MIN_DAYS
    if short or young:
        return "too early", (f"needs {FOOTER_MIN_EXPOSURES} exposures per arm and "
                             f"{FOOTER_MIN_DAYS} days")
    return ("final" if closed else "interim"), ""


def _footer_ab(win, window, window_status, today):
    """The capacity footer A/B for one window of buckets: per arm exposures, R4, PAR and A1
    (the arm is the joined ledger row's footer_arm; no field is `off`, in neither arm), the
    window from the footer's own stamp, "too early" under 100 exposures per arm or 7 days, and
    the exit rule's verdict once readable."""
    days_in, _ = _ab_days(win, window)
    by = cl.rollup(win, "footer", by="farm", days=days_in)
    arms = {arm: _footer_cell(by.get(arm, {})) for arm in ("on", "holdout")}
    days = _footer_days(window, today)
    closed = bool(window) and today > _dt.date.fromisoformat(window["end"])
    status, why = _footer_status(arms, days, closed)
    verdict = _footer_verdict(arms["on"], arms["holdout"]) if status != "too early" \
        else {"keep": None, "r4_ratio": None, "par_diff_pp": None, "a1_diff_pp": None}
    verdict["text"] = _footer_verdict_text(status, why, verdict["keep"])
    return {"arms": arms, "unattributed": {"calls": by.get(cl.FARM_OFF, {}).get("calls", 0)},
            "status": status, "min_exposures": FOOTER_MIN_EXPOSURES,
            "min_days": FOOTER_MIN_DAYS, "days": days, "window": window,
            "window_status": window_status, "verdict": verdict,
            "exit_rule": FOOTER_EXIT_RULE, "definition": FOOTER_EXPOSURE_NOTE}


def _footer_verdict_text(status, why, keep):
    if status == "too early":
        return f"too early ({why})"
    word = "keep `auto` as the default" if keep else "default the footer to `off`"
    return word if status == "final" else f"interim, {word}"


def _footer_pair(label, on, hold, fmt, diff=None):
    text = f"{label} on {fmt(on)} vs holdout {fmt(hold)}"
    return text if diff is None else f"{text} ({diff})"


def footer_ab_summary(f):
    """The footer A/B as one line of text: R4, PAR and A1 per arm, the exposures, the window
    and the verdict (the terminal wraps it; the exit rule follows on its own line)."""
    on, hold, v = f["arms"]["on"], f["arms"]["holdout"], f["verdict"]
    num = lambda x: "—" if x is None else f"{x:.1f}"
    pp = lambda d: None if d is None else f"{d:+.1f} pp"
    parts = [_footer_pair("R4", on["r4"], hold["r4"], num,
                          None if v["r4_ratio"] is None else f"x{v['r4_ratio']:.2f}"),
             _footer_pair("PAR", on["par"], hold["par"], _pct_text, pp(v["par_diff_pp"])),
             _footer_pair("A1", on["a1"], hold["a1"], _pct_text, pp(v["a1_diff_pp"])),
             f"exposures {on['exposures']:,} / {hold['exposures']:,}", _window_text(f)]
    if f.get("days"):
        parts.append(f"day {f['days']['elapsed']} of {f['days']['of']}")
    parts.append(v["text"])
    return "Footer A/B · " + " · ".join(parts)


def footer_ab_lines(f):
    """The terminal's text for the footer A/B: before any exposure one short line (the JSON and
    HTML say what is needed); otherwise the summary line and the exit rule in short."""
    if f["status"] == "too early" and not (f["arms"]["on"]["exposures"]
                                           or f["arms"]["holdout"]["exposures"]):
        return [f"Footer A/B · too early, no exposures yet ({_window_text(f)})"]
    return [footer_ab_summary(f),
            "exit rule (day 14): keep `auto` if on R4 >= 1.2x holdout or PAR >= +5 pp, with A1 "
            "no worse than -2 pp; else `off`"]


def _html_footer_ab(data):
    f = data.get("footer_ab")
    if not f:
        return ""
    cell = lambda x: _esc("—" if x is None else f"{x:,}")
    rows = [[_esc(arm), cell(c["exposures"]), cell(c["reads"]), cell(c["next_calls"]),
             cell(c["r4"]), _cell_pct(c["par"]), _cell_pct(c["a1"]), cell(c["calls"])]
            for arm, c in f["arms"].items()]
    return ('<h2>Footer A/B</h2><p class="sub">' + _esc(footer_ab_summary(f)) + "</p>"
            + _table(("Arm", "Exposures", "Direct reads", "Next IgorLM calls", "R4", "PAR",
                      "A1 (acted directly)", "Calls (ok)"), rows)
            + f'<p class="foot">{_esc(f["exit_rule"])}. {_esc(f["definition"])}.</p>')


def _metrics(win, ledger, days):
    """Every metric family (FR-10) for one window of buckets."""
    per_tool = _per_tool(win)
    rows = _ledger_window(ledger, days)
    return {"per_tool": per_tool, "sub_rows": _sub_rows(win), "breakdowns": _breakdowns(win),
            "flags": _flags(win),
            "gate": _gate(win), "bash": _bash(win), "controls": _controls(win, per_tool),
            "locate": _locate(win),
            "doctrine_fit": _doctrine(win), "intake": _intake(win), "local": _local(rows),
            "engines": _engines(rows),
            "join": _join(win, rows, per_tool), "errors": _errors(win, rows, per_tool)}


def status_path(index_path=None):
    """Where the background scan records its last attempt, success and error."""
    return index_path_for(index_path) + ".status"


def scan_status(index_path=None):
    """The background scan's record: last_attempt, last_success, last_error, results."""
    try:
        st = json.loads(hostfiles.read_replaced(status_path(index_path)).decode("utf-8"))
    except (OSError, ValueError):
        return {}
    return st if isinstance(st, dict) else {}


def _failed(status):
    attempt, success = status.get("last_attempt") or 0, status.get("last_success") or 0
    return bool(status.get("last_error")) and attempt >= success


def _scan_warning(idx, status, now):
    """A failed or stale history scan, in words; None when the scans are healthy."""
    if _failed(status):
        return f"last background scan failed: {status['last_error']}"
    ref = idx.get("last_scan") or idx.get("built_at")
    stale_s = scan_cadence.stale_scan_s(scan_cadence.current_interval_s())
    if not isinstance(ref, (int, float)) or now - ref <= stale_s:
        return None
    what = "last background scan" if idx.get("last_scan") else \
        "no background scan since the index was built"
    age = now - ref
    ago = f"{int(age // 3600)} hours" if age < 2 * 86400 else f"{int(age // 86400)} days"
    days = scan_cadence.retention().days            # read only: Claude Code's settings
    return (f"{what} {ago} ago — scan at least every {days} days, or "
            f"Claude Code's {days}-day cleanup deletes history before it is measured")


def _index_info(idx, info, prov, now):
    breaks = sorted({s for by in idx["days"].values() for s in by if s != series()})
    status = scan_status(info.get("path"))
    warn = _scan_warning(idx, status, now)
    return dict(info, series=series(), series_breaks=breaks, provisional_calls=prov[0],
                provisional_files=prov[1], last_scan=idx.get("last_scan"),
                built_at=idx.get("built_at"), background=status,
                warnings=([warn] if warn else []) + list(info.get("warnings") or []),
                stats=dict(idx.get("stats") or {}), files=len(idx["files"]),
                days=len(idx["days"]))


def _empty_report(days, info):
    data = {k: {} for k in ("scorecard", "per_tool", "sub_rows", "breakdowns", "flags", "gate",
                            "bash",
                            "controls", "doctrine_fit", "intake", "local", "engines", "join",
                            "errors", "r4", "gate_retune", "footer_ab")}
    info = dict({"provisional_calls": 0, "provisional_files": 0, "series_breaks": [],
                 "series": series(), "warnings": []}, **info)
    data.update(window_days=days, headline="", confounder="", index=info, trend=[],
                caveats=list(CAVEATS), evidence_ab={})
    return data


def _load(roots, index_path, ledger, scan, allow_cold, settle_s, now, briefing):
    path = index_path_for(index_path)
    if not scan:
        return _read_only(path)
    return update_index(roots, path, None, settle_s, now, allow_cold=allow_cold, ledger=ledger,
                        briefing=briefing)


def report_data(days=30, roots=None, index_path=None, ledger_path=None, scan=True,
                allow_cold=False, settle_s=None, now=None, briefing_dir=None):
    """Every effectiveness figure for one window, JSON-serializable (FR-10).

    scan=True first updates the index incrementally (a cold build only with allow_cold);
    scan=False reports the index as saved. Unsettled files are classified on the fly and
    included as provisional; ledger-side figures (M13, M14, M16) come from the ledger. Trend
    arrows always come from the whole history, whatever the window. The subagent-briefing
    log (in `briefing_dir`, default ~/.local/state/igorlm) is read once, for R4."""
    now = time.time() if now is None else now
    ledger = ledger_rows(ledger_path)
    briefing = bl.load(briefing_dir)
    idx, info = _load(roots, index_path, ledger, scan, allow_cold, settle_s, now, briefing)
    if idx is None:
        return _empty_report(days, info)
    prov, prov_calls, prov_files = _provisional(idx, ledger, briefing)
    view = _current_view(idx, prov)
    win = _window(view, days)
    data = dict(_metrics(win, ledger, days), window_days=days, caveats=list(CAVEATS),
                index=_index_info(idx, info, (prov_calls, prov_files), now))
    inputs, weekly = _score_inputs(win), _weekly_inputs(view)
    data["scorecard"] = scorecard(inputs, weekly, claim_breaks(ledger, now))
    data["trend"] = _trend_rows(weekly)
    data["headline"] = headline(_headline_inputs(inputs, days))
    data["confounder"] = _confounder_for(win, inputs)
    data["evidence_ab"] = _evidence_ab(win, *_holdout_dates(ledger_path))
    today = _dt.date.fromtimestamp(now)
    data["r4"] = _r4_section(win, briefing.since, today)
    data["gate_retune"] = _gate_retune(win, today)
    data["footer_ab"] = _footer_ab(win, *_holdout_dates(ledger_path, capacity.EXPERIMENT), today)
    return data


# ---- the scorecard (Phase 4) -------------------------------------------------------------
# OPEN USER DECISION: these grades are derived from one 7-week baseline (2026-10-09, see the
# plan's "What good looks like"). ("high", good, poor): GOOD at >= good, POOR below poor;
# ("low", good, poor): GOOD at <= good, POOR above poor; WATCH in between.
THRESHOLDS = {
    "A1": ("high", 60.0, 45.0),   # acted directly, all tools (%)
    "A2": ("low", 20.0, 35.0),    # digest RR@10 (%)
    "A3": ("low", -10.0, 5.0),    # search RR@10 minus the cited re-read after dir sweeps (pp)
    "A4": ("high", 70.0, 50.0),   # capped NET-2 / ledger claim (%)
    "A5": ("low", 5.0, 15.0),     # error rate per tool (%)
    "R1": ("low", 15.0, 30.0),    # `# direct` as the response to a gate redirect (%)
    "R2": ("low", 10.0, 20.0),    # pre-emptive `# direct` share of all Bash (%)
    "R3": ("low", 1.0, 2.0),      # directory grep sweeps per IgorLM search
    "R4": ("high", 8.0, 5.0),     # IgorLM calls per 100 direct reads, pooled subagents
}
# Below these, a grade or verdict is "insufficient data", never a grade.
MIN_SAMPLES = {"verdict": 100, "A1": 100, "A2": 30, "A3": 30, "A4": 30, "A5": 20, "R1": 50,
               "R2": 200, "R3": 30, "A3_sweeps": 30, "M2": 30,
               "AB": 100,            # ok calls in EACH evidence arm before the A/B is read
               "R4": 200}            # direct reads behind any one R4 figure
# 2026-10-09 baseline. M2 is the full-answer definition (82.6%, n=1,054); the oracle's
# 1,500-char version gave 76.8% (deliberate deviation 3, re-baselined 2026-10-09).
BASELINES = {"A1": 53.0, "A2": 25.9, "A3": 1.8, "A4": 60.7, "R1": 39.1, "R2": 30.0,
             "R3": 2.8, "M2": 82.6, "R4": 5.1}
LABELS = {"A1": "acted directly", "A2": "digest re-read @10", "A3": "search − grep re-read",
          "A4": "NET kept (capped)", "A5": "error rate", "R1": "# direct after a redirect",
          "R2": "pre-emptive # direct (Bash)", "R3": "dir sweeps per search",
          "R4": "IgorLM per 100 reads"}
UNITS = {"A3": "pp", "R3": "×", "R4": ""}
# R4 is graded on its own (its headline line) and deliberately NOT here: a metric in GRADED
# feeds the verdicts, and the shipped verdicts must not move (feature_subagent_briefing).
GRADED = ("A1", "A2", "A3", "A4", "R1", "R2", "R3")
INSUFFICIENT = "insufficient data"
TREND_WEEKS, TREND_PRIOR, TREND_MIN_N = 8, 4, 50
# Ledger-claim series breaks (user decision 2026-10-12, feature_search_output): a change in
# how the daemon computes a tool's avoided-token claim moves A4's denominator (the claim)
# with no change in behaviour. Each break is dated by the first ledger row of its tool that
# carries its marker field; the metric's trend then compares only the weeks that start on or
# after it, and the views name it while it is recent. (metric, tool, marker field, why)
CLAIM_BREAKS = (
    ("A4", "search", "claim_cap",
     "search's ledger claim fell from up to 100,000 chars to one grep's worth, 30,000 per "
     "pattern (feature_search_output), so A4 steps up with no change in behaviour"),
)
TREND_DELTA = {"pp": 5.0, "%": 5.0, "×": 0.5}
ALERT_RR = 35.0                 # the report's alert: digest+search RR@10, 2 weeks running
CONFOUNDER_PP = 3.0
M2_BANDS = ((70.0, "a locator: it finds the right lines, and Claude then reads them for "
                   "the verbatim text"),
            (50.0, "a partial locator"),
            (None, "a locator that often points at the wrong place"))
# R4 (feature_subagent_briefing): IgorLM uptake per 100 direct reads, by session kind and
# agent type. Direct reads and calls are M15 intake categories (eff_events.intake_category).
R4_DIRECT, R4_CALLS = cl.R4_DIRECT, cl.R4_CALLS
R4_DEFINITION = ("IgorLM calls per 100 direct reads (Read, Bash, Grep, Glob results); the "
                 "headline pools subagent and workflow transcripts")
R4_DEPLOY_WHY = ("the SubagentStart hook began briefing subagents on IgorLM; pre and post "
                 "values are shown side by side and the trend is not cut at the break. The "
                 "split is by day, so subagents that ran on the deploy day before the hook "
                 "was installed count as post-deploy (unbriefed)")
# The measurement the plan was written from, kept as R4's reference. Per-agent figures accrue
# from the deploy on (settled buckets are not backfilled). The analyzer's own pooled figure
# for the same window on the live index (read-only) was within 0.5 of 5.1, so BASELINES["R4"]
# stays 5.1 (plan Task 3.4).
R4_REFERENCE = {
    "date": "2026-10-13", "window": "2026-09-13 to 2026-10-13",
    "source": "orchestrator's transcript measurement (plan feature_subagent_briefing)",
    "per_100": {"main": 8.9, "subagents (pooled)": 5.1},
    "subagent_direct_reads": 63_224, "subagents": 2_401, "workflow_subagents": 1_807,
    "analyzer_check": {"per_100": 4.89, "n": 68_634, "main_per_100": 7.95,
                       "source": "live effectiveness index, read-only, 2026-10-13"}}


def _unit(metric):
    return UNITS.get(metric, "%")


def _rule(metric):
    direction, good, poor = THRESHOLDS[metric]
    u = _unit(metric)
    if direction == "high":
        return f"good ≥{good:g}{u} · poor <{poor:g}{u}"
    return f"good ≤{good:g}{u} · poor >{poor:g}{u}"


def _grade_of(metric, value):
    direction, good, poor = THRESHOLDS[metric]
    if direction == "high":
        return "GOOD" if value >= good else "POOR" if value < poor else "WATCH"
    return "GOOD" if value <= good else "POOR" if value > poor else "WATCH"


def grade(metric, value, n):
    """GOOD / WATCH / POOR for one metric, with its thresholds; INSUFFICIENT below the
    metric's minimum sample or without a value."""
    _, good, poor = THRESHOLDS[metric]
    enough = value is not None and n >= MIN_SAMPLES[metric]
    return {"metric": metric, "value": value, "n": n, "good": good, "poor": poor,
            "rule": _rule(metric), "baseline": BASELINES.get(metric), "trend": "",
            "grade": _grade_of(metric, value) if enough else INSUFFICIENT}


def trend(points, delta=TREND_DELTA["%"]):
    """Arrow for the latest weekly value against the pooled prior TREND_PRIOR weeks: shown
    when both sides have n >= TREND_MIN_N and they differ by at least `delta`."""
    pts = [p for p in points if p[1] is not None]
    if not pts:
        return {"arrow": "", "this": None, "prior": None}
    _, this, n_this = pts[-1]
    mean, n_prior = _pooled(pts[-1 - TREND_PRIOR:-1])
    return {"arrow": _arrow(this, mean, min(n_this, n_prior), delta), "this": this,
            "prior": None if mean is None else round(mean, 2), "n_this": n_this,
            "n_prior": n_prior}


def _pooled(points):
    """(n-weighted mean value, total n) of (label, value, n) points."""
    n = sum(k for _, _, k in points)
    return (sum(v * k for _, v, k in points) / n if n else None), n


def _arrow(this, mean, n, delta):
    if mean is None or n < TREND_MIN_N or abs(this - mean) < delta:
        return ""
    return "↑" if this > mean else "↓"


def rising_alert(points):
    """The report's own alert: digest+search RR@10 above ALERT_RR two weeks running."""
    last = [p for p in points if p[1] is not None][-2:]
    return len(last) == 2 and all(v > ALERT_RR and n >= TREND_MIN_N for _, v, n in last)


def _series(weekly, key, current=True):
    """(week, value, n) for the complete weeks (and the current week, when asked)."""
    pts = [(w, inp[key][0], inp[key][1]) for w, inp, complete in weekly[:-1] if complete]
    if weekly and current:
        w, inp, _ = weekly[-1]
        pts.append((w, inp[key][0], inp[key][1]))
    return pts


def _answer_verdict(metrics, a5, ok):
    core = [metrics[m]["grade"] for m in ("A1", "A2", "A4")]
    if ok < MIN_SAMPLES["verdict"]:
        verdict = INSUFFICIENT
    elif "POOR" in core:
        verdict = "POOR"
    elif all(g == "GOOD" for g in core) and all(x["grade"] != "POOR" for x in a5.values()):
        verdict = "GOOD"
    else:
        verdict = "MIXED"
    return {"verdict": verdict, "n": ok,
            "rule": "POOR if A1, A2 or A4 is POOR; GOOD if all three are GOOD and no tool is "
                    "POOR on A5; else MIXED"}


def _routing_verdict(metrics, ok):
    grades = [metrics[m]["grade"] for m in ("R1", "R2", "R3")]
    if ok < MIN_SAMPLES["verdict"] or all(g == INSUFFICIENT for g in grades):
        verdict = INSUFFICIENT
    elif "POOR" in grades:
        verdict = "POOR"
    else:
        verdict = "GOOD" if all(g == "GOOD" for g in grades) else "MIXED"
    return {"verdict": verdict, "n": ok,
            "rule": "POOR if any of R1-R3 is POOR; GOOD if all are GOOD; else MIXED"}


def _break_date(start, today, metric, tool, why):
    """One series break dated `start`: its first full ISO week, and whether it is recent
    (within the TREND_WEEKS weeks a trend can span)."""
    monday = start + _dt.timedelta(days=(-start.weekday()) % 7)     # the next Monday, or itself
    return {"metric": metric, "tool": tool, "date": start.isoformat(),
            "trend_from": iso_week(monday.isoformat()), "why": why,
            "recent": (today - start).days <= TREND_WEEKS * 7}


def claim_breaks(ledger, now=None):
    """The ledger-claim series breaks (CLAIM_BREAKS) the ledger shows, each dated by the
    first row of its tool carrying its marker field: [{metric, tool, date (local day),
    trend_from (ISO week), why, recent}]."""
    today = _dt.date.fromtimestamp(time.time() if now is None else now)
    out = []
    for metric, tool, field, why in CLAIM_BREAKS:
        days = {ev.local_day(r.get("ts")) for r in ledger
                if r.get("tool") == tool and r.get(field) is not None} - {"unknown"}
        if days:
            out.append(_break_date(_dt.date.fromisoformat(min(days)), today, metric, tool, why))
    return out


def _metric(m, inputs, weekly, breaks):
    """One graded metric and its trend arrow. Under a series break the trend leaves out the
    weeks that start before it, and the metric names the break."""
    out = grade(m, *inputs[m])
    brk = max((b for b in breaks if b["metric"] == m), key=lambda b: b["date"], default=None)
    points = _series(weekly, m)
    if brk is not None:
        points = [p for p in points if p[0] >= brk["trend_from"]]
        out["series_break"] = brk
    out["trend"] = trend(points, TREND_DELTA[_unit(m)])["arrow"]
    return out


def scorecard(inputs, weekly=(), breaks=()):
    """Grades, trends and the two verdicts (answer value, routing) from scorecard inputs:
    {"ok": n, "A1".."R3"/"M2"/"DS": (value, n), "A5": {tool: (value, n)}}; `weekly` is
    [(ISO week, inputs, complete)] oldest first, the last entry the current week, for the
    trend arrows (current week against the prior complete weeks) and the rising-RR alert
    (the last two complete weeks); `breaks` are claim_breaks()' series breaks."""
    metrics = {m: _metric(m, inputs, weekly, breaks) for m in GRADED}
    a5 = {t: grade("A5", *vn) for t, vn in sorted(inputs.get("A5", {}).items())}
    ok, m2 = inputs.get("ok", 0), inputs.get("M2", (None, 0))
    return {"answer_value": _answer_verdict(metrics, a5, ok),
            "routing": _routing_verdict(metrics, ok), "metrics": metrics, "a5": a5,
            "m2": {"value": m2[0], "n": m2[1], "baseline": BASELINES["M2"]},
            "alert": rising_alert(_series(weekly, "DS", current=False))}


def _diff(a, b):
    return None if a is None or b is None else round(a - b, 2)


def _rate_of(c, num, den="ok"):
    return (_pct(c.get(num, 0), c.get(den, 0)), c.get(den, 0))


def _score_inputs(win):
    """Scorecard inputs (value, n) from one window of buckets."""
    tools, total = cl.rollup(win, "calls", by="tool"), cl.rollup(win, "calls")
    ctrl, gate, bash = cl.rollup(win, "ctrl"), cl.rollup(win, "gate"), cl.rollup(win, "bash")
    dg, se = tools.get("digest", {}), tools.get("search", {})
    ds = collections.Counter(dg) + collections.Counter(se)
    # A3 compares search with directory sweeps (the report's M10), not with every grep.
    sweeps = ctrl.get("dgrep_calls", 0)
    grep_rr = _pct(ctrl.get("dgrep_cited", 0), sweeps) \
        if sweeps >= MIN_SAMPLES["A3_sweeps"] else None
    net, searches = _net(total), se.get("calls", 0)
    a5 = {t: (_pct(c.get("err", 0), c.get("ok", 0) + c.get("err", 0)),
              c.get("ok", 0) + c.get("err", 0)) for t, c in tools.items()}
    return {"ok": total.get("ok", 0), "A1": _rate_of(total, "x_direct"),
            "A2": _rate_of(dg, "rr_k"), "A3": (_diff(_rate_of(se, "rr_k")[0], grep_rr),
                                               se.get("ok", 0)),
            "A4": (net["capped_pct"], net["n"]), "A5": a5,
            "R1": _rate_of(gate, "resp:direct", "denials"),
            "R2": _rate_of(bash, "direct_pre", "bash"),
            "R3": (round(ctrl.get("dgrep_calls", 0) / searches, 2) if searches else None,
                   searches),
            "M2": _rate_of(total, "m2_hit", "m2_cmp"), "DS": _rate_of(ds, "rr_k"),
            "RR": _rate_of(total, "rr_k"), "FULL": _rate_of(total, "rr_full_k"),
            "NF": _rate_of(total, "nf_rr_k", "nf")}


def _by_week(view):
    weeks = collections.defaultdict(dict)
    for day, fams in view.items():
        week = iso_week(day)
        if week:
            weeks[week][day] = fams
    return weeks


def _weekly_inputs(view, today=None):
    """[(ISO week, scorecard inputs, complete)] for the last TREND_WEEKS ISO weeks up to the
    current one, from the whole history (never the report window). A prior week is complete
    when the history covers its Monday; the current week never is."""
    today = today or _dt.date.today()
    monday = today - _dt.timedelta(days=today.weekday())
    first = min((d for d in view if d != "unknown"), default=None)
    weeks, out = _by_week(view), []
    for k in range(TREND_WEEKS - 1, -1, -1):
        start = (monday - _dt.timedelta(weeks=k)).isoformat()
        complete = k > 0 and first is not None and first <= start
        out.append((iso_week(start), _score_inputs(weeks.get(iso_week(start), {})), complete))
    return out


def _trend_rows(weekly):
    """The weekly series the HTML trend draws: acted directly and re-read @10, all tools."""
    return [{"week": w, "complete": complete, "current": k == len(weekly) - 1,
             "acted_directly": inp["A1"][0], "rr_k": inp["RR"][0], "n": inp["ok"]}
            for k, (w, inp, complete) in enumerate(weekly)]


def _fmt(value, spec="{:.1f}"):
    return "—" if value is None else spec.format(value)


def _band(m2, n=None):
    if m2 is None:
        return "a locator (no cited-line comparison yet)"
    if n is not None and n < MIN_SAMPLES["M2"]:
        return f"a locator (too few comparable re-reads, n={n}, to say how precise)"
    return next(phrase for edge, phrase in M2_BANDS if edge is None or m2 >= edge)


def headline(h):
    """The one-sentence summary (plan, "Headline sentence")."""
    span = f"Last {h['days']} days" if h.get("days") else "All time"
    return (f"{span}: Claude acted directly on {_fmt(h['acted'])}% of {h['n']:,} IgorLM "
            f"answers. After {_fmt(h['reread'])}% it read the cited file anyway "
            f"({_fmt(h['full'])}% full-file; {_fmt(h.get('m2'), '{:.0f}')}% at the cited "
            f"lines), so IgorLM works as {_band(h.get('m2'), h.get('m2_n'))}. Net kept: "
            f"{_fmt(h['net_kept'])}% of the claim (capped view; the claim is an upper "
            "bound).")


def _headline_inputs(inputs, days):
    return {"days": days, "n": inputs["ok"], "acted": inputs["A1"][0],
            "reread": inputs["RR"][0], "full": inputs["FULL"][0], "m2": inputs["M2"][0],
            "m2_n": inputs["M2"][1], "net_kept": inputs["A4"][0]}


def confounder(cells, no_flag, overall):
    """RR@10 by Claude model x session kind and for no-flag answers: a model or harness
    shift must not read as an IgorLM regression (plan, "Confounder line")."""
    parts = ", ".join(f"{c['model'].removeprefix('claude-')} {c['kind']} {_fmt(c['rr'])}% "
                      f"(n={c['n']:,})" for c in cells)
    line = (f"Re-read @10 by Claude model × session kind: {parts or '—'}; no-flag answers "
            f"{_fmt(no_flag)}% vs all {_fmt(overall)}%")
    if no_flag is not None and overall is not None and abs(no_flag - overall) <= CONFOUNDER_PP:
        line += " — re-reads are not driven by flagged answers"
    return line + "."


def _confounder_for(win, inputs, top=4):
    cells = cl.rollup(win, "calls", by=("model", "kind"))
    ranked = sorted(cells.items(), key=lambda kv: -kv[1].get("ok", 0))[:top]
    rows = [{"model": m, "kind": k, "rr": _pct(c.get("rr_k", 0), c.get("ok", 0)),
             "n": c.get("ok", 0)} for (m, k), c in ranked if c.get("ok")]
    return confounder(rows, inputs["NF"][0], inputs["RR"][0])


# ---- R4: subagent uptake (feature_subagent_briefing) ---------------------------------------
def _r4(by_cat):
    """R4 for one cell of {intake category: counters}: IgorLM calls per 100 direct reads.
    The value is withheld (None, "insufficient data") under MIN_SAMPLES["R4"] direct reads."""
    n = sum(by_cat.get(c, {}).get("n", 0) for c in R4_DIRECT)
    calls = by_cat.get(R4_CALLS, {}).get("n", 0)
    if n < MIN_SAMPLES["R4"]:
        return {"value": None, "n": n, "calls": calls, "status": INSUFFICIENT}
    return {"value": round(100.0 * calls / n, 2), "n": n, "calls": calls, "status": "ok"}


def _r4_pooled(win, where, days=None):
    """One R4 cell over every intake key matching `where` (on `days`, when given)."""
    return _r4(cl.rollup(win, "intake", by="cat", where=where, days=days))


def _r4_by(win, dim, where=None):
    """{value of `dim` (a tuple of values when `dim` is a tuple): R4 cell}, largest sample
    first."""
    dims = dim if isinstance(dim, tuple) else (dim,)
    groups = collections.defaultdict(dict)
    for key, counters in cl.rollup(win, "intake", by=dims + ("cat",), where=where).items():
        groups[key[:-1] if len(dims) > 1 else key[0]][key[-1]] = counters
    cells = {g: _r4(cats) for g, cats in groups.items()}
    return dict(sorted(cells.items(), key=lambda kv: (-kv[1]["n"], str(kv[0]))))


def _r4_cross(win, where):
    """{agent type: {briefed state: R4 cell}} after the deploy: the plan's falsifier is per
    agent type (briefed vs unbriefed R4 for Explore, general-purpose and workflow agents)."""
    out = collections.defaultdict(dict)
    for (agent, state), cell in _r4_by(win, ("agent", "briefed"), where).items():
        out[agent][state] = cell
    return dict(out)


def _r4_deploy(win, since, today, where):
    """The dated "briefing deployed" marker with the pooled-subagent R4 before and after it,
    or None before any briefed firing. A marker only: no trend is truncated at it."""
    if not since:
        return None
    dated = [d for d in win if d != "unknown"]
    brk = _break_date(_dt.date.fromisoformat(since), today, "R4", "briefing", R4_DEPLOY_WHY)
    return dict(brk, pre=_r4_pooled(win, where, {d for d in dated if d < since}),
                post=_r4_pooled(win, where, {d for d in dated if d >= since}))


def _r4_section(win, since, today):
    """Every R4 figure for one window: the graded pooled-subagent headline (outside GRADED),
    by session kind, by agent type, the deploy marker, and briefed vs unbriefed after it."""
    sub = {"kind": set(bl.SUBAGENT_KINDS)}
    pooled = _r4_pooled(win, sub)
    after = dict(sub, briefed={"yes", "no", "unknown"})
    return {"definition": R4_DEFINITION,
            "headline": dict(grade("R4", pooled["value"], pooled["n"]), calls=pooled["calls"]),
            "by_kind": _r4_by(win, "kind"), "by_agent": _r4_by(win, "agent", sub),
            "deploy": _r4_deploy(win, since, today, sub), "briefed": _r4_by(win, "briefed", after),
            "by_agent_briefed": _r4_cross(win, after), "reference": R4_REFERENCE}


# ---- views -------------------------------------------------------------------------------
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
HEX_RE = re.compile(r"#[0-9a-fA-F]{6}\b")
_GRADE_SLOT = {"GOOD": 2, "WATCH": 3, "POOR": 7}     # cost.PALETTE["dark"] slots
_GRADE_CSS = {"GOOD": "var(--series-3)", "WATCH": "var(--series-4)",
              "POOR": "var(--series-2)", INSUFFICIENT: "var(--text-secondary)"}
_GRADE_W = len(INSUFFICIENT)


def strip_ansi(text):
    """Text without ANSI colour codes (what a terminal shows)."""
    return ANSI_RE.sub("", text)


def _painter(colour):
    if not colour:
        return lambda grade_word, text=None: text if text is not None else grade_word
    from igorlm import cost as _cost              # lazy: cost imports this module too
    dark = _cost.PALETTE["dark"]

    def paint(grade_word, text=None):
        text = grade_word if text is None else text
        slot = _GRADE_SLOT.get(grade_word)
        code = _cost._ansi(dark[slot]) if slot is not None else "\x1b[2m"
        return f"{code}{text}\x1b[0m"
    return paint


def _value(metric, v):
    u = _unit(metric)
    if v is None:
        return "—"
    if u == "":                     # R4: two places, so 4.96 never reads as a POOR "5.0"
        return f"{v:.2f}"
    return f"{v:+.1f}pp" if u == "pp" else f"{v:.2f}×" if u == "×" else f"{v:.1f}%"


def _metric_line(m, g, paint):
    word = g["grade"]
    return (f"  {m} {LABELS[m]:<27}{_value(m, g['value']):>8}  "
            f"{paint(word, word.ljust(_GRADE_W))} {g['rule']:<24} n={g['n']:,} {g['trend']}"
            ).rstrip()


def _a5_lines(a5, paint, width):
    graded = sorted(((t, g) for t, g in a5.items() if g["grade"] != INSUFFICIENT),
                    key=lambda tg: -(tg[1]["value"] or 0))
    if not graded:
        return ["  A5 errors per tool: insufficient data"]
    parts = [f"{t} {g['value']:.1f}% {g['grade']}" for t, g in graded]
    lines = textwrap.wrap(f"  A5 errors ({_rule('A5')}): " + " · ".join(parts),
                          width, subsequent_indent="     ")[:2]
    for t, g in graded:
        word = g["grade"]
        lines = [x.replace(f"{t} {g['value']:.1f}% {word}",
                           f"{t} {g['value']:.1f}% {paint(word)}", 1) for x in lines]
    return lines


def _title(data, width):
    days = data.get("window_days")
    span = f"last {days} days" if days else "all time"
    n = data["per_tool"]["ALL"]["ok"]
    head = f"── IgorLM effectiveness ── {span} · {n:,} answers "
    return head + "─" * max(0, width - len(head))


def _verdict_line(card, paint):
    av, rv = card["answer_value"]["verdict"], card["routing"]["verdict"]
    line = f"  answer value {paint(av)}   ·   routing {paint(rv)}"
    if card.get("alert"):
        line += f"   ⚠ digest+search re-read above {ALERT_RR:g}% two weeks running"
    return line


def _pct_text(v):
    """A rate as text, "—" when it has no denominator."""
    return "—" if v is None else f"{v:.1f}%"


def ab_summary(ab):
    """The Evidence A/B line: re-read @10 on vs holdout and their difference, both n, the
    too-early label, and the holdout window's dates."""
    on, hold, diff = ab["arms"]["on"], ab["arms"]["holdout"], ab["rr_k_diff_pp"]
    parts = [f"re-read @10 on {_pct_text(on['rr_k'])} vs holdout {_pct_text(hold['rr_k'])}"
             + ("" if diff is None else f" ({diff:+.1f} pp)"),
             f"n {on['n']:,} / {hold['n']:,}"]
    if ab["status"] != "ok":
        parts.append(f"too early (needs {ab['min_n']:,} per arm)")
    parts.append(_window_text(ab))
    return "Evidence A/B · " + " · ".join(parts)


def _window_text(ab):
    """The window's dates, or why there are none: no stamp yet is the normal state before
    the first eligible call, an unreadable stamp is not."""
    window = ab.get("window")
    if window:
        return f"window {window['start']} → {window['end']}"
    if ab.get("window_status") == "unreadable":
        return "window unknown (stamp unreadable)"
    return "window not started (no stamp yet)"


def series_break_text(brk):
    """A series break in words: its metric, date and cause, and the week its trend restarts."""
    return (f"{brk['metric']} series break {brk['date']}: {brk['why']}; its trend compares "
            f"weeks from {brk['trend_from']} on.")


def _break_lines(card, width):
    """The A4 series-break note under the A4 line, while the break is recent."""
    brk = card["metrics"]["A4"].get("series_break")
    if not (brk and brk.get("recent")):
        return []
    return textwrap.wrap(series_break_text(brk), width, initial_indent="     ",
                         subsequent_indent="     ")


def _status_lines(data, width):
    info, join = data["index"], data["join"]
    line = (f"ledger join {_fmt(join.get('join_pct'))}% (answered: "
            f"{_fmt(join.get('exact_pct'))}% exact, {_fmt(join.get('ts_pct'))}% by time) · "
            f"provisional {info.get('provisional_calls', 0):,} calls, "
            f"{info.get('provisional_files', 0)} active files")
    out = textwrap.wrap(line, width, initial_indent="  ", subsequent_indent="    ")
    for w in (info.get("warnings") or [])[:2]:
        out += textwrap.wrap("⚠ " + w, width, initial_indent="  ", subsequent_indent="    ")[:2]
    return out


_NO_CELL = {"value": None, "n": 0, "calls": 0}


def _r4_cell(cell):
    """An R4 cell as text: value (or —, two places like the graded line) and its n."""
    value = cell.get("value")
    return f"{'—' if value is None else f'{value:.2f}'} (n={cell.get('n', 0):,})"


def _fit(head, parts, width):
    """`head` plus as many " · "-joined parts as fit in `width` columns."""
    line = head
    for k, part in enumerate(parts):
        longer = line + (" · " if k else "") + part
        if len(longer) > width:
            break
        line = longer
    return line


def _r4_split_parts(r4):
    """After the deploy: briefed vs unbriefed (the unknown cell is in the HTML and JSON)."""
    b = r4.get("briefed") or {}
    return [f"{name} {_r4_cell(b.get(key, _NO_CELL))}"
            for key, name in (("yes", "briefed"), ("no", "unbriefed"))]


def _r4_lines(r4, paint, width):
    """R4's terminal block, at most 4 lines: the graded headline, by kind, the dated deploy
    marker with pre/post, then the briefed split and as many agent types as fit (largest
    sample first; the full table is in the HTML and JSON)."""
    if not r4:
        return []
    pad, dep = "     ", r4.get("deploy")
    agents = [f"{k} {_r4_cell(c)}" for k, c in r4["by_agent"].items()]
    agents = ["by agent: " + agents[0]] + agents[1:] if agents else []
    lines = [_metric_line("R4", r4["headline"], paint),
             _fit(pad + "by kind: ", [f"{k} {_r4_cell(c)}" for k, c in r4["by_kind"].items()],
                  width)]
    if dep:
        lines.append(_fit(f"{pad}briefing deployed {dep['date']}: subagents ",
                          [f"pre {_r4_cell(dep['pre'])}", f"post {_r4_cell(dep['post'])}"],
                          width))
        return lines + [_fit(pad, _r4_split_parts(r4) + agents, width)]
    return lines + [_fit(pad, ["briefing not deployed yet"] + agents, width)]


def _status_note(info):
    """What a non-ok index status says, for both views. Only "not built" (no index file yet)
    means `--build` helps; any other status ("error", "busy") shows its first warning and its
    own hint, or just the status. From 2026-10-16 an error read "not built — run
    `igorlmctl effectiveness --build`", and --build crashed the same way."""
    status, hint = info.get("status") or "not built", info.get("hint")
    if status == "not built":
        return hint or NOT_BUILT_HINT
    parts = (info.get("warnings") or [])[:1]
    if hint and hint != NOT_BUILT_HINT:
        parts.append(hint)
    return f"{status}: {' — '.join(parts)}" if parts else status


def _retune_lines(data, width):
    """The gate retune and footer A/B blocks, wrapped; each empty before its data exists."""
    blocks = ([gate_retune_line(data["gate_retune"])] if data.get("gate_retune") else [])
    blocks += footer_ab_lines(data["footer_ab"]) if data.get("footer_ab") else []
    return [line for text in blocks for line in textwrap.wrap(
        text, width, initial_indent="  ", subsequent_indent="    ")]


def terminal_lines(data, width=100, colour=False):
    """The Effectiveness section as terminal lines, each at most `width` visible columns."""
    info = data.get("index") or {}
    if info.get("status") != "ok":
        head = f"── IgorLM effectiveness ── {_status_note(info)} "
        if len(head) <= width:
            return [head]
        return textwrap.wrap(head, width, subsequent_indent="   ")[:STATUS_NOTE_LINES]
    paint, card = _painter(colour), data["scorecard"]
    lines = [_title(data, width), _verdict_line(card, paint)]
    lines += [_metric_line(m, card["metrics"][m], paint) for m in GRADED[:4]]
    lines += _break_lines(card, width)
    lines += _a5_lines(card["a5"], paint, width)
    lines += [_metric_line(m, card["metrics"][m], paint) for m in GRADED[4:]]
    lines += _r4_lines(data.get("r4"), paint, width)
    lines += textwrap.wrap(locate_line(data.get("locate")) or "", width,
                           subsequent_indent="    ")
    lines += reasons_lines((data.get("bash") or {}).get("direct_reasons"), width)
    lines += _engine_lines(data.get("engines"), width)
    if data.get("evidence_ab"):
        lines += textwrap.wrap(ab_summary(data["evidence_ab"]), width, initial_indent="  ",
                               subsequent_indent="    ")
    lines += _retune_lines(data, width)
    lines += textwrap.wrap(data["headline"], width, initial_indent="  ",
                           subsequent_indent="  ")
    lines += [paint(INSUFFICIENT, x) for x in textwrap.wrap(
        data["confounder"], width, initial_indent="  ", subsequent_indent="  ")]
    return lines + _status_lines(data, width)


def _esc(x):
    return _html.escape(str(x), quote=True)


def _table(heads, rows):
    head = "".join(f"<th>{_esc(h)}</th>" for h in heads)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _cell_pct(v):
    return _esc(_fmt(v) + ("%" if v is not None else ""))


def _graded_cell(word):
    return f'<span style="color: {_GRADE_CSS.get(word, "inherit")}">{_esc(word)}</span>'


def _html_verdicts(card):
    tiles = [("Answer value", card["answer_value"]), ("Claude routing", card["routing"])]
    return '<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="label">{_esc(label)}</div><div class="value">'
        f'{_graded_cell(v["verdict"])}</div><div class="note">{_esc(v["rule"])}</div></div>'
        for label, v in tiles) + "</div>"


def _html_scorecard(card):
    rows = [[_esc(f"{m} {LABELS[m]}"), _esc(_value(m, g["value"])), _graded_cell(g["grade"]),
             _esc(g["rule"]), _esc(_value(m, g["baseline"])), _esc(f"{g['n']:,}"),
             _esc(g["trend"])] for m, g in card["metrics"].items()]
    rows += [[_esc(f"A5 errors · {t}"), _esc(_value("A5", g["value"])), _graded_cell(g["grade"]),
              _esc(g["rule"]), "", _esc(f"{g['n']:,}"), ""] for t, g in card["a5"].items()]
    return _table(("Metric", "Value", "Grade", "Threshold", "Baseline", "n", "Trend"), rows)


def _html_break(card):
    """The A4 series-break note under the scorecard table, while the break is recent."""
    brk = card["metrics"]["A4"].get("series_break")
    if not (brk and brk.get("recent")):
        return ""
    return f'<p class="foot">{_esc(series_break_text(brk))}</p>'


def _polyline(points, colour, label):
    xy = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in points)
    dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{colour}" '
                   f'data-tip="{_esc(tip)}"></circle>' for x, y, tip in points)
    return (f'<polyline fill="none" stroke="{colour}" stroke-width="2" points="{xy}">'
            f'<title>{_esc(label)}</title></polyline>{dots}')


def _trend_label(r):
    return r["week"][-3:] + ("*" if r["current"] else "")


def _trend_points(weeks, key, name, step):
    return [(20 + k * step, 150 - r[key] * 1.3,
             f"{r['week']}{' (so far)' if r['current'] else ''}: {name} {_fmt(r[key])}% "
             f"(n={r['n']:,})") for k, r in enumerate(weeks) if r[key] is not None]


def _html_ab(data):
    """The Evidence A/B table, one row per arm, under its summary line."""
    ab = data.get("evidence_ab")
    if not ab:
        return ""
    rows = [[_esc(arm), _esc(f"{r['n']:,}"), _cell_pct(r["rr_k"]), _cell_pct(r["rr_edit_k"]),
             _cell_pct(r["m2_hit"]) + _esc(f" ({r['m2_n']:,})"), _cell_pct(r["acted_directly"]),
             _cell_pct(r["net_kept"]), _esc(_fmt(r["bare_line_refs"], "{:,}"))]
            for arm, r in ab["arms"].items()]
    return (f'<h2>Evidence A/B</h2><p class="sub">{_esc(ab_summary(ab))}</p>' + _table(
        ("Arm", "Calls (ok)", "Re-read @10 to understand", "Re-read @10 for edit",
         "Cited-line hit (n)", "Acted directly", "NET kept (capped)",
         "Calls with bare line refs"), rows))


def _html_trend(data):
    weeks = [r for r in data.get("trend") or [] if r["acted_directly"] is not None]
    if len(weeks) < 2:
        return ""
    step = 560 / (len(weeks) - 1)
    lines = [_polyline(_trend_points(weeks, key, name, step), colour, name)
             for key, name, colour in (("acted_directly", "acted directly", "var(--series-1)"),
                                       ("rr_k", "re-read @10", "var(--series-2)"))]
    axis = "".join(f'<text x="{20 + k * step:.1f}" y="172" text-anchor="middle">'
                   f'{_esc(_trend_label(r))}</text>' for k, r in enumerate(weeks))
    legend = ('<div class="legend"><span><i style="background: var(--series-1)"></i>acted '
              'directly</span><span><i style="background: var(--series-2)"></i>re-read @10'
              '</span><span>* this week, so far</span></div>')
    return (f'<h2>Weekly trend</h2><svg viewBox="0 0 600 180" role="img" aria-label="weekly '
            f'trend">{"".join(lines)}{axis}</svg>{legend}')


def _tool_cells(label, r):
    """One per-tool table row's cells (HTML-escaped): the label, then the call figures."""
    return [_esc(label), _esc(f"{r['calls']:,}"), _cell_pct(r["err_rate"]),
            _cell_pct(r["rr_k"]), _cell_pct(r["rr_full_k"]), _cell_pct(r["sf_k"]),
            _cell_pct(r["requery_strict_k"]), _cell_pct(r["acted_directly"]),
            _cell_pct(r["m2_hit"]), _cell_pct(r["net"]["capped_pct"])]


def _tools_note(data):
    """The note under the per-tool table once it has a locate row or a sub-row, with the
    re-read of an excerpted range; "" for a report saved before them."""
    subs = data.get("sub_rows") or {}
    if "locate" not in data["per_tool"] and not subs:
        return ""
    ex = subs.get("locate (excerpt)") or {}
    figure = ""
    if ex.get("excerpt_n"):
        figure = (f" Re-read of excerpted range: {_fmt(ex['excerpt_reread'])}% of "
                  f"{ex['excerpt_n']:,} locate calls that returned an excerpt (a Read "
                  "overlapping a returned range within 10 calls).")
    return f'<p class="foot">{_esc(TOOLS_NOTE + figure)}</p>'


def _html_tools(data):
    tools = sorted(((t, r) for t, r in data["per_tool"].items() if t != "ALL"),
                   key=lambda tr: -tr[1]["calls"]) + [("ALL", data["per_tool"]["ALL"])]
    subs = data.get("sub_rows") or {}
    rows = []
    for tool, r in tools:
        rows.append(_tool_cells(tool, r))
        rows += [_tool_cells("\u21b3 " + label, sub) for label, sub in subs.items()
                 if sub["parent"] == tool]
    return "<h2>Per tool</h2>" + _table(
        ("Tool", "Calls", "Errors", "Re-read @10", "Full re-read", "Fallback", "Re-ask",
         "Acted directly", "Cited-line hit", "NET kept (capped)"), rows) + _tools_note(data)


def _html_breakdowns(data):
    out = []
    for dim, title in (("kind", "Session kind"), ("model", "Claude model"),
                       ("project", "Project")):
        rows = [[_esc(k), _esc(f"{v['calls']:,}"), _cell_pct(v["rr_k"]),
                 _cell_pct(v["acted_directly"])] for k, v in data["breakdowns"][dim].items()]
        if rows:
            out.append(f"<h2>By {_esc(title.lower())}</h2>" + _table(
                (title, "Calls", "Re-read @10", "Acted directly"), rows))
    return "".join(out)


def _html_routing(data):
    g, b, c = data["gate"], data["bash"], data["controls"]
    row = [_esc(f"{g['denials']:,}"), _cell_pct(g["complied"]), _cell_pct(g["bypass"]),
           _esc(f"{b['bash']:,}"), _cell_pct(b["direct_share"]),
           _cell_pct(b["pre_emptive_of_bash"]), _esc(_fmt(c["sweep_ratio"], "{:.2f}"))]
    return "<h2>Claude routing</h2>" + _table(
        ("Gate redirects", "Complied", "# direct", "Bash calls", "# direct share",
         "Pre-emptive", "Sweeps per search"), [row]) + _html_reasons(b.get("direct_reasons")) \
        + _html_by_day(b.get("direct_by_day"))


def _day_cells(label, figs):
    """One by-day table row's cells (HTML-escaped): the label, then the day's figures."""
    return [_esc(label)] + [_esc(f"{figs[k]:,}") for k in _DAY_KEYS]


def _html_by_day(by_day):
    """FR-4.1: bare `# direct` and fix-its by day, the older days as one total, and the
    caveat naming the fix-it's deploy day; "" before the first Bash call and for a report
    saved before the view, so the routing part is then unchanged."""
    if not by_day or not by_day.get("rows"):
        return ""
    deploy = by_day["deploy_day"]
    body = [_day_cells("Earlier days", by_day["earlier"])] if any(by_day["earlier"].values()) \
        else []
    body += [_day_cells(r["day"] + (" (fix-it live)" if r["day"] == deploy else ""), r)
             for r in by_day["rows"]]
    pre, post = by_day["split"]["before"], by_day["split"]["from"]
    note = (f"The bare-# direct fix-it went live on {deploy}: from that day a bare marker is "
            "refused (a fix-it) instead of running. Bare # direct counts the bare markers that "
            "ran (before the deploy, or with IgorLM down); Fix-its counts the refusals. A day "
            f"before the deploy shows no fix-it by construction. In this window: before it "
            f"{pre['bare']:,} bare of {pre['direct']:,} # direct; from it {post['bare']:,} bare "
            f"of {post['direct']:,} # direct and {post['fixits']:,} fix-its.")
    return "<h3>Bare # direct and fix-its by day</h3>" + _table(
        ("Day", "Bash calls", "# direct", "Bare # direct", "Fix-its"), body) \
        + f'<p class="foot">{_esc(note)}</p>'


def _html_reasons(reasons):
    """FR-26: the `# direct` reasons table and its examples; "" before the first one (and
    for a report saved before Phase C), so the routing part is then unchanged."""
    if not reasons or not reasons.get("rows"):
        return ""
    rows = [[_esc(r["category"]), _esc(f"{r['count']:,}"), _cell_pct(r["share"]),
             _esc(f"{r['pre_emptive']:,}"), _esc(f"{r['after_redirect']:,}")]
            for r in reasons["rows"]]
    return "<h3># direct reasons</h3>" + _table(
        ("Reason", "Count", "Share", "Pre-emptive", "After a redirect"),
        rows) + _html_reason_examples(reasons.get("examples"))


def _html_reason_examples(examples):
    """The most frequent reason texts as a table, or "" when there are none."""
    rows = [[_esc(e["text"]), _esc(e["category"]), _esc(f"{e['count']:,}")]
            for e in examples or ()]
    return _table(("Most frequent reasons", "Category", "Count"), rows) if rows else ""


def _r4_row(label, cell):
    """One HTML row: label, R4 (two places), direct reads, IgorLM calls."""
    return [_esc(label), _esc(_fmt(cell.get("value"), "{:.2f}")),
            _esc(f"{cell.get('n', 0):,}"), _esc(f"{cell.get('calls', 0):,}")]


def _r4_deploy_html(r4):
    """The deploy note and its rows (pre, post, then each briefed state after it)."""
    dep = r4.get("deploy")
    if not dep:
        return ("<p class=\"foot\">Briefing not deployed yet: no briefed subagent is logged, so "
                "every subagent reads as pre-deploy.</p>"), []
    note = (f"Briefing deployed {dep['date']}: {dep['why']}; weeks from {dep['trend_from']} "
            "are post-deploy.")
    rows = [_r4_row(f"Subagents before {dep['date']}", dep["pre"]),
            _r4_row(f"Subagents from {dep['date']}", dep["post"])]
    names = {"yes": "briefed", "no": "not briefed", "unknown": "briefing unknown"}
    rows += [_r4_row(f"After deploy · {names.get(k, k)}", c) for k, c in r4["briefed"].items()]
    return f'<p class="foot">{_esc(note)}</p>', rows


def _html_r4(data):
    """R4: the graded headline (outside the verdicts), by kind, the deploy split, and by
    agent type, with the stored reference."""
    r4 = data.get("r4")
    if not r4:
        return ""
    head, ref = r4["headline"], r4["reference"]
    sub = (f"R4 · {r4['definition']}. Pooled subagents: {_value('R4', head['value'])} per 100 "
           f"reads, {head['grade']} ({head['rule']}; baseline {_fmt(head['baseline'])}; "
           f"n={head['n']:,}). Graded on its own: it is not part of any verdict.")
    note, rows = _r4_deploy_html(r4)
    rows = [_r4_row(f"Session kind · {k}", c) for k, c in r4["by_kind"].items()] + rows
    heads = ("IgorLM per 100 reads", "Direct reads", "IgorLM calls")
    agents = [_r4_row(k, c) for k, c in r4["by_agent"].items()]
    refs = ", ".join(f"{k} {v:g}" for k, v in ref["per_100"].items())
    foot = (f"Reference {ref['date']} ({ref['source']}, {ref['window']}): {refs} per 100 "
            "reads. Agent types accrue from the briefing deploy on.")
    return ("<h2>Subagent uptake (R4)</h2>" + f'<p class="sub">{_esc(sub)}</p>' + note
            + _table(("Group",) + heads, rows)
            + (_table(("Agent type",) + heads, agents) if agents else "")
            + f'<p class="foot">{_esc(foot)}</p>')


def _html_intake(data):
    rows = [[_esc(k), _esc(f"{v['n']:,}"), _esc(f"{v['tokens']:,}"), _cell_pct(v["share"])]
            for k, v in data["intake"].items()]
    return "<h2>What entered Claude's context</h2>" + _table(
        ("Category", "Results", "Tokens", "Share"), rows) if rows else ""


def _html_errors(data):
    sigs = data["errors"]["signatures"]
    rows = [[_esc(t), _esc(f"{r['calls']:,}"), _cell_pct(r["err_rate"]),
             _esc(f"{r['no_result']:,}"), _esc((sigs.get(t) or [{}])[0].get("signature", ""))]
            for t, r in data["errors"]["per_tool"].items()]
    return "<h2>Failures</h2>" + _table(
        ("Tool", "Calls", "Error rate", "No result", "Top error"), rows) if rows else ""


def _html_footer(data):
    join, info = data["join"], data["index"]
    text = (f"Joined to the ledger: {_fmt(join.get('join_pct'))}% of calls "
            f"({join['by_method'].get('exact', 0):,} exact, {_fmt(join.get('exact_pct'))}% "
            f"of calls with a result; {join['by_method'].get('ts', 0):,} by time, "
            f"{_fmt(join.get('ts_pct'))}%); ledger rows matched "
            f"{_fmt(join.get('ledger_matched_pct'))}%; {join['err_unlogged']:,} errors with no "
            f"ledger row. Provisional: {info.get('provisional_calls', 0):,} calls in "
            f"{info.get('provisional_files', 0)} files still active.")
    warns = "".join(f"<li>{_esc(w)}</li>" for w in info.get("warnings") or [])
    return f'<p class="foot">{_esc(text)}</p>' + (f'<ul class="warn">{warns}</ul>' if warns else "")


def html_parts(data):
    """The Effectiveness section's HTML as named parts, in the section's order (the
    performance page places them in its own sections). A non-ok index gives only the title
    and its status note."""
    info = data.get("index") or {}
    if info.get("status") != "ok":
        return {"title": "<h2>Effectiveness</h2>",
                "status": f'<p class="sub">{_esc(_status_note(info))}</p>'}
    card = data["scorecard"]
    return {"title": "<h2>Effectiveness</h2>",
            "headline": f'<p class="sub">{_esc(data["headline"])}</p>',
            "verdicts": _html_verdicts(card), "scorecard": _html_scorecard(card),
            "break": _html_break(card), "ab": _html_ab(data),
            "gate_retune": _html_gate_retune(data), "footer_ab": _html_footer_ab(data),
            "confounder": f'<p class="foot">{_esc(data["confounder"])}</p>',
            "trend": _html_trend(data), "tools": _html_tools(data),
            "breakdowns": _html_breakdowns(data), "routing": _html_routing(data),
            "r4": _html_r4(data), "intake": _html_intake(data), "errors": _html_errors(data),
            "footer": _html_footer(data),
            "caveats": '<ul class="caveats">' + "".join(f"<li>{_esc(c)}</li>"
                                                        for c in data["caveats"]) + "</ul>"}


def html_section(data):
    """The Effectiveness section for the cost report's HTML: offline, escaped, and coloured
    only through that report's CSS roles (no new hues). The join of html_parts."""
    return "\n".join(p for p in html_parts(data).values() if p)


# ---- the background history scan (FR-17; run by the daemon's scheduler, U-8) -----------------
def due_for_scan(last_ts, now=None, interval=SCAN_INTERVAL_S):
    """True when no background scan ran within `interval` seconds of `now`, or the recorded
    one lies in the future (a clock that was set ahead must not switch protection off)."""
    now = time.time() if now is None else now
    return last_ts is None or now < last_ts or now - last_ts >= interval


def last_scan_time(index_path=None):
    """When the last background scan ran (epoch seconds), or None."""
    idx = sf.read_state(index_path_for(index_path), _SPEC)
    return idx.get("last_scan") if idx else None


def _record_status(path, out, now):
    """Keep the background scan's outcome where the views read it (FR-17)."""
    st = scan_status(path)
    failed = {k: v for k, v in out.items() if v.get("status") != "ok"}
    st.update(last_attempt=now, results=out,
              last_error="; ".join(f"{k}: {v.get('error') or v.get('status')}"
                                   for k, v in failed.items()) or None)
    if not failed:
        st["last_success"] = now
    try:
        sf.save_state(status_path(path), st, mode=STATE_MODE)
    except OSError:
        pass                                        # the views then show the index's own age
    return st


def _scan_cost(roots, usage_index_path):
    try:
        from igorlm import cost as _cost            # lazy: cost imports this module too
        _cost.update_usage_index(roots, usage_index_path)
        return {"status": "ok"}
    except Exception as e:                          # a failed scan must not kill its caller
        return {"status": "error", "error": f"{type(e).__name__}: {e}"}


def _scan_effectiveness(roots, path, ledger_path, stamp):
    state_dir = os.path.dirname(path)
    # hostpaths.writable: the system's own answer to "may this user create a file here"
    # (os.access reads only the read-only flag on Windows, which a directory does not obey)
    if os.path.isdir(state_dir) and hostpaths.writable(state_dir) is False:
        return {"status": "error", "error": f"state dir {state_dir} is not writable",
                "scan": {"bytes_read": 0, "files_read": 0}}
    try:
        _, info = update_index(roots, path, ledger_path, allow_cold=True, stamp=stamp)
    except Exception as e:
        return {"status": "error", "error": f"{type(e).__name__}: {e}", "scan": {}}
    out = {"status": info["status"], "warnings": info["warnings"], "scan": info["scan"]}
    if info["status"] != "ok":
        out["error"] = "; ".join(info["warnings"]) or info["status"]
    return out


def background_scan(roots=None, index_path=None, usage_index_path=None, ledger_path=None):
    """Incremental scans of both indexes (cost, then effectiveness), cold builds allowed, so
    history is kept before Claude Code deletes it. The effectiveness index is stamped only
    when the cost scan worked too, and the outcome is recorded (scan_status). Never raises.
    Returns {"cost": {...}, "effectiveness": {...}}, each with a status."""
    path, now = index_path_for(index_path, usage_index_path), time.time()
    out = {"cost": _scan_cost(roots, usage_index_path)}
    out["effectiveness"] = _scan_effectiveness(roots, path, ledger_path,
                                               stamp=out["cost"]["status"] == "ok")
    _record_status(path, out, now)
    return out


# ---- CLI ---------------------------------------------------------------------------------
_USAGE = ("usage: effectiveness.py [--json] [--days N | --all] [--build] [--no-scan] "
          "[--settle-s SECONDS]")


def _number(kind, text):
    value = kind(text)
    if value < 0:
        raise ValueError(text)
    return value


_FLAGS = {"--json": ("json", True), "--build": ("build", True), "--all": ("days", None),
          "--no-scan": ("scan", False)}
_VALUES = {"--days": ("days", int), "-d": ("days", int), "--settle-s": ("settle_s", float)}


def _parse(argv):
    """Options from argv, or None for a usage error (bad flag, bad or negative number)."""
    opts = {"days": 30, "json": False, "build": False, "scan": True, "settle_s": None}
    args = list(argv[1:])
    try:
        while args:
            a = args.pop(0)
            if a in _FLAGS:
                opts[_FLAGS[a][0]] = _FLAGS[a][1]
            elif a in _VALUES and args:
                key, kind = _VALUES[a]
                opts[key] = _number(kind, args.pop(0))
            else:
                return None
    except ValueError:
        return None
    opts["days"] = opts["days"] or None             # --days 0 means all time, like --all
    return opts


def colour_wanted(explicit, environ=None, isatty=False):
    """Colour only for a human: an explicit choice wins; NO_COLOR (no-color.org) turns it
    off; otherwise a terminal on stdout turns it on."""
    if explicit is not None:
        return bool(explicit)
    if (os.environ if environ is None else environ).get("NO_COLOR"):
        return False
    return bool(isatty)


def main(argv):
    """`igorlmctl effectiveness` / `python3 igorlm/effectiveness.py`. Exit code."""
    opts = _parse(argv)
    if opts is None:
        print(_USAGE, file=sys.stderr)
        return 2
    data = report_data(days=opts["days"], scan=opts["scan"], allow_cold=opts["build"],
                       settle_s=opts["settle_s"])
    if opts["json"]:
        print(json.dumps(data, indent=2, default=str))
    else:
        colour = colour_wanted(None, isatty=sys.stdout.isatty())
        print("\n".join(terminal_lines(data, width=100, colour=colour)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
