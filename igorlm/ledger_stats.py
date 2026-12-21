"""Pure aggregations over IgorLM's ledger rows (feature_performance_report, Task 3.1).

One home for the ledger figures the performance report shows and the savings windows that
used to exist in three copies that disagreed (D-7): the MCP `savings_report` tool, the
performance report and `igorlmctl savings` all count savings here now, failed calls excluded.

Every function takes rows (dicts as the server writes them) and returns JSON-serializable
data; only read_rows and main touch a file. Stdlib only: server.py (venv) and the
CLI (system python3) both import it.

Run: python3 igorlm/ledger_stats.py --savings   (what `igorlmctl savings` prints)
"""
import collections
import datetime as _dt
import errno
import json
import math
import os
import re
import sys

DEFAULT_LEDGER = "~/.local/state/igorlm/ledger.jsonl"
OUTAGE_GAP_S = 1800              # failures further apart than this are separate windows
OUTAGE_MIN_CALLS = 2             # one failed call is a blip, not an outage
PERF_SERIES_DAYS = 30            # the Performance tab's daily series (feature_dashboard FR-60)
# A failure of the connection class: the engine (or the balancer in front of it) was not
# there to answer. Matched, lowercased, against the row's kind and detail. INFERRED: the
# ledger records failed calls, not engine up/down transitions (open question Q-1).
_CONNECTION = ("refused", "remote end closed", "remotedisconnected", "unhealthy",
               "failed to load", "lm link", "cannot serve", "bad gateway", "urlopen error",
               "connection reset", "connection aborted")
_BACKEND = re.compile(r"backend (local|remote)\b")


def ledger_path(path=None):
    """The ledger: the argument, else IGORLM_LEDGER, else the default."""
    return os.path.expanduser(path or os.environ.get("IGORLM_LEDGER") or DEFAULT_LEDGER)


def read_rows(path):
    """Every parsed ledger row (a JSON object); blank and unparseable lines are skipped. A
    missing ledger is []; any other failure to read it (a directory, no permission) raises,
    so a report shows the error instead of zeros. A directory is named as one on every
    system (IsADirectoryError, Linux's own answer: opening one on Windows says "Permission
    denied", which sends the reader after the wrong fault)."""
    if not os.path.lexists(path):
        return []
    if os.path.isdir(path):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                r = json.loads(line) if line.strip() else None
            except ValueError:
                continue
            if isinstance(r, dict):
                rows.append(r)
    return rows


def _ok(row):
    return row.get("ok", True) is not False       # rows before 2026-08-31 have no "ok"


def row_ts(row):
    """The row's epoch seconds, or None for a missing, non-numeric or non-finite one."""
    ts = row.get("ts")
    if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts):
        return None
    return ts if 0 < ts < 1e11 else None


def local_day(ts):
    return _dt.date.fromtimestamp(ts).isoformat()


def row_day(row):
    """The row's local day (ISO), or None when its timestamp is unusable."""
    ts = row_ts(row)
    return local_day(ts) if ts is not None else None


def in_window(rows, first_day):
    """Rows on or after local day `first_day` (all rows when None)."""
    if first_day is None:
        return list(rows)
    return [r for r in rows if (row_day(r) or "") >= first_day]


def before(rows, first_day):
    """Rows dated before local day `first_day` (none when it is None)."""
    if first_day is None:
        return []
    return [r for r in rows if row_day(r) is not None and row_day(r) < first_day]


# ---- savings (D-7) -------------------------------------------------------------------------
def savings_windows(rows, now):
    """(today, week, alltime) as [calls, tokens]: today since local midnight, week a rolling
    7 days. Failed calls saved nothing and are left out; the token sums are signed (a call
    that returned more than it read counts against the total)."""
    lt = _dt.datetime.fromtimestamp(now)
    midnight = lt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    week_ago = now - 7 * 86400
    today, week, alltime = [0, 0], [0, 0], [0, 0]
    for r in rows:
        if not _ok(r):
            continue
        saved, ts = r.get("est_claude_tokens_avoided") or 0, row_ts(r) or 0
        for window, start in ((alltime, None), (week, week_ago), (today, midnight)):
            if start is None or ts >= start:
                window[0] += 1
                window[1] += saved
    return today, week, alltime


SERIES_DAYS = 14                  # Home's savings sparkline (feature_dashboard FR-42c, FR-43)


def savings_series(rows, now, days=SERIES_DAYS):
    """[{"day": "YYYY-MM-DD", "calls": int, "tokens": int}, ...]: the last `days` local days
    ending today, oldest first, a day with no call zero-filled. Counted as savings_windows()
    counts: failed calls are left out, the token sums are signed; a row with no usable
    timestamp has no day and is left out too."""
    today = _dt.date.fromtimestamp(now)
    order = [(today - _dt.timedelta(days=back)).isoformat() for back in range(days - 1, -1, -1)]
    totals = {day: [0, 0] for day in order}
    for r in rows:
        bucket = totals.get(row_day(r)) if _ok(r) else None
        if bucket is not None:
            saved = r.get("est_claude_tokens_avoided")
            bucket[0] += 1
            bucket[1] += int(saved) if isinstance(saved, (int, float)) and \
                math.isfinite(saved) else 0
    return [{"day": day, "calls": totals[day][0], "tokens": totals[day][1]} for day in order]


def savings_text(rows, now):
    """`igorlmctl savings`: the per-tool lines (every row, as before) and the windows."""
    per = {}
    for r in rows:
        t = per.setdefault(str(r.get("tool", "?")), [0, 0, 0])
        t[0] += 1
        t[1] += r.get("source_bytes") or 0
        t[2] += r.get("est_claude_tokens_avoided") or 0
    lines = [f"IgorLM ledger — {len(rows)} calls"]
    lines += [f"  {k:16} {v[0]:>5} calls  {v[1]/1e6:>8.2f} MB processed  "
              f"~{v[2]:>10,} Claude tokens avoided"
              for k, v in sorted(per.items(), key=lambda x: -x[1][2])]
    for name, (calls, tokens) in zip(("today", "last 7 days", "ALL-TIME"),
                                     savings_windows(rows, now)):
        lines.append(f"  {name:16} {calls:>5} calls  {'':>19} ~{tokens:>10,} tokens avoided")
    return "\n".join(lines)


# ---- per tool, latency -----------------------------------------------------------------------
def percentile(values, q):
    """The nearest-rank q-quantile of `values` (any order); None for none."""
    s = sorted(values)
    if not s:
        return None
    return s[max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))]


def _pct(part, whole, digits=1):
    return round(part / whole * 100, digits) if whole else None


def per_tool(rows):
    """{tool: {calls, failed, fail_pct, p50_ms, p90_ms, claim}}. Latency is over ok calls
    only (a fast failure must not make a tool look quick); claim sums ok calls' avoided."""
    out = {}
    for tool, group in _by(rows, lambda r: str(r.get("tool", "?"))).items():
        ok = [r for r in group if _ok(r)]
        ms = [r["ms"] for r in ok if isinstance(r.get("ms"), (int, float))]
        failed = len(group) - len(ok)
        out[tool] = {"calls": len(group), "failed": failed,
                     "fail_pct": _pct(failed, len(group)),
                     "p50_ms": percentile(ms, 0.5), "p90_ms": percentile(ms, 0.9),
                     "claim": sum(r.get("est_claude_tokens_avoided") or 0 for r in ok)}
    return out


def _by(rows, key):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return dict(groups)


def failures_by_kind(rows):
    """{kind: {"n", "top": the most frequent detail (first 120 chars)}} of failed rows."""
    out = {}
    for kind, group in _by([r for r in rows if not _ok(r)],
                           lambda r: str(r.get("kind") or "unknown")).items():
        top = collections.Counter(str(r.get("detail") or "")[:120] for r in group)
        out[kind] = {"n": len(group), "top": top.most_common(1)[0][0]}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["n"]))


# ---- outages (inferred) ----------------------------------------------------------------------
def _connection_failure(row):
    if _ok(row):
        return False
    text = f"{row.get('kind') or ''} {row.get('detail') or ''}".lower()
    return any(p in text for p in _CONNECTION)


def _engine_of(row):
    engine = row.get("engine")
    if isinstance(engine, str) and engine:
        return engine.split("+")[0]
    m = _BACKEND.search(str(row.get("detail") or ""))
    return m.group(1) if m else None


def _splits(row, window):
    """An ok call on the window's engine (any engine, when the window names none) ends it."""
    if not _ok(row) or window is None:
        return False
    if not window["engines"]:
        return True
    return _engine_of(row) in window["engines"]


def outages(rows, gap_s=OUTAGE_GAP_S):
    """Windows of connection-class failures: merged while at most `gap_s` apart and no ok
    call on the same engine came in between. [{start, end, recovered_by, calls, engines,
    signature}], oldest first; a run of fewer than OUTAGE_MIN_CALLS is not a window."""
    out, window = [], None
    for r in sorted((r for r in rows if row_ts(r) is not None), key=row_ts):
        window = _outage_step(window, r, out, gap_s)
    if window is not None:
        out.append(window)
    return [_finish(w) for w in out if w["calls"] >= OUTAGE_MIN_CALLS]


def _outage_step(window, row, out, gap_s):
    """One row of the walk: an ok call on the window's engine closes it (recovered); a
    connection failure extends it, or starts a new one after a gap. The open window."""
    if _splits(row, window):
        out.append(dict(window, recovered_by=row_ts(row)))
        return None
    if not _connection_failure(row):
        return window
    if window is not None and row_ts(row) - window["end"] > gap_s:
        out.append(window)
        window = None
    return _extend(window, row)


def _extend(window, row):
    w = window or {"start": row_ts(row), "end": row_ts(row), "recovered_by": None, "calls": 0,
                   "engines": [], "sigs": collections.Counter()}
    w["end"], w["calls"] = row_ts(row), w["calls"] + 1
    engine = _engine_of(row)
    if engine and engine not in w["engines"]:
        w["engines"].append(engine)
    w["sigs"][f"{row.get('kind') or 'unknown'}: {str(row.get('detail') or '')[:100]}"] += 1
    return w


def _finish(w):
    sigs = w.pop("sigs")
    return dict(w, engines=sorted(w["engines"]), signature=sigs.most_common(1)[0][0])


def last_days(days, today):
    """The last `days` local days through `today` (a date), ISO, oldest first: the one rule
    behind every daily series here."""
    first = today - _dt.timedelta(days=days - 1)
    return [(first + _dt.timedelta(days=i)).isoformat() for i in range(days)]


def _in_days(rows, days, today):
    """(day slots, [(row, its day)] for the rows dated on one of them)."""
    slots = last_days(days, today)
    wanted = set(slots)
    return slots, [(r, d) for r in rows if (d := row_day(r)) in wanted]


def daily_failure_rate(rows, days, today):
    """[{day, calls, failed, fail_pct}] for the last `days` local days through `today`."""
    slots, dated = _in_days(rows, days, today)
    per = {d: [0, 0] for d in slots}
    for r, d in dated:
        per[d][0] += 1
        per[d][1] += 0 if _ok(r) else 1
    return [{"day": d, "calls": c, "failed": f, "fail_pct": _pct(f, c)}
            for d, (c, f) in per.items()]


def per_tool_daily(rows, days, today):
    """{tool: [{day, calls, failed, claim}]} for the last `days` local days through `today`,
    oldest first and zero-filled, for every tool with a call in them. `claim` sums the ok
    calls' avoided tokens (signed), as per_tool does; `failed` counts the failed calls."""
    slots, dated = _in_days(rows, days, today)
    per = {}
    for r, d in dated:
        tool = per.setdefault(str(r.get("tool", "?")), {s: [0, 0, 0] for s in slots})
        tally = tool[d]
        tally[0] += 1
        if _ok(r):
            tally[2] += r.get("est_claude_tokens_avoided") or 0
        else:
            tally[1] += 1
    return {tool: [{"day": d, "calls": c, "failed": f, "claim": k}
                   for d, (c, f, k) in series.items()]
            for tool, series in sorted(per.items())}


def savings_daily(rows, days, today):
    """[{day, calls, tokens}] for the last `days` local days through `today`, oldest first and
    zero-filled: the savings_windows rule per day (ok calls only, signed token sums)."""
    slots, dated = _in_days(rows, days, today)
    per = {d: [0, 0] for d in slots}
    for r, d in dated:
        if _ok(r):
            per[d][0] += 1
            per[d][1] += r.get("est_claude_tokens_avoided") or 0
    return [{"day": d, "calls": c, "tokens": t} for d, (c, t) in per.items()]


# ---- answer quality ----------------------------------------------------------------------
def _flag_shares(rows):
    """{tool: {"n", "shares": {flag: % of that tool's answers carrying flags}}}."""
    flagged = [r for r in rows if isinstance(r.get("flags"), list)]
    out = {}
    for tool, group in sorted(_by(flagged, lambda r: str(r.get("tool", "?"))).items()):
        counts = collections.Counter(f for r in group for f in set(r["flags"])
                                     if isinstance(f, str))
        out[tool] = {"n": len(group),
                     "shares": {f: _pct(n, len(group)) for f, n in counts.most_common()}}
    return out


def _unverified(rows):
    ev = [r for r in rows if isinstance(r.get("ev_cited"), int)
          and isinstance(r.get("ev_unverified"), int)]
    cited, unverified = sum(r["ev_cited"] for r in ev), sum(r["ev_unverified"] for r in ev)
    return {"cited": cited, "unverified": unverified, "pct": _pct(unverified, cited),
            "since": field_since(rows, "ev_cited")}


def _cut_off(rows):
    fin = [r for r in rows if isinstance(r.get("finish_reason"), str)]
    length = sum(1 for r in fin if r["finish_reason"] == "length")
    return {"n": len(fin), "length": length, "pct": _pct(length, len(fin)),
            "since": field_since(rows, "finish_reason")}


def quality_signals(rows):
    """Answer-quality signals, each over the rows that CARRY its field (a row predating the
    field is left out, never counted as zero): flag shares per tool, the unverified-citation
    rate, the share cut off at the token limit (finish_reason "length"), and ungrounded
    answers (failed as UngroundedAnswer)."""
    return {"flags": _flag_shares(rows), "unverified": _unverified(rows),
            "cut_off": _cut_off(rows), "flags_since": field_since(rows, "flags"),
            "ungrounded": sum(1 for r in rows if r.get("kind") == "UngroundedAnswer")}


def field_since(rows, field):
    """The first local day of a row carrying `field` (a value that is not None); None when
    no row does. Tells the reader from when a figure built on that field can be read."""
    days = [row_day(r) for r in rows if r.get(field) is not None and row_ts(r) is not None]
    return min(days, default=None)


def comparable_days(coverage_from, today):
    """The window, in days through `today`, that starts at `coverage_from`: the days where
    BOTH Claude spend and the IgorLM offset exist (the "since coverage" column). None when
    coverage is unknown; never below one day."""
    if not coverage_from:
        return None
    return max(1, (today - _dt.date.fromisoformat(coverage_from)).days + 1)


def main(argv):
    """`igorlmctl savings`. Returns the exit code."""
    if argv[1:] != ["--savings"]:
        print("usage: ledger_stats.py --savings", file=sys.stderr)
        return 2
    path = ledger_path()
    if not os.path.exists(path):
        print("No IgorLM calls recorded yet.")
        return 0
    import time
    print(savings_text(read_rows(path), time.time()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
