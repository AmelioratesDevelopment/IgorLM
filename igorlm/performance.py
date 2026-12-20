"""The performance report: recalculate everything, then report it (feature_performance_report).

One run brings both transcript indexes up to date (D-1 Option A): each is caught up
incrementally, or rebuilt from scratch when it is damaged, when the code that computes it
changed since its last full rebuild (a source fingerprint recorded in the index), or when
`--full` forces it. Then every figure is recomputed from the indexes, the ledger and the
config, section by section, each in its own guard (NFR-11): a failure costs its own box,
never the report.

This module orchestrates. It owns no index format (cost.py and effectiveness.py do) and no
metric definition (cost, effectiveness, ledger_stats and engine_mix do).

Stdlib only; runs on system python3 as a script (`igorlmctl performance`), headless too.

`--html` also serves programs and timers (feature_headless_report_refresh): the file it writes
carries a stamp, `--max-age MIN` skips the rebuild when that file is young enough, one lock
(`PATH.lock`) lets only one run build at a time, a run that opens no browser never swaps a good
report for a progress or an error page, and the exit codes and stdout follow HELP below. The
gather() dict is written beside the report as JSON (data_path_for), and kept or replaced with
it: the dashboard's Performance cards read that file (feature_dashboard FR-60).
"""
import contextlib
import datetime as _dt
import hashlib
import json
import math
import os
import re
import sys
import time

# `igorlmctl performance` runs this file as a SCRIPT (sys.path[0] is igorlm/), so the
# package imports below need the repo root on the path (the same shim as cost.py).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import cost  # noqa: E402
from igorlm import effectiveness as eff  # noqa: E402
from igorlm import engine_mix as em  # noqa: E402
from igorlm import ledger_stats as ls  # noqa: E402
from igorlm import perf_progress as pp  # noqa: E402
from igorlm import perf_render as pr  # noqa: E402
from igorlm import statefile as sf  # noqa: E402
from igorlm import transcripts as tx  # noqa: E402
from igorlm.hostos import desktop as hostdesktop  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402

fig = pr.fig
DAILY_DAYS = 60
# Ledger fields whose first day the coverage section names: a figure built on one of them
# can be read only from that day on.
FIELDS = ("ok", "flags", "call_id", "finish_reason", "ev_cited", "engine", "reasoning_tokens",
          "mode")
OFFSET_BASIS = ("the ledger's avoided tokens × the re-read amplification measured on this host "
                "× the input rate; an upper bound (it assumes Claude would read every byte)")
CLAIM_BASIS = "the ledger's claim: Claude would have read every source byte itself"
GPU_BASIS = "IgorLM's GPU time × the power and price in pricing.toml"
A4_BASIS = "A4: the capped NET kept as a share of the ledger claim (effectiveness classifier)"
PERF_CAVEATS = (
    "Outage windows are inferred from failed calls: a period with no calls shows nothing, and "
    "a daemon that was down records no call at all.",
    "Transcript rows without a working directory (a Claude Code row shape seen since "
    "2026-10-16) repeat tool calls already counted; a relative path in one would not resolve.",
)


# ---- the rebuild policy (Task 2.4) ------------------------------------------------------
def full_rebuild_reason(probe, fingerprint, forced=False):
    """Why an index must be rebuilt from scratch, or None to catch it up incrementally.

    `probe` is statefile.probe_state's view of the index. "forced" (--full) wins; then any
    state but "ok" (missing, unreadable, corrupt, older/newer schema, other roots); then
    "code changed" when the index records no fingerprint or a different one."""
    if forced:
        return "forced"
    if probe["status"] != "ok":
        return probe["status"]
    if (probe.get("rebuilt") or {}).get("fingerprint") != fingerprint:
        return "code changed"
    return None


# ---- refresh (Task 3.2) -----------------------------------------------------------------
def peak_rss_mb():
    """This process's peak resident memory so far, in MB: the high-water mark the system
    keeps for it (hostprocs.status: VmHWM on Linux, the peak working set on Windows). 0.0
    when the system does not say, which the report prints as it prints a missing figure."""
    peak_kb = hostprocs.meminfo_kb(hostprocs.status(os.getpid())).get("VmHWM")
    return round(peak_kb / 1024, 1) if peak_kb else 0.0


def _entry(mode, reason, status, t0, stats, warnings):
    return {"mode": mode, "reason": reason, "status": status,
            "secs": round(time.monotonic() - t0, 2), "files": stats.get("files_read", 0),
            "bytes": stats.get("bytes_read", 0), "warnings": [w for w in warnings if w]}


def _refresh_usage(full):
    """The usage index: rebuilt when full_rebuild_reason says so, else caught up. A rebuild
    that is busy or refused falls back to the incremental pass. (run entry, scan)."""
    t0 = time.monotonic()
    path, roots = cost.DEFAULT_INDEX_PATH, list(cost.DEFAULT_ROOTS)
    probe = sf.probe_state(path, cost._INDEX_SPEC, roots)
    reason, failed = full_rebuild_reason(probe, cost.usage_fingerprint(), full), {}
    if reason:
        out = cost.rebuild_usage_index(roots, path, reason=reason)
        if out["scan"] is not None:
            return (_entry("full", reason, out["status"], t0, out["scan"]["stats"],
                           out["warnings"]), out["scan"])
        failed = out
    scan = cost._scan_index(roots, path)
    warnings = failed.get("warnings", []) + [scan["stats"].get("index_warning")]
    return (_entry("refresh", reason, failed.get("status", "ok"), t0, scan["stats"], warnings),
            scan)


def _refresh_eff(full):
    """The effectiveness index, by the same rule. Caught up without a cold build: a busy
    lock shows the figures last saved (status "busy"). (run entry, index or None)."""
    t0 = time.monotonic()
    path, roots = eff.index_path_for(None), eff._roots(None)
    probe = sf.probe_state(path, eff._SPEC, roots)
    reason, failed = full_rebuild_reason(probe, eff.code_fingerprint(), full), {}
    if reason:
        idx, info = eff.rebuild_index(roots, path, reason=reason)
        if idx is not None:
            return (_entry("full", reason, info["rebuild"], t0, info["scan"], info["warnings"]),
                    idx)
        failed = info
    idx, info = eff.update_index(roots, path, allow_cold=False)
    status = "busy" if info.get("busy") else failed.get("rebuild") or info["status"]
    warnings = failed.get("warnings", []) + info.get("warnings", [])
    return _entry("refresh", reason, status, t0, info.get("scan") or {}, warnings), idx


def _guarded(fn, full):
    t0 = time.monotonic()
    try:
        return fn(full)
    except Exception as e:                      # one index failing must not stop the other
        return _entry("refresh", None, "error", t0, {}, [f"{type(e).__name__}: {e}"]), None


def refresh(full=False, progress=None):
    """Bring both indexes up to date (D-1). Returns (run, usage scan or None, effectiveness
    index or None); `run` says per index which mode ran, why, its status, seconds, files
    and bytes read, and the process's peak RSS. progress(i, label) is told each step."""
    t0 = time.monotonic()
    _tell(progress, 2, "Claude usage index: catch up or rebuild")
    usage, scan = _guarded(_refresh_usage, full)
    _tell(progress, 3, "effectiveness index: catch up or rebuild")
    effr, idx = _guarded(_refresh_eff, full)
    return ({"usage": usage, "effectiveness": effr, "forced": bool(full),
             "secs": round(time.monotonic() - t0, 2), "peak_rss_mb": peak_rss_mb()},
            scan, idx)


def _tell(progress, step, label):
    if progress is not None:
        progress(step, label)


# ---- gather (Task 3.2) ---------------------------------------------------------------------
class _Ctx:
    """What the sections share, each computed once and only when asked for (the ledger is
    read once, NFR-12). A failed computation re-raises in every section that needs it."""

    def __init__(self, days, scan, eff_idx, errors):
        self.days, self.today, self.now = days, _dt.date.today(), time.time()
        self._scan, self.eff_idx, self.errors, self._memo = scan, eff_idx, errors, {}

    def memo(self, key, fn):
        if key not in self._memo:
            try:
                self._memo[key] = (True, fn())
            except Exception as e:              # kept, re-raised for each consumer
                self._memo[key] = (False, e)
        ok, value = self._memo[key]
        if not ok:
            raise value
        return value

    def part(self, name, fn):
        """fn(), or {"error": "<Type>: <message>"} recorded under `name` (NFR-11)."""
        try:
            return fn()
        except Exception as e:                  # any failure costs this part only
            msg = f"{type(e).__name__}: {e}"
            self.errors.append(f"{name}: {msg}")
            return {"error": msg}

    def scan(self):
        return self.memo("scan", lambda: self._scan or cost._scan_index())

    def rows(self):
        return self.memo("rows", lambda: ls.read_rows(ls.ledger_path()))

    def window_rows(self):
        return ls.in_window(self.rows(), cost._cutoff(self.days))

    def pricing(self):
        return self.memo("pricing", cost.load_pricing)

    def cost(self, days):
        return self.memo(("cost", days), lambda: cost.report_data(
            days=days, _scan=self.scan(), _pricing=self.pricing()))

    def eff(self, days):
        return self.memo(("eff", days), lambda: eff.report_data(days=days, allow_cold=False))

    def coverage_from(self):
        return self.scan()["idx"].get("coverage_from")


def _span(days):
    return f"last {days} days" if days else "all time"


def _money(ctx, days, label):
    """The headline's money tiles for one window, each figure with its provenance."""
    d = ctx.cost(days)
    a4 = (((d.get("effectiveness") or {}).get("scorecard") or {}).get("metrics") or {})
    led = d["ledger"]
    return {"label": label, "days": days, "billing": d["billing"],
            "rates_asof": d["rates_asof"], "partial": d["partial"],
            "spend": fig(d["claude_usd"], "usd", "measured",
                         f"Claude's own transcripts at API rates as of {d['rates_asof']}"),
            "offset": fig(d["offset_usd"], "usd", "estimate", OFFSET_BASIS),
            "share": fig(None if d["partial"] else d["offset_pct"], "%", "estimate",
                         "the offset as a share of Claude spend over the same days"),
            "igorlm_usd": fig(d["igorlm_usd"], "usd", "estimate", GPU_BASIS),
            "net": fig(d["net_usd"], "usd", "estimate", "the offset minus IgorLM's own cost"),
            "avoided": fig(led["avoided"], "tokens", "estimate", CLAIM_BASIS),
            "net_kept_pct": fig((a4.get("A4") or {}).get("value"), "%", "estimate", A4_BASIS),
            "calls": fig(led["calls"], "calls", "measured"),
            "failed": fig(led["failed"], "calls", "measured")}


def _since(ctx):
    cov = ctx.coverage_from()
    if not cov:
        return {"error": "no coverage start recorded in the usage index"}
    return _money(ctx, ls.comparable_days(cov, ctx.today), f"since {cov}")


def _savings(ctx):
    windows = ls.savings_windows(ctx.rows(), ctx.now)
    return {name: {"calls": fig(c, "calls", "measured"),
                   "tokens": fig(t, "tokens", "estimate", CLAIM_BASIS)}
            for name, (c, t) in zip(("today", "week", "all"), windows)}


def _pre_coverage(ctx):
    """Ledger calls from before spend coverage: in no share, tallied apart (FR-5)."""
    cov = ctx.coverage_from()
    rows = [r for r in ls.before(ctx.rows(), cov) if r.get("ok", True) is not False]
    if not rows:
        return None
    days = sorted(ls.row_day(r) for r in rows)
    return {"calls": len(rows), "tokens": sum(r.get("est_claude_tokens_avoided") or 0
                                               for r in rows),
            "first_day": days[0], "last_day": days[-1], "coverage_from": cov}


def _headline(ctx):
    return {"window": ctx.part("headline.window", lambda: _money(ctx, ctx.days,
                                                                 _span(ctx.days))),
            "since": ctx.part("headline.since", lambda: _since(ctx)),
            "savings": ctx.part("headline.savings", lambda: _savings(ctx)),
            "savings_daily": ctx.part("headline.savings_daily", lambda: ls.savings_daily(
                ctx.rows(), ls.PERF_SERIES_DAYS, ctx.today)),
            "pre_coverage": ctx.part("headline.pre_coverage", lambda: _pre_coverage(ctx)),
            "months": ctx.part("headline.months", lambda: cost.monthly(
                _scan=ctx.scan(), _pricing=ctx.pricing()))}


def _claude_use(ctx):
    """The effectiveness report, with the scorecard metrics' names and units beside it
    (effectiveness.LABELS and UNITS, {id: text}), so a reader of the JSON can name A1..R4."""
    return {"report": ctx.eff(ctx.days), "labels": dict(eff.LABELS), "units": dict(eff.UNITS)}


def _tool_figs(t):
    return {"calls": fig(t["calls"], "calls", "measured"),
            "failed": fig(t["failed"], "calls", "measured"),
            "fail_pct": fig(t["fail_pct"], "%", "measured"),
            "p50_ms": fig(t["p50_ms"], "ms", "measured"),
            "p90_ms": fig(t["p90_ms"], "ms", "measured"),
            "claim": fig(t["claim"], "tokens", "estimate", CLAIM_BASIS)}


def _igorlm(ctx):
    if not os.path.lexists(ls.ledger_path()):
        return {"note": "no ledger yet"}
    rows = ctx.window_rows()
    return {"per_tool": {k: _tool_figs(v) for k, v in ls.per_tool(rows).items()},
            "outages": [dict(w, prov="inferred") for w in ls.outages(rows)],
            "failures": ls.failures_by_kind(rows),
            "quality": ls.quality_signals(rows),
            "daily": ls.daily_failure_rate(ctx.rows(), DAILY_DAYS, ctx.today),
            "per_tool_daily": ls.per_tool_daily(ctx.rows(), ls.PERF_SERIES_DAYS, ctx.today),
            "intake": ctx.part("igorlm.intake",
                               lambda: ctx.eff(ctx.days).get("intake") or {})}


def _overflow(ctx):
    mix = em.build(iter(ctx.rows()), cost._cutoff(ctx.days), ctx.today.isoformat())
    if mix is None:
        return {"mix": None, "note": em.absent_note(), "notes": []}
    return {"mix": mix, "note": None, "notes": em.notes(mix)}


def _size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _transcripts(ctx):
    files = tx.discover(list(cost.DEFAULT_ROOTS))
    days = sorted(d for d in ctx.scan()["idx"]["buckets"] if d != "unknown")
    return {"roots": list(cost.DEFAULT_ROOTS), "files": len(files),
            "bytes": sum(_size(f.path) for f in files), "coverage_from": ctx.coverage_from(),
            "retention_days": cost._retention_days(), "earliest_day": days[0] if days else None}


def _ledger_cov(ctx):
    rows = ctx.rows()
    return {"path": ls.ledger_path(), "rows": len(rows), "first_day": ls.field_since(rows, "ts")}


def _usage_cov(ctx):
    idx = ctx.scan()["idx"]
    return {"path": cost.DEFAULT_INDEX_PATH, "rebuilt": idx.get("rebuilt"),
            "days": len([d for d in idx["buckets"] if d != "unknown"]),
            "coverage_from": idx.get("coverage_from")}


def _settled_days(table):
    return sorted(d for d in (table or {}) if d != "unknown")


def _live_files(idx):
    return sum(1 for e in (idx.get("files") or {}).values() if (e.get("eff") or {}).get("log"))


def _eff_cov(ctx):
    path = eff.index_path_for(None)
    idx = ctx.eff_idx or sf.read_state(path, eff._SPEC) or {}
    days, stats = _settled_days(idx.get("days")) or [None], idx.get("stats") or {}
    return {"path": path, "first_day": days[0], "last_day": days[-1],
            "days": len(_settled_days(idx.get("days"))), "live_files": _live_files(idx),
            "unclassifiable": stats.get("unclassifiable", 0),
            "unclassifiable_first": stats.get("unclassifiable_first"),
            "rebuilt": idx.get("rebuilt"), "background": eff.scan_status(path)}


def _caveats(ctx):
    """cost's and effectiveness' caveats plus this report's, de-duplicated, with the
    retention taken from the actual setting (effectiveness' text says 30 days)."""
    ret = cost._retention_days()
    kept = f"after {ret} days" if ret else "never (no deletion horizon is set)"
    out = []
    for c in (list(ctx.cost(ctx.days)["caveats"]) + list(ctx.eff(ctx.days)["caveats"])
              + list(PERF_CAVEATS)):
        c = c.replace("after 30 days", kept)
        if c not in out:
            out.append(c)
    return out


def _coverage(ctx):
    parts = (("transcripts", _transcripts), ("ledger", _ledger_cov), ("usage_index", _usage_cov),
             ("eff_index", _eff_cov), ("caveats", _caveats),
             ("fields", lambda c: {f: ls.field_since(c.rows(), f) for f in FIELDS}))
    return {name: ctx.part(f"coverage.{name}", lambda fn=fn: fn(ctx)) for name, fn in parts}


SECTIONS = (("headline", _headline), ("claude_use", _claude_use), ("igorlm", _igorlm),
            ("overflow", _overflow), ("coverage", _coverage))


def gather(days=30, run=None, scan=None, eff_idx=None):
    """Every figure of sections a-e for a `days` window (None: all time), JSON-serializable:
    {generated_at, window_days, run, headline, claude_use, igorlm, overflow, coverage,
    errors}. Each section and part is built in its own guard; `errors` lists what failed."""
    errors = []
    ctx = _Ctx(days, scan, eff_idx, errors)
    data = {"generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "window_days": days, "run": run or {}}
    for name, build in SECTIONS:
        data[name] = ctx.part(name, lambda build=build: build(ctx))
    data["errors"] = errors
    return data


# ---- the CLI (Task 3.4) --------------------------------------------------------------------
USAGE = ("usage: performance.py [--days N | --all] [--html [PATH]] [--json] [--full] "
         "[--no-open] [--color | --no-color] [--progress] [--max-age MIN] [--wait SEC]")
HELP = USAGE + """

--html writes the report atomically to PATH (default ~/.local/state/igorlm/performance-report.html)
and opens it unless --no-open is given or this is a headless host (ssh, or no display).
--max-age MIN   skip the rebuild when PATH is a report built for the same window by the same
                code and younger than MIN minutes (needs --html; not with --json or --full)
--wait SEC      how long to wait for another run's lock on PATH.lock (default 30; 0 tries once)
--html with --json writes the report and prints the JSON on stdout.
--html also writes the --json dict beside the report, atomically, as PATH with its extension
replaced by .json (performance-report.json by default); a run that keeps the old report keeps
the old data with it.

exit  meaning                                          stdout
0     the report at PATH is current: built or fresh    the absolute PATH (with --json: the JSON)
1     the run failed, or no section could be computed  nothing
2     usage error                                      nothing
3     busy: another run held PATH.lock past --wait     PATH if a stamped report exists (it may be
                                                       stale), else nothing
stderr gets one status line, `performance report: built|fresh|busy PATH (detail)`. A run that
opens no browser keeps a stamped report at PATH while it rebuilds; --progress prints the report
job's progress lines instead of the path."""
DEFAULT_WAIT_S = 30.0
_FLAGS = {"--all": ("days", None), "--json": ("json", True), "--full": ("full", True),
          "--no-open": ("open", False), "--no-color": ("colour", False),
          "--color": ("colour", True), "--progress": ("progress", True)}
_NUMBERS = {"--max-age": ("max_age", "minutes"), "--wait": ("wait", "seconds")}


def _number(flag, unit, args):
    """The value after `flag`: a finite number of `unit`, 0 or more (ValueError otherwise)."""
    try:
        value = float(args.pop(0)) if args else -1.0
    except ValueError:
        value = -1.0
    if not 0 <= value < math.inf:                   # also false for NaN
        raise ValueError(f"{flag} needs a number of {unit}, 0 or more")
    return value


def _days(args):
    """The window after --days: a number of days, None (all time) for 0."""
    days = int(args.pop(0)) if args else -1
    if days < 0:
        raise ValueError("--days needs a number of days, 0 for all time")
    return days or None


def _check(opts):
    """ValueError for a combination of options that has no meaning."""
    if opts["max_age"] is None:
        return
    if not opts["html"]:
        raise ValueError("--max-age needs --html")
    if opts["json"] or opts["full"]:
        raise ValueError("--max-age cannot be combined with --json or --full: a skipped run "
                         "computes no figures, and --full always rebuilds")


def _parse(argv):
    """The options, or ValueError for anything unknown or malformed."""
    opts = {"days": 30, "json": False, "html": False, "path": None, "full": False,
            "open": True, "colour": None, "progress": False, "max_age": None,
            "wait": DEFAULT_WAIT_S}
    args = list(argv[1:])
    while args:
        a = args.pop(0)
        if a in ("--days", "-d"):
            opts["days"] = _days(args)
        elif a == "--html":
            opts["html"] = True
            if args and not args[0].startswith("-"):
                opts["path"] = args.pop(0)
        elif a in _NUMBERS:
            opts[_NUMBERS[a][0]] = _number(a, _NUMBERS[a][1], args)
        elif a in _FLAGS:
            opts[_FLAGS[a][0]] = _FLAGS[a][1]
        else:
            raise ValueError(f"unknown option {a!r}")
    _check(opts)
    return opts


def _warn(data):
    if data["errors"]:
        print(f"warning: {len(data['errors'])} part(s) of the report could not be computed: "
              + "; ".join(data["errors"]), file=sys.stderr)


def _all_failed(data):
    return all("error" in (data.get(name) or {}) for name, _ in SECTIONS)


def main(argv):
    """`igorlmctl performance`: terminal summary, --json, or --html [PATH]. Exit 0 (with a
    warning on stderr when parts failed), 1 when no section could be computed, 2 on usage, and
    for --html 3 when another run holds the report's lock past --wait (HELP has the contract)."""
    if argv[1:2] in (["-h"], ["--help"]):
        print(HELP)
        return 0
    try:
        opts = _parse(argv)
    except ValueError as e:
        print(f"{USAGE}\n{e}", file=sys.stderr)
        return 2
    if opts["html"]:
        return _html_run(opts)
    run, scan, idx = refresh(opts["full"])
    data = gather(opts["days"], run, scan, idx)
    _warn(data)
    if opts["json"]:
        print(json.dumps(data, indent=2, default=str))
    else:
        print(pr.terminal(data, colour=opts["colour"]))
    return 1 if _all_failed(data) else 0


# ---- the page (Task 5.4) --------------------------------------------------------------------
DEFAULT_HTML = "~/.local/state/igorlm/performance-report.html"
STEPS = ("check the indexes", "Claude usage index: catch up or rebuild",
         "effectiveness index: catch up or rebuild", "ledger and config", "figures", "the page")
DEFAULT_REBUILD_S = {"usage": 7.0, "effectiveness": 31.0}     # measured 2026-10-19 (L-1)


def _eta(full):
    """(seconds, why) when a full rebuild will run: the last rebuild's time per index (the
    measured default when there is none); (None, None) for a catch-up."""
    secs, why = 0.0, []
    for kind, path, spec, fp in (
            ("usage", cost.DEFAULT_INDEX_PATH, cost._INDEX_SPEC, cost.usage_fingerprint),
            ("effectiveness", eff.index_path_for(None), eff._SPEC, eff.code_fingerprint)):
        probe = sf.probe_state(path, spec, list(cost.DEFAULT_ROOTS))
        reason = full_rebuild_reason(probe, fp(), full)
        if reason:
            secs += (probe.get("rebuilt") or {}).get("secs") or DEFAULT_REBUILD_S[kind]
            why.append(f"{kind}: full rebuild, {reason}")
    return (secs, "; ".join(why)) if why else (None, None)


# ---- the headless rule (feature_headless_report_refresh Task 1.1) -----------------------------
def no_desktop_reason(env: dict | None = None) -> str | None:
    """Why this process is not on the desktop (so no browser is opened), or None when it is.

    IGORLM_NO_OPEN=1 in `env` comes first: nothing may be opened, whatever the desktop
    (hostdesktop.switched_off; every test run sets it). Then, where the system itself knows
    whether this process has a desktop (Windows: its window station, hostdesktop.session),
    that is the answer and the variables of the environment rule are not read: they do not
    exist there, and reading them said "no display" on every Windows desktop. Where the
    system does not know (Linux), the environment decides: environment_desktop_reason()."""
    forbidden = hostdesktop.switched_off(env)
    if forbidden:
        return forbidden
    on_desktop = hostdesktop.session()
    if on_desktop is None:
        return environment_desktop_reason(env)
    return None if on_desktop else hostdesktop.NO_SESSION


def environment_desktop_reason(env: dict | None = None) -> str | None:
    """The desktop rule over the environment `env` alone (pure): why a process with these
    variables is not on the desktop, or None when it is.

    The same branches and words as `no_desktop_reason` in bin/igorlmctl, which `igorlmctl
    headless` exposes and the installer asks; tests pin the two against each other. An ssh
    session counts as headless unless it plainly sits inside a local graphical login (logind
    sets XDG_SESSION_TYPE to x11/wayland there, and "tty" for ssh) with a local display."""
    env = os.environ if env is None else env
    if not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        return "no display here (DISPLAY and WAYLAND_DISPLAY unset)"
    if not (env.get("SSH_CONNECTION") or env.get("SSH_TTY")):
        return None
    session = env.get("XDG_SESSION_TYPE", "")
    if session in ("x11", "wayland") and (env.get("WAYLAND_DISPLAY")
                                          or env.get("DISPLAY", "").startswith(":")):
        return None
    return (f"this is an ssh session (SSH_CONNECTION/SSH_TTY set, XDG_SESSION_TYPE="
            f"{session or 'unset'}), not the desktop — even with X forwarding a browser opened "
            "here is not on the desktop")


def _why_closed(opts: dict) -> str | None:
    """Why this run opens no browser, or None when it opens one. --no-open wins, then the
    headless rule."""
    return "--no-open" if not opts["open"] else no_desktop_reason(os.environ)


# ---- the stamp: what makes a file "a report" (Task 1.2) ----------------------------------------
STAMP_TAG = "igorlm-performance-report v1"
_STAMP = re.compile(r"<!-- " + STAMP_TAG + r" days=(\d+|all) code=([0-9a-f]{40}) -->")
_TAIL_BYTES = 512          # the stamp sits just before </body>, inside the last 512 bytes
CLOCK_SKEW_S = 60          # a file dated this far ahead is clock skew; further is not a report


def code_fingerprint() -> str:
    """sha1 of the usage and effectiveness fingerprints: it changes exactly when a code change
    makes both indexes rebuild, which is when an old report no longer matches the code."""
    return hashlib.sha1((cost.usage_fingerprint() + eff.code_fingerprint()).encode()).hexdigest()


def stamp_for(days: int | None, fingerprint: str) -> str:
    """The comment that marks a finished report: its window and the code that computed it."""
    return f"<!-- {STAMP_TAG} days={days or 'all'} code={fingerprint} -->"


def _with_stamp(page, stamp):
    head, sep, tail = page.rpartition("</body>")
    return f"{head}{stamp}\n{sep}{tail}" if sep else page + stamp + "\n"


def read_stamp(path: str) -> tuple[str, str] | None:
    """(days, code) from the stamp near the end of the file at `path`; None when the path is
    missing, unreadable or a directory, or the file is not a finished report (a progress page,
    an error page). Reads 512 bytes, no index."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - _TAIL_BYTES))
            tail = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    found = _STAMP.findall(tail)
    return found[-1] if found else None


def _stamped_age_s(path: str, now: float | None = None) -> float | None:
    """Seconds since the stamped report at `path` was written (0 for a clock-skewed few
    seconds ahead), or None when it is not a report or is dated far in the future."""
    if read_stamp(path) is None:
        return None
    try:
        age = (time.time() if now is None else now) - os.stat(path).st_mtime
    except OSError:
        return None
    return None if age < -CLOCK_SKEW_S else max(age, 0.0)


def report_age_s(path: str, days: int | None, fingerprint: str) -> float | None:
    """Like _stamped_age_s, but only for a report of this window (`days`, None for all time)
    computed by this code; any other stamp is a miss."""
    if read_stamp(path) != (str(days or "all"), fingerprint):
        return None
    return _stamped_age_s(path)


def _may_replace(path: str, unattended: bool) -> bool:
    """False only for an unattended run (no browser opens) facing a stamped report: that
    file is what a program is reading, and a progress page, an error page or an all-failed
    page must not take its place. A first run (nothing stamped there) writes as ever."""
    return not (unattended and read_stamp(path) is not None)


def data_path_for(path: str) -> str:
    """The data file written beside the report at `path`: its extension replaced by .json
    (performance-report.html -> performance-report.json), never `path` itself."""
    root, ext = os.path.splitext(path)
    return path + ".json" if ext.lower() == ".json" else root + ".json"


def _write_final(path: str, data: dict, unattended: bool, days: int | None,
                 fingerprint: str) -> bool:
    """Write the finished report and its data beside it (both atomically, the data first, so
    a reader that sees the new report finds its data), or neither when _final_page keeps what
    is at `path`. True when they were written. When the page cannot be written, the new data
    is removed again (OSError re-raised): new data never sits beside an old report."""
    page = _final_page(data, path, unattended, days, fingerprint)
    if page is None:
        return False
    data_file = data_path_for(path)
    sf.save_text(data_file, json.dumps(data, default=str))
    try:
        sf.save_text(path, page)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(data_file)
        raise
    return True


def _final_page(data: dict, path: str, unattended: bool, days: int | None,
                fingerprint: str) -> str | None:
    """The text to write as the finished report, or None to leave what is at `path`. A page
    with every section failed is never stamped, and in an unattended run never replaces a
    stamped report."""
    page = pr.page(data)
    if not _all_failed(data):
        return _with_stamp(page, stamp_for(days, fingerprint))
    return page if _may_replace(path, unattended) else None


# ---- the page (Task 5.4) --------------------------------------------------------------------
class _Progress:
    """The progress page at `path` (rewritten atomically per step, unless an unattended run
    would be hiding a stamped report) and, with --progress, one perf_progress line per step on
    stdout for the report job."""

    def __init__(self, path, lines, eta, unattended=False):
        self.path, self.lines, self.t0, self.eta = path, lines, time.monotonic(), eta
        self.unattended = unattended

    def step(self, i, label=None):
        steps = [(STEPS[k], "done" if k + 1 < i else "running" if k + 1 == i else "pending")
                 for k in range(len(STEPS))]
        if _may_replace(self.path, self.unattended):
            sf.save_text(self.path, pr.progress_page(steps, time.monotonic() - self.t0, *self.eta))
        if self.lines:
            print(pp.line(i, len(STEPS), label or STEPS[i - 1]), flush=True)


def _report(opts, progress, fingerprint):
    run, scan, idx = refresh(opts["full"], progress=progress.step)
    progress.step(4)
    data = gather(opts["days"], run, scan, idx)
    progress.step(6)
    _write_final(progress.path, data, progress.unattended, opts["days"], fingerprint)
    return data


def _status(kind, path, detail):
    """The one stderr line of a --html run: built, fresh or busy."""
    print(f"performance report: {kind} {path} ({detail})", file=sys.stderr)


def _say_path(path, opts):
    """stdout for a current report that was not rebuilt: the path, or the `done` progress line."""
    print(pp.done(path) if opts["progress"] else path, flush=True)


def _skip_if_fresh(path, opts, fingerprint):
    """True, after saying so, when --max-age is given and the report at `path` is a stamped one
    of this window and code that is younger than that."""
    limit = opts["max_age"]
    if limit is None:
        return False
    age = report_age_s(path, opts["days"], fingerprint)
    if age is None or age >= limit * 60:
        return False
    _status("fresh", path, f"{age / 60:.1f} min old, max-age {limit:g}")
    _say_path(path, opts)
    return True


@contextlib.contextmanager
def _run_lock(path, wait):
    """The whole-run lock: an exclusive flock on `<path>.lock` (statefile.state_lock, so the
    same flock and timeout as the index locks). Yields True when held, False when it is not
    (the directory is unusable, or another run held it for longer than `wait` seconds)."""
    with sf.state_lock(path, wait) as held:
        yield held


def _lock_problem(path):
    """Why `<path>.lock` cannot be opened the way statefile.state_lock opens it (for append),
    or None when it can, so a lock that failed was held by another run. Opening a flock'd file
    still works, so a held lock is never mistaken for a broken one."""
    lock = path + ".lock"
    try:
        with open(lock, "a"):
            return None
    except OSError as e:
        fix = ("remove it or chown it so this user can write it" if os.path.lexists(lock)
               else f"make {os.path.dirname(lock)} writable")
        return f"cannot lock {lock}: {e.strerror} ({fix})"


def _lock_failed(path, opts):
    """What a run that could not take the lock reports: exit 1 when the lock file cannot be
    opened at all (a root-owned file left by sudo, a directory in its place, an unwritable
    directory), exit 3 (busy) when another run has it. The service counts 3 as success, so a
    broken lock file must never look like busy."""
    problem = _lock_problem(path)
    if problem:
        return _failed_run(path, opts, problem, page=False)
    age = _stamped_age_s(path)
    last = f"last report is {age / 60:.0f} min old" if age is not None else "no report yet"
    _status("busy", path, f"another run holds {path}.lock; waited {opts['wait']:g} s; {last}")
    if age is not None:
        print(path, flush=True)
    if opts["progress"]:
        print(pp.error("another performance run is in progress"), flush=True)
    return 3


def _html_run(opts):
    """--html: skip when the report is fresh (--max-age); else take the run lock, then the
    progress page first (opened once, D-2), then the report atomically in its place; `done
    PATH` (or `error MSG` and an error page) for the report job. Exit 0, 1 when the run failed, no
    section could be computed or the lock file cannot be opened, 3 when another run held the
    lock past --wait."""
    path = os.path.abspath(os.path.expanduser(opts["path"] or DEFAULT_HTML))
    fingerprint = code_fingerprint()
    if _skip_if_fresh(path, opts, fingerprint):
        return 0
    with _run_lock(path, opts["wait"]) as held:
        if not held:
            return _lock_failed(path, opts)
        if _skip_if_fresh(path, opts, fingerprint):      # the run we waited for built it
            return 0
        return _build(path, opts, fingerprint)


def _build(path, opts, fingerprint):
    """The run itself, with the lock held."""
    closed = _why_closed(opts)                  # why no browser opens; None when one does
    unattended = closed is not None
    try:
        progress = _Progress(path, opts["progress"], _eta(opts["full"]), unattended)
        progress.step(1)
        if not unattended:
            cost.open_in_browser(path)
        data = _report(opts, progress, fingerprint)
    except Exception as e:                      # the page says what failed; so does stderr
        return _failed_run(path, opts, f"{type(e).__name__}: {e}", unattended)
    return _finish(path, opts, data, closed)


def _finish(path, opts, data, closed):
    """Output and exit code of a run that produced `data`."""
    _warn(data)
    failed = _all_failed(data)
    if opts["progress"]:
        print(f"performance report written to {path}" + ("" if closed is None else " (not opened)"))
        print(pp.done(path), flush=True)
    elif failed:
        print("performance report failed: no section could be computed", file=sys.stderr)
    elif opts["json"]:
        print(json.dumps(data, indent=2, default=str))
    else:
        print(path)
    if not failed:
        _status("built", path, "opened" if closed is None else f"not opened: {closed}")
    return 1 if failed else 0


def _failed_run(path, opts, msg, unattended=False, page=True):
    """Report a failure: stderr, the `error` progress line, and (unless `page` is False, or an
    unattended run would be hiding a stamped report) the error page. Exit 1."""
    print(f"performance report failed: {msg}", file=sys.stderr)
    if page and not _may_replace(path, unattended):
        print(f"performance report: kept the previous report at {path}", file=sys.stderr)
    elif page:
        try:
            sf.save_text(path, pr.error_page(msg, "igorlmctl performance --html"))
        except OSError as e:
            msg += f" (and the error page could not be written: {e})"
    if opts["progress"]:
        print(pp.error(msg), flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
