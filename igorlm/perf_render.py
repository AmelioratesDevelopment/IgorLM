"""The performance report's views: the page, the progress page, the terminal summary.

Presentation only (feature_performance_report, Task 5.3): performance.gather() computes,
this module renders. Every number the page builds itself is a figure made by fig(), which
names how it was obtained (FR-10): measured, estimate or inferred. The renderer refuses an
untagged figure, so a number cannot reach the page without its provenance: estimates show
"≈" and an "est." badge, with their basis on hover; inferred figures say so.

The page is self-contained (NFR-7): no network, every string escaped, cost.py's CSS roles,
palette and tooltip script reused by import, and the effectiveness and engine_mix
sub-renderers reused rather than copied. Stdlib only.
"""
import datetime as _dt
import html
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import cost  # noqa: E402
from igorlm import effectiveness as eff  # noqa: E402
from igorlm import engine_mix as em  # noqa: E402
from igorlm import favicon  # noqa: E402

PROVENANCE = ("measured", "estimate", "inferred")
WIDTH = 100
SECTION_TITLES = (("headline", "(a) Is IgorLM paying for itself?"),
                  ("claude-use", "(b) How Claude uses IgorLM"),
                  ("igorlm", "(c) How well IgorLM performs"),
                  ("overflow", "(d) Overflow to the second engine"),
                  ("coverage", "(e) Data coverage and caveats"))
CLAUDE_USE_PARTS = ("headline", "verdicts", "scorecard", "break", "ab", "confounder", "trend",
                    "breakdowns", "routing", "r4")
IGORLM_PARTS = ("tools", "intake", "errors")
LEGEND = ("≈ / est. = estimate (its basis on hover); inferred = derived from failed calls, "
          "blind while idle; every other figure is measured.")
_EXTRA_CSS = """
  .viz-root { --deemph: color-mix(in srgb, var(--text-secondary) 45%, var(--surface-1)); }
  section { margin-top: 40px; }
  h3 { font-size: 12px; font-weight: 600; color: var(--text-secondary); margin: 22px 0 8px; }
  .cols { display: grid; gap: 18px; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }
  .est { font-size: 10px; border: 1px solid var(--grid); border-radius: 4px; padding: 0 4px;
         margin-left: 4px; color: var(--text-secondary); }
  .run { background: var(--surface-2); border-radius: 10px; padding: 10px 14px; font-size: 13px; }
  details summary { cursor: pointer; color: var(--text-secondary); font-size: 12px;
                    margin-top: 8px; }
"""


# ---- figures (Task 3.3) --------------------------------------------------------------------
def fig(value, unit, prov, basis=None):
    """One figure with its provenance: {"value", "unit", "prov", "basis"}. `prov` must be
    measured, estimate or inferred; `basis` says how an estimate was made (shown on hover)."""
    if prov not in PROVENANCE:
        raise ValueError(f"figure provenance must be one of {PROVENANCE}, not {prov!r}")
    return {"value": value, "unit": unit, "prov": prov, "basis": basis}


def check_fig(f):
    """`f` when it is a figure with a valid provenance; ValueError otherwise (FR-10)."""
    if not isinstance(f, dict) or f.get("prov") not in PROVENANCE or "value" not in f:
        raise ValueError(f"untagged figure: {f!r}"[:200])
    return f


def fmt(f):
    """A figure's value as text, by unit; "—" for none (provenance is shown beside it)."""
    f, v = check_fig(f), f["value"]
    if v is None:
        return "—"
    unit = f["unit"]
    if unit == "usd":
        text = f"${v:,.2f}"
    elif unit == "%":
        text = f"{v:.1f}%"
    elif unit == "ms":
        text = f"{v / 1000:.1f} s"
    else:
        text = f"{v:,}"
    return text


def tfmt(f):
    """fmt() for the terminal, where there is no badge: "≈ <value> est." for an estimate."""
    text = fmt(f)
    return f"≈ {text} est." if f["prov"] == "estimate" and f["value"] is not None else text


def _e(x):
    return html.escape(str(x), quote=True)


def _badge(prov):
    return {"estimate": '<span class="est">≈ est.</span>',
            "inferred": '<span class="est">inferred</span>'}.get(prov, "")


def tile(label, f, note=""):
    """A KPI tile for one figure: data-prov always; an estimate's basis in data-tip."""
    f = check_fig(f)
    tip = f' data-tip="{_e(f["basis"])}"' if f.get("basis") else ""
    return (f'<div class="kpi" data-prov="{f["prov"]}"{tip}><div class="label">{_e(label)} '
            f'{_badge(f["prov"])}</div><div class="value">{_e(fmt(f))}</div>'
            f'<div class="note">{_e(note)}</div></div>')


def _table(heads, rows):
    head = "".join(f"<th>{_e(h)}</th>" for h in heads)
    body = "".join("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _error_box(part):
    return f'<ul class="warn"><li>could not be computed: {_e(part["error"])}</li></ul>'


def _failed(part):
    return isinstance(part, dict) and "error" in part


# ---- (a) the headline ------------------------------------------------------------------------
def _money_tiles(m):
    if _failed(m):
        return _error_box(m)
    share = fmt(m["share"]) if m["share"]["value"] is not None else "share not shown"
    tiles = [tile("Claude spend", m["spend"], f"rates as of {m['rates_asof']}"),
             tile("IgorLM offset", m["offset"], f"{share} of Claude spend"),
             tile("IgorLM's own cost", m["igorlm_usd"], "GPU energy"),
             tile("Net", m["net"], "offset minus IgorLM's cost"),
             tile("Tokens avoided (claim)", m["avoided"], "the ledger's claim"),
             tile("NET kept (A4, capped)", m["net_kept_pct"], "of the claim"),
             tile("IgorLM calls", m["calls"], f"{m['failed']['value']:,} failed")]
    return f'<h3>{_e(m["label"])}</h3><div class="kpis">{"".join(tiles)}</div>'


def _savings_tiles(sv):
    if _failed(sv):
        return "<h3>Savings windows</h3>" + _error_box(sv)
    names = (("today", "Today"), ("week", "Last 7 days"), ("all", "All time"))
    tiles = "".join(tile(f"{label}: tokens avoided", sv[k]["tokens"],
                         f"{sv[k]['calls']['value']:,} calls") for k, label in names)
    return f'<h3>Savings windows</h3><div class="kpis">{tiles}</div>'


def _months_html(months, billing):
    if _failed(months):
        return "<h3>Per month</h3>" + _error_box(months)
    label = "Avoided by IgorLM" if billing == "subscription" else "Saved by IgorLM"
    chart, legend = cost._html_months_chart(months, label)
    return ("<h3>Per month: actual spend plus what IgorLM avoided</h3>" + chart + legend
            + cost._html_month_table(months, label.replace(" by IgorLM", "")))


def _pre_note(pre):
    if not pre or _failed(pre):
        return ""
    return (f'<p class="foot">IgorLM calls before spend coverage ({_e(pre["first_day"])} to '
            f'{_e(pre["last_day"])}): {pre["calls"]:,} calls, {pre["tokens"]:,} tokens '
            f'{_badge("estimate")}, in no share.</p>')


def _headline(h):
    billing = (h["window"] if not _failed(h["window"]) else {}).get("billing", "subscription")
    return (f'<div class="cols"><div>{_money_tiles(h["window"])}</div>'
            f'<div>{_money_tiles(h["since"])}</div></div>' + _savings_tiles(h["savings"])
            + _months_html(h["months"], billing) + _pre_note(h["pre_coverage"]))


# ---- (b) Claude's use, (c) IgorLM ----------------------------------------------------------
def _eff_parts(data):
    """The effectiveness report's named parts (empty when it failed)."""
    use = data.get("claude_use") or {}
    if _failed(use):
        return {}
    parts = eff.html_parts(use["report"])
    if parts.get("verdicts"):          # graded by heuristic classifiers: measured (heuristic)
        parts["verdicts"] = parts["verdicts"].replace('<div class="kpi">',
                                                      '<div class="kpi" data-prov="measured">')
    return parts


def _claude_use(data, parts):
    if _failed(data["claude_use"]):
        return _error_box(data["claude_use"])
    sub = ('<p class="sub">Measured by heuristic classifiers over Claude\'s transcripts (the '
           '10-call window, path matching, the gate response window); their caveats are in (e).'
           '</p>')
    if "status" in parts:
        return sub + parts["status"]
    return sub + "\n".join(parts[k] for k in CLAUDE_USE_PARTS if parts.get(k))


def _per_tool(per):
    rows = [(t, fmt(v["calls"]), fmt(v["failed"]), fmt(v["fail_pct"]), fmt(v["p50_ms"]),
             fmt(v["p90_ms"]), fmt(v["claim"])) for t, v in sorted(per.items())]
    return ("<h3>Per tool (latency of ok calls)</h3>"
            + _table(("Tool", "Calls", "Failed", "Failure rate", "p50", "p90",
                      "Claim (est.)"), rows))


def _when(ts):
    return _dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else "—"


def _outages(outs):
    head = '<h3>Outage windows <span class="est">inferred</span> from failed calls</h3>'
    if not outs:
        return head + '<p class="sub">none in this window</p>'
    rows = [(_when(o["start"]), _when(o["end"]), _when(o["recovered_by"]), o["calls"],
             ", ".join(o["engines"]) or "?", o["signature"]) for o in outs]
    return head + _table(("Start", "Last failure", "Recovered by", "Failed calls", "Engine",
                          "Signature"), rows)


def _daily(days):
    """The daily failure rate as a strip of bars, with its legend and table view."""
    W, H = 940, 60
    col = W / max(1, len(days))
    bars = "".join(
        f'<rect x="{i * col + 1:.1f}" y="{H - (d["fail_pct"] or 0) / 100 * H:.2f}" '
        f'width="{max(1.0, col - 2):.1f}" height="{(d["fail_pct"] or 0) / 100 * H:.2f}" '
        f'fill="var(--series-2)" data-tip="{_e(d["day"])}: {d["failed"]} of {d["calls"]} '
        f'failed"/>' for i, d in enumerate(days) if d["calls"])
    rows = [(d["day"], d["calls"], d["failed"], "—" if d["fail_pct"] is None
             else f"{d['fail_pct']:.1f}%") for d in days if d["calls"]]
    return (f"<h3>Daily failure rate, last {len(days)} days</h3>"
            f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Daily failure rate">{bars}</svg>'
            '<div class="legend"><span><i style="background:var(--series-2)"></i>share of '
            "calls that failed (bar height: 0 to 100%)</span></div>"
            "<details><summary>Per day</summary>"
            + _table(("Day", "Calls", "Failed", "Failure rate"), rows) + "</details>")


def _quality(q):
    rows = [(t, v["n"], ", ".join(f"{k} {p:.1f}%" for k, p in v["shares"].items()) or "none")
            for t, v in q["flags"].items()]
    u, c = q["unverified"], q["cut_off"]
    lines = [f"Unverified citations: {_pct(u['pct'])} of {u['cited']:,} cited (since "
             f"{u['since'] or '—'})",
             f"Cut off at the token limit: {_pct(c['pct'])} of {c['n']:,} answers (since "
             f"{c['since'] or '—'})",
             f"Ungrounded answers (failed): {q['ungrounded']:,}"]
    return ("<h3>Answer quality (rows carrying each field; flags since "
            f"{_e(q['flags_since'] or '—')})</h3>"
            + _table(("Tool", "Answers", "Flag shares"), rows)
            + "".join(f'<p class="foot">{_e(x)}</p>' for x in lines))


def _pct(v):
    return "—" if v is None else f"{v:.1f}%"


def _igorlm(data, parts):
    m = data["igorlm"]
    if _failed(m):
        return _error_box(m)
    if m.get("note"):
        return f'<p class="sub">{_e(m["note"])}</p>'
    kinds = [(k, v["n"], v["top"]) for k, v in m["failures"].items()]
    return (_per_tool(m["per_tool"]) + _outages(m["outages"]) + _daily(m["daily"])
            + _quality(m["quality"]) + "<h3>Failures by kind</h3>"
            + _table(("Kind", "Calls", "Most frequent detail"), kinds)
            + "\n".join(parts[k] for k in IGORLM_PARTS if parts.get(k)))


# ---- (d) overflow, (e) coverage ------------------------------------------------------------
def _engines(data):
    report = (data.get("claude_use") or {}).get("report") or {}
    by = (report.get("engines") or {}).get("by_engine") or {}
    rows = [(k, v["rows"], v["failed"], _secs(v["p50_ms"]), _secs(v["p90_ms"]),
             v.get("fast_reasoned", "—")) for k, v in by.items()]
    if not rows:
        return ""
    return ("<h3>Latency per engine (ok calls)</h3>"
            + _table(("Engine", "Calls", "Failed", "p50", "p90", "Fast calls that reasoned"),
                     rows))


def _secs(ms):
    return "—" if ms is None else f"{ms / 1000:.1f} s"


def _overflow(data):
    o = data["overflow"]
    if _failed(o):
        return _error_box(o)
    if o["mix"] is None:
        return f'<p class="sub">{_e(o["note"])}</p>'
    notes = "".join(f"<li>{_e(n)}</li>" for n in o["notes"])
    return (em.html_section(o["mix"]) + _engines(data)
            + f'<ul class="caveats">{notes}</ul>')


def _src_transcripts(t):
    return ("Transcripts", t["coverage_from"] or "—", "today",
            f"{t['files']:,} files, {t['bytes'] / 1e6:,.0f} MB",
            f"retention {t['retention_days'] or 'none'} days; earliest partial day "
            f"{t['earliest_day'] or '—'}")


def _src_ledger(led):
    return ("Ledger", led["first_day"] or "—", "today", f"{led['rows']:,} rows", "")


def _src_usage(u):
    return ("Usage index", u["coverage_from"] or "—", "today", f"{u['days']:,} days",
            f"last full rebuild: {(u['rebuilt'] or {}).get('at') or 'never'}")


def _src_eff(e):
    bg = e["background"] or {}
    error = f"; last error: {bg['last_error']}" if bg.get("last_error") else ""
    return ("Effectiveness index", e["first_day"] or "—", e["last_day"] or "—",
            f"{e['days']:,} days, {e['live_files']:,} live files",
            f"last background scan: {_when(bg.get('last_success'))}{error}")


def _sources(c):
    """The sources table; a source that could not be read shows as an error box."""
    parts = ((c["transcripts"], _src_transcripts), (c["ledger"], _src_ledger),
             (c["usage_index"], _src_usage), (c["eff_index"], _src_eff))
    rows = [row(part) for part, row in parts if not _failed(part)]
    return (_table(("Source", "From", "To", "Volume", "Notes"), rows)
            + "".join(_error_box(part) for part, _ in parts if _failed(part)))


def _run_rows(run):
    rows = []
    for kind in ("usage", "effectiveness"):
        r = run.get(kind) or {}
        rows.append((kind, r.get("mode", "—"), r.get("reason") or "—", r.get("status", "—"),
                     f"{r.get('secs', 0):.1f} s", f"{r.get('files', 0):,}",
                     f"{(r.get('bytes') or 0) / 1e6:,.0f} MB"))
    return rows


def _lost(c):
    cov = _ok(c["transcripts"], {}).get("coverage_from")
    first = _ok(c["ledger"], {}).get("first_day")
    return [f"Claude spend before {cov or 'coverage'}: Claude Code had deleted those "
            "transcripts before the usage index was first built.",
            f"IgorLM calls from {first or '—'} to the day before {cov or 'coverage'}: they "
            "have no comparable spend and are in no share (the headline's footnote).",
            "Effectiveness history of transcripts deleted before that index was first built.",
            "Outages with no calls, and any time the daemon itself was down: nothing records "
            "uptime.",
            "On a full rebuild, days older than the retention horizon are kept from the "
            "previous index, never recomputed."]


def _ok(part, default):
    """A coverage part, or `default` when it failed (its error box shows elsewhere)."""
    return default if _failed(part) else part


def _coverage(data):
    c = data["coverage"]
    if _failed(c):
        return _error_box(c)
    fields, e = _ok(c["fields"], {}), _ok(c["eff_index"], {})
    skipped = (f"{e.get('unclassifiable', 0):,} transcript blocks could not be summarised "
               f"(first: {e.get('unclassifiable_first') or '—'}).")
    caveats = c["caveats"] if not _failed(c["caveats"]) else [c["caveats"]["error"]]
    return (_sources(c) + "<h3>Ledger fields, first day carried</h3>"
            + _table(("Field", "Since"), [(k, v or "never") for k, v in fields.items()])
            + "<h3>Recalculated on this run</h3>"
            + _table(("Index", "Mode", "Reason", "Status", "Time", "Files", "Read"),
                     _run_rows(data.get("run") or {}))
            + "<h3>What cannot be recovered</h3><ul>"
            + "".join(f"<li>{_e(x)}</li>" for x in _lost(c)) + "</ul>"
            + f'<p class="foot">{_e(skipped)}</p><p class="foot">{_e(LEGEND)}</p>'
            + '<ul class="caveats">' + "".join(f"<li>{_e(x)}</li>" for x in caveats) + "</ul>")


# ---- the page --------------------------------------------------------------------------------
def _run_parts(run):
    """What this run recalculated, per index, plus the peak memory: plain sentences."""
    parts = []
    for kind, name in (("usage", "Claude usage index"), ("effectiveness", "effectiveness index")):
        r = run.get(kind) or {}
        what = "full rebuild" if r.get("mode") == "full" else "caught up"
        why = f" ({r['reason']})" if r.get("reason") else ""
        parts.append(f"{name}: {what}{why}, {r.get('secs', 0):.1f} s, "
                     f"{r.get('files', 0):,} files / {(r.get('bytes') or 0) / 1e6:,.0f} MB read")
    parts.append(f"peak memory {run.get('peak_rss_mb', 0):,.0f} MB")
    return parts


def _run_strip(run):
    if not run:
        return ""
    return (f'<p class="run"><b>Recalculated on this run</b>: '
            f'{_e("; ".join(_run_parts(run)))}</p>')


def _warnings(data):
    run = data.get("run") or {}
    items = list(data.get("errors") or [])
    for kind in ("usage", "effectiveness"):
        items += (run.get(kind) or {}).get("warnings") or []
    if not items:
        return ""
    return '<ul class="warn">' + "".join(f"<li>{_e(w)}</li>" for w in items) + "</ul>"


def _section(sid, title, body):
    return f'<section id="{sid}"><h2>{_e(title)}</h2>\n{body}</section>\n'


def _window(days):
    return f"last {days} days" if days else "all time"


def page(data):
    """The whole report as one self-contained HTML page (sections a-e in order)."""
    parts = _eff_parts(data)
    bodies = {"headline": lambda: (_headline(data["headline"]) if not _failed(data["headline"])
                                   else _error_box(data["headline"])),
              "claude-use": lambda: _claude_use(data, parts),
              "igorlm": lambda: _igorlm(data, parts),
              "overflow": lambda: _overflow(data),
              "coverage": lambda: _coverage(data)}
    sections = "".join(_section(sid, title, _guarded(bodies[sid]))
                       for sid, title in SECTION_TITLES)
    sub = f"{_window(data.get('window_days'))} · generated {data.get('generated_at', '')}"
    return _shell("IgorLM performance", f'<p class="sub">{_e(sub)}</p>'
                  + _run_strip(data.get("run")) + _warnings(data) + sections)


def _guarded(fn):
    """A section's body, or an error box when rendering it failed (NFR-11)."""
    try:
        return fn()
    except Exception as e:                      # one section's renderer must not cost the page
        return _error_box({"error": f"{type(e).__name__}: {e}"})


def _shell(title, body, head_extra="", script=None):
    return (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"{head_extra}{favicon.link_tag()}<title>{_e(title)}</title>\n"
            f"<style>{cost.css()}{_EXTRA_CSS}</style>"
            f'</head>\n<body><div class="viz-root">\n<h1>{_e(title)}</h1>\n{body}'
            f'</div><div id="tip"></div>\n{cost._TIP_SCRIPT if script is None else script}'
            "</body></html>\n")


RELOAD_S = 2
_RELOAD_JS = ("<script>setTimeout(function () { location.reload(); }, %d);</script>"
              % (RELOAD_S * 1000 + 500))


def progress_page(steps, elapsed_s, eta_s=None, note=None):
    """The page the browser shows while the report runs (D-2): the steps, done / running /
    pending, the elapsed time and an ETA; it reloads itself every RELOAD_S seconds (meta
    refresh, a JS fallback, and words for when neither works)."""
    marks = {"done": "✓", "running": "…", "pending": "·"}
    items = "".join(f"<li>{marks.get(state, '·')} {_e(label)}</li>" for label, state in steps)
    eta = f" · about {eta_s:.0f} s in all" if eta_s else ""
    why = f" ({note})" if note else ""
    body = (f'<p class="sub">Recalculating{_e(why)}: {elapsed_s:.0f} s so far{_e(eta)}. This page '
            "turns into the report when it is ready; press F5 if it does not update.</p>"
            f"<ul>{items}</ul>")
    return _shell("IgorLM performance: working", body,
                  head_extra=f'<meta http-equiv="refresh" content="{RELOAD_S}">\n',
                  script=_RELOAD_JS)


def error_page(message, command):
    """The page left when the run failed: what failed and how to run it again."""
    body = (f'<ul class="warn"><li>The report could not be made: {_e(message)}</li></ul>'
            f'<p class="sub">Run it again in a terminal to see more: <code>{_e(command)}</code>'
            "</p>")
    return _shell("IgorLM performance: failed", body, script="")


# ---- the terminal (NFR-10) -------------------------------------------------------------------
class _Term:
    """Line building for the terminal: every line clipped to WIDTH visible columns BEFORE
    any colour is added; bold headings and dim notes only when colour is on."""

    def __init__(self, colour):
        self.on, self.lines = colour, []

    def add(self, text="", style=None):
        text = text if len(text) <= WIDTH else text[:WIDTH - 1] + "…"
        codes = {"head": "\x1b[1m", "dim": cost._DIM}
        self.lines.append(codes[style] + text + cost._RESET if self.on and style else text)

    def paint(self, text):
        hue = cost._ansi(cost.PALETTE["dark"][em.REMOTE_SLOT])
        return hue + text + cost._RESET if self.on else text

    def dim(self, text):
        return cost._DIM + text + cost._RESET if self.on else text


def _t_money(t, h):
    w, s = h["window"], h["since"]
    if _failed(w):
        t.add(f"  headline unavailable: {w['error']}")
        return
    since = "" if _failed(s) else f"   ({s['label']}: "
    t.add(f"  Claude spend        {tfmt(w['spend'])}"
          + (since + tfmt(s["spend"]) + ")" if since else ""))
    share = "" if w["share"]["value"] is None else f", {fmt(w['share'])} of spend"
    t.add(f"  IgorLM offset       {tfmt(w['offset'])}{share}"
          + (since + tfmt(s["offset"]) + ")" if since else ""))
    t.add(f"  IgorLM's own cost   {tfmt(w['igorlm_usd'])}   net {tfmt(w['net'])}")
    t.add(f"  Tokens avoided      {tfmt(w['avoided'])} claimed · NET kept "
          f"{tfmt(w['net_kept_pct'])} (A4)")
    sv = h["savings"]
    if _failed(sv):
        t.add(f"  Savings windows unavailable: {sv['error']}")
        return
    t.add("  Savings             " + " · ".join(
        f"{name} {tfmt(sv[k]['tokens'])} ({sv[k]['calls']['value']:,} calls)"
        for k, name in (("today", "today"), ("week", "7 days"), ("all", "all time"))))


def _t_use(t, data):
    use = data["claude_use"]
    if _failed(use):
        t.add(f"  unavailable: {use['error']}")
        return
    report = use["report"]
    card = report.get("scorecard") or {}
    if (report.get("index") or {}).get("status") != "ok" or not card:
        t.add(f"  unavailable: {eff._status_note(report.get('index') or {})}")
        return
    value = ((report.get("r4") or {}).get("headline") or {}).get("value")
    per_100 = "—" if value is None else f"{value:g}"
    t.add(f"  answer value {card['answer_value']['verdict']} · Claude routing "
          f"{card['routing']['verdict']} · R4 {per_100} IgorLM calls per 100 direct reads "
          "(heuristic classifiers)")


def _t_igorlm(t, m):
    if _failed(m) or m.get("note"):
        t.add("  " + (m.get("error") or m.get("note")))
        return
    t.add(f"  {'tool':16} {'calls':>8} {'failed':>8} {'p50':>8} {'p90':>8}")
    for tool, v in sorted(m["per_tool"].items(), key=lambda kv: -kv[1]["calls"]["value"]):
        t.add(f"  {tool[:16]:16} {fmt(v['calls']):>8} {fmt(v['fail_pct']):>8} "
              f"{fmt(v['p50_ms']):>8} {fmt(v['p90_ms']):>8}")
    outs = m["outages"]
    t.add(f"  Outage windows (inferred from failed calls): {len(outs) or 'none'}")
    for o in outs[-5:]:
        t.add(f"    {_when(o['start'])} to {_when(o['end'])[11:]}  {o['calls']:,} failed  "
              f"{', '.join(o['engines']) or '?'}  {o['signature']}", "dim")


def _t_overflow(t, o):
    if _failed(o):
        t.add(f"  unavailable: {o['error']}")
    elif o["mix"] is None:
        t.add(f"  {o['note']}")
    else:
        t.lines += em.terminal_lines(o["mix"], WIDTH, t.paint, t.dim)


def _t_coverage(t, c):
    if _failed(c):
        t.add(f"  unavailable: {c['error']}")
        return
    tr, led, e = c["transcripts"], c["ledger"], c["eff_index"]
    if not _failed(tr):
        t.add(f"  transcripts {tr['files']:,} files, {tr['bytes'] / 1e6:,.0f} MB; spend "
              f"coverage from {tr['coverage_from']}; retention {tr['retention_days']} days")
    if not _failed(led):
        t.add(f"  ledger {led['rows']:,} rows since {led['first_day'] or '—'}")
    if not _failed(e):
        t.add(f"  effectiveness index {e['first_day'] or '—'} to {e['last_day'] or '—'}, "
              f"{e['unclassifiable']:,} blocks skipped")


def terminal(data, colour=None):
    """The ≤ 100-column summary `igorlmctl performance` prints (works headless)."""
    t = _Term(cost._want_colour(colour))
    t.add(f"IgorLM performance — {_window(data.get('window_days'))} · generated "
          f"{data.get('generated_at', '')}", "head")
    for part in _run_parts(data["run"]) if data.get("run") else []:
        t.add("  " + part, "dim")
    for err in data.get("errors") or []:
        t.add(f"  warning: {err}")
    steps = (("(a) Is IgorLM paying for itself?", lambda: _t_money(t, data["headline"])
              if not _failed(data["headline"]) else t.add("  " + data["headline"]["error"])),
             ("(b) How Claude uses IgorLM", lambda: _t_use(t, data)),
             ("(c) How well IgorLM performs", lambda: _t_igorlm(t, data["igorlm"])),
             ("(d) Overflow to the second engine", lambda: _t_overflow(t, data["overflow"])),
             ("(e) Data coverage", lambda: _t_coverage(t, data["coverage"])))
    for title, render in steps:
        t.add()
        t.add(title, "head")
        try:
            render()
        except Exception as e:                  # one block's renderer must not cost the summary
            t.add(f"  unavailable: {type(e).__name__}: {e}")
    t.add()
    t.add("full detail: igorlmctl performance --html", "dim")
    return "\n".join(t.lines)
