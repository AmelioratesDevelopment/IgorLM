"""How often IgorLM overflows past its first engine: section (d) of the performance report.

Since #19 every ledger row names the engine(s) that served it (`engine`: engine names joined
by "+" in first-served order), since D-4 the routing `mode` it ran in, and since
feature_lmstudio_multi_engine Phase 3 the call's highest `rank` (FR-17: the served entry's
index in the saved model list). build() counts, for a window, by day and by month, how many
of the calls that reached an engine an engine other than `local` served (the two-colour
view: every engine but local is "remote"), plus a per-engine table and an overflow count.

It says "overflow" only where that is true. A row whose mode is `ordered:<spread>` (a saved
model list) overflowed when its `rank` is above 0 and the spread is not round-robin
(round-robin serves "by spread"). Every other row keeps the mode reading: in local-first
mode a remote engine serves a call only when local is busy or down; in any other mode it
serves by mode. A row's own valid mode wins. A mode-less row takes, after a save, the list's
`ordered:<spread>` from models.json's last change (mtime) on; older ones take the mode file's
mode from that file's mtime on, and anything earlier is "mode not recorded", so a save never
reclassifies history (H2-16).

Rows that name no configured engine (before #19, vision calls, report tools, a balancer that
was down, an engine no longer configured) are in no count. A single remote engine is named
by its optional `label` (D-5), else "remote engine"; several are "remote engines". Salvaged
from the parked feature_overflow_reporting (its design, minus the cost-report integration).
Stdlib only; never imports cost.
"""
import collections
import datetime as _dt
import html
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import backends  # noqa: E402
from igorlm import ledger_stats as ls  # noqa: E402
from igorlm import routing_mode  # noqa: E402

DAY_CAP = 60                     # the by-day views draw at most this many days
REMOTE_SLOT = 0                  # palette slot of the remote engines: --series-1; local is --deemph
GLYPHS = "▁▂▃▄▅▆▇█"              # a day's remote share in eighths, rounded up (absolute scale)
NAME_COLS = 24                   # the terminal clips a long label to this many columns
ONE_ENGINE = "One engine configured — nothing overflows"
NO_TAGS = "No call names the engine that served it yet"
LOCAL = "local"
ORDERED = "ordered:"             # a saved list's mode prefix: ordered:<spread>
BY_SPREAD = "round-robin"        # the spread whose rank is never overflow
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_Tag = collections.namedtuple("_Tag", "day ts served ok mode rank names")
_Config = collections.namedtuple("_Config", "remotes label known")
_Saved = collections.namedtuple("_Saved", "spread first mtime")


# ---- the data ------------------------------------------------------------------------------
def _rank(value):
    """A row's `rank` when it is a non-negative int, else None (an older daemon wrote none)."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 \
        else None


def _classify(row, known):
    """A tagged row as a _Tag, or None when it names no engine in `known`."""
    engine, day = row.get("engine"), ls.row_day(row)
    if not isinstance(engine, str) or day is None:
        return None
    names = tuple(dict.fromkeys(n for n in engine.split("+") if n in known))
    if not names:
        return None
    local, remote = LOCAL in names, any(n != LOCAL for n in names)
    served = "both" if remote and local else "remote" if remote else "local"
    return _Tag(day, ls.row_ts(row), served, row.get("ok", True) is not False, row.get("mode"),
                _rank(row.get("rank")), names)


def _engine_config():
    """_Config(number of engines other than local, the label of a single one or None, the
    engine names a row may name). Every engine is configured from effective(): the saved
    list's entries (disabled ones too: history may name them) plus backends.toml's engines
    (a fail-closed list must not hide the history of engines it no longer admits), or
    backends.toml's engines before a save. An unusable backends.toml leaves only the saved
    list's names (_stored_config)."""
    legacy = frozenset(backends.VALID_NAMES)
    try:
        eff = backends.effective()
        toml = backends.load() if eff.source == "saved" else []
    except (backends.ConfigError, OSError, ValueError):
        return _stored_config(legacy)
    engines = list(eff.engines)
    if eff.source == "saved":
        engines += [e["engine"] or {"name": e["name"]} for e in eff.selection["entries"]]
        engines += toml
    by_name = {}
    for e in engines:
        by_name.setdefault(e["name"], e)          # the first (live) dict of a name wins
    engines = list(by_name.values())
    remotes = [e for e in engines if e["name"] != LOCAL]
    label = remotes[0].get("label") if len(remotes) == 1 else None
    return _Config(len(remotes), label, legacy | {e["name"] for e in engines})


def _stored_config(legacy):
    """_engine_config() while backends.toml is unusable: a saved list's entry names (read
    without the TOML) stay countable, so a broken config hides no history; with no saved
    list nothing but the legacy names is configured (EC-04)."""
    if backends.selection_source() != "saved":
        return _Config(0, None, legacy)
    stored, _note = backends.stored_selection()
    names = {e["name"] for e in (stored or {}).get("entries", ())}
    remotes = [n for n in names if n != LOCAL]
    return _Config(len(remotes), None, legacy | names)


def _saved_list():
    """_Saved(spread, first enabled entry, models.json mtime) once a list is saved, else None.
    Read through effective()'s read-only stored half, which never reads backends.toml, so a
    broken TOML cannot hide a save from the attribution."""
    if backends.selection_source() != "saved":
        return None
    path = backends.models_path()
    try:
        mtime = os.stat(path).st_mtime
    except (OSError, TypeError):
        return None
    stored, _note = backends.stored_selection(path)
    if stored is None:
        return None
    first = next((e["name"] for e in stored["entries"] if e.get("enabled")), None)
    return _Saved(stored["spread"], first, mtime)


def _ordered_spread(mode):
    """The spread of a valid `ordered:<spread>` mode, else None."""
    if isinstance(mode, str) and mode.startswith(ORDERED) \
            and mode[len(ORDERED):] in backends.SPREADS:
        return mode[len(ORDERED):]
    return None


class _Modes:
    """The mode a row ran in: its own valid mode; else, after a save, the list's
    `ordered:<spread>` for rows from models.json's mtime on; else the mode file's mode for
    rows from that file's mtime on (every row when there is no file: the mode never
    changed); else "unrecorded". An unreadable or garbage mode file dates nothing (EC-05).
    `now` is the Routing mode tile: the saved list's spread (and `first` its first model)
    after a save, the mode file's mode before it."""

    def __init__(self):
        mode, note = routing_mode.read_mode()
        self.file_mode, self.note = (None, note) if note else (mode, None)
        try:
            self.file_mtime = (os.stat(routing_mode.STATE_FILE).st_mtime
                               if self.file_mode else None)
        except OSError:
            self.file_mtime = None
        self.saved = _saved_list()
        if self.saved:
            self.now, self.first = ORDERED + self.saved.spread, self.saved.first
            self.since = ls.local_day(self.saved.mtime)
            # self.note stays: a garbage mode file still leaves older rows "unrecorded".
        else:
            self.now, self.first = self.file_mode, None
            self.since = ls.local_day(self.file_mtime) if self.file_mtime else None

    def of(self, tag):
        if isinstance(tag.mode, str) and (tag.mode in routing_mode.MODES
                                          or _ordered_spread(tag.mode)):
            return tag.mode
        if self.saved and tag.ts >= self.saved.mtime:
            return self.now
        if self.file_mode and (self.file_mtime is None or tag.ts >= self.file_mtime):
            return self.file_mode
        return "unrecorded"

    def overflowed(self, tag):
        """FR-17: an ordered row with a `rank` overflowed when rank > 0 and its spread is not
        round-robin; every other row keeps the mode reading (local-first remote = overflow)."""
        mode = self.of(tag)
        spread = _ordered_spread(mode)
        if spread is not None:
            return tag.rank is not None and tag.rank > 0 and spread != BY_SPREAD
        return mode == "local-first" and tag.served != "local"


def _pct(part, whole):
    return round(part / whole * 100, 1) if whole else None


def _counts(tags):
    remote = [t for t in tags if t.served != "local"]
    return {"calls": len(tags), "remote": len(remote),
            "both": sum(1 for t in remote if t.served == "both"),
            "failed": sum(1 for t in remote if not t.ok),
            "share_pct": _pct(len(remote), len(tags))}


def _days(win, first, today):
    """[{day, calls, remote, both, failed, share_pct}] from `first` through today, capped at
    the last DAY_CAP days; (days, capped)."""
    first, last = _dt.date.fromisoformat(first), _dt.date.fromisoformat(today)
    capped = (last - first).days + 1 > DAY_CAP
    if capped:
        first = last - _dt.timedelta(days=DAY_CAP - 1)
    per = collections.defaultdict(list)
    for t in win:
        per[t.day].append(t)
    days = [(first + _dt.timedelta(days=i)).isoformat()
            for i in range(max(0, (last - first).days + 1))]
    return [dict(day=d, **_counts(per.get(d, []))) for d in days], capped


def _peak(days):
    """The drawn day the remote engine served the most calls (the latest on a tie)."""
    best = max((d for d in days if d["remote"]), key=lambda d: (d["remote"], d["day"]),
               default=None)
    if best is None:
        return None
    return {k: best[k] for k in ("day", "calls", "remote", "share_pct")}


def _months(tags, cov):
    """All-time month rows from the month tracking began; that month is partial unless
    tracking began on its 1st."""
    per = collections.defaultdict(list)
    for t in tags:
        per[t.day[:7]].append(t)
    return [dict(month=m, partial=m == cov[:7] and cov[8:] != "01", **_counts(per[m]))
            for m in sorted(per)]


def _shown(tags, configured):
    """Whether the section exists: a row names an engine, and either a remote engine is
    configured or a row names one anyway."""
    return bool(tags) and (configured or any(t.served != "local" for t in tags))


def build(rows, cutoff, today):
    """The section's data for rows on or after local day `cutoff` (None: all time) through
    `today` (ISO), or None when there is nothing to show: no row names an engine, or none
    names a remote one and no engine but local is configured (one engine: nothing
    overflows)."""
    config = _engine_config()
    tags = [t for t in (_classify(r, config.known) for r in rows) if t is not None]
    if not _shown(tags, config.remotes):
        return None
    modes, cov = _Modes(), min(t.day for t in tags)
    first = max(cutoff or cov, cov)                 # the window, or tracking when later
    win = [t for t in tags if t.day >= (cutoff or "")]
    days, capped = _days(win, first, today)
    over = [modes.overflowed(t) for t in win]       # aligned with win
    return dict(status="ok", error=None, label=config.label, remotes=config.remotes,
                coverage_from=cov, partial=first > (cutoff or ""), **_counts(win),
                by_mode=_by_mode(modes, win), overflow=sum(over),
                ordered=any(_ordered_spread(modes.of(t)) for t in win),
                engines=_per_engine(win, over), mode_now=modes.now, list_first=modes.first,
                mode_since=modes.since, mode_note=modes.note, days=days, days_capped=capped,
                peak=_peak(days), months=_months(tags, cov))


def _by_mode(modes, win):
    """{mode: remote-served calls} in the window."""
    return dict(collections.Counter(modes.of(t) for t in win if t.served != "local"))


def _per_engine(win, over):
    """[{name, calls, overflow, failed}] for every engine a window row names, busiest first
    (a call served by two engines counts on each). `over`: overflow flags aligned with win."""
    per = collections.defaultdict(lambda: {"calls": 0, "overflow": 0, "failed": 0})
    for t, overflowed in zip(win, over):
        for name in t.names:
            c = per[name]
            c["calls"] += 1
            c["overflow"] += overflowed
            c["failed"] += not t.ok
    return [dict(name=n, **c) for n, c in sorted(per.items(), key=lambda kv: (-kv[1]["calls"],
                                                                              kv[0]))]


def absent_note():
    """Section (d)'s one line when build() returned None (D-6)."""
    return NO_TAGS if _engine_config().remotes else ONE_ENGINE


# ---- words shared by the views ---------------------------------------------------------------
def display_name(mix):
    """The remote engines' name: a single one's label (control characters removed), else
    "remote engine", or "remote engines" when more than one engine but local is configured."""
    label = _CONTROL.sub("", mix.get("label") or "").strip()
    return label or ("remote engines" if mix.get("remotes", 1) > 1 else "remote engine")


def _served_by(mix):
    return display_name(mix) if mix.get("label") else f"the {display_name(mix)}"


def _list_view(mix):
    """Whether the overflow figure and the per-engine counts are shown: a window row ran on
    a saved model list, or more than two engines served."""
    return bool(mix.get("ordered")) or len(mix.get("engines") or ()) > 2


def qualifier(mix):
    """What the remote calls were: overflow (local-first), by mode, or mode not recorded."""
    by_mode, n = mix["by_mode"], mix["remote"]
    if not n:
        return f"no overflow ({mix['mode_now']})" if mix["mode_now"] == "local-first" \
            else f"none served by {_served_by(mix)}"
    if len(by_mode) == 1:
        mode = next(iter(by_mode))
        return _single(mode)
    order = sorted(by_mode, key=lambda m: (m != "local-first", m == "unrecorded", m))
    return " · ".join(_part(m, by_mode[m]) for m in order)


def _single(mode):
    if mode == "local-first":
        return "all overflow (local-first)"
    if mode == "unrecorded":
        return "mode not recorded"
    if _ordered_spread(mode):
        return f"all {_list_reading(mode)} ({mode})"
    return f"all by mode ({mode})" + (", not overflow" if mode == "remote-first" else "")


def _part(mode, n):
    if mode == "local-first":
        return f"{n:,} overflow (local-first)"
    if mode == "unrecorded":
        return f"{n:,} mode not recorded"
    if _ordered_spread(mode):
        return f"{n:,} {_list_reading(mode)} ({mode})"
    return f"{n:,} by mode ({mode})"


def _list_reading(mode):
    """How a saved list's remote calls read: by spread (round-robin) or by list order (the
    overflow among them is counted by rank, apart)."""
    return "by spread" if _ordered_spread(mode) == BY_SPREAD else "by list order"


def _idle(mix):
    return f"— no calls reached an engine in this window (tracked since {mix['coverage_from']})"


def notes(mix):
    """The section's reading notes (FR-10)."""
    name = display_name(mix)
    serves = "serve" if name == "remote engines" else "serves"
    out = [f"Overflow: in local-first mode {name} {serves} a call only when local is busy or "
           f"down; in any other mode {'they' if serves == 'serve' else 'it'} {serves} by mode, "
           "which is not overflow.",
           "A call's mode is the one its ledger row records; an older row takes the mode file's "
           "mode from the file's last change on, and anything earlier is \"mode not recorded\".",
           f"Shares are of calls that reached an engine (rows naming the engine that served "
           f"them, tracked since {mix['coverage_from']}); failed calls included.",
           f"A call that also ran on local (a retry or a refit) counts once, as served by {name}."]
    if _list_view(mix):
        out += ["With a saved model list (mode ordered:<spread>) a call is overflow when it was "
                "served past the list's first usable model (rank above 0) under fill-first or "
                "least-busy; under round-robin every model serves by spread, which is not "
                "overflow. A row written before the daemon recorded rank reads by mode.",
                "After a save, a row with no recorded mode takes the list's ordered:<spread> "
                "from models.json's last change on; older rows keep the mode file's reading.",
                "Per engine, a call served by two engines counts on each."]
    if mix["days_capped"]:
        out.append(f"The by-day views show the last {DAY_CAP} days.")
    return out


# ---- the terminal ----------------------------------------------------------------------------
def _glyph(day):
    if not day["calls"]:
        return "·"
    if not day["remote"]:
        return "_"
    return GLYPHS[max(1, math.ceil(day["remote"] / day["calls"] * 8)) - 1]


def _clip(text, width):
    return text if len(text) <= width else text[:width - 1] + "…"


def terminal_lines(mix, width, paint, dim):
    """The section as terminal lines, each at most `width` visible columns; paint() colours
    the by-day strip in the remote hue, dim() the legend."""
    name = _clip(display_name(mix), NAME_COLS)
    if not mix["calls"]:
        head = f"  {name}   {_idle(mix)}"
    else:
        head = (f"  {name}   {mix['remote']:,} of {mix['calls']:,} calls  "
                f"{mix['share_pct']:.1f}%  {qualifier(mix)}")
    lines = [_clip(head, width)]
    if mix["calls"] and _list_view(mix):
        lines += [_clip(x, width) for x in _list_lines(mix)]
    if mix["calls"]:
        lines += _strip_lines(mix, paint)
    lines += [_clip(x, width) for x in _month_lines(mix)]
    legend = (f"† tracking began {mix['coverage_from']} · " if any(
        m["partial"] for m in mix["months"]) else "") + "· = no calls · _ = calls, none remote"
    return lines + [dim(_clip("    " + legend, width))]


def _strip_lines(mix, paint):
    strip = "".join(_glyph(d) for d in mix["days"])
    label = (f"by day, last {DAY_CAP} days" if mix["days_capped"]
             else f"by day since {mix['days'][0]['day']}")
    out = [f"    {label}   {paint(strip)}"]
    p = mix["peak"]
    if p:
        out.append(f"    busiest {p['day']}: {p['remote']:,} of {p['calls']:,} "
                   f"({p['share_pct']:.0f}%)")
    n = mix["remote"]
    out.append(f"    {mix['both']:,} of the {n:,} also ran on local; "
               f"{mix['failed']:,} of the {n:,} failed")
    return out


def _list_lines(mix):
    """The overflow figure and the per-engine counts (FR-17)."""
    share = _pct(mix["overflow"], mix["calls"])
    per = " · ".join(f"{_CONTROL.sub('', e['name'])} {e['calls']:,}"
                     + (f" ({e['overflow']:,} overflow)" if e["overflow"] else "")
                     for e in mix["engines"])
    return [f"    overflow    {mix['overflow']:,} of {mix['calls']:,} calls ({share:.1f}%) "
            f"past the first engine", f"    per engine  {per}"]


def _month_lines(mix):
    out = []
    for i, m in enumerate(mix["months"]):
        lead = "    per month   " if i == 0 else " " * 16
        share = "—" if m["share_pct"] is None else f"{m['share_pct']:.1f}%"
        out.append(f"{lead}{m['month']}{'†' if m['partial'] else ' '}  {m['remote']:>9,} of "
                   f"{m['calls']:>9,}   {share}")
    return out


# ---- HTML ------------------------------------------------------------------------------------
def _e(x):
    return html.escape(str(x), quote=True)


def _tile(label, value, note):
    return (f'<div class="kpi" data-prov="measured"><div class="label">{_e(label)}</div>'
            f'<div class="value">{_e(value)}</div><div class="note">{_e(note)}</div></div>')


def _tiles(mix):
    out = [_tile(f"Served by {_served_by(mix)}",
                 f"{mix['remote']:,} of {mix['calls']:,} calls",
                 f"{mix['share_pct']:.1f}% of calls that reached an engine")]
    p = mix["peak"]
    if p:
        out.append(_tile("Busiest day", p["day"],
                         f"{p['remote']:,} of {p['calls']:,} ({p['share_pct']:.0f}%)"))
    if _list_view(mix):
        out.append(_tile("Overflow", f"{mix['overflow']:,} of {mix['calls']:,} calls",
                         "served past the first engine (rank above 0, or local-first remote)"))
    since = f"since {mix['mode_since']}" if mix["mode_since"] else (mix["mode_note"] or "")
    if mix.get("list_first"):
        since = f"first: {mix['list_first']}" + (f" · {since}" if since else "")
    out.append(_tile("Routing mode", mix["mode_now"] or "unknown", since))
    return f'<div class="kpis">{"".join(out)}</div>'


def _tip(d):
    tip = f"{d['day']}: remote {d['remote']:,} of {d['calls']:,} calls ({d['share_pct']:.0f}%)"
    if d["both"]:
        tip += f", {d['both']:,} also on local"
    if d["failed"]:
        tip += f", {d['failed']:,} failed"
    return tip


def _columns(mix):
    """One column per day with calls: remote at the bottom in the remote hue, local above it
    in --deemph, both on ONE absolute scale (px per call)."""
    W, H = 940, 120
    days = mix["days"]
    col = W / max(1, len(days))
    scale = H / max([d["calls"] for d in days] + [1])
    out = []
    for i, d in enumerate(days):
        if not d["calls"]:
            continue
        rh, lh = d["remote"] * scale, (d["calls"] - d["remote"]) * scale
        x, w = i * col + 1, max(1.0, col - 2)
        out.append(
            f'<g data-day="{d["day"]}" data-calls="{d["calls"]}" data-remote="{d["remote"]}" '
            f'data-remote-h="{rh:.2f}" data-local-h="{lh:.2f}" data-tip="{_e(_tip(d))}">'
            f'<rect data-engine="remote" x="{x:.1f}" y="{H - rh:.2f}" width="{w:.1f}" '
            f'height="{rh:.2f}" fill="var(--series-{REMOTE_SLOT + 1})"/>'
            f'<rect data-engine="local" x="{x:.1f}" y="{H - rh - lh:.2f}" width="{w:.1f}" '
            f'height="{lh:.2f}" fill="var(--deemph)"/></g>')
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Calls per day by engine">'
            f'{"".join(out)}</svg>')


def _rows_html(rows, key):
    def share(x):
        return "—" if x["share_pct"] is None else f"{x['share_pct']:.1f}%"
    return "".join(
        f'<tr><td>{_e(x[key])}{"†" if x.get("partial") else ""}</td><td>{x["calls"]:,}</td>'
        f'<td>{x["remote"]:,}</td><td>{share(x)}</td><td>{x["both"]:,}</td>'
        f'<td>{x["failed"]:,}</td></tr>' for x in rows)


def _table(rows, key, first):
    return (f'<table><thead><tr><th>{_e(first)}</th><th>Calls</th><th>Remote</th><th>Share</th>'
            f'<th>Also on local</th><th>Failed</th></tr></thead>'
            f'<tbody>{_rows_html(rows, key)}</tbody></table>')


def html_section(mix):
    """The section as self-contained HTML (inline SVG, no network), every string escaped."""
    name = display_name(mix)
    head = f"<h2>{_e(name[:1].upper() + name[1:])} &mdash; overflow</h2>"
    if not mix["calls"]:
        return head + f'<p class="sub">{_e(_idle(mix))}</p>' + _month_table(mix)
    legend = (f'<div class="legend"><span><i style="background:var(--series-{REMOTE_SLOT + 1})">'
              f'</i>{_e(name)}</span><span><i style="background:var(--deemph)"></i>local '
              f'engine</span><span>share = {_e(name)} ÷ calls that reached an engine</span></div>')
    per_day = [d for d in mix["days"] if d["calls"]]
    return (head + _tiles(mix) + f'<p class="sub">{_e(qualifier(mix))}</p>' + _columns(mix)
            + legend + "<details><summary>Per day</summary>"
            + _table(per_day, "day", "Day") + "</details>" + _engine_table(mix)
            + _month_table(mix))


def _engine_table(mix):
    """Calls, overflow and failures per engine, when the list view applies (FR-17)."""
    if not _list_view(mix):
        return ""
    body = "".join(f'<tr><td>{_e(e["name"])}</td><td>{e["calls"]:,}</td>'
                   f'<td>{e["overflow"]:,}</td><td>{e["failed"]:,}</td></tr>'
                   for e in mix["engines"])
    return ('<h3>By engine</h3><table><thead><tr><th>Engine</th><th>Calls</th>'
            f'<th>Overflow</th><th>Failed</th></tr></thead><tbody>{body}</tbody></table>')


def _month_table(mix):
    partial = any(m["partial"] for m in mix["months"])
    foot = (f'<p class="foot">† tracking began {_e(mix["coverage_from"])}</p>' if partial else "")
    return "<h3>By month</h3>" + _table(mix["months"], "month", "Month") + foot
