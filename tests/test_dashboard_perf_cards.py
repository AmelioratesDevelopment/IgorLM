#!/usr/bin/env python3
"""Static-source tests for the Performance tab as cards (feature_dashboard Phase 10, FR-61, and
the page half of NFR-60).

The house style of tests/test_dashboard_page.py: the shell (igorlm/settings_page.html) and the
Performance fragment (igorlm/settings_panels/performance.html) are read as text; the markup,
the CSS and the JS are checked on the source. Nothing is served and no browser is opened (the
NFR-40 screenshots are the visual check).

  * T-103 (FR-61) the cards: Money (spend, offset and net, with the stacked spend-and-offset
    bar), Savings (today, week, all and the 30-day sparkline), Tools (calls per tool as bars,
    fail % and p50/p90 as text), Reliability (failures by kind, the outages on a timeline
    strip), Engine mix (local versus remote as a stacked bar), Effectiveness (the scorecard
    metrics with their grades), Coverage (what the report covers, its caveats) and Full report
    (the existing sandboxed frame). Each card has an identity hue, is opened by its named
    "Details" link or a click, by a hash route (#performance/<card>, #performance/tools/<tool>),
    and Back, Esc or the browser's Back return to the cards (the shell's drill-down helper, the
    pattern of Home's FR-44). A part of the report that is {"error"} gets a card that says so;
    a 404 from the data route is the "No report data yet: press Refresh" state. Every chart is
    SVG built by the shell's script, labelled, and every detail chart has a table beside it
  * T-104 (FR-61) every figure that carries a provenance (prov: measured, estimate or inferred,
    and its basis) shows both in its drill-down: the detail views' figures table has a
    Provenance and a Basis column, and the outages table says how an outage was found
  * T-105 (NFR-60, the page half) the cards render from the JSON file only: the tab GETs the
    data route (no body, so never a POST), only when the report it shows was built at another
    time than the cards' data (so a finished Refresh reloads them and an idle poll does not),
    and nothing on the data path names the refresh route (U-5: only Refresh rebuilds)

MOCKING (RULE 5): none. Every check reads the shipped files.

Run: python3 tests/test_dashboard_perf_cards.py
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_dashboard_look import TILES, _fn, contrast, style_of, themes  # noqa: E402
from test_dashboard_page import SHELL, Doc, _read, fragment, markup_of, script_of  # noqa: E402

DATA_API = "/settings/api/performance/data"
NO_DATA = "No report data yet: press Refresh."
# card id -> (its drill, the S.viz helper its compact chart uses, or None for the frame's card)
CARDS = {"perf-money": ("money", "stack"), "perf-savings": ("savings", "spark"),
         "perf-tools": ("tools", "bar"), "perf-reliability": ("reliability", "strip"),
         "perf-mix": ("mix", "stack"), "perf-effect": ("effectiveness", "ring"),
         "perf-coverage": ("coverage", "bar"), "perf-full": ("report", None)}
# drill -> the card builder and the detail builder the fragment names for it
BUILDERS = {"money": ("moneyCard", "moneyDetail"), "savings": ("savingsCard", "savingsDetail"),
            "tools": ("toolsCard", "toolsDetail"),
            "reliability": ("reliabilityCard", "reliabilityDetail"),
            "mix": ("mixCard", "mixDetail"), "effectiveness": ("effectCard", "effectDetail"),
            "coverage": ("coverageCard", "coverageDetail"), "report": ("reportCard", "reportDetail")}
# the details whose part of the report carries figures ({value, unit, prov, basis})
FIG_DETAILS = ("moneyDetail", "savingsDetail", "toolDetail")
BACKEND = [os.path.join(os.path.dirname(SHELL), name) for name in (
    "performance.py", "engine_mix.py", "ledger_stats.py", "effectiveness.py", "cost.py")]
# Keys the fragment reads, each of which the report's producers must write (as a "key" literal
# or a key= keyword): the page's half of the data contract (the quality gate's M7).
CONTRACT = ("generated_at", "window_days", "headline", "savings", "savings_daily", "months",
            "window", "since", "spend", "offset", "share", "igorlm_usd", "net", "avoided",
            "net_kept_pct", "billing", "rates_asof", "partial", "per_tool", "per_tool_daily",
            "outages", "failures", "daily", "quality", "fail_pct", "p50_ms", "p90_ms", "claim",
            "recovered_by", "signature", "prov", "basis", "top", "unverified", "cut_off",
            "ungrounded", "flags_since", "mix", "note", "share_pct", "remote", "both",
            "coverage_from", "peak", "mode_now", "mode_note", "overflow", "days", "claude_usd",
            "offset_usd", "net_usd", "transcripts", "ledger", "usage_index", "eff_index",
            "caveats", "fields", "first_day", "retention_days", "earliest_day", "scorecard",
            "metrics", "grade", "rule", "baseline", "trend", "verdict", "answer_value", "routing",
            "a5", "errors", "labels", "units")


def perf_src():
    return script_of(fragment("performance"))


def perf_doc():
    return Doc(markup_of(fragment("performance")))


def shell_src():
    return script_of(_read(SHELL))


# ---- T-103 (FR-61): the cards --------------------------------------------------------------
def t103_every_card_has_a_tile_a_named_details_link_and_a_body():
    doc = perf_doc()
    _t, grid, _anc = doc.by_id("perf-grid")
    assert "cards" in grid.get("class", "").split(), grid
    for ident, (drill, _chart) in CARDS.items():
        tag, a, anc = doc.by_id(ident)
        assert tag == "article" and "card" in a.get("class", "").split(), (ident, a)
        assert any(x.get("id") == "perf-grid" for x in anc), (ident, "in the card grid")
        assert a.get("data-tile") in TILES and a.get("data-drill") == drill, (ident, a)
        assert "tabindex" not in a, (ident, "the link, not the article, is the tab stop")
        title = a.get("aria-labelledby")
        assert title and doc.by_id(title)[0] == "h3", (ident, title)
        links = [x for t, x, anc2 in doc.elements if t == "a" and "drill-link" in
                 x.get("class", "") and any(y.get("id") == ident for y in anc2)]
        assert len(links) == 1 and links[0].get("href") == "#performance/" + drill, (ident, links)
        assert links[0].get("aria-label"), (ident, "the link names its card")
        assert doc.by_id(ident + "-body"), (ident, "the slot the script fills")


def t103_the_detail_view_and_the_full_report_inside_it():
    doc = perf_doc()
    tag, a, _anc = doc.by_id("perf-detail")
    assert "hidden" in a, "the cards show first"
    tag, a, _anc = doc.by_id("perf-detail-back")
    assert tag == "button" and a.get("type") == "button", a
    tag, a, _anc = doc.by_id("perf-detail-title")
    assert tag == "h3" and a.get("tabindex") == "-1", "focus moves to the detail's title"
    doc.by_id("perf-detail-body")
    tag, a, anc = doc.by_id("perf-report-view")
    assert "hidden" in a and any(x.get("id") == "perf-detail" for x in anc), a
    for inner in ("perf-frame", "perf-fallback"):
        _t, _a, anc = doc.by_id(inner)
        assert any(x.get("id") == "perf-report-view" for x in anc), (inner, "the frame's view")
    for outer in ("perf-toolbar", "perf-error", "perf-msg"):
        _t, _a, anc = doc.by_id(outer)
        assert not any(x.get("id") in ("perf-cards", "perf-detail") for x in anc), outer


def t103_the_cards_and_details_are_built_per_drill():
    src = perf_src()
    cards = re.search(r"CARDS = \{(.*?)\};", src, re.S)
    details = re.search(r"DETAILS = \{(.*?)\};", src, re.S)
    assert cards and details, "one map of card builders and one of detail builders"
    for drill, (card, detail) in BUILDERS.items():
        assert re.search(r"\b" + drill + r": " + card + r"\b", cards.group(1)), (drill, card)
        assert re.search(r"\b" + drill + r": " + detail + r"\b", details.group(1)), (drill, detail)
        _fn(src, card)
        _fn(src, detail)
    for ident, (drill, chart) in CARDS.items():
        if chart:
            body = _fn(src, BUILDERS[drill][0])
            assert "S.viz." + chart + "(" in body, (ident, chart)


def t103_card_charts_say_their_numbers_as_text_too():
    src = perf_src()
    money = _fn(src, "moneyCard") + _fn(src, "moneyLegend")
    assert "moneyLegend(body, w)" in _fn(src, "moneyCard"), "the bar's parts in words"
    for part in ("spend", "offset", "net"):
        assert "w." + part in money, (part, "Money shows spend, offset and net")
    savings = _fn(src, "savingsCard")
    assert "SPANS.map(" in savings, "today, week and all, each in words"
    spans = re.search(r"SPANS = \[(.*?)\];", src, re.S).group(1)
    for span in ("today", "week", "all"):
        assert '["' + span + '", ' in spans, span
    assert "savings_daily" in savings, "the 30-day sparkline"
    tools = _fn(src, "toolsCard")
    for fig in ("calls", "fail_pct", "p50_ms", "p90_ms"):
        assert "." + fig in tools, fig
    rel = _fn(src, "reliabilityCard")
    assert "failures" in rel and "outages" in rel, rel
    mix = _fn(src, "mixCard")
    assert "mixCounts(mix)" in mix and "share_pct" in mix and "mixLegend(" in mix, mix
    counts = _fn(src, "mixCounts")
    assert "local:" in counts and "remote:" in counts, "local versus remote"
    eff = _fn(src, "effectCard")
    assert "scorecard" in eff and "metrics" in eff and "grade" in eff, eff
    cov = _fn(src, "coverageCard")
    assert "caveats" in cov and "transcripts" in cov and "ledger" in cov, cov


def t103_a_failed_part_gets_a_card_that_says_so():
    src = perf_src()
    unavailable = _fn(src, "unavailable")
    assert "part.error" in unavailable and "part.note" in unavailable, unavailable
    for drill, (card, _detail) in BUILDERS.items():
        if drill != "report":
            body = _fn(src, card)
            if "mixOf(body, d)" in body:
                body = _fn(src, "mixOf")
            assert "unavailable(" in body, (card, "a {\"error\"} part says so")
    rows = _fn(src, "rowsOf")
    assert "part.error" in rows and "saySection(" in rows, "a list part that failed says so"
    cov = _fn(src, "coverageCard")
    assert "unavailable(c.transcripts)" in cov and "unavailable(c.ledger)" in cov, \
        "M3: a failed coverage sub-part is not shown as zeros"
    assert "unavailable(part)" in _fn(src, "coverageBlock")
    fill = _fn(src, "fillCard")
    assert "S.clear(" in fill, fill
    say = _fn(src, "saySection")
    assert '"msg err"' in say, "a failed part reads as an error, in words"


def t103_no_data_yet_is_its_own_state():
    """A 404 hides the data cards and says so; the Full report card stays (FR-61: the stamped
    report stays reachable when no JSON is beside it, as after an update: the gate's H2)."""
    doc = perf_doc()
    tag, a, anc = doc.by_id("perf-nodata")
    assert "hidden" in a and any(x.get("id") == "perf-cards" for x in anc), a
    for ident, (drill, _chart) in CARDS.items():
        _t, a, _anc = doc.by_id(ident)
        assert ("data-needs-data" in a) == (drill != "report"), (ident, a)
    src = perf_src()
    assert 'NO_DATA = "' + NO_DATA + '"' in src
    load = _fn(src, "loadData")
    assert "r.status === 404" in load and "renderNoData()" in load, load
    assert "stamp !== dataFor" in load, "a read for an older stamp never renders"
    none = _fn(src, "renderNoData")
    assert "showDataCards(false)" in none and '$("perf-nodata")' in none, none
    assert 'fillCard($("perf-full"), null)' in none, "Full report keeps its card"
    assert "perf-grid" not in none, "the grid, with Full report in it, stays"
    assert "[data-needs-data]" in _fn(src, "showDataCards")


def t103_routes_open_details_through_the_shells_drill_down():
    src = perf_src()
    assert re.search(r'S\.panels\.register\("performance", \{[^}]*route: drills\.route', src)
    assert re.search(r'drills = S\.drilldown\(\{\s*panel: "performance"', src), src
    for key, ident in (("cards", "perf-cards"), ("detail", "perf-detail"),
                       ("title", "perf-detail-title"), ("body", "perf-detail-body"),
                       ("back", "perf-detail-back")):
        assert re.search(key + r': "' + ident + '"', src), key
    title = _fn(src, "titleOf")
    assert '"tools/"' in title and "toolOf(sub)" in title, "#performance/tools/<tool>"
    tool = _fn(src, "toolOf")
    assert "decodeURIComponent" in tool and "catch" in tool, "a malformed escape is no crash"
    assert "toolLink(name)" in _fn(src, "toolsDetail"), "each tool opens its view"
    assert '"#performance/tools/" + encodeURIComponent(' in _fn(src, "toolLink")
    detail = _fn(src, "renderDetail")
    assert "DETAILS[" in detail and "toolDetail(" in detail, detail
    assert "drills.refresh()" in _fn(src, "renderCards"), "an open detail follows new data"


def t103_the_shells_drill_down_helper():
    """FR-44's pattern, shared: a click on a card (not on a control inside it, not the end of a
    text selection) or its link opens the detail by hash; Back and Esc return (Esc not while a
    dialog is open); history.back() only after an open from the cards on this page; the title
    takes focus, and focus goes back to the card's link."""
    src = shell_src()
    body = _fn(src, "drilldown")
    assert 'INTERACTIVE = "a, button, input, select, textarea, summary, dialog"' in src
    for want in ("closest(INTERACTIVE)", "window.getSelection()", '"Escape"', "dialog[open]",
                 "history.back()", "location.replace(", ".focus()",
                 "a.drill-link", "pending"):
        assert want in body, want
    assert "drilldown: drilldown" in src, "exported as S.drilldown"


def t103_the_full_report_card_opens_the_sandboxed_frame():
    src = perf_src()
    detail = _fn(src, "reportDetail")
    assert '$("perf-report-view").hidden = false' in detail, detail
    assert "showFrame()" in detail, "the frame loads when its view opens"
    frame = _fn(src, "showFrame")
    assert "built_at !== shownBuiltAt" in frame and "frameFor(" in frame, frame
    render = _fn(src, "renderDetail")
    assert '$("perf-report-view").hidden = true' in render, "other details hide the frame"


def t103_the_new_charts_are_labelled_svg_in_the_shell():
    src = shell_src()
    for helper in ("stack", "strip"):
        body = _fn(src, helper)
        assert "chart(" in body and "svgEl(" in body, (helper, "labelled SVG, built by script")
    assert re.search(r"viz: \{ bar: bar, ring: ring, spark: spark, columns: columns, "
                     r"stack: stack,\s+strip: strip, level: level \}", src), "exported"
    stack = _fn(src, "stack")
    assert 'setAttribute("data-hue"' in stack or '"data-hue": ' in stack, "each part's hue"
    table = _fn(src, "table")
    for want in ('el("table", "data")', '"caption"', '"th"', '"td"'):
        assert want in table, want
    assert "table: table" in src, "exported as S.table"
    css = style_of(_read(SHELL))
    for rule in (r"svg\.viz-stack\s*\{", r"svg\.viz-strip\s*\{",
                 r"\.viz-mark\s*\{[^}]*var\(--st-crit\)", r'\[data-hue="muted"\]\s*\{'):
        assert re.search(rule, css), rule


def t103_every_detail_chart_has_a_table_beside_it():
    src = perf_src()
    helpers = {"moneyMonths(": _fn(src, "moneyMonths"), "dailyBlock(": _fn(src, "dailyBlock")}
    for helper, body in helpers.items():
        assert "S.viz.columns(" in body and "tableInto(" in body, helper
    for detail in ("moneyDetail", "savingsDetail", "toolDetail", "reliabilityDetail",
                   "mixDetail"):
        body = _fn(src, detail)
        charts = [h for h in helpers if h in body] + [c for c in ("S.viz.strip(",) if c in body]
        assert charts, (detail, "a larger chart")
        assert "tableInto(" in body or all(h in helpers for h in charts), \
            (detail, "the chart's table equivalent")
    assert "S.table(" in _fn(src, "tableInto") and "S.table(" in _fn(src, "figTable")


def t103_no_markup_from_data():
    text = fragment("performance") + _read(SHELL)
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "DOMParser",
                   "createContextualFragment", "document.write"):
        assert banned not in text, banned


# ---- T-104 (FR-61): provenance in the drill-down --------------------------------------------
def t104_every_figure_shows_its_provenance_and_basis():
    src = perf_src()
    table = _fn(src, "figTable")
    for want in ('"Provenance"', '"Basis"', "f.prov", "f.basis", "S.table("):
        assert want in table, want
    assert re.search(r'PROV_WORDS = \{ measured: "[^"]+", estimate: "[^"]+", '
                     r'inferred: "[^"]+" \}', src), "the three provenance words"
    for detail in FIG_DETAILS:
        assert "figTable(" in _fn(src, detail), (detail, "its figures with their provenance")
    rel = _fn(src, "reliabilityDetail")
    assert "o.prov" in rel and '"Provenance"' in rel, "an outage says how it was found"


# ---- T-105 (NFR-60, the page half): cards from the JSON only, never a build -------------------
def t105_the_cards_load_from_the_data_route_only_and_never_build():
    src = perf_src()
    assert f'DATA_API = "{DATA_API}"' in src
    assert src.count("DATA_API") == 2, "named once, read once"
    data = _fn(src, "loadData")
    assert "S.api(DATA_API)" in data, "a GET: S.api with no body sends no POST"
    for fn in ("loadData", "renderCards", "renderNoData"):
        assert "REFRESH_API" not in _fn(src, fn), (fn, "showing data never rebuilds")
    load = _fn(src, "load")
    assert "report.built_at !== dataFor" in load and "loadData(" in load, load
    assert src.count("REFRESH_API") == 2, "Refresh is still the only rebuild (U-5)"


# ---- the quality gate's findings, pinned (H1, M1, M2, M4, M7, L1) ----------------------------
def h1_engine_mix_counts_both_once():
    """engine_mix counts `remote` as every call not served by local alone, so `both` is inside
    it; the bar's three parts are local, both and remote only, and they add up to the calls."""
    em = _read(BACKEND[1])
    assert 'remote = [t for t in tags if t.served != "local"]' in em, "the backend's rule"
    assert 'sum(1 for t in remote if t.served == "both")' in em, "both is a subset of remote"
    src = perf_src()
    counts = _fn(src, "mixCounts")
    assert "- remote - both" not in counts, "both is not taken from local a second time"
    assert "remoteOnly: remote - both" in counts and "(Number(mix.calls) || 0) - remote" in counts
    parts = _fn(src, "mixParts")
    assert "n.remoteOnly" in parts and "value: n.remote }" not in parts, parts


def m1_an_all_time_report_says_all_time():
    src = perf_src()
    days = _fn(src, "windowDays")
    assert ": null;" in days, "window_days null is an all-time report, not 30 days"
    assert '"all time"' in _fn(src, "spanText")
    win = _fn(src, "windowOf")
    assert "first_day" in win and "if (windowDays(d))" in win, "the strip spans the history"
    assert "plural(windowDays(d)" not in src.replace('"the last " + plural(windowDays(d)', ""), \
        "every other caption goes through spanText"


def m2_effectiveness_values_keep_their_decimal():
    card = _fn(perf_src(), "effectCard")
    assert "metricValue(d, id, x.value)" in card and "valueText(" not in card, card
    assert 'return v.toFixed(1) + " " + u;' in _fn(perf_src(), "metricValue"), "53.0 %, not 53 %"


def m4_the_outage_mark_reaches_3_to_1_on_the_card_in_both_themes():
    css = style_of(_read(SHELL))
    assert re.search(r"\.viz-mark\s*\{[^}]*var\(--viz-mark", css)
    for theme in themes():
        assert contrast(theme["--viz-mark"], theme["--card"]) >= 3.0, theme["--viz-mark"]


def l1_table_rows_have_row_headers():
    table = _fn(shell_src(), "table")
    assert 'el(i ? "td" : "th"' in table and 'setAttribute("scope", "row")' in table, table
    assert 'th.setAttribute("scope", "col")' in table


def m7_every_key_the_cards_read_is_written_by_the_report():
    src = perf_src()
    backend = "\n".join(_read(p) for p in BACKEND)
    for key in CONTRACT:
        assert re.search(r"\b" + key + r"\b", src), (key, "the fragment reads it")
        assert ('"' + key + '"' in backend or re.search(r"\b" + key + r"=", backend)), \
            (key, "no producer writes it")


def fr61_the_effectiveness_metrics_are_named_with_their_code_after():
    """The coordinator's addition: the card and its detail show each metric's name from the
    report (claude_use.labels, effectiveness.LABELS) with its code (A1..R3) as a muted suffix;
    a report without names (an older build) falls back to the code alone."""
    src = perf_src()
    name = _fn(src, "metricName")
    assert "claude_use" in name and ".labels" in name and ": id;" in name, name
    label = _fn(src, "metricLabel")
    assert '"metric-code"' in label and "metricName(d, id)" in label, label
    for fn in ("effectCard", "effectDetail"):
        assert "metricLabel(d, id)" in _fn(src, fn), (fn, "the name, not the bare code")
    assert 'metricName(d, "A5")' in _fn(src, "effectDetail"), "A5's per-tool table is named too"
    css = style_of(_read(SHELL))
    assert re.search(r"\.metric-code\s*\{[^}]*var\(--muted\)", css), "the code is muted"


def l7_a_tools_view_goes_back_to_tools():
    """A tool's view is inside Tools: its Back button says "Back to Tools" and, opened straight
    at its hash, goes to #performance/tools (after an open from Tools it is a history step)."""
    shell = _fn(shell_src(), "drilldown")
    assert "o.parentOf" in shell and 'textContent = "← Back to " +' in shell, shell
    assert '(up ? "/" + up.sub : "")' in shell, "Back goes to the parent view"
    parent = _fn(perf_src(), "parentOf")
    assert "TOOLS_PREFIX" in parent and 'sub: "tools", title: "Tools"' in parent, parent
    assert re.search(r'parentOf: parentOf', perf_src()), "handed to S.drilldown"


def rerun_lows_caveats_fields_empty_ledger_and_a_steady_alert():
    """The re-gate's LOWs: a failed caveats or fields part says so (M3r); an all-time report
    with no ledger history says that, not "0 of 1 day" (L11); a data read that keeps failing
    while a build polls keeps one alert instead of hiding and re-announcing it (L6r)."""
    src = perf_src()
    detail = _fn(src, "coverageDetail")
    assert "rowsOf(cbox, c.caveats)" in detail and "unavailable(c.fields)" in detail, detail
    assert '"could not be built"' in _fn(src, "coverageCard")
    assert '"No ledger history yet."' in _fn(src, "coverageCard")
    render = _fn(src, "render")
    assert "if (dataError)" in render and "S.message(" in render, render
    assert "dataError = text" in _fn(src, "dataFailed")
    assert "dataError = null" in _fn(src, "loadData")


# ---- the polish pass (2026-11-20): Esc anywhere, Back through history, units (U1) -------------
def polish_esc_closes_a_detail_from_anywhere_on_the_page():
    """The laptop's Firefox: Esc did nothing once focus was outside the panel (a click on the
    page margin, the header or the footer puts focus on <body>, and a keydown there never
    reaches a listener on the panel). The key listener is the document's, so Esc closes the
    open detail wherever focus is, except in a text field (Esc is the field's) or while a
    dialog is open (its Esc closes only the dialog), and only for the panel that is shown."""
    body = _fn(shell_src(), "drilldown")
    assert 'document.addEventListener("keydown"' in body, body
    assert '$("panel-" + o.panel).addEventListener("keydown"' not in body, "not on the panel"
    assert re.search(r'TYPING = "input, textarea, select, \[contenteditable\]"', shell_src())
    assert "closest(TYPING)" in body and "dialog[open]" in body, body
    assert '$("panel-" + o.panel).hidden' in body, "a hidden tab's open detail stays put"
    assert re.search(r'ev\.key !== "Escape" \|\| !open \|\| ev\.defaultPrevented \|\|', body), \
        "the other drill-down's Esc, or a control's, is not handled twice"


def polish_back_steps_back_only_to_the_parent_entry():
    """L7r: cards -> Tools -> a tool -> Back, then Back again, pushed a new #performance entry.
    Each entry opened from this page records the route it was opened from (history.state's
    drillFrom), and Back is history.back() only when that is the route Back goes to (the
    cards, or the parent view); otherwise it replaces the entry, so it never pushes one."""
    body = _fn(shell_src(), "drilldown")
    assert re.search(r"if \(title && pending !== null\) \{[^}]*history\.replaceState\(\{ "
                     r"drillFrom: pending \}, \"\"\)", body), "stamped only on an open from here"
    assert re.search(r"\(history\.state \|\| \{\}\)\.drillFrom === target\) \{ "
                     r"history\.back\(\); return; \}\s+location\.replace\(target\);", body), body
    assert re.search(r'target = "#" \+ o\.panel \+ \(up \? "/" \+ up\.sub : ""\)', body), body
    assert "function here() { return open ? prefix + open : \"#\" + o.panel; }" in body, \
        "the route the open came from: the view shown at the click"
    assert "location.hash = \"#\" + o.panel" not in body, "Back never pushes an entry"
    assert "openedHere" not in body, "the entry's own state, not a flag for the last open"


def polish_back_from_a_tool_focuses_that_tools_link():
    """L7r: back in Tools from a tool's view, focus goes to that tool's link in the list, not
    to the Tools title (the title still takes focus on an open)."""
    body = _fn(shell_src(), "drilldown")
    assert "function childLink(" in body and 'querySelectorAll("a[href]")' in body, body
    assert "var back = parentOf(was);" in body, body
    assert "if (back && back.sub === open && inDetail && childLink(was)) {" in body, body
    assert 'a.getAttribute("href") === prefix + sub' in body, body


def polish_a_card_click_follows_its_details_link():
    """A click on a card goes where its Details link goes (Home's Setup card: the LM Studio
    tab), so Home can share the helper; only a link into this panel is an open from here."""
    body = _fn(shell_src(), "drilldown")
    assert "location.hash = href" in body and 'card.querySelector("a.drill-link")' in body, body
    assert "location.hash = prefix + card" not in body, "not the drill's own hash"
    assert "indexOf(prefix) === 0) { pending = here(); }" in body, body
    mod = re.search(r"function modified\(ev\) \{(.*?)\n    \}", body, re.S).group(1)
    for k in ("ctrlKey", "metaKey", "shiftKey", "altKey", "defaultPrevented"):
        assert "ev." + k in mod, (k, "a modifier-click opens a new tab: no open from here")
    assert "if (modified(ev) || ev.target.closest(INTERACTIVE)" in body, body
    assert "if (a && !modified(ev)) { opening(" in body, body


def u1_effectiveness_values_carry_their_units():
    """U1: each scorecard value shows its unit from the report (claude_use.units, that is
    effectiveness.UNITS: A3 in pp, R3 as x, a metric not named there in %, as
    effectiveness._unit has it), on the card and in the detail (value, baseline and A5's
    per-tool rows). A report built before units were added shows the bare numbers."""
    src = perf_src()
    unit = _fn(src, "metricUnit")
    assert "claude_use" in unit and ".units" in unit and '"%"' in unit, unit
    assert "return null;" in unit, "no units in the report: no unit is guessed"
    value = _fn(src, "metricValue")
    assert "metricUnit(d, id)" in value, value
    for want in ('if (u === null) { return v.toFixed(1); }',
                 'if (u === "") { return v.toFixed(2); }',          # R4, as effectiveness._value
                 'if (u === "×") { return v.toFixed(2) + "×"; }',
                 'if (u === "pp") { return (v >= 0 ? "+" : "") + v.toFixed(1) + " pp"; }',
                 'return v.toFixed(1) + " " + u;'):
        assert want in value, (want, value)
    assert "metricValue(d, id, x.value)" in _fn(src, "effectCard")
    detail = _fn(src, "effectDetail")
    for want in ("metricValue(d, id, x.value)", "metricValue(d, id, x.baseline)",
                 'metricValue(d, "A5", x.value)'):
        assert want in detail, (want, detail)
    assert "String(round1(x.value))" not in detail, "no bare value is left"


TESTS = [t103_every_card_has_a_tile_a_named_details_link_and_a_body,
         t103_the_detail_view_and_the_full_report_inside_it,
         t103_the_cards_and_details_are_built_per_drill,
         t103_card_charts_say_their_numbers_as_text_too,
         t103_a_failed_part_gets_a_card_that_says_so,
         t103_no_data_yet_is_its_own_state,
         t103_routes_open_details_through_the_shells_drill_down,
         t103_the_shells_drill_down_helper,
         t103_the_full_report_card_opens_the_sandboxed_frame,
         t103_the_new_charts_are_labelled_svg_in_the_shell,
         t103_every_detail_chart_has_a_table_beside_it,
         t103_no_markup_from_data,
         t104_every_figure_shows_its_provenance_and_basis,
         t105_the_cards_load_from_the_data_route_only_and_never_build,
         h1_engine_mix_counts_both_once,
         m1_an_all_time_report_says_all_time,
         m2_effectiveness_values_keep_their_decimal,
         m4_the_outage_mark_reaches_3_to_1_on_the_card_in_both_themes,
         l1_table_rows_have_row_headers,
         m7_every_key_the_cards_read_is_written_by_the_report,
         fr61_the_effectiveness_metrics_are_named_with_their_code_after,
         l7_a_tools_view_goes_back_to_tools,
         rerun_lows_caveats_fields_empty_ledger_and_a_steady_alert,
         polish_esc_closes_a_detail_from_anywhere_on_the_page,
         polish_back_steps_back_only_to_the_parent_entry,
         polish_back_from_a_tool_focuses_that_tools_link,
         polish_a_card_click_follows_its_details_link,
         u1_effectiveness_values_carry_their_units]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
