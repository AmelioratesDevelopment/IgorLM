#!/usr/bin/env python3
"""Tests for the cost report's monthly rollup and its two renderers.

The plain-text report was unreadable in a narrow dialog (it wrapped the numbers mid-value), so
the report grew a coloured terminal form and a self-contained HTML form with charts. The
properties pinned here are the ones that would otherwise rot quietly:

  * a month BEFORE IgorLM existed must not render as "$0.00 saved" — absence of a tool
    is not a measurement of zero,
  * colour disappears when the output is not a terminal, so piping stays parseable,
  * the HTML is self-contained (no CDN, no network) because it is opened from the dashboard on a
    machine that may be offline, and
  * it ships a legend AND a table view — the validated palette carries a documented
    light-mode contrast WARN whose relief is exactly that.

Run: python3 tests/test_cost_render.py
"""
import atexit
import json
import os
import re
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Hermetic: point cost.py at a temp Claude settings file BEFORE importing it (the path is
# read at import), so no test ever reads the real ~/.claude/settings.json.
SETTINGS = os.path.join(tempfile.mkdtemp(prefix="igorlm-test-"), "settings.json")
with open(SETTINGS, "w") as _f:
    json.dump({"cleanupPeriodDays": 30}, _f)
os.environ["IGORLM_CLAUDE_SETTINGS"] = SETTINGS
# Nothing this suite runs may open a real browser (the one opener obeys this).
os.environ["IGORLM_NO_OPEN"] = "1"
atexit.register(shutil.rmtree, os.path.dirname(SETTINGS), True)
from igorlm import cost


def fixture(d, months, ledger_months):
    """months: {"YYYY-MM": output_tokens}; ledger_months: {"YYYY-MM": avoided}."""
    root = os.path.join(d, "projects", "proj")
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "s.jsonl"), "w") as f:
        for month, out in months.items():
            f.write(json.dumps({
                "timestamp": f"{month}-15T12:00:00",
                "message": {"model": "claude-opus-5", "usage": {
                    "input_tokens": 0, "output_tokens": out,
                    "output_tokens_details": {"thinking_tokens": 0},
                    "cache_read_input_tokens": 1_000_000,
                    "cache_creation": {"ephemeral_1h_input_tokens": 100_000,
                                       "ephemeral_5m_input_tokens": 0}}}}) + "\n")
    led = os.path.join(d, "ledger.jsonl")
    with open(led, "w") as f:
        for month, avoided in ledger_months.items():
            ts = time.mktime(time.strptime(f"{month}-15 12:00:00", "%Y-%m-%d %H:%M:%S"))
            f.write(json.dumps({"ts": ts, "tool": "digest", "source_bytes": 0,
                                "prompt_tokens": 0, "completion_tokens": 0,
                                "returned_chars": 0, "est_claude_tokens_avoided": avoided,
                                "ms": 60_000, "note": "", "ok": True}) + "\n")
    return [os.path.join(d, "projects")], os.path.join(d, "idx.json"), led


def kw(d, months, ledger_months):
    roots, idx, led = fixture(d, months, ledger_months)
    return {"roots": roots, "index_path": idx, "ledger_path": led,
            "pricing_path": os.path.join(d, "absent.toml")}


# ---- monthly rollup --------------------------------------------------------------

def monthly_rolls_up_per_month_from_the_existing_day_index():
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-07": 1_000_000, "2026-08": 2_000_000}, {"2026-08": 1_000_000})
        rows = cost.monthly(**k)
        got = {r["month"]: r for r in rows}
        assert sorted(got) == ["2026-07", "2026-08"], sorted(got)
        # opus-5: 1M out = $25; cache 1M read x0.1 = $0.50; 100k 1h write x2 = $1.00
        assert abs(got["2026-07"]["claude_usd"] - 26.50) < 1e-6, got["2026-07"]
        assert abs(got["2026-08"]["claude_usd"] - 51.50) < 1e-6, got["2026-08"]
        assert rows == sorted(rows, key=lambda r: r["month"]), "months must be chronological"


def months_before_igorlm_are_not_reported_as_zero_saved():
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-07": 1_000_000, "2026-08": 1_000_000}, {"2026-08": 500_000})
        got = {r["month"]: r for r in cost.monthly(**k)}
        assert got["2026-07"]["offset_usd"] is None, \
            "no IgorLM calls that month is UNKNOWN, not zero savings"
        assert got["2026-07"]["calls"] == 0
        assert got["2026-08"]["offset_usd"] > 0, got["2026-08"]
        text = cost.report(days=None, color=False, **k)
        line = [l for l in text.splitlines() if "2026-07" in l]
        assert line, text
        assert "—" in line[0] and "$0.00" not in line[0], \
            f"a pre-IgorLM month must read as unknown, not $0.00:\n{line[0]}"


def a_month_with_calls_but_nothing_avoided_is_a_real_zero():
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-08": 1_000_000}, {"2026-08": 0})
        got = {r["month"]: r for r in cost.monthly(**k)}
        assert got["2026-08"]["offset_usd"] == 0.0, "calls happened; zero avoided IS measured"
        assert got["2026-08"]["calls"] == 1


# ---- terminal rendering ----------------------------------------------------------

ESC = "\x1b["


def colour_is_suppressed_when_the_output_is_not_a_terminal():
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-08": 1_000_000}, {"2026-08": 500_000})
        plain = cost.report(days=None, color=False, **k)
        assert ESC not in plain, "piped output must stay plain so it can be parsed"
        coloured = cost.report(days=None, color=True, **k)
        assert ESC in coloured, "colour must be available when asked for"
        # Same information either way — colour is presentation, not content.
        assert "2026-08" in plain and "2026-08" in coloured


def no_color_env_var_wins_over_autodetection():
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-08": 1_000_000}, {"2026-08": 500_000})
        old = os.environ.get("NO_COLOR")
        os.environ["NO_COLOR"] = "1"
        try:
            assert ESC not in cost.report(days=None, **k), "NO_COLOR must be honoured"
        finally:
            os.environ.pop("NO_COLOR", None)
            if old is not None:
                os.environ["NO_COLOR"] = old


def terminal_lines_stay_within_the_width_budget():
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-08": 900_000_000}, {"2026-08": 500_000})
        for line in cost.report(days=None, color=False, width=100, **k).splitlines():
            assert len(line) <= 100, f"{len(line)} chars — would wrap in a terminal:\n{line}"


def t25_the_monthly_header_sits_over_its_columns():
    """T-25 (feature_rename_project FR-21): colour off, two months. The right edge of the
    header's "actual" is the right edge of the amount in every row, and the header's last
    label ends where the rows' avoided figure ends. A structural check, not a golden: a change
    of wording passes, a change of width fails."""
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-07": 1_000_000, "2026-08": 2_000_000},
               {"2026-07": 400_000, "2026-08": 500_000})
        lines = cost.report(days=None, color=False, **k).splitlines()
    head = [line for line in lines if line.lstrip().startswith("per month")]
    rows = [line for line in lines if re.match(r" +2026-0[78]", line)]
    assert len(head) == 1 and len(rows) == 2, "\n".join(lines)
    labels = [m.end() for m in re.finditer(r"\S+", head[0])][-2:]
    for row in rows:
        figures = [m.end() for m in re.finditer(r"\$[\d,]+\.\d\d", row)]
        assert figures == labels, (f"the header's last two labels end at columns {labels}, "
                                   f"this row's figures at {figures}:\n{head[0]}\n{row}")


# ---- HTML rendering --------------------------------------------------------------

def html_is_self_contained_and_offline():
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-08": 1_000_000}, {"2026-08": 500_000})
        html = cost.render_html(days=None, **k)
        assert "<svg" in html, "the charts must be inline SVG"
        for bad in ("http://", "https://", "//cdn", "<iframe"):
            assert bad not in html, f"must not reach the network: found {bad!r}"
        assert "<script src" not in html


def html_ships_a_legend_and_a_table_view():
    # The validated palette carries a documented light-mode contrast WARN; its relief is
    # visible labels or a table view. Both are therefore part of the contract.
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-08": 1_000_000}, {"2026-08": 500_000})
        html = cost.render_html(days=None, **k)
        assert "<table" in html and "</table>" in html, "a table view must exist"
        assert 'class="legend"' in html, "a legend must be present for >= 2 series"


def html_declares_dark_mode_under_both_scopes():
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-08": 1_000_000}, {"2026-08": 500_000})
        html = cost.render_html(days=None, **k)
        assert "prefers-color-scheme: dark" in html, "OS dark mode"
        assert '[data-theme="dark"]' in html, "an explicit dark stamp must win too"
        assert '[data-theme="light"]' in html, "...and a light stamp must beat OS-dark"


def html_bar_geometry_is_proportional_to_the_data():
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-07": 1_000_000, "2026-08": 3_000_000}, {})
        html = cost.render_html(days=None, **k)
        bars = {m.group(1): float(m.group(2)) for m in
                re.finditer(r'data-month="([\d-]+)"[^>]*data-bar-length="([\d.]+)"', html)}
        assert set(bars) == {"2026-07", "2026-08"}, bars
        # 2026-07 claude = 26.50, 2026-08 = 76.50 -> the ratio must survive into geometry
        assert abs(bars["2026-07"] / bars["2026-08"] - 26.50 / 76.50) < 0.02, bars


def html_escapes_hostile_model_names():
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        os.makedirs(root)
        with open(os.path.join(root, "s.jsonl"), "w") as f:
            f.write(json.dumps({"timestamp": "2026-08-15T12:00:00", "message": {
                "model": "<script>alert(1)</script>", "usage": {
                    "input_tokens": 10, "output_tokens": 10,
                    "cache_read_input_tokens": 0, "cache_creation": {}}}}) + "\n")
        html = cost.render_html(days=None, roots=[os.path.join(d, "projects")],
                                index_path=os.path.join(d, "idx.json"),
                                ledger_path=os.path.join(d, "none.jsonl"),
                                pricing_path=os.path.join(d, "absent.toml"))
        assert "<script>alert" not in html, "model names come from files and must be escaped"


def a_tiny_but_real_slice_is_still_visible():
    """claude-sonnet-5 at 0.07% of spend rendered as a ~1px sliver, which reads as a
    rendering artifact rather than data. A non-zero slice gets a visible minimum width —
    the same rule the terminal bar follows with its thin edge."""
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "projects", "proj")
        os.makedirs(root)
        with open(os.path.join(root, "s.jsonl"), "w") as f:
            for model, out in (("claude-opus-5", 10_000_000), ("claude-sonnet-5", 100)):
                f.write(json.dumps({"timestamp": "2026-08-15T12:00:00", "message": {
                    "model": model, "usage": {"input_tokens": 0, "output_tokens": out,
                    "cache_read_input_tokens": 0, "cache_creation": {}}}}) + "\n")
        html = cost.render_html(days=None, roots=[os.path.join(d, "projects")],
                                index_path=os.path.join(d, "idx.json"),
                                ledger_path=os.path.join(d, "none.jsonl"),
                                pricing_path=os.path.join(d, "absent.toml"))
        widths = [float(m.group(1)) for m in re.finditer(r'data-seg-width="([\d.]+)"', html)]
        assert len(widths) == 2, widths
        assert min(widths) >= 4.0, f"a real slice must not render as a sliver: {widths}"


def colour_follows_the_model_not_its_rank():
    """Assigning hues by rank means changing the window repaints the survivors — a reader
    who learned "opus-5 is blue" is then misled. Colour must key off the entity."""
    def fill_for(model, html):
        m = re.search(r'fill="var\(--series-(\d)\)" data-tip="' + re.escape(model), html)
        return m.group(1) if m else None

    def build(d, opus_out, sonnet_out):
        root = os.path.join(d, "projects", "proj")
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, "s.jsonl"), "w") as f:
            for model, out in (("claude-opus-5", opus_out), ("claude-sonnet-5", sonnet_out)):
                f.write(json.dumps({"timestamp": "2026-08-15T12:00:00", "message": {
                    "model": model, "usage": {"input_tokens": 0, "output_tokens": out,
                    "cache_read_input_tokens": 0, "cache_creation": {}}}}) + "\n")
        return cost.render_html(days=None, roots=[os.path.join(d, "projects")],
                                index_path=os.path.join(d, "idx.json"),
                                ledger_path=os.path.join(d, "none.jsonl"),
                                pricing_path=os.path.join(d, "absent.toml"))

    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        opus_leads = build(d1, 10_000_000, 1_000)      # opus ranks first
        sonnet_leads = build(d2, 1_000, 10_000_000)    # sonnet ranks first
        for model in ("claude-opus-5", "claude-sonnet-5"):
            a, b = fill_for(model, opus_leads), fill_for(model, sonnet_leads)
            assert a and b, (model, a, b)
            assert a == b, f"{model} changed colour when the ranking flipped: {a} -> {b}"
        # ...and two models on screen together must never share a hue.
        fills = re.findall(r'fill="var\(--series-(\d)\)" data-tip="claude', opus_leads)
        assert len(fills) == len(set(fills)), f"co-occurring models share a colour: {fills}"


# ---- honesty copy shared by both views (bug_cost_accounting Phase 4) -------------------

def usage_line(model, out=10, inp=0, cread=0, mid=None, ts="2026-08-15T12:00:00"):
    row = {"timestamp": ts, "message": {"model": model, "usage": {
        "input_tokens": inp, "output_tokens": out, "cache_read_input_tokens": cread,
        "cache_creation": {"ephemeral_1h_input_tokens": 1_000, "ephemeral_5m_input_tokens": 0}}}}
    if mid:
        row["message"]["id"] = mid
    return row


def put(d, rel, rows):
    p = os.path.join(d, "projects", *rel.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def views(d, days=None):
    k = {"roots": [os.path.join(d, "projects")], "index_path": os.path.join(d, "idx.json"),
         "ledger_path": os.path.join(d, "none.jsonl"),
         "pricing_path": os.path.join(d, "absent.toml")}
    text = cost.report(days=days, color=False, **k)
    return text, " ".join(text.split()), cost.render_html(days=days, **k)


def html_warns_about_an_unpriced_model():
    """RT-04 (D1c): the terminal listed unpriced models but the HTML never did, so the
    HTML report silently dropped 85% of October's spend."""
    with tempfile.TemporaryDirectory() as d:
        put(d, "proj/s.jsonl", [usage_line("claude-mystery-9", inp=500_000),
                                usage_line("claude-opus-5", out=1_000)])
        _, _, html = views(d)
    warn = re.search(r'<ul class="warn">(.*?)</ul>', html, re.S)
    assert warn, "an unpriced model must raise a warning block in the HTML"
    assert "claude-mystery-9" in warn.group(1) and "unpriced" in warn.group(1), warn.group(1)


def both_views_call_the_offset_an_upper_bound():
    """RT-18 (FR-16): the ledger credits every source byte as context Claude would have
    read, so the avoided figure is an upper bound, and both views must say so."""
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-08": 1_000_000}, {"2026-08": 500_000})
        text = cost.report(days=None, color=False, **k)
        html = cost.render_html(days=None, **k)
    assert "upper bound" in text.lower(), text
    assert "upper bound" in html.lower(), "the HTML caveat must call it an upper bound"


def both_views_split_spend_by_session_kind():
    """T-08 (FR-15): main sessions vs subagents vs workflows, in both views."""
    with tempfile.TemporaryDirectory() as d:
        put(d, "proj/s.jsonl", [usage_line("claude-opus-5", out=100_000, mid="msg_1")])
        put(d, "proj/s/subagents/agent-a.jsonl",
            [usage_line("claude-opus-5", out=200_000, mid="msg_2")])
        put(d, "proj/s/subagents/workflows/wf_1/agent-b.jsonl",
            [usage_line("claude-opus-5", out=300_000, mid="msg_3")])
        text, _, html = views(d)
    line = [l for l in text.splitlines() if "by kind" in l]
    assert line, text
    assert all(w in line[0] for w in ("main", "subagent", "workflow")) and len(line[0]) <= 100, line
    assert "$2.51" in line[0] and "$7.51" in line[0], line[0]      # 100k/300k out + 1h write
    assert "Spend by session kind" in html, "the HTML needs the session-kind table"
    table = re.search(r"Spend by session kind</h2>\s*<table>(.*?)</table>", html, re.S)
    assert table and "workflow" in table.group(1) and "$7.51" in table.group(1), html[-3000:]


def unrecognized_transcripts_are_announced_in_both_views():
    """FR-7 + Risks: a .jsonl under a session dir that matches no known shape is NOT
    counted; the count must be visible, so a Claude Code layout change cannot hide spend."""
    with tempfile.TemporaryDirectory() as d:
        put(d, "proj/s.jsonl", [usage_line("claude-opus-5")])
        put(d, "proj/s/newshape/x.jsonl", [usage_line("claude-opus-5", mid="msg_x")])
        _, flat, html = views(d)
    for view, body in (("terminal", flat), ("html", html)):
        assert "1 .jsonl" in body and "not counted" in body, (view, body[-2000:])


def a_long_context_prompt_is_caveated_in_both_views():
    """EC-18: haiku-5-5 bills more beyond a 100K-token prompt; that tier is not modelled,
    so such prompts are counted and both views say the figure is understated for them."""
    with tempfile.TemporaryDirectory() as d:
        put(d, "proj/s.jsonl", [usage_line("claude-haiku-5-5", inp=50_000, cread=80_000)])
        _, flat, html = views(d)
    for view, body in (("terminal", flat), ("html", html)):
        assert "100K" in body and "claude-haiku-5-5" in body, (view, body[-2000:])


# ---- quality-gate follow-ups (H1, M3) ------------------------------------------------

def months_before_coverage_are_partial_and_show_no_share():
    """H1: a month whose transcripts Claude Code deleted before the index existed has
    complete ledger figures but truncated spend, so its share was overstated ~15x. It is
    flagged partial; both views show its share as — with a footnote naming the date."""
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-08": 1_000_000, "2026-09": 1_000_000, "2026-10": 1_000_000},
               {"2026-08": 500_000, "2026-09": 500_000, "2026-10": 500_000})
        cost.monthly(**k)                                      # builds the index
        with open(k["index_path"]) as f:
            idx = json.load(f)
        idx["coverage_from"] = "2026-09-09"
        with open(k["index_path"], "w") as f:
            json.dump(idx, f)
        got = {m["month"]: m for m in cost.monthly(**k)}
        all_time = cost.report_data(days=None, **k)
        text = cost.report(days=None, color=False, **k)
        html = cost.render_html(days=None, **k)
    assert [got[m]["partial"] for m in ("2026-08", "2026-09", "2026-10")] == [True, True, False]
    assert got["2026-08"]["share_pct"] is None and got["2026-09"]["share_pct"] is None, got
    assert got["2026-08"]["offset_usd"] > 0, "the measured offset itself is still shown"
    assert got["2026-10"]["share_pct"] > 0, got["2026-10"]
    assert all_time["coverage_from"] == "2026-09-09" and all_time["partial"] is True
    for month in ("2026-08", "2026-09"):
        row = [l for l in text.splitlines() if l.strip().startswith(month)]
        assert row and f"{month}*" in row[0] and "%" not in row[0], (month, row)
        cell = re.search(rf"<tr><td>{month}\*</td>(.*?)</tr>", html)
        assert cell and "%" not in cell.group(1), (month, cell and cell.group(1))
    assert "%" in [l for l in text.splitlines() if l.strip().startswith("2026-10")][0]
    note = "transcripts before 2026-09-09 had been deleted by Claude Code"
    assert note in " ".join(text.split()), text
    assert note in html, "the HTML needs the same footnote"


def the_terminal_prints_the_notes_too():
    """M3: cost_report (the MCP tool) returns the terminal text, so notes that only the
    HTML carried (retention, cached rates, upper bound) never reached Claude."""
    with tempfile.TemporaryDirectory() as d:
        k = kw(d, {"2026-10": 1_000_000}, {"2026-10": 500_000})
        text = cost.report(days=30, color=False, **k)
    flat = " ".join(text.split())
    assert "deletes transcripts after 30 days" in flat, text
    assert "cached table" in flat and "UPPER BOUND" in flat, text
    assert all(len(l) <= 100 for l in text.splitlines()), max(map(len, text.splitlines()))


# ---- feature_performance_report Phase 5 (Task 5.2): the chart helpers --------------------------
GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "perf_golden",
                      "cost_render.html")


def rt07_render_html_is_byte_identical_and_its_charts_come_from_the_helpers():
    """RT-07: the golden was captured from render_html BEFORE the chart helpers were pulled
    out (a fixture with fixed dates and no retention horizon, so it is the same every day);
    the page is byte-identical, and the helpers the performance page reuses render exactly
    the charts it contains."""
    with open(SETTINGS, "w") as f:
        json.dump({"cleanupPeriodDays": 999999}, f)
    try:
        with tempfile.TemporaryDirectory() as d:
            k = kw(d, {"2026-07": 30_000, "2026-08": 90_000, "2026-09": 45_000},
                   {"2026-08": 2_000_000, "2026-09": 900_000})
            page = cost.render_html(days=None, **k)
            data, months, pricing = cost._render_inputs(None, k["roots"], k["index_path"],
                                                        k["ledger_path"], k["pricing_path"])
    finally:
        with open(SETTINGS, "w") as f:
            json.dump({"cleanupPeriodDays": 30}, f)
    # feature_rename_project T-16 (FR-17): the tab icon is one <link> immediately before
    # <title>; the golden is every other byte of the page and is not regenerated for the icon
    from igorlm import favicon
    icon = favicon.link_tag()
    assert icon and icon + "<title>" in page, "the tab icon"
    with open(GOLDEN) as f:
        assert page.replace(icon, "", 1) == f.read(), "render_html changed"
    share_svg, legend = cost._html_model_share(data, pricing)
    assert share_svg in page and legend in page
    chart, month_legend = cost._html_months_chart(months, "Avoided by IgorLM")
    assert chart in page and month_legend in page
    assert cost._TIP_SCRIPT in page and cost.css() in page


TESTS = [monthly_rolls_up_per_month_from_the_existing_day_index,
         rt07_render_html_is_byte_identical_and_its_charts_come_from_the_helpers,
         months_before_igorlm_are_not_reported_as_zero_saved,
         a_month_with_calls_but_nothing_avoided_is_a_real_zero,
         colour_is_suppressed_when_the_output_is_not_a_terminal,
         no_color_env_var_wins_over_autodetection,
         terminal_lines_stay_within_the_width_budget,
         t25_the_monthly_header_sits_over_its_columns,
         html_is_self_contained_and_offline,
         html_ships_a_legend_and_a_table_view,
         html_declares_dark_mode_under_both_scopes,
         html_bar_geometry_is_proportional_to_the_data,
         html_escapes_hostile_model_names,
         a_tiny_but_real_slice_is_still_visible,
         colour_follows_the_model_not_its_rank,
         html_warns_about_an_unpriced_model,
         both_views_call_the_offset_an_upper_bound,
         both_views_split_spend_by_session_kind,
         unrecognized_transcripts_are_announced_in_both_views,
         a_long_context_prompt_is_caveated_in_both_views,
         months_before_coverage_are_partial_and_show_no_share,
         the_terminal_prints_the_notes_too]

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
