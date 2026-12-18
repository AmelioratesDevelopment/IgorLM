#!/usr/bin/env python3
"""Static-source tests for the dashboard's look and Home's Update button (feature_dashboard
Phase 8, FR-40..FR-42, and the page side of Phase 9, FR-50 and FR-52).

The house style of tests/test_dashboard_page.py: the shell (igorlm/settings_page.html) and
the panel fragments (igorlm/settings_panels/*.html) are read as text; the CSS tokens, the
markup and the JS are checked on the source. Nothing is served and no browser is opened (the
screenshots of NFR-40 are the visual check).

  * T-80 (FR-40) one token block in the shell, light in :root and dark under
    prefers-color-scheme, with the plan's palette values; the text colours meet WCAG AA
    (4.5:1) on the page and card surfaces in both themes; no external font, script or URL
  * T-81 (FR-41) every card of every tab has an identity hue (data-tile, mapped to --tile) and
    the ring, the 3 px left border and the left-edge tint; the section headings carry the
    accent bar; status words have their classes; the cards the scripts build get a tile too
  * T-82 (FR-42) Home's charts: the engine load bars (warn at 75 %, crit at 90 %), the setup
    ring, the 14-day savings sparkline (absent series: no chart, totals only), the history
    scan's age against its cadence and the sticky summary bar. Each is SVG built by script with
    createElementNS, never markup from data, and carries a text equivalent
  * T-84 (FR-44, Phase 10) the Home cards with data drill down: each is focusable, opens its
    detail view on a click or Enter (never on a click meant for a control inside it), by a
    hash route (#home/engines), and Back, Esc or the browser's Back return to the cards; the
    Setup card opens the LM Studio tab; Savings' detail has a larger bar chart and a table
  * T-90 (FR-50) the Update button in the IgorLM card, shown when the checkout is behind; its
    confirm (Cancel focused) lists the pending commits as text and says IgorLM restarts
  * T-94 (FR-52) the progress and the outcome: the log tail in a live region, a refusal's
    changed files and the "Set my changes aside and update" button behind its own confirm,
    the restart followed by the shell's reconnect; Restart and App Control wait while an
    update runs (EC-51); an IgorLM without the update route says so; the state line is
    the live region (the log tail is not re-read on every poll), and only an update this page
    saw run (its unit) makes "done" wait for the restart
  * T-95 (FR-52 additions) Check for updates (shown while there is an upstream) posts the check
    route and renders the card again; the updates line says "as of" the last fetch; the fetch
    note shows as a notice; a 400 is an error like the others

MOCKING (RULE 5): none. Every check reads the shipped files.

Run: python3 tests/test_dashboard_look.py
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_dashboard_page import (  # noqa: E402
    SHELL, Doc, _read, _squash, fragment, markup_of, script_of)

PANELS = ("home", "performance", "models", "catalog", "lmstudio", "about")
UPDATE_API = "/settings/api/update"
UPDATE_CHECK_API = "/settings/api/update/check"
# The plan's palette (Phase 8 addendum): token -> (light, dark).
PALETTE = {
    "--viz-local": ("#1baf7a", "#199e70"),       # aqua: the local engine
    "--viz-remote": ("#a13fc0", "#c56bd6"),      # purple: the LM Link engine
    "--viz-vision": ("#eb6834", "#d95926"),      # orange: vision
    "--viz-accent": ("#2a78d6", "#3987e5"),      # blue: savings, links, single series
    "--st-good": ("#0ca30c", "#0ca30c"),
    "--st-warn": ("#fab219", "#fab219"),
    "--st-crit": ("#d03b3b", "#d03b3b"),
    "--panel-ring": ("rgb(15 23 42 / .12)", "rgb(255 255 255 / .08)"),
    "--track": ("rgb(15 23 42 / .10)", "rgb(255 255 255 / .10)"),
}
TILES = {"local": "--viz-local", "remote": "--viz-remote", "vision": "--viz-vision",
         "accent": "--viz-accent"}
# Text on a surface: each must reach 4.5:1 (WCAG 1.4.3) in both themes.
TEXT_ON = {"--fg": ("--bg", "--card"), "--muted": ("--bg", "--card"),
           "--link": ("--bg", "--card"), "--good-ink": ("--bg", "--card"),
           "--warn-ink": ("--bg", "--card"), "--crit-ink": ("--bg", "--card"),
           "--primary-fg": ("--primary-bg",), "--warn-fg": ("--warn-bg",),
           "--err-fg": ("--err-bg",), "--ok-fg": ("--ok-bg",)}


def style_of(text):
    return "\n".join(re.findall(r"<style[^>]*>(.*?)</style>", text, re.S))


def _block(css, start):
    """The text of the {...} block that opens at the first `start` match (braces balanced)."""
    m = re.search(start, css)
    assert m, start
    i = css.index("{", m.start())
    depth = 0
    for j in range(i, len(css)):
        depth += {"{": 1, "}": -1}.get(css[j], 0)
        if depth == 0:
            return css[i + 1:j]
    raise AssertionError(f"unbalanced block at {start}")


def _tokens(block):
    return {k: v.strip() for k, v in re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;]+);", block)}


def themes():
    """(light tokens, dark tokens): the shell's :root, and its :root under the dark scheme."""
    css = style_of(_read(SHELL))
    light = _tokens(_block(css, r"(?m)^:root\s*\{"))
    dark_media = _block(css, r"@media \(prefers-color-scheme: dark\)\s*\{\s*:root")
    dark = dict(light, **_tokens(_block(dark_media, r":root\s*\{")))
    return light, dark


def _luminance(hexcolor):
    h = hexcolor.lstrip("#")
    assert re.fullmatch(r"[0-9a-fA-F]{6}", h), hexcolor

    def lin(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(int(h[i:i + 2], 16)) for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def home_src():
    return script_of(fragment("home"))


def _fn(src, name):
    m = re.search(r"function " + name + r"\([^)]*\) \{(.*?)\n  \}", src, re.S)
    assert m, name
    return m.group(1)


# ---- T-80 (FR-40): tokens and theme ------------------------------------------------------------
def t80_one_token_block_with_the_palette_in_both_themes():
    light, dark = themes()
    for token, (want_light, want_dark) in PALETTE.items():
        assert light.get(token) == want_light, (token, light.get(token))
        assert dark.get(token) == want_dark, (token, dark.get(token))
    css = style_of(_read(SHELL))
    assert css.count("prefers-color-scheme: dark") >= 1
    assert "color-scheme: light dark" in css, "native controls and scrollbars follow the theme"


def t80_text_colours_meet_aa_on_every_surface_in_both_themes():
    for name, toks in zip(("light", "dark"), themes()):
        for fg, surfaces in TEXT_ON.items():
            for surface in surfaces:
                ratio = contrast(toks[fg], toks[surface])
                assert ratio >= 4.5, (name, fg, toks[fg], surface, toks[surface], round(ratio, 2))


def t80_no_external_font_script_or_url_and_a_system_font_stack():
    css = style_of(_read(SHELL))
    for banned in ("@import", "@font-face", "url(", "http:", "https:"):
        assert banned not in css, banned
    assert re.search(r"font:[^;]*system-ui", css), "a system font stack"
    for ident in PANELS:
        doc = Doc(markup_of(fragment(ident)))
        for tag, a, _anc in doc.elements:
            for attr in ("src", "href", "xlink:href"):
                assert not re.match(r"(https?:)?//", a.get(attr, "")), (ident, tag, a)
    assert "<link" not in _read(SHELL)


def t80_the_dark_theme_gives_the_lockup_a_hairline_edge_and_the_light_theme_none():
    """feature_rename_project Task 4.4, the owner's decision of 2026-12-17: the lockup's dark
    tile would merge with the dark page, so the dark block gives the image one edge that
    follows its shape: a drop-shadow with no offset, one pixel of blur and a token of the dark
    palette that stands out from the page. It holds nothing else, so the size stays in the one
    class rule, and that rule (both themes) has no filter: the light theme is unchanged."""
    css = style_of(_read(SHELL))
    rule = r"\.brand-lockup\s*\{([^}]*)\}"
    dark_media = _block(css, r"@media \(prefers-color-scheme: dark\)\s*\{\s*:root")
    in_dark = re.findall(rule, dark_media)
    assert len(in_dark) == 1, f"one lockup rule in the dark block: {in_dark}"
    edge = re.fullmatch(r"\s*filter:\s*drop-shadow\(0 0 1px var\((--[a-z0-9-]+)\)\);?\s*",
                        in_dark[0])
    assert edge, f"one hairline drop-shadow from a token and nothing else: {in_dark[0]!r}"
    _light, dark = themes()
    assert edge.group(1) in dark, f"{edge.group(1)} is not one of the page's tokens"
    ratio = contrast(dark[edge.group(1)], dark["--bg"])
    assert ratio >= 3, f"the edge must stand out from the dark page: {round(ratio, 2)}:1"
    every = re.findall(rule, css)
    assert len(every) == 2, f"the size rule and the dark edge, no third: {every}"
    sized = [body for body in every if body != in_dark[0]]
    assert len(sized) == 1 and "filter" not in sized[0] and "shadow" not in sized[0], sized
    assert re.search(r"\bheight:\s*\d+px", sized[0]) and "width: auto" in sized[0], sized


# ---- T-81 (FR-41): cards, headings, rows ------------------------------------------------------
def t81_every_card_of_every_tab_has_a_tile():
    for ident in PANELS:
        doc = Doc(markup_of(fragment(ident)))
        for tag, a, _anc in doc.elements:
            is_card = tag == "article" or (tag == "section" and a.get("role") != "tabpanel")
            if is_card:
                assert a.get("data-tile") in TILES, (ident, tag, a)
    built = script_of(fragment("catalog"))
    assert re.search(r'el\("article", "card"\)', built)
    assert 'setAttribute("data-tile"' in built, "a card a script builds gets a tile too"
    # Performance: its body is cards since FR-61 (each checked by the loop above and by
    # tests/test_dashboard_perf_cards.py); its header and the frame's container keep the tokens.
    perf = Doc(markup_of(fragment("performance")))
    assert [a for t, a, _anc in perf.elements if t == "article" and a.get("data-tile")], \
        "the Performance cards (FR-61)"
    _t, bar, _anc = perf.by_id("perf-toolbar")
    assert "toolbar" in bar.get("class", ""), bar
    _t, box, _anc = perf.by_id("perf-frame")
    assert "frame-box" in box.get("class", ""), box
    css = style_of(_read(SHELL))
    for rule in (r"\.toolbar\s*\{[^}]*var\(--panel-ring\)",
                 r"\.frame-box[^{]*\{[^}]*var\(--panel-ring\)"):
        assert re.search(rule, css), rule


def t81_the_tiles_ring_left_border_and_tint_are_in_the_shell():
    css = style_of(_read(SHELL))
    for tile, token in TILES.items():
        assert re.search(r'\[data-tile="' + tile + r'"\]\s*\{\s*--tile:\s*var\(' + token + r'\)',
                         css), tile
    card = _block(css, r"(?m)^\.card,")
    assert "border: 1px solid var(--panel-ring)" in card, card
    assert "border-radius: 8px" in card, card
    assert "border-left: 3px solid var(--tile, var(--viz-accent))" in card, card
    tint = ("linear-gradient(to right, color-mix(in srgb, var(--tile, var(--viz-accent)) {}%, "
            "transparent), transparent 45%)")
    assert tint.format(9) in card, "light: a 9 % tint"
    dark_media = _block(css, r"@media \(prefers-color-scheme: dark\)\s*\{\s*:root")
    assert tint.format(14) in dark_media, "dark: a 14 % tint"


def t81_headings_rows_and_status_words():
    css = style_of(_read(SHELL))
    bar = _block(css, r"\.heading::before|h2::before")
    for want in ("width: 3px", "height: 1.05em",
                 "linear-gradient(to bottom, var(--viz-accent), var(--viz-remote))"):
        assert want in bar, (want, bar)
    rows = _block(css, r"dl\.facts-list > div|dl\.facts-list dt, dl\.facts-list dd")
    assert "var(--row)" in rows, rows
    for word, ink in (("good", "--good-ink"), ("warn", "--warn-ink"), ("crit", "--crit-ink")):
        assert re.search(r"\.value-" + word + r"\s*\{[^}]*color: var\(" + ink + r"\)", css), word
    assert re.search(r"\.muted\s*\{[^}]*color: var\(--muted\)", css)


def t81_the_shell_facts_helper_builds_label_value_rows():
    shell = script_of(_read(SHELL))
    facts = _fn(shell, "facts")
    assert 'el("div", "fact")' in facts, "one row per pair, so the row gets its track"
    assert 'el("dt"' in facts and 'el("dd"' in facts, facts


# ---- T-82 (FR-42): the charts on Home ---------------------------------------------------------
def t82_charts_are_svg_built_by_script_with_a_text_equivalent():
    shell = script_of(_read(SHELL))
    assert 'SVG_NS = "http://www.w3.org/2000/svg"' in shell
    assert "document.createElementNS(SVG_NS" in shell
    chart = _fn(shell, "chart")
    assert 'setAttribute("role", "img")' in chart and 'setAttribute("aria-label"' in chart, chart
    for helper in ("bar", "ring", "spark"):
        body = _fn(shell, helper)
        assert "chart(" in body, (helper, "every chart is labelled")
    assert re.search(r"viz: \{ bar: bar, ring: ring, spark: spark, columns: columns, "
                     r"stack: stack,\s+strip: strip, level: level \}", shell), \
        "FR-61 adds stack and strip"
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "DOMParser",
                   "createContextualFragment"):
        assert banned not in _read(SHELL) and banned not in fragment("home"), banned


def t82_load_bars_warn_at_75_and_crit_at_90():
    shell = script_of(_read(SHELL))
    assert "WARN_AT = 0.75" in shell and "CRIT_AT = 0.9" in shell
    level = _fn(shell, "level")
    assert "CRIT_AT" in level and "WARN_AT" in level, level
    css = style_of(_read(SHELL))
    assert re.search(r'\[data-level="warn"\] \.viz-fill\s*\{\s*fill: var\(--st-warn\)', css)
    assert re.search(r'\[data-level="crit"\] \.viz-fill\s*\{\s*fill: var\(--st-crit\)', css)
    engines = _fn(home_src(), "renderEngines")
    assert "S.viz.bar(" in engines and "row.inflight" in engines and "row.limit" in engines
    assert "hueOf(row)" in engines, "each engine bar has its engine's hue"
    hue = _fn(home_src(), "hueOf")
    assert '"local"' in hue and '"remote"' in hue, hue


def t82_setup_ring_from_the_summary_counts():
    setup = _fn(home_src(), "renderSetup")
    assert "S.viz.ring(" in setup and "setup.ok" in setup and "setup.applicable" in setup
    assert "S.setupSentence(setup)" in setup, "the sentence stays as the text"


def t82_savings_sparkline_degrades_to_totals_without_a_series():
    savings = _fn(home_src(), "renderSavings")
    assert "savings.series" in savings
    assert "S.viz.spark(" in savings
    assert re.search(r"series\.length", savings), "no series: no chart, the totals stay"
    assert "home-savings-total" in savings, "a text total beside the sparkline"
    doc = Doc(markup_of(fragment("home")))
    assert doc.by_id("home-savings-chart") and doc.by_id("home-savings-total")


def t82_history_scan_age_against_its_cadence():
    scan = _fn(home_src(), "renderHistory")
    assert 'S.place($("home-scan-chart"), scanBar(scan))' in scan, scan
    bar = _fn(home_src(), "scanBar")
    assert "cadenceSeconds(scan.cadence)" in bar and "S.viz.bar(" in bar, bar
    assert "scanBar(" in _fn(home_src(), "renderSummary"), "the summary bar shows it too"
    doc = Doc(markup_of(fragment("home")))
    assert doc.by_id("home-scan-chart")


def t82_sticky_summary_bar_with_engines_setup_savings_and_scan():
    doc = Doc(markup_of(fragment("home")))
    tag, a, _anc = doc.by_id("home-summary")
    assert a.get("aria-label"), "the summary bar is a named region"
    for part in ("engines", "setup", "savings", "scan"):
        doc.by_id(f"home-sum-{part}")
        doc.by_id(f"home-sum-{part}-value")
    css = style_of(_read(SHELL))
    assert re.search(r"\.summary-bar\s*\{[^}]*position: sticky", css)
    assert "function renderSummary(" in home_src()


# ---- T-90 (FR-50): the Update button and its confirm ------------------------------------------
def t90_update_button_in_the_igorlm_card_when_behind():
    doc = Doc(markup_of(fragment("home")))
    tag, a, anc = doc.by_id("home-update")
    assert tag == "button" and a.get("type") == "button" and "hidden" in a, a
    assert any(x.get("id") == "home-daemon" for x in anc), "in the IgorLM card"
    why = (a.get("aria-describedby") or "").split()
    assert why and all(doc.by_id(w) for w in why), a
    src = home_src()
    assert 'UPDATE_API = "' + UPDATE_API + '"' in src
    assert "freshness.behind > 0" in src
    assert re.search(r'\$\("home-update"\)\.addEventListener\("click", askUpdate\)', src)


def t90_update_confirm_lists_the_commits_as_text_and_says_igorlm_restarts():
    text = fragment("home")
    doc = Doc(markup_of(text))
    tag, a, _anc = doc.by_id("home-update-confirm")
    assert tag == "dialog" and a.get("aria-labelledby") == "home-update-confirm-title", a
    assert "home-update-confirm-text" in a.get("aria-describedby", ""), a
    _t, cancel, _anc = doc.by_id("home-update-cancel")
    assert "autofocus" in cancel, "Cancel is the default"
    assert doc.by_id("home-update-pending")[0] == "ul"
    said = _squash(doc.text_of("home-update-confirm-text"))
    assert "IgorLM restarts" in said, said
    ask = _fn(script_of(text), "askUpdate")
    assert 'getAttribute("aria-disabled") === "true") { return; }' in ask
    assert '$("home-update-cancel").focus()' in ask and "showModal()" in ask
    pending = _fn(script_of(text), "renderPending")
    assert "commitItem(c)" in pending, pending
    item = _fn(script_of(text), "commitItem")
    assert "c.sha" in item and "c.subject" in item and "S.el(" in item, item
    assert re.search(r"S\.api\(UPDATE_API, \{ stash: stash \}\)", script_of(text))


# ---- T-94 (FR-52): progress and outcome -------------------------------------------------------
def t94_progress_state_line_is_live_and_the_log_tail_is_shown_as_text():
    doc = Doc(markup_of(fragment("home")))
    tag, a, anc = doc.by_id("home-update-state")
    assert a.get("role") == "status" and a.get("aria-live") == "polite", a
    assert not any("hidden" in x for x in anc), "a live region outside the hidden box"
    tag, a, _anc = doc.by_id("home-update-log")
    assert tag == "pre" and "aria-live" not in a, "the whole tail is not re-read on each poll"
    src = home_src()
    for state in ('"idle"', '"running"', '"done"', '"refused"', '"failed"'):
        assert state in src, state
    view = _fn(src, "renderUpdateView")
    assert "u.log_tail" in view and "textContent" in view, view
    assert "setText(" in view, "the state line changes only when its text does"


def t94_a_refusal_shows_the_changed_files_and_offers_the_stash_update():
    text = fragment("home")
    doc = Doc(markup_of(text))
    doc.by_id("home-update-refused")
    assert doc.by_id("home-update-changed")[0] == "ul"
    tag, a, _anc = doc.by_id("home-update-stash")
    assert tag == "button" and a.get("type") == "button", a
    assert _squash(doc.text_of("home-update-stash")) == "Set my changes aside and update"
    tag, a, _anc = doc.by_id("home-update-stash-confirm")
    assert tag == "dialog" and a.get("aria-labelledby") == "home-update-stash-title", a
    _t, cancel, _anc = doc.by_id("home-update-stash-cancel")
    assert "autofocus" in cancel
    said = _squash(doc.text_of("home-update-stash-text"))
    assert "IgorLM restarts" in said and "stash" in said, said
    src = script_of(text)
    assert "u.changed_files" in _fn(src, "renderUpdateView")
    assert re.search(r"startUpdate\(true\)", src) and re.search(r"startUpdate\(false\)", src)


def t94_the_restart_is_followed_by_the_shells_reconnect():
    src = home_src()
    watch = _fn(src, "awaitUpdateRestart")
    assert "S.reconnect(" in watch, watch
    assert "if (stopped || restarting) { return; }" in watch, "never after a Stop"
    started = _fn(src, "startUpdate")
    assert "r.status !== 202" in started and "r.data.error" in started, started
    assert "startedUnit = r.data.unit" in started, "the run this page asked for, by its unit"
    assert "400" in started, "a bad body (400) is an error like 409 and 503"


def t94_only_a_run_this_page_saw_makes_done_wait_for_the_restart():
    src = home_src()
    ours = _fn(src, "ours")
    assert "u.unit === startedUnit" in ours and "sawRunning" in ours, ours
    step = _fn(src, "updateTransition")
    assert "!ours(u)" in step and 'state === "done"' in step, step
    assert "UPDATE_START_MS" in step, "a run never seen starting stops being awaited"
    assert 'return "reconnect"' in step
    load = _fn(src, "load")
    assert "awaitUpdateRestart" in load, "IgorLM gone mid-update is the restart, not an error"


def t94_ec51_restart_and_app_control_wait_while_an_update_runs():
    busy = re.search(r"function busy\(\) \{([^}]*)\}", home_src()).group(1)
    assert "updating" in busy, busy


def t94_a_igorlm_without_the_update_route_says_so():
    src = home_src()
    assert "UPDATE_UNAVAILABLE" in src and "r.status === 404" in src


# ---- T-84 (FR-44): the Home cards drill down ----------------------------------------------------
DRILLS = {"home-daemon": "igorlm", "home-engines": "engines", "home-savings": "savings",
          "home-setup": "setup", "home-scan": "scan"}


def t84_cards_with_data_are_focusable_and_name_their_drill_down():
    """Each card with data is reached by keyboard through its own named link (Enter opens
    it); the whole card opens on a click. The link, not the <article>, is the control, so a
    screen reader announces something actionable (WCAG 4.1.2)."""
    doc = Doc(markup_of(fragment("home")))
    for ident, drill in DRILLS.items():
        tag, a, _anc = doc.by_id(ident)
        assert a.get("data-drill") == drill and "tabindex" not in a, (ident, a)
        links = [x for t, x, anc in doc.elements if t == "a" and "drill-link" in
                 x.get("class", "") and any(y.get("id") == ident for y in anc)]
        want = "#lmstudio" if drill == "setup" else "#home/" + drill
        assert len(links) == 1 and links[0].get("href") == want, (ident, links)
        assert links[0].get("aria-label"), (ident, "the link names its card")
    tag, a, _anc = doc.by_id("home-detail")
    assert "hidden" in a, "the cards show first"
    tag, a, _anc = doc.by_id("home-detail-back")
    assert tag == "button" and a.get("type") == "button", a
    tag, a, _anc = doc.by_id("home-detail-title")
    assert a.get("tabindex") == "-1", "focus moves to the detail's title"
    doc.by_id("home-detail-body")
    doc.by_id("home-cards")


def t84_click_or_enter_opens_by_hash_and_controls_inside_do_not():
    """M5: Home's drill-downs are the shell's S.drilldown (the same code as Performance's), so
    a click on a card follows its Details link (Setup's goes to #lmstudio) and a click on a
    control inside a card is the control's."""
    src = home_src()
    assert re.search(r'drills = S\.drilldown\(\{\s*panel: "home"', src), "Home uses the helper"
    for key, ident in (("cards", "home-cards"), ("detail", "home-detail"),
                       ("title", "home-detail-title"), ("body", "home-detail-body"),
                       ("back", "home-detail-back")):
        assert re.search(key + r': "' + ident + '"', src), key
    assert 'home: "Home"' in src, "its Back button says Back to Home"
    shell = _fn(script_of(_read(SHELL)), "drilldown")
    assert "closest(INTERACTIVE)" in shell, "a click on a button inside a card is the button's"
    assert 'querySelector("a.drill-link")' in shell, "a card click goes where its link goes"
    assert 'INTERACTIVE = "a, button, input, select, textarea, summary, dialog"' in \
        script_of(_read(SHELL))


def t84_route_shows_the_detail_and_back_or_esc_return_to_the_cards():
    src = home_src()
    assert re.search(r'S\.panels\.register\("home", \{[^}]*route: drills\.route', src)
    title = _fn(src, "titleOf")
    assert "DETAILS" in title and "DRILL_TITLES[sub]" in title and "null" in title, title
    shell = _fn(script_of(_read(SHELL)), "drilldown")
    assert "$(o.detail).hidden" in shell and "$(o.cards).hidden" in shell, shell
    assert "$(o.title).focus()" in shell, shell
    assert 'document.addEventListener("keydown"' in shell, "Esc from anywhere on the page"
    assert "renderDetail()" in _fn(src, "render"), "an open detail follows each poll"
    assert "drills.refresh()" in _fn(src, "renderDetail"), "through the helper"
    shell = script_of(_read(SHELL))
    from_hash = _fn(shell, "fromHash")
    assert 'split("/")' in from_hash, from_hash
    assert "hooks.route" in shell, "the shell hands a panel the rest of its hash"


def m5_home_has_no_click_through_code_of_its_own():
    """M5: the copy Home kept of the click-through code is gone; only its details, its titles
    and the poll's no-rebuild check (a screen reader keeps its place) are Home's."""
    src = home_src()
    for gone in ("function openDrill", "function closeDrill", "function detailKey",
                 "function cardClick", "function linkOf", "INTERACTIVE", "history.back",
                 "pendingOpen", "openedHere", 'addEventListener("keydown"', "drillOpen"):
        assert gone not in src, gone
    detail = _fn(src, "renderDetail")
    assert "drills.current()" in detail and "drillKey" in detail, detail
    assert "drillKey = " in _fn(src, "drawDetail"), "the key of what was drawn"
    assert "render: drawDetail" in src, src


def t84_each_detail_renders_from_the_payload_with_text_equivalents():
    src = home_src()
    assert re.search(r"DETAILS = \{ igorlm: igorlmDetail, engines: enginesDetail, "
                     r"savings: savingsDetail,\s+scan: scanDetail \}", src)
    savings = _fn(src, "savingsDetail")
    assert "S.viz.columns(" in savings and 'S.el("table"' in savings, savings
    assert '"th"' in savings and '"td"' in savings, "the chart's table equivalent"
    engines = _fn(src, "enginesDetail")
    # the health text (healthy, and since bug_dashboard_followups reachable) is engineHealth's
    assert "S.viz.bar(" in engines and "engineHealth(row)" in engines, engines
    assert "row.healthy" in _fn(src, "engineHealth"), "health still comes from the row"
    igorlm = _fn(src, "igorlmDetail")
    assert "freshness" in igorlm and "update" in igorlm, igorlm
    scan = _fn(src, "scanDetail")
    assert "last_attempt" in scan and "last_error" in scan, scan
    shell = script_of(_read(SHELL))
    assert "chart(" in _fn(shell, "columns"), "the bar chart is labelled like every chart"


# ---- T-95 (FR-52 additions): check for updates, as of, the fetch note ---------------------------
def t95_check_for_updates_posts_the_check_route_and_renders_again():
    text = fragment("home")
    doc = Doc(markup_of(text))
    tag, a, anc = doc.by_id("home-update-check")
    assert tag == "button" and a.get("type") == "button" and "hidden" in a, a
    assert any(x.get("id") == "home-daemon" for x in anc)
    why = (a.get("aria-describedby") or "").split()
    assert why and all(doc.by_id(w) for w in why), a
    src = script_of(text)
    assert 'UPDATE_CHECK_API = "' + UPDATE_CHECK_API + '"' in src
    shown = _fn(src, "renderUpdateButton")
    assert '$("home-update-check").hidden = !freshness.upstream' in shown, shown
    check = _fn(src, "checkForUpdates")
    assert "S.api(UPDATE_CHECK_API, {})" in check, check
    assert "r.data.behind" in check and "r.data.pending" in check, check
    assert "r.data.fetched_at" in check, "the check's own fetch time is the new as-of"
    assert "409" in check and "503" in check, "a running check or update is an error as said"
    assert "renderDaemon(last)" in check and "load()" in check, "the card renders again"
    assert '$("home-update-check").addEventListener("click", checkForUpdates)' in src


def t95_the_updates_line_says_as_of_the_last_fetch_and_shows_the_fetch_note():
    doc = Doc(markup_of(fragment("home")))
    doc.by_id("home-update-asof")
    tag, a, _anc = doc.by_id("home-update-fetchnote")
    assert "hidden" in a and "msg" in a.get("class", ""), a
    src = home_src()
    asof = _fn(src, "updatesLine")
    assert "fetched_at" in asof and "as of " in asof and "clock(" in asof, asof
    view = _fn(src, "renderUpdateView")
    assert "u.fetch_note" in view, view


# ---- the history scan's judgement is a word, not only a colour (WCAG 1.4.1) ---------------------
def t82_a_late_or_stale_scan_says_so_in_words():
    src = home_src()
    word = _fn(src, "scanWord")
    assert "(overdue)" in word and "(stale)" in word, word
    for fn in ("scanBar", "renderSummary", "renderHistory"):
        assert "scanWord(" in _fn(src, fn), fn


def _blend(top, bottom, alpha):
    t = [int(top[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(bottom[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join("%02x" % round(x * alpha + y * (1 - alpha)) for x, y in zip(t, b))


def _rgba(value):
    m = re.fullmatch(r"rgb\((\d+) (\d+) (\d+) / (\.\d+|0\.\d+)\)", value)
    assert m, value
    return "#" + "".join("%02x" % int(m.group(i)) for i in (1, 2, 3)), float(m.group(4))


def t80_text_meets_aa_on_a_tinted_card_edge_with_a_row_track():
    """The worst real surface: a card's left-edge tint (9 % light, 14 % dark, every tile hue)
    under a row track. Text there must still reach 4.5:1."""
    for name, toks, tint in (("light", themes()[0], 0.09), ("dark", themes()[1], 0.14)):
        row, alpha = _rgba(toks["--row"])
        for hue in ("--viz-local", "--viz-remote", "--viz-vision", "--viz-accent"):
            surface = _blend(row, _blend(toks[hue], toks["--card"], tint), alpha)
            for fg in ("--fg", "--muted", "--link", "--good-ink", "--warn-ink", "--crit-ink"):
                ratio = contrast(toks[fg], surface)
                assert ratio >= 4.5, (name, hue, fg, surface, round(ratio, 2))


# ---- the review's four fixes (2026-11-19) -------------------------------------------------------
def t82_a_single_slot_engine_keeps_its_hue_at_any_load():
    """warn/crit mean "filling up": only for an engine with 2 or more slots, or one with calls
    waiting. A one-slot engine at 1 of 1 is simply busy, not an alarm."""
    src = home_src()
    lvl = _fn(src, "engineLevel")
    assert "row.limit >= 2" in lvl and "row.waiting" in lvl and "S.viz.level(f)" in lvl, lvl
    assert '"ok"' in lvl, lvl
    engines = _fn(src, "renderEngines")
    assert "engineLevel(row, f)" in engines and "S.viz.level(f)" not in engines, engines


def t82_the_scan_bar_keeps_its_hue_on_schedule_and_warns_only_when_overdue():
    src = home_src()
    lvl = _fn(src, "scanLevel")
    assert "scanFailed(scan)" in lvl and "SCAN_STALE * period" in lvl, lvl
    assert "age > period" in lvl, "overdue (past one cadence) is warn"
    failed = _fn(src, "scanFailed")
    assert "last_error" in failed and "last_attempt" in failed, failed
    assert "SCAN_LATE" not in src, "no warning while the scan is on schedule"
    bar = _fn(src, "scanBar")
    assert '"accent"' in bar and '"vision"' not in bar, "a calm identity hue, not orange"
    word = _fn(src, "scanWord")
    assert "(overdue)" in word and "(stale)" in word and "last attempt failed" in word, word


def t82_the_savings_sparkline_fills_its_card_with_the_totals_under_it():
    doc = Doc(markup_of(fragment("home")))
    _t, chart, anc = doc.by_id("home-savings-chart")
    assert not any("viz-row" in x.get("class", "") for x in anc), "not squeezed beside text"
    savings = _fn(home_src(), "renderSavings")
    assert "S.viz.spark(tokens," in savings, savings
    assert re.search(r"\{ width: \d+, height: (6[4-9]|7\d|80) \}", savings), "64-80 high"
    assert "best day" in savings, savings
    spark = _fn(script_of(_read(SHELL)), "spark")
    assert "size.width" in spark and "size.height" in spark, spark
    assert re.search(r"svg\.viz-spark\.wide\s*\{[^}]*width: 100%", style_of(_read(SHELL)))


def t82_the_savings_detail_chart_fills_its_card_with_a_y_scale():
    shell = script_of(_read(SHELL))
    cols = _fn(shell, "columns")
    assert "topText" in cols and "viz-grid" in cols, "a labelled line at the top value"
    css = style_of(_read(SHELL))
    rule = re.search(r"svg\.viz-columns\s*\{([^}]*)\}", css).group(1)
    assert "width: 100%" in rule and "max-width" not in rule, rule
    detail = _fn(home_src(), "savingsDetail")
    assert "S.viz.columns(" in detail and '"accent", "~" + number(' in detail, detail


# ---- the re-gate's findings (N1, N2, N4, N5) ------------------------------------------------------
def t84_back_steps_back_only_after_an_open_on_this_page():
    """N1: a tab opened straight at #home/engines has no history to step back through, so
    Back and Esc go to #home there; history.back() only to the entry it was opened from
    (the shared helper: history.state's drillFrom)."""
    shell = _fn(script_of(_read(SHELL)), "drilldown")
    assert "pending" in shell and "drillFrom" in shell and "history.back()" in shell, shell
    assert "active === $(\"panel-\" + o.panel)" in shell, "N5: focus on the panel"


def t95_check_waits_for_a_restart_or_an_action_and_keeps_the_payload_as_sent():
    src = home_src()
    assert '"home-update-check"' in re.search(r"function lockActions\(\) \{(.*?)\n  \}", src,
                                               re.S).group(1)
    shown = _fn(src, "renderUpdateButton")
    assert "restarting || acting" in shown, shown
    check = _fn(src, "checkForUpdates")
    assert "last.freshness.behind =" not in check and "checkedBehind = r.data.behind" in check
    want = _fn(src, "wantUpdate")                       # N3: not on every 10 s poll
    assert "UPDATE_REFRESH_MS" in want and "update === null" in want, want
    assert "UPDATE_REFRESH_MS = 60000" in src


TESTS = [t80_one_token_block_with_the_palette_in_both_themes,
         t80_text_colours_meet_aa_on_every_surface_in_both_themes,
         t80_no_external_font_script_or_url_and_a_system_font_stack,
         t80_the_dark_theme_gives_the_lockup_a_hairline_edge_and_the_light_theme_none,
         t81_every_card_of_every_tab_has_a_tile,
         t81_the_tiles_ring_left_border_and_tint_are_in_the_shell,
         t81_headings_rows_and_status_words,
         t81_the_shell_facts_helper_builds_label_value_rows,
         t82_charts_are_svg_built_by_script_with_a_text_equivalent,
         t82_load_bars_warn_at_75_and_crit_at_90,
         t82_setup_ring_from_the_summary_counts,
         t82_savings_sparkline_degrades_to_totals_without_a_series,
         t82_history_scan_age_against_its_cadence,
         t82_sticky_summary_bar_with_engines_setup_savings_and_scan,
         t84_cards_with_data_are_focusable_and_name_their_drill_down,
         t84_click_or_enter_opens_by_hash_and_controls_inside_do_not,
         t84_route_shows_the_detail_and_back_or_esc_return_to_the_cards,
         m5_home_has_no_click_through_code_of_its_own,
         t84_each_detail_renders_from_the_payload_with_text_equivalents,
         t84_back_steps_back_only_after_an_open_on_this_page,
         t95_check_waits_for_a_restart_or_an_action_and_keeps_the_payload_as_sent,
         t90_update_button_in_the_igorlm_card_when_behind,
         t90_update_confirm_lists_the_commits_as_text_and_says_igorlm_restarts,
         t80_text_meets_aa_on_a_tinted_card_edge_with_a_row_track,
         t82_a_late_or_stale_scan_says_so_in_words,
         t82_a_single_slot_engine_keeps_its_hue_at_any_load,
         t82_the_scan_bar_keeps_its_hue_on_schedule_and_warns_only_when_overdue,
         t82_the_savings_sparkline_fills_its_card_with_the_totals_under_it,
         t82_the_savings_detail_chart_fills_its_card_with_a_y_scale,
         t94_progress_state_line_is_live_and_the_log_tail_is_shown_as_text,
         t94_only_a_run_this_page_saw_makes_done_wait_for_the_restart,
         t95_check_for_updates_posts_the_check_route_and_renders_again,
         t95_the_updates_line_says_as_of_the_last_fetch_and_shows_the_fetch_note,
         t94_a_refusal_shows_the_changed_files_and_offers_the_stash_update,
         t94_the_restart_is_followed_by_the_shells_reconnect,
         t94_ec51_restart_and_app_control_wait_while_an_update_runs,
         t94_a_igorlm_without_the_update_route_says_so]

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
