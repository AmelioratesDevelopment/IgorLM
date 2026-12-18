#!/usr/bin/env python3
"""feature_settings_tui: the pure state and reducer (igorlm/tui_model.py).

Phase 4 covers T-06..T-10 (Models editing: reorder, toggle and the privacy list, add a
candidate as addCandidate does, the Save body, every save outcome), T-11's Models half (edits
survive tab switches), T-18 (confirmations for q and Reload), T-19's buffer half (edits kept
and Save disabled while down), EC-05 (a context budget as parseInt and n > 0 take it), EC-06
(an empty connection URL), EC-09's save half and EC-10 (a vision value not offered).

Phase 2 covers T-11 (the catalog, LM Studio and About half: re-fetched when shown again), T-17
(the keymap: help generated from it, no collisions, no modifier keys), T-19 (the daemon-down
backoff 2, 4, 8, 15, 15 s and `r`), EC-02 (a resize with the help open), EC-09 (a stale result
is dropped), EC-12 (key normalisation) and the shell (the rail's manual activation).

No stand-ins: the reducer is a plain function, fed settings_client.Result values built from the
real-daemon fixtures (tests/fixtures/tui). Stdlib only (system python3).

Run: python3 tests/test_tui_model.py (from the repo root)
"""
import copy
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402
import tui_fixtures as fx  # noqa: E402

try:
    import tui_drive as td  # noqa: E402
    from igorlm import tui_model as tm  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"tui_model not importable: {_exc}")
    td = tm = None

STATE = fx.load("state_saved.json")
CATALOG = fx.load("catalog.json")
CATALOG_PATH, STATE_PATH = "/settings/api/catalog", "/settings/api/state"
FORBIDDEN = re.compile(r"^(ctrl|shift|alt)-")
UNSHIFTED = set("abcdefghijklmnopqrstuvwxyz0123456789[]-=") | {
    "up", "down", "left", "right", "home", "end", "pgup", "pgdn", "enter", "esc", "tab",
    "space", "backspace", "delete"}
NEEDS_NO_UNSHIFTED = {"focus_prev", "redraw"}   # Tab cycles forward; frames redraw themselves


def paths(effects):
    return [e.path for e in td.requests(effects)]


# ---- the shell --------------------------------------------------------------------------
def shell_init_opens_the_panel_and_fetches_its_source():
    s, eff = tm.init("lmstudio", rows=24, cols=80, now=0.0)
    assert tm.TABS[s.tab][0] == "lmstudio" and paths(eff) == [CATALOG_PATH], (s.tab, eff)
    s, eff = tm.init(None, rows=24, cols=80, now=0.0)
    assert s.tab == 0 and paths(eff) == [STATE_PATH], eff


def shell_the_rail_moves_focus_and_enter_activates():
    s = td.loaded("catalog", catalog_doc=CATALOG)
    assert s.focus == "rail"
    s, eff = td.keys(s, "down")
    assert s.tab == 1 and s.rail == 2 and not eff, "manual activation: moving does not show"
    s, eff = td.keys(s, "enter")
    assert s.tab == 2 and paths(eff) == [CATALOG_PATH], (s.tab, eff)
    s, _ = td.keys(s, "home")
    assert s.rail == 0
    s, _ = td.keys(s, "end")
    assert s.rail == 3
    s, eff = td.keys(s, "1")
    assert s.tab == 0 and s.rail == 0 and paths(eff) == [STATE_PATH], eff


def shell_tab_cycles_the_focus_zones():
    s = td.loaded("catalog", catalog_doc=CATALOG)
    s, _ = td.keys(s, "tab")
    assert s.focus == "cards", s.focus
    s, _ = td.keys(s, "tab")
    assert s.focus == "rail", s.focus
    s, _ = td.keys(s, "btab")
    assert s.focus == "cards", s.focus


# ---- T-11: the read-only tabs re-fetch when shown again; Models does not ------------------
def t11_read_only_tabs_refresh_when_shown_again_models_does_not():
    s = td.loaded("catalog", catalog_doc=CATALOG)
    for key in ("3", "4", "2"):
        s, eff = td.keys(s, key)
        assert paths(eff) == [CATALOG_PATH], (key, eff)
        s, _ = td.answer(s, eff, lambda e: td.ok(CATALOG))
    s, eff = td.keys(s, "1")
    assert paths(eff) == [STATE_PATH], eff
    s, _ = td.answer(s, eff, lambda e: td.ok(STATE))
    s, eff = td.keys(s, "2", "1")
    assert paths(eff) == [CATALOG_PATH], "Models is loaded once, as the page's load hook"
    s, eff = td.keys(s, "r")
    assert paths(eff) == [], "r is unbound on Models: a keystroke cannot drop edits"


def t11_r_refreshes_the_read_only_tabs():
    for panel in ("catalog", "lmstudio", "about"):
        s = td.loaded(panel, catalog_doc=CATALOG)
        s, eff = td.keys(s, "r")
        assert paths(eff) == [CATALOG_PATH], (panel, eff)


# ---- T-17: one keymap drives dispatch and help ----------------------------------------------
def t17_the_help_is_generated_from_the_keymap():
    text = "\n".join(tm.help_lines())
    for b in tm.KEYMAP:
        assert b.help in text, b
        for k in b.keys:
            assert tm.key_label(k) in text, (b, k)


def t17_no_collisions_and_no_modifier_keys():
    seen = {}
    for b in tm.KEYMAP:
        assert b.action in tm.ACTIONS, f"{b.action} has no handler"
        for k in b.keys:
            assert (b.zone, k) not in seen, f"{k!r} is bound twice in {b.zone}"
            seen[b.zone, k] = b.action
            assert not FORBIDDEN.match(k) and k != "ctrl-s", k
        if b.action not in NEEDS_NO_UNSHIFTED:
            assert set(b.keys) & UNSHIFTED, f"{b.action} needs a modifier: {b.keys}"


# ---- T-19: down, then backoff ------------------------------------------------------------------
def t19_a_down_source_retries_at_2_4_8_15_15():
    s = td.downed("catalog")
    assert s.sources["catalog"].down == td.DOWN_MESSAGE
    fired = []
    for tenth in range(0, 500):
        now = tenth / 10
        s, eff = td.feed(s, tm.Tick(now))
        if td.requests(eff):
            fired.append(now)
            s, _ = td.answer(s, eff, lambda e: td.down())
    gaps = [b - a for a, b in zip([0.0] + fired, fired)]
    assert gaps[:5] == [2, 4, 8, 15, 15], (fired, gaps)
    s, eff = td.keys(s, "r")
    assert paths(eff) == [CATALOG_PATH], "r retries at once"
    s, _ = td.answer(s, eff, lambda e: td.ok(CATALOG))
    assert s.sources["catalog"].down is None and s.sources["catalog"].data
    s, eff = td.feed(s, tm.Tick(60.0))
    assert not eff, "an answered source stops retrying"


def t19_only_the_shown_source_retries():
    s = td.downed("about")
    s, eff = td.keys(s, "1")
    s, _ = td.answer(s, eff, lambda e: td.ok(STATE))
    s, eff = td.feed(s, tm.Tick(30.0))
    assert not eff, "the catalog source is not retried while Models is shown"


# ---- EC-02: a resize with an overlay open -------------------------------------------------
def ec02_a_resize_keeps_the_help_open():
    s = td.loaded("catalog", catalog_doc=CATALOG)
    s, _ = td.keys(s, "?")
    assert s.overlay and s.overlay.kind == "help"
    s, _ = td.feed(s, tm.Resize(10, 40))
    assert (s.rows, s.cols) == (10, 40) and s.overlay.kind == "help"
    s, _ = td.keys(s, "esc")
    assert s.overlay is None


# ---- EC-09: a stale result is dropped ------------------------------------------------------
def ec09_a_stale_result_is_dropped():
    s, first = tm.init("catalog", rows=24, cols=80, now=0.0)
    s, second = td.keys(s, "3")
    old, new = td.requests(first)[0], td.requests(second)[0]
    assert old.rid != new.rid
    stale = dict(CATALOG, entries=[])
    s2, eff = td.feed(s, tm.Result(old.rid, td.ok(stale)))
    assert s2.sources["catalog"].data is None and not eff, "superseded: dropped"
    s2, _ = td.feed(s2, tm.Result(new.rid, td.ok(CATALOG)))
    assert s2.sources["catalog"].data["entries"], "the current answer applies"
    s3, _ = td.feed(s2, tm.Result(new.rid, td.ok(stale)))
    assert s3.sources["catalog"].data["entries"], "an answer is applied once"


def ec09_results_are_sanitized_where_the_state_is_built():
    doc = dict(CATALOG, about=dict(CATALOG["about"], commit="ab\x1b[2Jcd\x07\x9b1m\r"))
    s = td.loaded("about", catalog_doc=doc)
    assert s.sources["catalog"].data["about"]["commit"] == "abcd", \
        s.sources["catalog"].data["about"]["commit"]


# ---- EC-12: key normalisation ---------------------------------------------------------------
def ec12_key_normalisation():
    cases = {"\x1b": ["esc"], "\x1b[Z": ["btab"], "\t": ["tab"], "\r": ["enter"],
             "\n": ["enter"], "\x7f": ["backspace"], "\x08": ["backspace"], "\x0c": ["redraw"],
             " ": ["space"], "ab": ["a", "b"], "\x1b[A": ["up"], "\x1bOB": ["down"],
             "\x1b[H": ["home"], "\x1bOF": ["end"], "\x1b[1~": ["home"], "\x1b[4~": ["end"],
             "\x1b[5~": ["pgup"], "\x1b[6~": ["pgdn"], "\x1b[3~": ["delete"],
             "\x1bx": ["alt-x"], "\x1b\x1b": ["esc", "esc"], "\x13": ["ctrl-s"],
             "\x1b[1;5A": [], "\x1b[1;2B": [], "\x1b[15~": [], "\x1b[24~a": ["a"],
             "\x1bOP": [], "\x1b[": ["alt-["], "\x1b[200~": []}
    for raw, want in cases.items():
        assert tm.normalise(raw) == want, (raw, tm.normalise(raw), want)
    assert tm.normalise("é") == ["é"]
    s = td.loaded("catalog", catalog_doc=CATALOG)
    s2, eff = td.keys(s, "ctrl-s", "alt-x")
    assert not eff and s2.tab == s.tab, "unbound keys do nothing"


# ---- purity, and the Models retry before a list exists (M1) ----------------------------
def purity_reduce_never_changes_its_input():
    import copy as _copy
    s = td.loaded("catalog", STATE, CATALOG)
    for ev in (tm.Key("tab"), tm.Key("enter"), tm.Key("pgdn"), tm.Tick(5.0), tm.Key("?"),
               tm.Viewport("catalog", 3, 9), tm.Key("3"), tm.Resize(30, 90)):
        before = _copy.deepcopy(s)
        s2, _ = tm.reduce(s, ev)
        assert s == before, f"{ev} changed its input"
        s = s2


def m1_r_reloads_models_while_no_list_is_loaded():
    s, eff = tm.init("models", rows=24, cols=80)
    s, _ = td.answer(s, eff, lambda e: td.ok({"error": "boom"}, status=500))
    assert s.buffer is None and s.sources["state"].error == "boom"
    s, eff = td.keys(s, "r")
    assert paths(eff) == [STATE_PATH], eff


def l4_a_viewport_for_another_tab_is_ignored():
    s = td.loaded("catalog", STATE, CATALOG)
    s, _ = td.feed(s, tm.Viewport("lmstudio", 7, 9))
    assert "lmstudio" not in s.scroll


def m2_invisible_format_characters_are_removed():
    assert tm.sanitize("a\u202eb\u200bc\u2028d\ufeffe") == "abcde"

# ======== Phase 4: Models editing parity ===============================================
BADGES = fx.load("state_badges.json")
MIGRATED = fx.load("state_migrated.json")
SELECTION_PATH, TEST_PATH = "/settings/api/selection", "/settings/api/test"


def models(doc=STATE):
    """A state on Models with `doc` loaded and the focus on the list."""
    s = td.loaded("models", doc, CATALOG)
    s, _ = td.keys(s, "tab")
    assert s.focus == "list", s.focus
    return s


def names(s):
    return [r["entry"]["name"] for r in s.buffer.rows]


def posts(effects):
    return [e for e in effects if isinstance(e, tm.Post)]


def t06_k_and_j_reorder_and_the_ends_are_no_ops():
    s = models()
    order = names(s)
    s, eff = td.keys(s, "K")
    assert names(s) == order and not s.buffer.dirty and not eff, "the first row cannot go up"
    s, _ = td.keys(s, "J")
    assert names(s) == [order[1], order[0]] + order[2:] and s.buffer.sel == 1 and s.buffer.dirty
    s, _ = td.keys(s, "[")                       # the unshifted alias
    assert names(s) == order and s.buffer.sel == 0
    s, _ = td.keys(s, *["down"] * len(order))
    last = names(s)
    s, _ = td.keys(s, "]")
    assert names(s) == last, "the last row cannot go down"


def t07_space_toggles_and_the_privacy_list_follows():
    s = models()
    assert tm.privacy_labels(s.buffer.rows) == ["remote"], tm.privacy_labels(s.buffer.rows)
    s, _ = td.keys(s, "down", "space")
    assert s.buffer.rows[1]["entry"]["enabled"] is False and s.buffer.dirty
    assert tm.privacy_labels(s.buffer.rows) == []
    s, _ = td.keys(s, "space")
    assert tm.privacy_labels(s.buffer.rows) == ["remote"]


def t08_add_builds_the_entry_as_add_candidate_does():
    discovered = next(m for m in MIGRATED["models"] if m["model"] == "mine-b")
    assert tm.entry_from_candidate(discovered) == {
        "name": "mine-b", "enabled": False, "autoload": False, "model": "mine-b",
        "url": discovered["url"], "context_budget": 8192, "parallel": 1}, discovered
    toml = dict(discovered, kind="toml", name="spare")
    assert tm.entry_from_candidate(toml) == {"name": "spare", "enabled": False,
                                             "autoload": False}
    bare = dict(discovered, context_budget=None, parallel=None)
    assert "context_budget" not in tm.entry_from_candidate(bare)
    s = models(MIGRATED)
    before = len(s.buffer.rows)
    want = s.buffer.candidates[0]["name"]
    s, _ = td.keys(s, "tab", "a")
    assert len(s.buffer.rows) == before + 1 and s.buffer.rows[-1]["entry"]["name"] == want
    assert want not in [m["name"] for m in s.buffer.candidates] and s.buffer.dirty
    s, _ = td.keys(s, "enter")
    assert len(s.buffer.rows) == before + 2, "Enter adds too"


def t09_save_posts_the_pages_body():
    s = models()
    s, eff = td.keys(s, "J", "s")
    (p,) = posts(eff)
    assert p.path == SELECTION_PATH, p
    assert p.body == {"version": STATE["version"], "selection": {
        "connection": {}, "spread": STATE["selection"]["spread"],
        "vision": STATE["selection"]["vision"], "entries": [r["entry"] for r in s.buffer.rows]}}
    s, eff = td.keys(s, "s")
    assert not posts(eff) and "in progress" in s.flash, "one save at a time"


def _saved(outcome_status="applied", message="Saved and applied."):
    doc = dict(STATE, version=STATE["version"] + 1)
    return {"outcome": {"status": outcome_status, "applied": outcome_status == "applied",
                        "ok": True, "version": doc["version"], "message": message},
            "warnings": ["a warning"], "state": doc}


def _save(s, result):
    s, eff = td.keys(s, "J", "s")
    return td.answer(s, eff, lambda e: result)[0]


def t10_every_save_outcome():
    s = _save(models(), td.ok(_saved()))
    assert not s.buffer.dirty and s.sources["state"].data["version"] == STATE["version"] + 1
    assert s.buffer.messages == [("ok", "Saved and applied."), ("ok", "a warning")]
    s = _save(models(), td.ok(_saved("written", "Written, not applied.")))
    assert s.buffer.messages[0] == ("warn", "Written, not applied.") and not s.buffer.dirty
    s = _save(models(), td.ok({"errors": ["bad entry"], "warnings": ["careful"]}, status=400))
    assert s.buffer.dirty and ("err", "bad entry") in s.buffer.messages
    assert ("warn", "careful") in s.buffer.messages
    newer = dict(STATE, version=9)
    s = _save(models(), td.ok({"error": "the list changed (version 9)", "state": newer},
                              status=409))
    assert not s.buffer.dirty and s.sources["state"].data["version"] == 9
    assert s.buffer.messages == [("err", "the list changed (version 9) "
                                         "This view now shows the current list.")]
    assert names(s) == [e["name"] for e in newer["selection"]["entries"]], "replaced"
    s = _save(models(), td.ok({"error": "busy"}, status=503))
    assert s.buffer.dirty and s.buffer.messages == [("err", "busy")]
    s = _save(models(), td.down())
    assert s.buffer.dirty and s.sources["state"].down and \
        s.buffer.messages[0][1].startswith("IgorLM did not answer")


def t11_edits_survive_tab_switches():
    s, _ = td.keys(models(), "J")
    rows, dirty = copy.deepcopy(s.buffer.rows), s.buffer.dirty
    s, eff = td.keys(s, "2")
    s, _ = td.answer(s, eff, lambda e: td.ok(CATALOG))
    s, eff = td.keys(s, "1")
    assert not td.requests(eff) and s.buffer.rows == rows and s.buffer.dirty == dirty


def t18_q_and_reload_ask_first_when_dirty():
    s, eff = td.keys(models(), "q")
    assert any(isinstance(e, tm.Quit) for e in eff), "clean: q quits at once"
    s, _ = td.keys(models(), "J")
    for key, want in (("q", tm.Quit), ("R", tm.Fetch), ("l", tm.Fetch)):
        asked, eff = td.keys(s, key)
        assert asked.overlay.kind == "confirm" and not eff, key
        kept, eff = td.keys(asked, "esc")
        assert kept.overlay is None and not eff and kept.buffer.rows == s.buffer.rows
        _, eff = td.keys(asked, "y")
        assert any(isinstance(e, want) for e in eff), (key, eff)
    s2, eff = td.keys(s, "R", "enter")
    assert not eff and s2.overlay is None and s2.buffer.dirty, "Enter means no: edits kept"
    s2, eff = td.keys(s, "R", "y")
    s2, _ = td.answer(s2, eff, lambda e: td.ok(STATE))
    assert not s2.buffer.dirty, "reloaded from disk"


def t19_while_down_the_buffer_stays_and_save_is_disabled():
    s = _save(models(), td.down())
    rows = copy.deepcopy(s.buffer.rows)
    s2, eff = td.keys(s, "s")
    assert not posts(eff) and tm.NOT_ANSWERING in s2.flash, s2.flash
    s2, eff = td.keys(s, "t")
    assert not posts(eff) and tm.NOT_ANSWERING in s2.buffer.test_result
    s2, eff = td.feed(s, tm.Tick(60.0))
    assert paths(eff) == [STATE_PATH], "the retry probes the daemon"
    s2, _ = td.answer(s2, eff, lambda e: td.ok(dict(STATE, version=7)))
    assert s2.sources["state"].down is None and s2.buffer.rows == rows and s2.buffer.dirty, \
        "a probe keeps the edits"


def ec05_a_context_budget_as_parseint_takes_it():
    for text, want in (("12", 12), (" 42", 42), ("12abc", 12), ("0", None), ("-5", None),
                       ("abc", None), ("", None), ("+7", 7), ("0x10", None)):
        got = tm.parse_int_js(text)
        assert (got if got and got > 0 else None) == want, (text, got)
    s = models(BADGES)
    s, _ = td.keys(s, *["down"] * 3)
    assert tm.needs_context(s.buffer.rows[3]["entry"], s.buffer.rows[3]["item"])
    for typed, want in (("8192", 8192), ("0", None), ("abc", None)):
        s2, _ = td.keys(s, "c", *list(typed), "enter")
        assert s2.overlay is None and s2.buffer.rows[3]["entry"].get("context_budget") == want, \
            (typed, s2.buffer.rows[3]["entry"])
    s2, _ = td.keys(s, "c", "9", "esc")
    assert "context_budget" not in s2.buffer.rows[3]["entry"] and not s2.buffer.dirty
    s2, _ = td.keys(s, "up", "c")
    assert s2.overlay is None, "c only where LM Studio reports no context length"


def ec06_an_empty_url_sends_no_connection_and_tests_the_default():
    s, _ = td.keys(models(), "tab", "tab", "down", "down", "enter", *list("http://x:1"), "enter")
    assert s.buffer.conn == "http://x:1" and s.buffer.dirty
    s2, eff = td.keys(s, "s")
    assert posts(eff)[0].body["selection"]["connection"] == {"url": "http://x:1"}
    s, _ = td.keys(s, "enter", *["backspace"] * 20, "enter")
    assert s.buffer.conn == ""
    s2, eff = td.keys(s, "s")
    assert posts(eff)[0].body["selection"]["connection"] == {}
    s2, eff = td.keys(s, "t")
    assert posts(eff)[0].body == {"url": STATE["connection_default"]}
    s2, _ = td.answer(s2, eff, lambda e: td.ok({"ok": True, "models": 3}))
    assert s2.buffer.test_result == "reachable: 3 models listed"
    s2, eff = td.keys(s, "t")
    s2, _ = td.answer(s2, eff, lambda e: td.ok({"ok": False, "error": "refused"}))
    assert s2.buffer.test_result == "unreachable: refused"
    s2, eff = td.keys(s, "t")
    s2, _ = td.answer(s2, eff, lambda e: td.ok({"error": "url is required"}, status=400))
    assert s2.buffer.test_result == "url is required"


def options_left_and_right_cycle_spread_and_vision():
    s, _ = td.keys(models(), "tab", "tab")
    assert s.focus == "options"
    spreads = STATE["spreads"]
    s, _ = td.keys(s, "right")
    assert s.buffer.spread == spreads[(spreads.index(STATE["selection"]["spread"]) + 1)
                                      % len(spreads)] and s.buffer.dirty
    s, _ = td.keys(s, "left", "down", "left")
    assert s.buffer.vision == s.buffer.visions[-1]


def ec09_m1_no_edit_or_save_while_a_reload_or_save_answers():
    s = models()
    s, reload = td.keys(s, "R")                  # clean: reloads at once
    for key in ("J", "space", "s"):
        s2, eff = td.keys(s, key)
        assert not posts(eff) and not s2.buffer.dirty and "loading" in s2.flash, (key, s2.flash)
    s, _ = td.answer(s, reload, lambda e: td.ok(STATE))
    s, eff = td.keys(s, "J", "s")
    for key in ("space", "K", "s"):
        s2, more = td.keys(s, key)
        assert not posts(more) and "save is in progress" in s2.flash, (key, s2.flash)
    s, _ = td.answer(s, eff, lambda e: td.ok(_saved()))
    s2, _ = td.answer(s, reload, lambda e: td.ok(dict(STATE, version=0)))
    assert s2.sources["state"].data["version"] == STATE["version"] + 1, "an old answer is dropped"


def h1_a_context_editor_across_a_buffer_replacement():
    s = models(BADGES)
    s, eff = td.keys(s, "J", "s")
    s, _ = td.keys(s, "down", "down", "down")
    shorter = copy.deepcopy(BADGES)
    shorter["selection"]["entries"] = shorter["selection"]["entries"][:1]
    s, _ = td.answer(s, eff, lambda e: td.ok({"error": "stale", "state": shorter}, status=409))
    assert len(s.buffer.rows) == 1 and s.buffer.sel == 0
    s = models(BADGES)
    s, _ = td.keys(s, *["down"] * 3, "c", "5")
    assert s.overlay.kind == "editor" and s.overlay.target == "mine-c"
    s.buffer.rows.reverse()                       # what a replacement could leave under it
    s2, _ = td.keys(s, "enter")
    row = next(r for r in s2.buffer.rows if r["entry"]["name"] == "mine-c")
    assert row["entry"]["context_budget"] == 5, "the budget lands on its own entry, by name"
    s, _ = td.keys(models(BADGES), *["down"] * 3, "c", "7")
    s.overlay.target = "gone"
    s2, _ = td.keys(s, "enter")
    assert not s2.buffer.dirty and "no longer in the list" in s2.flash


def m3_a_second_test_supersedes_the_first():
    s, first = td.keys(models(), "t")
    s, second = td.keys(s, "t")
    s, _ = td.answer(s, first, lambda e: td.ok({"ok": True, "models": 1}))
    assert s.buffer.test_result == "testing...", "the first test's answer is dropped"
    s, _ = td.answer(s, second, lambda e: td.ok({"ok": True, "models": 2}))
    assert s.buffer.test_result == "reachable: 2 models listed"


def l5_a_save_keeps_the_cursor_and_the_test_result():
    s, eff = td.keys(models(), "t")
    s, _ = td.answer(s, eff, lambda e: td.ok({"ok": True, "models": 2}))
    s, eff = td.keys(s, "J", "s")
    s, _ = td.answer(s, eff, lambda e: td.ok(_saved()))
    assert s.buffer.sel == 1 and s.buffer.test_result == "reachable: 2 models listed"


def ec10_a_vision_value_not_offered_is_kept():
    doc = copy.deepcopy(STATE)
    doc["selection"]["vision"] = "gone-model"
    b = tm.build_buffer(doc)
    assert b.visions == doc["vision_choices"] + ["gone-model"] and b.vision == "gone-model"


def line_edit_inserts_moves_and_deletes():
    v, c = "", 0
    for k in "abc":
        v, c = tm.line_edit(v, c, k)
    assert (v, c) == ("abc", 3)
    for k, want in (("left", ("abc", 2)), ("backspace", ("ac", 1)), ("home", ("ac", 0)),
                    ("delete", ("c", 0)), ("end", ("c", 1)), ("space", ("c ", 2)),
                    ("right", ("c ", 2)), ("é", ("c é", 3)), ("up", ("c é", 3))):
        v, c = tm.line_edit(v, c, k)
        assert (v, c) == want, (k, v, c)


TESTS = [shell_init_opens_the_panel_and_fetches_its_source,
         shell_the_rail_moves_focus_and_enter_activates, shell_tab_cycles_the_focus_zones,
         t11_read_only_tabs_refresh_when_shown_again_models_does_not,
         t11_r_refreshes_the_read_only_tabs, t17_the_help_is_generated_from_the_keymap,
         t17_no_collisions_and_no_modifier_keys, t19_a_down_source_retries_at_2_4_8_15_15,
         t19_only_the_shown_source_retries, ec02_a_resize_keeps_the_help_open,
         ec09_a_stale_result_is_dropped, ec09_results_are_sanitized_where_the_state_is_built,
         ec12_key_normalisation, purity_reduce_never_changes_its_input,
         m1_r_reloads_models_while_no_list_is_loaded, l4_a_viewport_for_another_tab_is_ignored,
         m2_invisible_format_characters_are_removed,
         t06_k_and_j_reorder_and_the_ends_are_no_ops,
         t07_space_toggles_and_the_privacy_list_follows,
         t08_add_builds_the_entry_as_add_candidate_does, t09_save_posts_the_pages_body,
         t10_every_save_outcome, t11_edits_survive_tab_switches,
         t18_q_and_reload_ask_first_when_dirty,
         t19_while_down_the_buffer_stays_and_save_is_disabled,
         ec05_a_context_budget_as_parseint_takes_it,
         ec06_an_empty_url_sends_no_connection_and_tests_the_default,
         options_left_and_right_cycle_spread_and_vision,
         ec09_m1_no_edit_or_save_while_a_reload_or_save_answers,
         h1_a_context_editor_across_a_buffer_replacement, m3_a_second_test_supersedes_the_first,
         l5_a_save_keeps_the_cursor_and_the_test_result, ec10_a_vision_value_not_offered_is_kept,
         line_edit_inserts_moves_and_deletes]

if __name__ == "__main__":
    st.run(TESTS)
