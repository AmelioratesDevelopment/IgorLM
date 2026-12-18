#!/usr/bin/env python3
"""feature_settings_tui: the pure frame renderer (igorlm/tui_view.py).

Phase 4 covers T-14 (every Models display value as models.html produces it: the location and
catalog badges, presence, the ctx/live/fast/cooling-down facts, the context prompt, the
privacy warning, the candidates, the save messages) and T-12 for the confirmation and the line
editor.

Phase 2 covers T-12 (the credit on every screen, every line exactly `cols` wide, exactly `rows`
lines), T-13 (terminal-injection safety), T-15 (the Model catalog), T-16 (LM Studio and About,
and About while down), T-17's view half (the help overlay shows the keymap), EC-01 (below
40x10), EC-03 (a list longer than the screen) and EC-11 (Unicode, and its ASCII fallback).

Frames are built through the real reducer from the real-daemon fixtures; no stand-ins.
Stdlib only (system python3).

Run: python3 tests/test_tui_view.py (from the repo root)
"""
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

# Nothing here saves, but the down screen names `igorlmctl models`; staged like every suite
# that mentions it (T-39): HOME is throwaway and IGORLM_BALANCER names a closed port.
FILES = st.stage("igorlm-tui-view-")
import tui_fixtures as fx  # noqa: E402
from igorlm.credit import CREDIT  # noqa: E402

try:
    import tui_drive as td  # noqa: E402
    from igorlm import tui_model as tm  # noqa: E402
    from igorlm import tui_view as tv  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"tui modules not importable: {_exc}")
    td = tm = tv = None

STATE = fx.load("state_saved.json")
CATALOG = fx.load("catalog.json")
ENTRIES = fx.load("catalog_entries.json")
INVALID = fx.load("catalog_invalid.json")
LICENCE_LINE = "Licence: MIT"                 # the whole line, so no qualifier can follow "MIT"
PANELS = ("models", "catalog", "lmstudio", "about")
SIZES = ((80, 24), (60, 20), (40, 10), (32, 6), (20, 3))     # (cols, rows)


def text(lines):
    return "\n".join(lines)


def joined(lines):
    return " ".join(line.strip() for line in lines)


def check_frame(lines, rows, cols, what):
    assert len(lines) == rows, (what, len(lines), rows)
    for line in lines:
        assert tv.width(line) == cols, (what, cols, repr(line))
    assert CREDIT in joined(lines), (what, lines)


def with_overlay(s, *names):
    s, _ = td.keys(s, *names)
    return s


def screens(rows, cols):
    """Every Phase 2 screen kind at one size: four tabs loaded, four down, the help."""
    out = {}
    for p in PANELS:
        out[p + " loaded"] = td.loaded(p, STATE, CATALOG, rows=rows, cols=cols)
        out[p + " down"] = td.downed(p, rows=rows, cols=cols)
    out["help"] = with_overlay(td.loaded("catalog", STATE, CATALOG, rows=rows, cols=cols), "?")
    return out


def sized(s, rows, cols):
    s, _ = td.feed(s, tm.Resize(rows, cols))
    return s


# ---- T-12 / EC-01: the credit is on every frame ------------------------------------------
def t12_the_credit_is_on_every_screen_at_every_size():
    for cols, rows in SIZES:
        for what, s in screens(rows, cols).items():
            check_frame(tv.render(s), rows, cols, f"{what} {cols}x{rows}")


def t12_compose_reserves_the_credit_first():
    lines = tv.compose(["x" * 200] * 50, 10, 40)
    check_frame(lines, 10, 40, "compose")
    assert lines[-1].strip() == CREDIT
    narrow = tv.compose(["body"], 4, 20)
    assert narrow[-2].strip() and narrow[-1].strip() and CREDIT in joined(narrow[-2:]), narrow


def ec01_below_40x10_is_the_too_small_screen():
    for cols, rows in ((32, 6), (20, 3), (39, 24), (80, 9)):
        s = td.loaded("catalog", STATE, CATALOG, rows=rows, cols=cols)
        lines = tv.render(s)
        check_frame(lines, rows, cols, f"too small {cols}x{rows}")
        if rows >= 4:
            assert "too small" in text(lines).lower(), lines


# ---- T-13: nothing from the API can drive the terminal -------------------------------------
def t13_controls_and_escapes_never_reach_a_frame():
    evil = "a\x1b[2Jb\x07c\x9b1md\re\x00f\x1b]0;title\x07g"
    state = copy.deepcopy(STATE)
    for m in state["models"]:
        m["label"] = m["model"] = evil
    for e in state["selection"]["entries"]:
        e["label"] = evil
    cat = copy.deepcopy(CATALOG)
    cat["lmstudio"].update(home=evil, api=evil, app=evil)
    cat["lmstudio"]["guidance"]["text"] = evil + "\n" + evil
    cat["entries"][0]["display_name"] = evil
    cat["about"]["commit"] = evil
    for p in PANELS:
        s = td.loaded(p, state, cat)
        for lines in (tv.render(s), tv.render(with_overlay(s, "tab", "enter"))):
            for line in lines:
                bad = [c for c in line if ord(c) < 0x20 or 0x7f <= ord(c) <= 0x9f]
                assert not bad, (p, repr(line))
    assert tm.sanitize(evil) == "abcdefg", repr(tm.sanitize(evil))
    assert tm.sanitize("one\ntwo\tthree") == "one\ntwo three"


# ---- T-15: the Model catalog -------------------------------------------------------------------
def t15_catalog_cards_summaries_pins_and_install():
    s = td.loaded("catalog", STATE, ENTRIES, rows=80, cols=160)
    out = text(tv.render(s))
    approved, cand = ENTRIES["entries"]
    for c in (approved, cand):
        assert c["display_name"] in out, c["display_name"]
    assert "[approved]" in out and "[candidate, not approved]" in out
    assert "[not downloaded]" in out and "[hash mismatch]" in out
    assert "Install (disabled): " + approved["install"]["reason"] in out
    assert "View only: " + ENTRIES["actions"]["reason"] + "." in out
    assert "candidate entry is hidden" in out, "the candidates setting line"
    assert "Model key" not in out, "cards start collapsed"
    s, _ = td.keys(s, "tab", "enter")
    out = text(tv.render(s))
    for pin in ("Model key: qwen3.6-35b-a3b", "Size: 13.2 GB in 1 file",
                "Context length: 172032", "Parallel requests: 1", "GPU offload: max",
                "Flash attention: on", "K/V cache: q8_0 / q8_0", "K/V cache on GPU: on",
                "Runtime: llama.cpp 2.31.2 or later (2.25.2 ignored reasoning_effort=none)",
                "Needs: cuda, 16000 MiB GPU memory, 15000 MiB free disk",
                "Source: https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF (IQ3_XXS)",
                "Tested on: linux + cuda | NVIDIA 16 GB class | maintainer-server | 2026-08-31",
                "On this machine: [unknown] this machine's OS or GPU is not known",
                "Loaded here as qwen3.6-35b-a3b.", "missing: "):
        assert pin in out, (pin, out)
    s, _ = td.keys(s, "down", "enter")
    out = text(tv.render(s))
    assert "context_length: pinned 172032, loaded 8192" in out, out
    assert "flash_attention: not reported" in out and "No passing test record yet." in out


def t15_an_invalid_catalog_shows_its_problems():
    out = text(tv.render(td.loaded("catalog", STATE, INVALID, rows=40, cols=160)))
    assert "is invalid, so it offers nothing:" in out
    for p in INVALID["catalog"]["problems"]:
        assert p in out, p


# ---- T-16: LM Studio and About ------------------------------------------------------------------
def t16_lmstudio_facts_setup_and_guidance():
    s = td.loaded("lmstudio", STATE, CATALOG, rows=200, cols=160)
    out = text(tv.render(s))
    lm = CATALOG["lmstudio"]
    for fact in ("Install kind: none", "lms (command line): not found",
                 "LM Studio home: " + lm["home"], "App: -", "Models folder: " + lm["models_dir"],
                 "API: " + lm["api"] + ": not answering", "Runtime: not known",
                 "This machine: linux, GPU not known",
                 "Catalog actions: " + CATALOG["actions"]["reason"],
                 "LM Studio was not found on this machine."):
        assert fact in out, (fact, out)
    assert "IgorLM never runs them" in out, "the guidance is labelled as never run"
    for line in lm["guidance"]["text"].splitlines():
        assert line.strip() in out, line
    counts = CATALOG["setup"]["counts"]
    total = len(CATALOG["setup"]["checks"]) - counts.get("n/a", 0)
    assert f"{counts['ok']} of {total} checks ok" in out, out
    for c in CATALOG["setup"]["checks"]:
        assert c["title"] in out, c["title"]


def _lmstudio_with_s9_fix(fix):
    """The "Do this for me" line(s) of the LM Studio tab rendered wide, with check S9's fix
    replaced by `fix` (a plain dict)."""
    catalog = copy.deepcopy(CATALOG)
    s9 = [c for c in catalog["setup"]["checks"] if c["id"] == "S9"]
    assert len(s9) == 1, "the fixture must carry check S9"
    s9[0]["fix"] = fix
    lines = tv.render(td.loaded("lmstudio", STATE, catalog, rows=200, cols=200))
    return joined(line for line in lines if "Do this for me" in line)


ACT_TEXT = "To turn LM Link off, run:\n  lms link disable"


def m1_an_enabled_act_names_where_it_can_run():
    """The setup branch's shape: offer() adds label, enabled True and reason None."""
    out = _lmstudio_with_s9_fix({"kind": "act", "action": "A2", "text": ACT_TEXT,
                                 "label": "Turn LM Link off", "enabled": True, "reason": None,
                                 "will_run": ["lms", "link", "disable"],
                                 "undo": ["lms", "link", "enable"], "fingerprint": "f00d"})
    assert "Turn LM Link off" in out, out
    assert "Settings page in a browser" in out, out
    assert "igorlmctl setup --fix A2" in out, out
    assert "not available here" not in out and "()" not in out, out


def m1_a_disabled_act_keeps_its_reason():
    """This branch's fixture shape: no label, enabled False, a reason."""
    reason = "Confirmed setup actions arrive in the next update"
    out = _lmstudio_with_s9_fix({"kind": "act", "action": "A2", "text": ACT_TEXT,
                                 "enabled": False, "reason": reason})
    assert f"Do this for me: not available here ({reason})" in out, out
    assert "igorlmctl setup --fix" not in out, out


def m1_a_disabled_act_without_a_reason_prints_no_empty_brackets():
    """A reason that is None, empty or missing (the old shape) leaves no "()" behind."""
    for fix in ({"kind": "act", "action": "A2", "text": ACT_TEXT, "enabled": False,
                 "reason": None},
                {"kind": "act", "action": "A2", "text": ACT_TEXT, "reason": ""},
                {"kind": "act", "text": ACT_TEXT}):
        out = _lmstudio_with_s9_fix(fix)
        assert "Do this for me: not available here" in out, (fix, out)
        assert "()" not in out, (fix, out)
        assert "igorlmctl setup --fix" not in out, (fix, out)


def _the_licence_line_is_plain_mit(lines):
    """The About tab's licence is a panel line of its own (the text after the rail's "|") that
    says exactly "Licence: MIT"."""
    assert LICENCE_LINE in [line.partition("|")[2].strip() for line in lines], lines


def t16_about_loaded_and_down():
    lines = tv.render(td.loaded("about", STATE, CATALOG, cols=140))
    out = text(lines)
    a = CATALOG["about"]
    _the_licence_line_is_plain_mit(lines)
    for want in (CREDIT, "Commit: " + a["commit"],
                 f'Documentation: README.md, section "{a["docs"]["section"]}"'):
        assert want in out, (want, out)
    lines = tv.render(td.downed("about"))
    out = text(lines)
    _the_licence_line_is_plain_mit(lines)
    assert "Commit: IgorLM is not answering" in out, out
    assert out.count(CREDIT) >= 2, "the panel's credit and the footer's"


def l1_the_tui_and_the_catalog_name_one_licence():
    """The TUI shows its own copy of the licence while the daemon is down; it must be the one
    the catalog API serves (about.html's copy is pinned by test_settings_tabs)."""
    from igorlm import catalog_panel
    assert tv.LICENCE == catalog_panel.LICENCE == "MIT", (tv.LICENCE, catalog_panel.LICENCE)


def t16_the_down_screen_points_at_the_offline_tools():
    out = text(tv.render(td.downed("catalog", rows=30)))
    for want in ("IgorLM is not answering", td.DOWN_MESSAGE, "Retrying in 2 s",
                 "igorlmctl status", "systemctl --user status igorlm", "igorlmctl models"):
        assert want in out, (want, out)


# ---- T-17 (view half): the help overlay is the keymap ---------------------------------------
def t17_the_help_overlay_scrolls_through_every_binding():
    s = with_overlay(td.loaded("catalog", STATE, CATALOG, rows=24, cols=80), "?")
    seen = text(tv.render(s))
    for _ in range(60):
        s, _ = td.keys(s, "pgdn")
        seen += text(tv.render(s))
    for b in tm.KEYMAP:
        assert b.help in seen, b.help


# ---- EC-03: a list longer than the screen ---------------------------------------------------
def ec03_a_long_list_scrolls_and_the_credit_stays():
    state = copy.deepcopy(STATE)
    base_entry, base_item = state["selection"]["entries"][0], state["models"][0]
    state["selection"]["entries"] = [dict(base_entry, name=f"e{i:02}") for i in range(60)]
    state["models"] = [dict(base_item, name=f"e{i:02}", label=f"row {i:02}") for i in range(60)]
    s = td.loaded("models", state, CATALOG)
    s, _ = td.keys(s, "tab", *["down"] * 59)
    f = tv.frame(s)
    out = text(f.lines)
    assert "row 59" in out and "row 00" not in out, out
    check_frame(f.lines, 24, 80, "60 rows")
    assert f.lines[-1].strip() == CREDIT
    s, _ = td.feed(s, tm.Viewport("models", f.offset, f.max_offset))
    s, _ = td.keys(s, *["up"] * 59)
    assert "row 00" in text(tv.render(s))


# ---- EC-11: Unicode -----------------------------------------------------------------------------
def ec11_unicode_is_shown_or_replaced_and_never_overruns():
    state = copy.deepcopy(STATE)
    state["models"][0]["label"] = "café 模型 long-name"
    for ascii_only in (False, True):
        s = td.loaded("models", state, CATALOG, ascii_only=ascii_only)
        lines = tv.render(s)
        check_frame(lines, 24, 80, f"unicode ascii_only={ascii_only}")
        out = text(lines)
        if ascii_only:
            assert "caf? ?? long-name" in out and all(ord(c) < 128 for c in out), out
        else:
            assert "café 模型 long-name" in out, out
    for cols in (40, 41):
        assert tv.width(tv.fit("ab模型模型模型模型模型模型模型模型模型模型模型模型模型", cols, False)) == cols


# ---- EC-02 (view half) / M3: the help after a resize, wrapped at 40 columns -----------
def ec02_the_help_renders_after_a_resize_and_wraps():
    s = with_overlay(td.loaded("catalog", STATE, CATALOG), "?")
    s, _ = td.feed(s, tm.Resize(10, 40))
    check_frame(tv.render(s), 10, 40, "help 40x10")
    seen = ""
    for _ in range(len(tm.help_text(40)) + 2):
        seen += " ".join(x.strip(" |") for x in tv.render(s))
        s, _ = td.keys(s, "down")
    squeezed = " ".join(seen.split())
    for b in tm.KEYMAP:
        assert b.help in squeezed, ("wrapped, not cut", b.help)


# ---- H2/M4: a payload from another version never crashes the reducer or the view -----------
def _odd_payloads():
    yield {}, {}
    nulls = {k: None for k in STATE}, {k: None for k in CATALOG}
    yield nulls
    cat = copy.deepcopy(ENTRIES)
    for c in cat["entries"]:
        c.pop("id")
        c.update(size="big", runtime="llama", state={"diff": ["x"], "files": [None]},
                 tested_on=[None, {}])
    cat["lmstudio"].update(runtime="v1", machine="x", guidance="text")
    cat["about"] = "x"
    cat["setup"] = {"checks": [None, {"fix": "x", "engines": "y"}], "counts": None}
    yield {"models": [{"name": {}}], "selection": {"entries": [{"name": []}]}}, {}
    state = copy.deepcopy(STATE)
    state["models"].append({"label": "no name"})
    state["models"].append({"name": ["a list"]})
    cat["setup"]["checks"].append({"status": ["x"], "engines": [{"status": {}}]})
    cat["setup"]["counts"] = {"n/a": "two", "ok": []}
    state["selection"]["entries"].append({"enabled": True})
    yield state, cat


def h2_odd_payloads_render_without_a_crash():
    for state, cat in _odd_payloads():
        for p in PANELS:
            s = td.loaded(p, state, cat)
            for names in ((), ("tab", "enter"), ("tab", "down", "enter", "down", "up")):
                s2, _ = td.keys(s, *names)
                check_frame(tv.render(s2), 24, 80, f"odd payload on {p}")


def l1_the_credit_start_survives_where_it_cannot_fit():
    assert tv.compose(["x"], 1, 20)[0].strip() == "IgorLM, created by"

# ======== Phase 4: the Models tab ======================================================
BADGES = fx.load("state_badges.json")


def t14_models_rows_show_every_badge_presence_and_fact():
    out = text(tv.render(td.loaded("models", BADGES, CATALOG, rows=60, cols=160)))
    for want in ("local * autoload", "[this machine] [approved]",
                 "[LM Link peer] [catalog model, not verified here]",
                 "[this machine] [not in catalog]",
                 "qwen3.6-35b-a3b | loaded | ctx 65536 (backends.toml) | live 65536 (configured)"
                 " | fast: reasoning-effort",
                 "remote-qwen3.6-35b-a3b | downloaded | ctx 32768 (backends.toml) | live 32768 "
                 "(configured) | fast: reasoning-effort | cooling down",
                 "mine-b | presence unknown | ctx 8192 (saved) | fast: reasoning-effort",
                 "mine-b | not listed | context: LM Studio reports none, press c to enter one",
                 "Enabled and not on this machine (remote): file contents of calls "
                 "routed here leave this machine.",
                 "Saved model list, version 1.", "! " + BADGES["note"],
                 "qwen3-vl-4b-instruct  [unknown] [not in catalog]",
                 "qwen3-vl-4b-instruct | downloaded | vision | fast: assistant-prefill",
                 "Nothing here is used until you add and enable it.",
                 "From lms on this machine at", "Spread: < fill-first >", "Vision: < auto >",
                 "LM Studio connection: (default) " + BADGES["connection_default"]):
        assert want in out, (want, out)
    assert "[x]" in out and "[ ]" in out


def t14_the_migrated_source_line_and_no_candidates():
    doc = copy.deepcopy(fx.load("state_migrated.json"))
    doc["models"] = [m for m in doc["models"] if m["in_selection"]]
    out = text(tv.render(td.loaded("models", doc, CATALOG, rows=60, cols=160)))
    assert "Not saved yet: this list is backends.toml and the routing mode." in out
    assert "Nothing else to add." in out


def t14_save_messages_and_the_test_result_render():
    s = td.loaded("models", STATE, CATALOG, rows=60, cols=160)
    s, eff = td.keys(s, "tab", "J", "s")
    s, _ = td.answer(s, eff, lambda e: td.ok({"errors": ["bad entry"], "warnings": ["careful"]},
                                              status=400))
    s, eff = td.keys(s, "t")
    s, _ = td.answer(s, eff, lambda e: td.ok({"ok": True, "models": 3}))
    out = text(tv.render(s))
    for want in ("x bad entry", "! careful", "Test: reachable: 3 models listed",
                 "[unsaved edits]", "s: save   t: test   R or l: reload from disk"):
        assert want in out, (want, out)


def t12_the_confirmation_and_the_line_editor_carry_the_credit():
    for cols, rows in SIZES:
        base = td.loaded("models", STATE, CATALOG, rows=rows, cols=cols)
        dirty, _ = td.keys(base, "tab", "J")
        confirm, _ = td.keys(dirty, "q")
        editor, _ = td.keys(base, "tab", "tab", "tab", "down", "down", "enter", *"http://h:1")
        for what, s in (("confirm", confirm), ("editor", editor)):
            assert s.overlay and s.overlay.kind == what, (what, s.overlay)
            check_frame(tv.render(s), rows, cols, f"{what} {cols}x{rows}")
            s2, _ = td.feed(s, tm.Resize(rows + 5, cols + 7))        # EC-02 with a dialog
            check_frame(tv.render(s2), rows + 5, cols + 7, f"{what} resized")
    base = td.loaded("models", STATE, CATALOG)
    editor, _ = td.keys(base, "tab", "tab", "tab", "down", "down", "enter", *"http://h:1")
    f = tv.frame(editor)
    assert f.cursor and "> http://h:1" in f.lines[f.cursor[0]], (f.cursor, f.lines)
    row, col = f.cursor
    assert f.lines[row][col - 1] == "1" and f.lines[row][col] == " ", "after the last char"
    for rows, cols in ((10, 40), (12, 44), (24, 60)):              # M2: small sizes
        small = td.loaded("models", STATE, CATALOG, rows=rows, cols=cols)
        small, _ = td.keys(small, "tab", "tab", "tab", "down", "down", "enter", *"http://h:1")
        f = tv.frame(small)
        assert f.cursor and "> http://h:1" in f.lines[f.cursor[0]], (rows, cols, f.lines)
        assert any("Enter: accept" in line for line in f.lines), (rows, cols)


def t14_a_models_down_banner_keeps_the_buffer():
    s = td.loaded("models", STATE, CATALOG)
    s, eff = td.keys(s, "tab", "J", "s")
    s, _ = td.answer(s, eff, lambda e: td.down())
    out = text(tv.render(s))
    assert "Not saved, IgorLM is not answering" in out and "remote" in out, out


TESTS = [t12_the_credit_is_on_every_screen_at_every_size, t12_compose_reserves_the_credit_first,
         ec01_below_40x10_is_the_too_small_screen, t13_controls_and_escapes_never_reach_a_frame,
         t15_catalog_cards_summaries_pins_and_install, t15_an_invalid_catalog_shows_its_problems,
         t16_lmstudio_facts_setup_and_guidance, t16_about_loaded_and_down,
         l1_the_tui_and_the_catalog_name_one_licence,
         m1_an_enabled_act_names_where_it_can_run, m1_a_disabled_act_keeps_its_reason,
         m1_a_disabled_act_without_a_reason_prints_no_empty_brackets,
         t16_the_down_screen_points_at_the_offline_tools,
         t17_the_help_overlay_scrolls_through_every_binding,
         ec03_a_long_list_scrolls_and_the_credit_stays,
         ec11_unicode_is_shown_or_replaced_and_never_overruns,
         ec02_the_help_renders_after_a_resize_and_wraps, h2_odd_payloads_render_without_a_crash,
         l1_the_credit_start_survives_where_it_cannot_fit,
         t14_models_rows_show_every_badge_presence_and_fact,
         t14_the_migrated_source_line_and_no_candidates,
         t14_save_messages_and_the_test_result_render,
         t12_the_confirmation_and_the_line_editor_carry_the_credit,
         t14_a_models_down_banner_keeps_the_buffer]

if __name__ == "__main__":
    st.run(TESTS)
