#!/usr/bin/env python3
"""feature_model_profiles Phase 4: the pages (static source checks, as the dashboard suites do).

Pinned here (the plan's Test Plan IDs):

  * T-17  home.html has the "Model configuration" card (the vision hue, its titled heading,
          the CPU / GPU / Auto selector built from the payload's three labelled placements,
          the status word as text, "Use approved settings"); models.html has the Configuration
          editor (a section in the vision hue saying its controls apply at once and are not
          part of Save, a <details> per catalog model, a labelled placement <select>, the
          disabled reason of a setting that cannot apply, the status badge beside FR-14's
          catalog badge, and the Options tile's "Runs on" line). The exact text "Custom
          configuration: not approved" is a constant of each page. Scripts stay nonce'd and
          build the DOM (no innerHTML or its relatives).
  * T-24  (its page half) catalog.html shows a card's "served" line with its link.
  * FR-8 of bug_vision_cpu_host_ram: both panels carry the CPU vision engine's host-RAM
          refusal line, filled from the payload's vision_ram block and hidden without one.

Static reads only; nothing is mocked.

Run: python3 tests/test_profiles_pages.py
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from test_dashboard_page import Doc, fragment, markup_of, script_of  # noqa: E402

CUSTOM = '"Custom configuration: not approved"'
RESET = '"Use approved settings"'
BANNED = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write")


def _scripts_are_nonced_and_build_the_dom(text):
    for tag in re.findall(r"<script[^>]*>", text):
        assert 'nonce="{{NONCE}}"' in tag, tag
    script = script_of(text)
    for banned in BANNED:
        assert banned not in script, banned
    return script


# ---- T-17: Home's card ------------------------------------------------------------------------
def t17_home_has_the_model_configuration_card():
    text = fragment("home")
    doc = Doc(markup_of(text))
    tag, a, _anc = doc.by_id("home-models")
    assert tag == "article" and a.get("data-tile") == "vision", a
    assert a.get("aria-labelledby") == "home-models-title", a
    tag, _a, _anc = doc.by_id("home-models-title")
    assert tag == "h3"
    assert "Model configuration" in markup_of(text)
    tag, a, _anc = doc.by_id("home-models-placement")
    assert a.get("role") == "group" and a.get("aria-labelledby"), a
    for ident in ("home-models-list", "home-models-where", "home-models-refusal",
                  "home-models-note"):
        doc.by_id(ident)
    script = _scripts_are_nonced_and_build_the_dom(text)
    assert CUSTOM in script and RESET in script
    assert '"/settings/api/profiles/set"' in script and '"/settings/api/profiles/reset"' in script
    assert "renderProfiles(d.profiles" in script, "Home renders the payload's block"
    assert "block.placements" in script, "the three placements come from the payload"
    assert "status_word" in script, "the status is a word, not a colour alone"


def t17_home_placement_choices_post_the_set_route():
    script = script_of(fragment("home"))
    assert re.search(r'setting: "vision_placement"', script), "the selector posts the setting"
    assert re.search(r"choice\(\$\(\"home-models-placement\"\)", script), \
        "the selector is the house's choice() group (keyboard, aria-pressed)"


# ---- T-17: the Models tab editor ------------------------------------------------------------------
def t17_models_has_the_configuration_editor():
    text = fragment("models")
    doc = Doc(markup_of(text))
    tag, a, _anc = doc.by_id("profiles")
    assert tag == "section" and a.get("data-tile") == "vision", a
    flat = " ".join(markup_of(text).split())
    assert "Model configuration" in flat and "apply at once" in flat and "not part of Save" in flat
    doc.by_id("profiles-list")
    doc.by_id("vision-runs")
    script = _scripts_are_nonced_and_build_the_dom(text)
    assert CUSTOM in script and RESET in script
    assert 'el("details"' in script and '"Configuration"' in script, "a disclosure per model"
    assert 'el("select"' in script and 'setAttribute("aria-label"' in script, \
        "the placement select is labelled"
    assert "applicability" in script, "a setting that cannot apply says why"
    assert '"/settings/api/profiles"' in script and '"/settings/api/profiles/set"' in script
    assert "profileBadge(" in script, "a status badge beside the catalog badge"
    assert "Runs on: " in script
    tag, a, _anc = doc.by_id("profiles-msg")
    assert a.get("role") == "status" and a.get("aria-live") == "polite", a
    assert '"Apply"' in script and 'sel.addEventListener("change"' not in script, \
        "a placement applies on an explicit button, never on each arrow key (gate M6)"
    assert "restoreEditor(" in script, "a rebuild keeps focus and the open disclosures"
    assert "the whole tested combination" in script and "row.runtime" in script, \
        "the Models card explains the runtime case (user decision 2026-11-23)"


# ---- bug_vision_cpu_host_ram FR-8: the host-RAM refusal on both panels -----------------------
def fr8_both_panels_show_the_cpu_vision_engines_host_ram_refusal():
    """FR-8 (OD-9): Home's Model configuration card and the Models tab each carry one status
    line for the CPU vision engine's host-RAM refusal, filled from the payload's vision_ram
    block (its text) and hidden when the block is null."""
    home = fragment("home")
    tag, a, _anc = Doc(markup_of(home)).by_id("home-models-ram")
    assert tag == "p" and a.get("role") == "status" and "hidden" in a, a
    assert 'shownIf($("home-models-ram"), block.vision_ram ? block.vision_ram.text : "")' in \
        script_of(home)
    models = fragment("models")
    tag, a, _anc = Doc(markup_of(models)).by_id("vision-ram")
    assert a.get("role") == "status" and "hidden" in a.get("class", ""), a
    script = script_of(models)
    assert 'message($("vision-ram"), "warn", ram.text)' in script, "shown with its text"
    assert 'show($("vision-ram"), false)' in script, "hidden when no refusal stands"


# ---- T-24 (page half): the catalog card's served line ---------------------------------------------
def t24_the_catalog_card_shows_how_a_vision_model_is_served():
    script = _scripts_are_nonced_and_build_the_dom(fragment("catalog"))
    assert "c.served" in script and "servedRow(" in script, "the card shows the served line"


TESTS = [t17_home_has_the_model_configuration_card,
         t17_home_placement_choices_post_the_set_route,
         t17_models_has_the_configuration_editor,
         fr8_both_panels_show_the_cpu_vision_engines_host_ram_refusal,
         t24_the_catalog_card_shows_how_a_vision_model_is_served]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                                       # report and go on
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
