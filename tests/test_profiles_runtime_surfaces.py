#!/usr/bin/env python3
"""feature_model_profiles × feature_lmstudio_management: the runtime surfaces agree (the merge
gate of integration/pilot 0c15c33, findings M2, L1, L2 and L4).

Pinned here:

  * M2  S12's advice for a runtime below the minimum, and for an untested one, names the
        tested runtime(s) when the approved profile has them, so following it never leaves
        S16 "not approved"; with no tested runtime the old "a newer one" advice stays.
  * L2  one wording for LM Studio's place: S12's fix, S16's fix and doctor's runtime fix
        (profiles_api.RUNTIME_FIX) all say "in LM Studio (Runtime)" and point at the LM Studio
        tab's Runtimes card (catalog.RUNTIMES_CARD).
  * L1  the Runtimes card marks the versions tested for the approved profile
        (lmstudio_manage.runtimes_card(..., tested=)), and the page shows the mark on the card
        and in its Details view.
  * L4  the TUI's LM Studio intro says what the tab does for runtimes, as the README does: it
        lists them and the versions LM Studio offers; it does not claim to update them.

Real files only (a temp LM Studio home with runtime folders); nothing is mocked.

Run: python3 tests/test_profiles_runtime_surfaces.py
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from igorlm import catalog  # noqa: E402
from igorlm import lmstudio_manage as lm  # noqa: E402
from igorlm import lmstudio_runtimes as lr  # noqa: E402
from igorlm import profiles_api  # noqa: E402
from igorlm import setup_fixes  # noqa: E402
from igorlm import tui_view  # noqa: E402
import profile_fixtures as pf  # noqa: E402

RT = "llama.cpp-linux-x86_64-nvidia-cuda12-avx2"
TESTED = f"{RT} 2.31.2"
PLACE = "in LM Studio (Runtime)"


def _sel(version):
    return {"name": RT, "version": version}


def m2_too_old_and_untested_advice_names_the_tested_runtime():
    chat = pf.chat()
    records = chat["tested"]
    old = catalog.runtime_match(chat, records, _sel("2.25.2"))
    assert old.tier == catalog.TIER_TOO_OLD and TESTED in old.reason, old.reason
    assert catalog.RUNTIMES_CARD in old.reason and PLACE in old.reason, old.reason
    new = catalog.runtime_match(chat, records, _sel("2.80.1"))
    assert new.tier == catalog.TIER_NOT_APPROVED and new.reason.count(TESTED) == 1, new.reason
    assert "(or download) a tested runtime" in new.reason, new.reason
    assert catalog.RUNTIMES_CARD_MARKS in new.reason and PLACE in new.reason, new.reason
    assert "(or download) a tested runtime" in old.reason, \
        "re-gate M1: a tested one may need downloading"
    bare = catalog.runtime_match(chat, [], _sel("2.25.2"))
    assert "a newer one" in bare.reason and catalog.RUNTIMES_CARD in bare.reason, bare.reason
    assert catalog.runtime_verdict(chat, _sel("2.25.2"))[1].endswith(
        catalog.tested_runtime_advice(())), "fit()'s reason keeps the no-records advice"


def l2_one_wording_for_lm_studios_place():
    s12 = setup_fixes.fix_for("Linux", "S12").text
    s16 = setup_fixes.fix_for("Linux", "S16").text
    for text in (s12, s16, profiles_api.RUNTIME_FIX):
        assert PLACE in text, text
        assert catalog.RUNTIMES_CARD in text.replace("The LM Studio", "the LM Studio"), text
    assert "Runtime settings" not in s16 + profiles_api.RUNTIME_FIX


def l1_the_runtimes_card_marks_the_tested_versions():
    with tempfile.TemporaryDirectory() as d:
        home = os.path.join(d, "lmhome")
        for n in (RT + "-2.80.1", RT + "-2.31.2"):
            os.makedirs(os.path.join(home, "extensions", "backends", n))
        inv = lr.inventory(home, (RT, "2.80.1"))
        card = lm.runtimes_card(inv, None, tested=(TESTED, f"{RT} 2.79.0"))
        fam = next(f for f in card["families"] if f["name"] == RT)
        assert fam["tested"] == ["2.31.2"], fam
        assert card["tested_missing"] == [f"{RT} 2.79.0"], card
        assert lm.runtimes_card(inv, None)["families"][0]["tested"] == []
    with open(os.path.join(ROOT, "igorlm", "settings_panels", "lmstudio.html")) as f:
        page = f.read()
    assert 'var TESTED_MARK = "tested for the approved profile";' in page
    card_line = page[page.index("function familyLine"):page.index("function renderRuntimes")]
    detail = page[page.index("function drawDetail"):page.index("function titleOf")]
    assert "TESTED_MARK" in card_line and "TESTED_MARK" in detail, \
        "the card line and the Details view both show the mark"
    assert "rt.tested_missing" in page, "a tested runtime that is not installed is named"


def m2_the_models_card_explains_a_missing_runtime_folder_in_the_shared_words():
    """Re-gate M2: the Models card's runtime text covers the not-installed tier and takes its
    fix from the block (profiles_api.RUNTIME_FIX), the one wording."""
    with open(os.path.join(ROOT, "igorlm", "settings_panels", "models.html")) as f:
        page = f.read()
    text = page[page.index("var RUNTIME_WHY"):page.index("function profileEntry")]
    assert '"not-installed"' in text and "folder is missing" in text, text
    assert "profiles.runtime_fix" in text and "Select a tested runtime in LM" not in text
    from profile_fixtures import LAPTOP
    block = profiles_api.block(profiles_api.Ports(
        machine=lambda: LAPTOP, applies=lambda: True, placement=lambda: None,
        in_use=lambda: {}, changed=lambda _e: None,
        state_dir=lambda: tempfile.mkdtemp(), entries=lambda: [pf.chat()]))
    assert block["runtime_fix"] == profiles_api.RUNTIME_FIX


def l4_the_tui_intro_says_what_the_tab_does_for_runtimes():
    intro = " ".join(tui_view.LMSTUDIO_INTRO.split())
    assert "how to update them" not in intro, intro
    assert "lists its runtimes and the versions LM Studio offers" in intro, intro
    assert "never installs LM Studio and never runs anything as administrator" in intro


TESTS = [m2_too_old_and_untested_advice_names_the_tested_runtime,
         l2_one_wording_for_lm_studios_place,
         l1_the_runtimes_card_marks_the_tested_versions,
         l4_the_tui_intro_says_what_the_tab_does_for_runtimes,
         m2_the_models_card_explains_a_missing_runtime_folder_in_the_shared_words]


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
