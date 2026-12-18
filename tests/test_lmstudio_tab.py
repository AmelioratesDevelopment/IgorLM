#!/usr/bin/env python3
"""Static checks of the LM Studio tab and the reversal text (plan feature_lmstudio_management:
T-31 (FR-20), T-32 (FR-21), the dialog half of FR-14, and FR-18 on the page).

  T-31  the old sentence ("never installs or updates LM Studio or its runtimes") appears in no
        UI or code string and not in the README; the new intro is in the tab, the TUI and the
        README; first-install guidance still says IgorLM never runs those steps
  T-32  the tab has the LM Studio, Runtimes and Server settings cards with `data-tile`, the
        Runtimes card drills down (#lmstudio/runtimes) through the shared S.drilldown, and it
        shows "Update available" badges and the other extensions read-only
  FR-14 the confirm dialog offers Now / When idle / Unload first for a disruptive action and
        posts management actions to their own route with the choice
  FR-18 every action button follows its offer's `enabled` (view-only hosts get the reason)

HERMETIC: reads files only. Stdlib only.

Run: python3 tests/test_lmstudio_tab.py (from the repo root)
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import tui_view  # noqa: E402

TAB = os.path.join(ROOT, "igorlm", "settings_panels", "lmstudio.html")
OLD = re.compile(r"never\s+installs\s+or\s+updates\s+LM\s+Studio", re.I)
NEW = "never installs LM Studio and never runs anything as administrator"


def _read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def _flat(text):
    return " ".join(text.split())


def t31_the_reversal_text_is_everywhere_and_the_old_sentence_nowhere():
    hits = []
    for folder in ("igorlm", "bin"):
        for dirpath, dirs, files in os.walk(os.path.join(ROOT, folder)):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for name in files:
                if name.endswith((".py", ".html", ".sh")) or folder == "bin":
                    path = os.path.join(dirpath, name)
                    if OLD.search(_flat(_read(path))):
                        hits.append(os.path.relpath(path, ROOT))
    if OLD.search(_flat(_read(os.path.join(ROOT, "README.md")))):
        hits.append("README.md")
    assert hits == [], hits
    assert NEW in _flat(_read(TAB)), "the tab's intro"
    assert NEW in _flat(tui_view.LMSTUDIO_INTRO), "the TUI's intro"
    assert NEW in _flat(_read(os.path.join(ROOT, "README.md"))), "the README"
    assert "IgorLM never runs them" in _flat(_read(TAB)), "first install stays guide-only"


def t32_the_three_cards_the_drill_down_and_the_badges():
    html = _read(TAB)
    for card, tile in (("lms-version", "local"), ("lms-runtimes", "local"),
                       ("lms-server", "local")):
        m = re.search(r'<article[^>]*id="' + card + r'"[^>]*>', html, re.S)
        assert m and f'data-tile="{tile}"' in m.group(0), card
    assert re.search(r'id="lms-runtimes"[^>]*data-drill="runtimes"', html, re.S)
    assert 'href="#lmstudio/runtimes"' in html and "drill-link" in html
    assert "S.drilldown(" in html and "route: drills.route" in html
    assert "Update available" in html and "badge" in html
    assert "Other LM Studio extensions" in html
    assert 'id="lms-check"' in html, "the Check for updates button"


def t_fr14_the_dialog_offers_when_choices_and_posts_to_the_offers_route():
    html = _read(TAB)
    assert re.search(r'<fieldset[^>]*id="lms-confirm-when"', html), "the when choices"
    for value in ("now", "when-idle", "unload-first"):
        assert f'value="{value}"' in html, value
    assert "fix.route" in html and "body.when" in html, "the route and the choice are posted"
    assert "fix.busy" in html, "Now says why it is not available while LM Studio is busy"


def t_fr18_every_action_button_follows_its_offer():
    html = _read(TAB)
    assert html.count("!offer.enabled") + html.count("!fix.enabled") >= 2, \
        "the setup fixes and the management offers both disable from the offer"


TESTS = [t31_the_reversal_text_is_everywhere_and_the_old_sentence_nowhere,
         t32_the_three_cards_the_drill_down_and_the_badges,
         t_fr14_the_dialog_offers_when_choices_and_posts_to_the_offers_route,
         t_fr18_every_action_button_follows_its_offer]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
