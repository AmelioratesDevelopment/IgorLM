#!/usr/bin/env python3
"""feature_claude_code_plugin T-10 (NFR-3, Task 2.3, decision D-1): the doctrine's size budget.

The plugin injects docs/claude-instructions.md as one SessionStart `additionalContext` field.
Claude Code caps that field at 10,000 characters (plan fact F-7); over the cap it writes the
text to a file and shows Claude only a 2,000-character preview, which silently guts the
doctrine. The test limit is 9,900, 100 under the cap; Task 2.3's trim (57dbf8f) left the
file several hundred characters under it, so ordinary doctrine edits do not trip it.

This is the only whole-file size limit. tests/test_clew_build.py T-16 is a growth limit on
clew_build's own addition: it measures the one row that names clew_build against that row's
length before clew_build, so doctrine edits outside that row never move it.

Characters, not bytes: the cap counts characters, and the doctrine holds multi-byte ones
(em dashes, arrows, the warning sign).

MOCKING (RULE 5): none.

Run: python3 tests/test_doctrine_budget.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCTRINE = os.path.join(ROOT, "docs", "claude-instructions.md")
SESSIONSTART_CAP = 10_000          # Claude Code's additionalContext limit (F-7)
TEST_LIMIT = 9_900                 # NFR-3: 100 characters of headroom under the cap


def t10_the_doctrine_fits_the_sessionstart_cap():
    """T-10: len(doctrine) <= 9,900 characters; the message names the cap and the options."""
    with open(DOCTRINE, encoding="utf-8") as f:
        size = len(f.read())
    assert size <= TEST_LIMIT, (
        f"docs/claude-instructions.md is {size:,} characters; the limit is {TEST_LIMIT:,}. "
        f"Claude Code caps a SessionStart additionalContext field at {SESSIONSTART_CAP:,} "
        "characters (F-7) and past it shows Claude only a 2,000-character preview. "
        "Options: trim the doctrine (cut repetition and wording, never a rule), or fall back "
        "to the hybrid (install.sh keeps the doctrine in CLAUDE.md; the plugin carries only "
        "the hooks, D-1(b)).")


TESTS = [t10_the_doctrine_fits_the_sessionstart_cap]

if __name__ == "__main__":
    failed = 0
    for test in TESTS:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
