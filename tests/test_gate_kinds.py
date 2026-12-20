#!/usr/bin/env python3
"""Tests for igorlm/gate_kinds.py's `# direct` grammar and reason vocabulary
(feature_igorlm_share_boost Phase C, C.5 and C.6; FR-25, FR-26, FR-27).

The Bash gate and the effectiveness analyzer read the `# direct` escape through ONE grammar,
so the gate's bypass and the report's census cannot disagree. Pinned:

  T-C10  a bare marker is (True, None),
  T-C11  the reason after `:`, `-`, a dash or `(...)`, or after nothing, is kept, stripped,
  T-C12  `# directory` and `# direct_x` are not the marker; `#direct` is,
  T-C13  a whitespace-only, punctuation-only, too-short or placeholder reason is bare,
  T-C14  the marker is case-insensitive; inside quotes it still counts (documented),
  T-C15  reason_category's table: first match wins, eight categories,
  FR-27  the bare-direct fix-it is one line with FIXIT_MARK and no GATE_MARK, its kind is
         `bash:bare-direct`, and only real redirects count as redirect kinds,
  FR-25  every rule A-F redirect now names `# direct: <reason>`, never a bare marker,
  T-03   (feature_offset_gaps_phase5 FR-1, FR-2) the three view redirects take the gate's
         threshold from their caller, name `excerpt=True` before the insist / `# direct`
         escape, and never hold a literal 120 of their own,
  T-3.7  the clew gate's redirect (feature_offset_gaps_round2 FR-3.3) carries GATE_MARK, is
         its own redirect kind `clew:dossier`, names clew_digest (clew_explore for a walk)
         with the root and subjects, offers the repeat escape, and stays within 400 chars.

Pure functions; nothing is mocked. Stdlib only.

Run: python3 tests/test_gate_kinds.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import gate_kinds as gk  # noqa: E402

M = gk.direct_marker


def t_c10_a_bare_marker_has_no_reason():
    for cmd in ("ls -la # direct", "ls # direct  ", "tail big.log  # direct\n"):
        assert M(cmd) == (True, None), (cmd, M(cmd))
    assert M("ls -la") == (False, None)
    assert M("") == (False, None)


def t_c11_reasons_after_each_separator():
    cases = {"sed -n '1,300p' f.c # direct: need exact lines": "need exact lines",
             "cat f # direct - small file": "small file",
             "cat f # direct (quoting it verbatim)": "quoting it verbatim",
             "cat f # direct — interactive pager": "interactive pager",
             "cat f # direct – binary": "binary",
             "cat f # direct need raw output": "need raw output",
             "cat f #direct:edit it": "edit it",
             "cat f # direct:   spaced out   ": "spaced out"}
    for cmd, reason in cases.items():
        assert M(cmd) == (True, reason), (cmd, M(cmd))


def t_c12_directory_is_not_the_marker():
    for cmd in ("ls ~/x # directory listing", "echo hi # direct_x", "ls # directed"):
        assert M(cmd) == (False, None), (cmd, M(cmd))
    assert M("ls #direct") == (True, None)


def t_c13_empty_punctuation_short_or_placeholder_reasons_are_bare():
    for cmd in ("ls # direct:   ", "ls # direct: ...", "ls # direct: ok", "ls # direct ()",
                "ls # direct: <reason>", "ls # direct: <why>", "ls # direct: -- !!"):
        assert M(cmd) == (True, None), (cmd, M(cmd))
    assert M("ls # direct: why") == (True, "why"), "three characters is enough"


def t_c14_case_and_quotes():
    assert M("ls # DIRECT: x") == (True, None), "x is too short: bare"
    assert M("ls # Direct: Need Exact Lines") == (True, "Need Exact Lines")
    assert M('echo "# direct"') == (True, None), "inside quotes it still counts"
    assert M("a # direct\nb # direct: second line reason") == (True, "second line reason"), \
        "the first marker that carries a reason wins"
    assert M("a # direct: first one\nb # direct") == (True, "first one")


def t_c15_reason_categories_first_match_wins():
    table = {None: "bare", "": "bare",
             "need exact lines to quote": "verbatim",
             "need the raw output": "verbatim",
             "line numbers for the review": "verbatim",
             "exact text for the edit": "edit",
             "about to modify this block": "edit",
             "small file, 40 lines": "small",
             "a 60-line config": "small",
             "already bounded by head": "small",
             "installs the package": "side_effect",
             "restarts the daemon": "side_effect",
             "git commit needs no digest": "side_effect",
             "interactive": "igorlm_unfit",
             "won't fit the local window": "igorlm_unfit",
             "binary file": "igorlm_unfit",
             "IgorLM is down": "igorlm_unfit",
             "verify the build passed": "check",
             "sanity check of the path": "check",
             "because I said so": "other"}
    for reason, want in table.items():
        assert gk.reason_category(reason) == want, (reason, gk.reason_category(reason), want)
    assert set(gk.REASON_CATEGORIES) == {"verbatim", "edit", "small", "side_effect",
                                         "igorlm_unfit", "check", "other", "bare"}
    for reason in table:
        assert gk.reason_category(reason) in gk.REASON_CATEGORIES


def fr27_the_fixit_is_its_own_kind_and_not_a_redirect():
    text = gk.bare_direct_fixit()
    assert "\n" not in text and len(text) <= 240, text
    assert gk.FIXIT_MARK in text and gk.GATE_MARK not in text, text
    assert "# direct: <" in text and "drop the marker" in text, text
    assert gk.denial_kind("PreToolUse:Bash hook error: " + text) == gk.BASH_BARE_DIRECT
    assert gk.denial_kind(gk.read_range("/w/a.c", 1, 300, 300, 9, 120)) == gk.READ_RANGE
    assert gk.denial_kind("an ordinary error") is None
    assert not gk.is_redirect_kind(gk.BASH_BARE_DIRECT)
    assert not gk.is_redirect_kind(None) and not gk.is_redirect_kind("")
    for kind in (gk.READ, gk.READ_RANGE, gk.BASH_VIEW, gk.BASH_GREP, gk.BASH_CAT, "other"):
        assert gk.is_redirect_kind(kind), kind


def fr25_redirects_name_a_reasoned_marker():
    for kind in gk.WHY:
        text = gk.bash_redirect("search", 'pattern: "x"',
                                gk.why(kind, seg="x", kb=9, pattern="foo_bar"), 400)
        assert "`# direct: <reason>`" in text, text
        assert "`# direct` appended" not in text, text
    assert "`# direct: <reason>`" in gk.bash_view("sed -n '1,300p' a.c", "/w/a.c", 1, 300,
                                                  300, 9, 120)


def t03_the_view_redirects_quote_the_threshold_and_name_the_excerpt_first():
    """T-03 (FR-1, FR-2): for each threshold the text has that number, `excerpt=True`, the
    verbatim-up-to-40-lines promise, and says so BEFORE the escape; the kind is unchanged."""
    for max_lines in (120, 60, 77):
        texts = {
            gk.READ_RANGE: (gk.read_range("/w/a.c", 1, 300, 300, 9, max_lines),
                            "Repeat this same Read"),
            gk.READ: (gk.read_whole("/w/a.c", 900, 40, 500, max_lines), "EXACT text"),
            gk.BASH_VIEW: (gk.bash_view("sed -n '1,300p' a.c", "/w/a.c", 1, 300, 300, 9,
                                        max_lines), "`# direct: <reason>`")}
        for kind, (text, escape) in texts.items():
            assert gk.gate_kind(text) == kind and gk.GATE_MARK in text, (kind, text)
            assert "excerpt=True" in text and "up to 40" in text, (kind, text)
            assert str(max_lines) in text, (max_lines, kind, text)
            assert text.index("excerpt=True") < text.index(escape), (kind, text)
            if max_lines != 120:
                assert "120" not in text, (max_lines, kind, text)
    assert "mcp__igorlm__locate(paths:" in gk.bash_view("x", "/w/a.c", 1, 2, 3, 4, 60)


def t37_the_clew_dossier_redirect_is_its_own_kind():
    """T-3.7 (FR-3.3): GATE_MARK, kind clew:dossier (a redirect), clew_digest with the root
    and the subjects, the 2-minute repeat escape, at most 400 chars; no older kind's needles
    are in it, so the analyzer files it under clew:dossier only."""
    text = gk.clew_dossier("/work/repo", ["power_mgr_tick"])
    assert gk.GATE_MARK in text and gk.DOSSIER_MARK in text, text
    assert gk.denial_kind(text) == gk.CLEW_DOSSIER == "clew:dossier", gk.denial_kind(text)
    assert gk.denial_kind("PreToolUse:mcp__clew__dossier hook error: " + text) == gk.CLEW_DOSSIER
    assert gk.is_redirect_kind(gk.CLEW_DOSSIER)
    assert "mcp__igorlm__clew_digest(" in text and '"/work/repo"' in text, text
    assert '"power_mgr_tick"' in text and "2 minutes" in text, text
    assert len(text) <= gk.DENIAL_MAX == 400, len(text)
    two = gk.clew_dossier("/work/repo", ["a_fn", "b_fn"], qualified="")
    assert '["a_fn", "b_fn"]' in two, two
    q = gk.clew_dossier("/work/repo", ["main"], qualified="pkg.mod.main")
    assert 'qualified: "pkg.mod.main"' in q, q
    for later in gk.KINDS[1:]:
        needles, kind = later
        assert not all(n in text for n in needles), kind
    assert gk.KINDS[0] == ((gk.DOSSIER_MARK,), gk.CLEW_DOSSIER), gk.KINDS[0]


def t37b_a_walk_goes_to_clew_explore_and_the_arguments_are_never_cut():
    """T-3.7 (FR-3.3, quality gate M2): depth >= 2 redirects to clew_explore. However long
    the call, its `target` and `subject` arguments are never truncated or dropped: the
    ToolSearch hint goes first, then the explanatory prose shrinks; the mark, the kind, the
    tool and the 2-minute repeat always survive."""
    walk = gk.clew_dossier("/work/repo", ["power_mgr_tick"], depth=3)
    assert "mcp__igorlm__clew_explore(" in walk and "clew_digest" not in walk, walk
    assert gk.denial_kind(walk) == gk.CLEW_DOSSIER and len(walk) <= gk.DENIAL_MAX, walk
    root = "/work/" + "deep/" * 70 + "repo"
    subjects = [f"a_rather_long_symbol_name_number_{i}" for i in range(8)]
    for depth in (1, 2):
        text = gk.clew_dossier(root, subjects, depth=depth)
        assert gk.denial_kind(text) == gk.CLEW_DOSSIER and "2 minutes" in text, text
        assert f"target: {json.dumps(root)}" in text, text
        assert "mcp__igorlm__clew_" in text and "ToolSearch" not in text, text
        if depth == 1:
            assert f"subject: {json.dumps(subjects)}" in text, text
    assert len(gk.clew_dossier("/r", [])) <= gk.DENIAL_MAX


def rt37_m2_a_long_root_and_subject_stay_whole_under_the_cap():
    """RT (quality gate M2): an 84-char root (a real worktree-pool depth) and a long subject
    come back verbatim, under the cap, by dropping the ToolSearch hint; a short call keeps
    the hint."""
    root = "/srv/build/.local/share/agent-worktrees/repository-name/feature-branch-checkout-0042"
    subject = "a_rather_long_subject_name_used_by_the_redirect_test"
    assert len(root) == 84, len(root)
    text = gk.clew_dossier(root, [subject])
    assert f"target: {json.dumps(root)}" in text and f"subject: {json.dumps(subject)}" in text, \
        text
    assert len(text) <= gk.DENIAL_MAX, (len(text), text)
    assert "ToolSearch" not in text and "edit or quote" in text, text
    assert gk.denial_kind(text) == gk.CLEW_DOSSIER and "2 minutes" in text, text
    q = gk.clew_dossier(root, [subject], qualified="pkg.module.a_rather_long_subject_name")
    assert 'qualified: "pkg.module.a_rather_long_subject_name"' in q and root in q, q
    assert len(q) <= gk.DENIAL_MAX, (len(q), q)
    assert "ToolSearch" in gk.clew_dossier("/work/repo", ["power_mgr_tick"])


def ps_one_vocabulary_for_both_shells():
    """The shell gate judges Claude Code's PowerShell tool by the Bash gate's rules, so a
    PowerShell command's denial is the same builder's text: the same kind for the analyzer,
    the same mark, the same escape; and `#` starting a comment in PowerShell too, the
    `# direct` marker is read from a PowerShell command as from a Bash one."""
    path = "C:\\w\\big.py"
    view = gk.bash_view("Get-Content big.py -TotalCount 400", path, 1, 400, 400, 18, 120)
    assert gk.denial_kind(view) == gk.BASH_VIEW and json.dumps(path) in view, view
    sweep = gk.bash_redirect("search", 'pattern: "x"', gk.why(
        gk.BASH_GREP, seg="Get-ChildItem -Recurse | Select-String x"), 400)
    assert gk.denial_kind(sweep) == gk.BASH_GREP and "`# direct: <reason>`" in sweep, sweep
    run = gk.bash_redirect("run_and_digest", 'script: "pytest -q"', gk.why(
        gk.BASH_BUILD, seg="& pytest.exe -q 2>&1"), 400)
    assert gk.denial_kind(run) == gk.BASH_BUILD and gk.is_redirect_kind(gk.BASH_BUILD), run
    assert M("Get-Content big.py -TotalCount 400 # direct: need the exact lines") == \
        (True, "need the exact lines")
    assert M("Get-ChildItem -Recurse | Select-String x <# direct - every hit #>")[0]
    assert M("Get-ChildItem -Force # direct") == (True, None)
    assert M("Get-ChildItem -Directory # directories only") == (False, None)


TESTS = [t_c10_a_bare_marker_has_no_reason, ps_one_vocabulary_for_both_shells,
         t_c11_reasons_after_each_separator,
         t_c12_directory_is_not_the_marker,
         t_c13_empty_punctuation_short_or_placeholder_reasons_are_bare,
         t_c14_case_and_quotes,
         t_c15_reason_categories_first_match_wins,
         fr27_the_fixit_is_its_own_kind_and_not_a_redirect,
         fr25_redirects_name_a_reasoned_marker,
         t03_the_view_redirects_quote_the_threshold_and_name_the_excerpt_first,
         t37_the_clew_dossier_redirect_is_its_own_kind,
         t37b_a_walk_goes_to_clew_explore_and_the_arguments_are_never_cut,
         rt37_m2_a_long_root_and_subject_stay_whole_under_the_cap]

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
