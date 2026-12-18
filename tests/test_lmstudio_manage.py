#!/usr/bin/env python3
"""Tests for igorlm/lmstudio_manage.py and the management action M1 in setup_actions
(plan feature_lmstudio_management Phases 3-5, the parts Phase 0 unblocked; decisions D-P0-1,
D-P0-2, D-P0-4, D-P0-5 accepted 2026-11-23).

  T-4/T-5 (as built after V-1)  `lms runtime get --list` prints one row per runtime FAMILY
                    (NAME, LATEST LOCAL, AVAILABLE, LM Studio's status); "Update available" is
                    LM Studio's own status column (D-P0-4), never a version comparison of ours
  EC-10             a failed check keeps the previous result with its time
  D-P0-5            the non-llama.cpp families are listed read-only, apart
  D-P0-1            the version card shows package.json's version as "app files", and dpkg's
                    version as "package record" only when they differ
  RT-L4             (bug_bench_lmstudio_version_null) an llmster card carries the install
                    folder's version and kind "llmster", for the panel's llmster label
  D-P0-2            the update guidance names LM Studio's in-app updater first, then the sudo
                    apt line for the package record; text only, never an argv (T-39)
  FR-13 / T-20      M1 is confirmed through setup_actions (fingerprint, refusal order, journal)
  T-28 / FR-18      on a view-only host M1 is refused before any port (lms call count 0)
  FR-14 / T-24      the dialog's "when" rule: a non-disruptive action takes no "when"; a
                    disruptive one is refused "busy" for Now while LM Studio is in use

HERMETIC: the V-1 and V-2 fixtures (tests/fixtures/lmstudio_mgmt/), temp state dirs and temp
LM Studio homes. The `lms` port is a plain function returning the V-1 fixture text and counting
its calls (fixed facts through an injected port, as the plan's no-mocking table allows). No
`lms`, no network, no LM Studio. Stdlib only.

Run: python3 tests/test_lmstudio_manage.py (from the repo root)
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures", "lmstudio_mgmt")
sys.path.insert(0, ROOT)
from igorlm import lmstudio_app as la  # noqa: E402
from igorlm import lmstudio_runtimes as lr  # noqa: E402
from igorlm import setup_actions as sa  # noqa: E402
try:
    from igorlm import lmstudio_manage as lm  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"lmstudio_manage not importable: {_exc}")
    lm = None

CUDA12 = "llama.cpp-linux-x86_64-nvidia-cuda12-avx2"
AVX2 = "llama.cpp-linux-x86_64-avx2"


def _get_list():
    with open(os.path.join(FIXTURES, "runtime_get_list.txt")) as f:
        return f.read()


def _v2():
    with open(os.path.join(FIXTURES, "server_facts.json")) as f:
        return json.load(f)


def t4_get_list_parses_one_row_per_family_with_lm_studios_status():
    rows = lm.parse_get_list(_get_list())
    by = {r.name: r for r in rows}
    assert len(rows) == 7, rows
    assert (by[CUDA12].latest_local, by[CUDA12].available, by[CUDA12].update) == \
        ("2.80.1", "2.80.1", False), by[CUDA12]
    assert (by[AVX2].latest_local, by[AVX2].available, by[AVX2].update) == \
        ("2.73.0", "2.80.1", True), by[AVX2]
    assert by[AVX2].status == "update available"
    assert by[CUDA12].engine and not by["harmony-linux-x86_64-avx2"].engine
    assert lm.parse_get_list("") is None and lm.parse_get_list("error: offline\n") is None
    odd = lm.parse_get_list("NAME  LATEST LOCAL  AVAILABLE\nfoo-bar  -  1.2.3  something new\n")
    assert odd[0].latest_local is None and odd[0].update is None, odd


def t5_update_available_is_lm_studios_status_never_our_comparison():
    """D-P0-4: a row whose versions differ but whose status says up-to-date is up-to-date."""
    text = "NAME  LATEST LOCAL  AVAILABLE  STATUS\n" \
           f"{CUDA12}  2.80.1  2.81.0  up-to-date\n{AVX2}  2.80.1  2.80.1  update available\n"
    by = {r.name: r.update for r in lm.parse_get_list(text)}
    assert by == {CUDA12: False, AVX2: True}, by


def ec10_a_failed_check_keeps_the_previous_result_with_its_time():
    with tempfile.TemporaryDirectory() as d:
        assert lm.read_check(d) is None
        ok = lm.record_check(d, 0, _get_list(), 1000.0)
        assert ok["ok_at"] == 1000.0 and ok["error"] is None and len(ok["families"]) == 7, ok
        bad = lm.record_check(d, 1, "error: could not reach LM Studio's servers\n", 2000.0)
        assert bad["ok_at"] == 1000.0 and bad["checked_at"] == 2000.0, bad
        assert bad["families"] == ok["families"] and "Could not check" in bad["error"], bad
        assert "could not reach" in bad["error"], bad
        assert lm.read_check(d) == bad
        junk = lm.record_check(d, 0, "nothing like a table\n", 3000.0)
        assert junk["families"] == ok["families"] and junk["error"], junk
        one = lm.parse_get_list(f"{CUDA12}  2.80.1  up-to-date\n")
        assert one is None, "one version cell is a format not seen: not read"


def ec10c_a_malformed_check_file_never_breaks_the_card():
    """Gate M1: the check file is read on every GET; a bad entry is dropped, never raised."""
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, lm.CHECK_FILE), "w") as f:
            json.dump({"families": [{"engine": True}, 7, {"name": CUDA12, "update": "yes",
                                                          "available": 2}],
                       "checked_at": "soon", "error": ["x"]}, f)
        doc = lm.read_check(d)
        assert [f["name"] for f in doc["families"]] == [CUDA12], doc
        assert doc["families"][0]["update"] is None and doc["families"][0]["available"] is None
        assert doc["checked_at"] is None and doc["error"] is None, doc
        inv = lr.inventory(os.path.join(d, "none"), None)
        assert lm.runtimes_card(inv, doc)["families"][0]["name"] == CUDA12
        with open(os.path.join(d, lm.CHECK_FILE), "w") as f:
            f.write("[1, 2]")
        assert lm.read_check(d) is None


def t_d_p0_5_other_extensions_are_listed_apart_and_read_only():
    with tempfile.TemporaryDirectory() as d:
        home = os.path.join(d, "lmhome")
        for n in (CUDA12 + "-2.80.1", CUDA12 + "-2.79.0", AVX2 + "-2.73.0"):
            os.makedirs(os.path.join(home, "extensions", "backends", n))
        inv = lr.inventory(home, (CUDA12, "2.80.1"))
        check = lm.record_check(d, 0, _get_list(), 1000.0)
        card = lm.runtimes_card(inv, check)
        fams = {f["name"]: f for f in card["families"]}
        assert fams[CUDA12]["selected"] == "2.80.1" and fams[CUDA12]["update"] is False
        assert fams[CUDA12]["versions"] == ["2.80.1", "2.79.0"], fams[CUDA12]
        assert fams[AVX2]["update"] is True and fams[AVX2]["available"] == "2.80.1"
        assert "harmony-linux-x86_64-avx2" not in fams
        others = {o["name"] for o in card["other_extensions"]}
        assert others == {"harmony-linux-x86_64-avx2",
                          "office-document-processor-linux-x86_64-avx2"}, others
        assert all("actions" not in o for o in card["other_extensions"])
        not_installed = fams["llama.cpp-linux-x86_64-vulkan-avx2"]
        assert not_installed["versions"] == [] and not_installed["update"] is True
        assert card["selected"] == {"name": CUDA12, "version": "2.80.1", "installed": True}
        assert card["updates"] == 4, card["updates"]
        nocheck = lm.runtimes_card(inv, None)
        assert nocheck["checked_at"] is None and nocheck["updates"] is None
        assert {f["name"] for f in nocheck["families"]} == {CUDA12, AVX2}


def t_d_p0_1_the_version_card_shows_app_files_and_a_differing_package_record():
    v2 = _v2()
    kind = la.Kind(la.DESKTOP_DEB, "/opt/LM-Studio/lm-studio", "installed by the package", True)
    ver = la.AppVersion(v2["package_json_version"], "/opt/LM-Studio/resources/app/package.json")
    card = lm.version_card(kind, ver, v2["dpkg_package"]["version"])
    assert card["app_files"] == "0.4.23+1" and card["package_record"] == "0.4.20+1", card
    assert card["source"].endswith("package.json") and card["confirmed"] is False
    same = lm.version_card(kind, ver, "0.4.23+1")
    assert same["package_record"] is None, "shown only when it differs"
    none = lm.version_card(la.Kind(la.UNKNOWN, None, "not installed", True), None, None)
    assert none["app_files"] is None and none["guidance"], none
    unknown_app = lm.version_card(kind, None, "0.4.20+1")
    assert unknown_app["package_record"] is None, "no comparison without the app's version"


def rt_l4_the_card_carries_llmsters_install_folder_version():
    """bug_bench_lmstudio_version_null RT-L4 (FR-7): the version card of an llmster install
    carries its install folder's version and kind (the panel labels it as llmster), no package
    record, and llmster's own update guidance."""
    kind = la.Kind(la.LLMSTER, "/u/.lmstudio/llmster/0.0.20-1/llmster", "", True)
    card = lm.version_card(kind, la.app_version(kind), None)
    assert card["kind"] == "llmster" and card["app_files"] == "0.0.20-1", card
    assert card["source"] == "/u/.lmstudio/llmster/0.0.20-1" and card["confirmed"] is False
    assert card["package_record"] is None, card
    assert "daemon update" in "\n".join(card["guidance"]), card["guidance"]


def t_d_p0_2_the_guidance_names_the_in_app_updater_first_and_never_runs_sudo():
    deb = lm.version_card(la.Kind(la.DESKTOP_DEB, "/opt/LM-Studio/lm-studio", "", True),
                          la.AppVersion("0.4.23+1", "x"), "0.4.20+1")
    text = "\n".join(deb["guidance"])
    assert text.index("in-app updater") < text.index("sudo apt install"), text
    assert "IgorLM never runs" in text and lm.DOWNLOAD_PAGE in text, text
    appimage = lm.version_card(la.Kind(la.DESKTOP_APPIMAGE, "/u/LM.AppImage", "", True), None,
                               None)
    assert "sudo" not in "\n".join(appimage["guidance"])
    llmster = lm.version_card(la.Kind(la.LLMSTER, "/u/.lmstudio/llmster", "", True), None, None)
    assert "daemon update" in "\n".join(llmster["guidance"])
    card = lm.action_card("/u/.lmstudio/bin/lms", None, None)
    for action_id, action in sa.MANAGE_ACTIONS.items():    # T-39: no argv builder elevates
        words = [*action.argv(card), *sa.manage_offer(action_id, card)["will_run"].split()]
        assert not any(w in a for a in words for w in ("sudo", "pkexec", "doas", "runas")), \
            (action_id, words)
    assert not any(w in a for a in lm.CHECK_ARGV for w in ("sudo", "pkexec"))


def _ports(d, calls, rc=0, applies=True):
    def lms(*args, timeout):
        calls.append(args)
        return rc, _get_list() if rc == 0 else "error: offline"
    return sa.Ports(ensure_lmstudio=None, lms=lms, applies=lambda: applies,
                    state_dir=lambda: d)


def _card(d, gate=None):
    return lm.action_card(lms="/u/.lmstudio/bin/lms", gate=gate, check=lm.read_check(d))


def t20_m1_is_confirmed_through_setup_actions_and_journaled():
    with tempfile.TemporaryDirectory() as d:
        calls = []
        offer = sa.manage_offer(sa.CHECK_RUNTIMES, _card(d))
        assert offer["enabled"] and offer["will_run"] == \
            "/u/.lmstudio/bin/lms runtime get --list", offer
        assert offer["disruptive"] is False and offer["whens"] == [], offer
        assert "Nothing changes" in offer["undo"] and offer["route"] == sa.MANAGE_ROUTE
        out = sa.run_manage(sa.CHECK_RUNTIMES, offer["fingerprint"], _ports(d, calls),
                            sa.SETTINGS, lambda: _card(d))
        assert out["outcome"] == sa.RAN and calls == [("runtime", "get", "--list")], out
        assert lm.read_check(d)["families"], "the result is kept with its time"
        again = sa.run_manage(sa.CHECK_RUNTIMES, offer["fingerprint"], _ports(d, calls),
                              sa.SETTINGS, lambda: _card(d))
        assert again["why"] == sa.STALE and len(calls) == 1, "a newer check: confirm again"
        bad = sa.run_manage("M9", "x", _ports(d, calls), sa.SETTINGS, lambda: _card(d))
        assert bad["why"] == sa.UNKNOWN_ACTION
        lines = [r for r in sa.read_journal(d) if r.get("action") in ("M1", "M9")]
        assert [r["outcome"] for r in lines] == ["ran", "refused:stale",
                                                 "refused:unknown-action"], lines
        assert lines[0]["will_run"] == offer["will_run"] and lines[0]["target"] == "runtimes"


def ec10b_a_failed_m1_is_failed_with_the_previous_result_kept():
    with tempfile.TemporaryDirectory() as d:
        calls = []
        offer = sa.manage_offer(sa.CHECK_RUNTIMES, _card(d))
        sa.run_manage(sa.CHECK_RUNTIMES, offer["fingerprint"], _ports(d, calls), sa.SETTINGS,
                      lambda: _card(d))
        offer = sa.manage_offer(sa.CHECK_RUNTIMES, _card(d))
        out = sa.run_manage(sa.CHECK_RUNTIMES, offer["fingerprint"], _ports(d, calls, rc=1),
                            sa.SETTINGS, lambda: _card(d))
        assert out["outcome"] == sa.FAILED and "Could not check" in out["detail"], out
        assert len(lm.read_check(d)["families"]) == 7


def t28_view_only_refuses_before_any_port():
    with tempfile.TemporaryDirectory() as d:
        calls = []
        view_only = "view-only: IgorLM does not manage this LM Studio"
        offer = sa.manage_offer(sa.CHECK_RUNTIMES, _card(d, gate=view_only))
        assert not offer["enabled"] and offer["reason"] == view_only, offer
        out = sa.run_manage(sa.CHECK_RUNTIMES, offer["fingerprint"], _ports(d, calls),
                            sa.SETTINGS, lambda: _card(d, gate=view_only))
        assert out["why"] == sa.VIEW_ONLY and calls == [], out
        live = sa.manage_offer(sa.CHECK_RUNTIMES, _card(d))
        out = sa.run_manage(sa.CHECK_RUNTIMES, live["fingerprint"],
                            _ports(d, calls, applies=False), sa.SETTINGS, lambda: _card(d))
        assert out["why"] == sa.VIEW_ONLY and calls == [], "the live gate, right before"


def t24_the_dialogs_when_rule():
    """FR-14 / T-24 (the dialog half): Now / When idle / Unload first are offered only for a
    disruptive action; Now is refused busy, with the reasons, while LM Studio is in use."""
    assert sa.when_refusal(False, None, []) is None
    assert sa.when_refusal(False, "now", ["x"]) is None, "busy never stops a check"
    assert sa.when_refusal(False, "when-idle", [])[0] == sa.BAD_WHEN
    assert sa.when_refusal(True, None, [])[0] == sa.BAD_WHEN
    assert sa.when_refusal(True, "now", []) is None
    why, detail = sa.when_refusal(True, "now", ["2 calls are running"])
    assert why == sa.BUSY and "2 calls are running" in detail
    assert sa.when_refusal(True, "when-idle", ["2 calls are running"]) is None
    assert sa.when_refusal(True, "unload-first", ["x"]) is None
    assert sa.WHEN_CHOICES == ("now", "when-idle", "unload-first")


TESTS = [t4_get_list_parses_one_row_per_family_with_lm_studios_status,
         t5_update_available_is_lm_studios_status_never_our_comparison,
         ec10_a_failed_check_keeps_the_previous_result_with_its_time,
         ec10c_a_malformed_check_file_never_breaks_the_card,
         t_d_p0_5_other_extensions_are_listed_apart_and_read_only,
         t_d_p0_1_the_version_card_shows_app_files_and_a_differing_package_record,
         rt_l4_the_card_carries_llmsters_install_folder_version,
         t_d_p0_2_the_guidance_names_the_in_app_updater_first_and_never_runs_sudo,
         t20_m1_is_confirmed_through_setup_actions_and_journaled,
         ec10b_a_failed_m1_is_failed_with_the_previous_result_kept,
         t28_view_only_refuses_before_any_port,
         t24_the_dialogs_when_rule]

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
