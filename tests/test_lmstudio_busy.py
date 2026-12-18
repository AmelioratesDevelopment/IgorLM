#!/usr/bin/env python3
"""Tests for igorlm/lmstudio_busy.py, the one rule of "may LM Studio be disturbed now" (plan
feature_lmstudio_management, Phase 2 Task 2.1: T-22, T-23, EC-7, EC-9, RT-3).

reasons(snapshot) gives one plain-language reason per thing that would be interrupted; quiet()
is true only when a whole window of samples had none. catalog_panel.install_refusal() asks the
same module while a management job is past waiting-idle (RT-3).

The `status` word of a loading `lms ps` row is unverified (Phase 0 V-4 records it), so every
local row whose status is not "idle" counts as busy; an LM Link peer's row never does (its
calls through this LM Studio are in the balancer's in-flight count instead, EC-9).

HERMETIC: plain dicts. No test double. Stdlib only.

Run: python3 tests/test_lmstudio_busy.py (from the repo root)
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import catalog  # noqa: E402
from igorlm import catalog_panel  # noqa: E402
try:
    from igorlm import lmstudio_busy as lb  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"lmstudio_busy not importable: {_exc}")
    lb = None

LOCAL_GEN = {"identifier": "qwen3.6-35b-a3b", "status": "generating", "deviceIdentifier": None}
LOCAL_LOADING = {"identifier": "qwen3-vl-4b-instruct", "status": "loading",
                 "deviceIdentifier": None}
LOCAL_IDLE = {"identifier": "qwen3.6-35b-a3b", "status": "idle", "deviceIdentifier": None}
PEER_GEN = {"identifier": "big-model", "status": "generating", "deviceIdentifier": "peer-1"}


def t22_one_reason_per_key_and_none_when_clear():
    """T-22 (FR-14): each snapshot key alone gives exactly one reason; all clear gives none."""
    assert lb.reasons({}) == []
    clear = {"inflight_local": 0, "ps_rows": [LOCAL_IDLE, PEER_GEN], "catalog_job_running": False,
             "vision_busy": False, "healer_loading": False, "management_job_running": False}
    assert lb.reasons(clear) == [], lb.reasons(clear)
    cases = {"inflight_local": (2, "2 calls are running on this machine's LM Studio"),
             "ps_rows": ([LOCAL_GEN, LOCAL_IDLE], "qwen3.6-35b-a3b is generating"),
             "catalog_job_running": (True, "the catalog"),
             "vision_busy": (True, "vision"),
             "healer_loading": (True, "loading"),
             "management_job_running": (True, "being updated")}
    for key, (value, text) in cases.items():
        got = lb.reasons(dict(clear, **{key: value}))
        assert len(got) == 1 and text in got[0], (key, got)
    assert lb.reasons(dict(clear, inflight_local=1)) == \
        ["1 call is running on this machine's LM Studio"]
    two = lb.reasons(dict(clear, ps_rows=[LOCAL_GEN, LOCAL_LOADING]))
    assert len(two) == 1 and "qwen3-vl-4b-instruct is loading" in two[0], two


def ec9_lm_link_calls_count_through_the_balancer_never_through_a_peers_row():
    """EC-9 (FR-17): a peer's generating row is not this LM Studio's; calls to an LM Link
    model served through this LM Studio arrive as inflight_local."""
    assert lb.reasons({"ps_rows": [PEER_GEN]}) == []
    assert lb.reasons({"inflight_local": 1, "ps_rows": [PEER_GEN]}) != []
    odd = [None, "row", {"status": None}, {"identifier": "x"}, {"status": "idle"}]
    assert lb.reasons({"ps_rows": odd}) == [], "malformed rows never raise or count"
    assert lb.reasons({"ps_rows": None, "inflight_local": "3"}) == []


def t23_quiet_needs_the_whole_window_clear():
    """T-23 (FR-14): a single busy sample resets the window; a short history is not quiet."""
    clear, busy = [], ["2 calls are running on this machine's LM Studio"]
    samples = [(0.0, clear), (2.0, clear), (4.0, clear), (6.0, clear), (8.0, clear),
               (10.0, clear)]
    assert lb.quiet(samples, 10.0) is True
    assert lb.quiet(samples[:-1], 10.0) is False, "8 s of quiet is not a 10 s window"
    reset = samples[:3] + [(5.0, busy)] + [(t, clear) for t in (7.0, 9.0, 11.0, 13.0)]
    assert lb.quiet(reset, 10.0) is False, "one busy sample resets the window"
    assert lb.quiet(reset + [(15.0, clear), (17.0, clear)], 10.0) is True
    assert lb.quiet([], 10.0) is False
    assert lb.quiet([(0.0, busy), (20.0, busy)], 10.0) is False


def ec7_rt3_the_install_refusal_asks_the_same_rule_while_maintenance_runs():
    """EC-7's other half and RT-3: while a management job is past waiting-idle, Install is
    refused "LM Studio is being updated"; waiting-idle or finished jobs refuse nothing."""
    entry = {"role": "chat"}
    fits = (catalog.FITS, "")
    ok = {"ok": True, "reason": ""}
    refuse = catalog_panel.install_refusal
    assert refuse(entry, fits, ok, None) is None
    for state in ("holding", "running", "restarting", "reloading", "verifying"):
        why = refuse(entry, fits, ok, None, maintenance={"state": state, "label": "x"})
        assert why == lb.reasons({"management_job_running": True})[0], (state, why)
    for state in ("waiting-idle", "done", "failed", "interrupted", "refused"):
        assert refuse(entry, fits, ok, None, maintenance={"state": state}) is None, state


def rg_h2_not_known_is_never_idle():
    """Gate H2 (FR-8): lms ps unanswered while LM Studio runs, or the balancer's count
    unreadable, is a reason; with LM Studio down a None listing is just "nothing loaded"."""
    got = lb.reasons({"ps_rows": None, "lmstudio_running": True})
    assert got == [lb.PS_UNKNOWN], got
    assert lb.reasons({"ps_rows": None, "lmstudio_running": False}) == []
    assert lb.reasons({"inflight_local": None}) == [lb.INFLIGHT_UNKNOWN]
    assert lb.reasons({"inflight_local": 0, "ps_rows": [], "lmstudio_running": True}) == []


def rg_merge_maintenance_precedes_slice_3b_verify_and_install_decision_forwards_it():
    """Merge re-gate L2: maintenance refuses before 3b's files_present rule for a non-chat
    entry, and install_decision forwards facts["maintenance"]."""
    vision = {"id": "v", "role": "vision", "files": []}
    ok = {"ok": True, "reason": ""}
    fits = (catalog.FITS, "")
    held = {"state": "running"}
    want = lb.reasons({"management_job_running": True})[0]
    assert catalog_panel.install_refusal(vision, fits, ok, None, files_present=True) is None
    assert catalog_panel.install_refusal(vision, fits, ok, None, files_present=True,
                                         maintenance=held) == want
    chat = next(e for e in catalog.load()[0] if e["role"] == "chat")
    with tempfile.TemporaryDirectory() as models:
        facts = {"actions": ok, "maintenance": {"state": "holding"}, "machine": None,
                 "models_dir": models, "hash_cache": {}, "rows": [], "listed": set(),
                 "v1_models": []}
        assert catalog_panel.install_decision(chat, facts, {chat["id"]}) == want
        facts["maintenance"] = None
        assert catalog_panel.install_decision(chat, facts, {chat["id"]}) != want


def rg_l3_load_now_and_add_refuse_while_a_management_job_holds_lm_studio():
    """Gate L3 (FR-14, FR-15): slice 3b's "Load now" and "Add to my list (loads it now)" ask
    the same rule as Install: while a management job is past waiting-idle they are disabled
    with lmstudio_busy's reason; waiting-idle or finished jobs disable nothing."""
    chat = next(e for e in catalog.load()[0] if e["role"] == "chat")
    ident = "host-" + chat["model_key"]
    want = lb.reasons({"management_job_running": True})[0]
    state = {"identifier": ident, "state": catalog.VERIFIED, "listed": True}
    base = {"autoload": ident, "actions": {"ok": True, "reason": ""}, "ps_rows": []}
    free = catalog_panel.load_now_state(chat, state, base)
    assert free["enabled"] is True, free
    held = catalog_panel.load_now_state(chat, state, dict(base, maintenance={"state": "holding"}))
    assert held["enabled"] is False and held["reason"] == want, held
    waiting = dict(base, maintenance={"state": "waiting-idle"})
    assert catalog_panel.load_now_state(chat, state, waiting)["enabled"] is True
    rule = catalog_panel.LocationRule(lambda _i: (chat, ident), None, {}, [])
    add_facts = {"location_rule": rule, "actions": {"ok": True, "reason": ""},
                 "maintenance": {"state": "running"}}
    added = catalog_panel.add_state(chat, dict(state, listed=False), add_facts)
    assert added["shown"] and added["enabled"] is False and added["reason"] == want, added
    assert catalog_panel.maintenance_refusal({"maintenance": None}) is None


TESTS = [t22_one_reason_per_key_and_none_when_clear,
         ec9_lm_link_calls_count_through_the_balancer_never_through_a_peers_row,
         t23_quiet_needs_the_whole_window_clear,
         ec7_rt3_the_install_refusal_asks_the_same_rule_while_maintenance_runs,
         rg_h2_not_known_is_never_idle,
         rg_merge_maintenance_precedes_slice_3b_verify_and_install_decision_forwards_it,
         rg_l3_load_now_and_add_refuse_while_a_management_job_holds_lm_studio]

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
