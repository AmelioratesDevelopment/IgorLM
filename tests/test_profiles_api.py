#!/usr/bin/env python3
"""feature_model_profiles Phase 4: the profile blocks and handlers (igorlm/profiles_api.py).

Pinned here (the plan's Test Plan IDs):

  * T-16  the profile block is built from the catalog, the overrides file and a placement-record
          dict; building it with a PATH holding no `lms` and no `nvidia-smi` succeeds and runs
          no subprocess (NFR-2).
  * T-18  the block's rows for approved / custom / none: the status word ("Approved profile
          cuda-16gb", the exact "Custom configuration: not approved", "No approved profile"),
          the diffs (approved -> effective, with the source) and the reset action; an in-use
          model with no catalog entry is "No approved profile", never "not approved" (EC-13).
  * T-19  (its block half) applicability reasons per setting, on a view-only fixture.
  * TM-4  a recording change port passed to the handlers: a stored change kicks it once with
          the entry id; a refused one never does (mock APPROVED by user 2026-11-22: the
          route's only side effect beyond the file is the kick into the daemon).
  * the set/reset handlers' answers: 200 with the block, 400 for an unknown entry, setting or
    value (nothing written), 503 when the overrides cannot be written (EC-15).
  * doctor's profile lines (Task 4.4): one per model in use, with `fix: igorlmctl profile
    reset <entry>` when custom.
  * TM-02 (bug_vision_cpu_host_ram FR-8; mock APPROVED by user 2026-12-09): a plain
    vision_ram port returning fixed data; the block carries the CPU vision engine's
    host-RAM refusal.

Real files in a temp HOME; the approved vision entry is built from the shipped one as in
tests/profile_fixtures.py. Only TM-4's recorder and TM-02's port are doubles.

Run: python3 tests/test_profiles_api.py
"""
import copy
import json
import os
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
_SANDBOX = tempfile.mkdtemp(prefix="igorlm-profiles-api-")
os.environ["HOME"] = os.path.join(_SANDBOX, "home")
os.makedirs(os.environ["HOME"])
for _knob in ("IGORLM_VISION_PLACEMENT", "IGORLM_VISION_CTX", "IGORLM_CATALOG_FILE"):
    os.environ.pop(_knob, None)
from igorlm import model_profiles as mp  # noqa: E402
from igorlm import vision_placement as vp  # noqa: E402
import file_trouble  # noqa: E402
from profile_fixtures import LAPTOP, UNKNOWN  # noqa: E402
from profile_fixtures import approved_vision as _approved_vision, chat as _chat  # noqa: E402
try:
    from igorlm import profiles_api as pa
except ImportError as _exc:                       # the red phase: each test fails on its own
    print(f"igorlm.profiles_api not importable: {_exc}")
    pa = None

CUSTOM = "Custom configuration: not approved"


def _state():
    return tempfile.mkdtemp(prefix="state-", dir=_SANDBOX)


class Recorder:
    """TM-4's change port: records each kick (mock APPROVED by user 2026-11-22)."""

    def __init__(self):
        self.calls = []

    def __call__(self, entry_id):
        self.calls.append(entry_id)
        return "started"


RT = "llama.cpp-linux-x86_64-nvidia-cuda12-avx2"


def _ports(state, machine=LAPTOP, applies=True, in_use=None, rec=None, changed=None,
           entries=None, runtime="2.31.2"):
    chat, vision = _chat(), _approved_vision()
    pool = entries if entries is not None else [chat, vision]
    use = in_use if in_use is not None else {"chat": chat["model_key"], "chat_entry": chat["id"],
                                             "vision": vision["model_key"]}
    return pa.Ports(machine=lambda: machine, applies=lambda: applies,
                    placement=lambda: rec, in_use=lambda: use,
                    changed=changed or (lambda _entry: None), state_dir=lambda: state,
                    entries=lambda: pool,
                    host=lambda: None if runtime is None else {
                        "os": "linux", "accelerator": machine,
                        "runtime": {"name": RT, "version": runtime}})


def _row(block, entry_id):
    return next(r for r in block["models"] if r["entry"] == entry_id)


# ---- T-16 ---------------------------------------------------------------------------------
def t16_the_block_runs_no_subprocess():
    empty = tempfile.mkdtemp(prefix="path-", dir=_SANDBOX)
    saved = os.environ.get("PATH")
    os.environ["PATH"] = empty
    try:
        rec = vp.record("cpu", "approved profile", vp.decide("cpu", None), at=1.0)
        t0 = time.perf_counter()
        block = pa.block(_ports(_state(), rec=vp.state_block(rec)))
        took = time.perf_counter() - t0
    finally:
        os.environ["PATH"] = saved
    assert block["placement"]["target"] == "cpu" and block["models"], block
    # NFR-2's target is 20 ms on these fixtures; the bound here is loose so a loaded test
    # machine never makes it flaky. The measured time is printed for the record.
    print(f"  (T-16: block built in {took * 1000:.1f} ms)")
    assert took < 0.5, took


# ---- T-18 ---------------------------------------------------------------------------------
def t18_approved_custom_and_none_rows():
    state, vision = _state(), _approved_vision()
    block = pa.block(_ports(state))
    row = _row(block, vision["id"])
    assert row["status"] == "approved" and row["status_word"] == "Approved profile", row
    assert row["profile_id"].endswith("/cuda-16gb") and row["in_use"] == "vision", row
    assert block["custom_text"] == CUSTOM and block["reset_label"] == "Use approved settings"
    mp.set_override(vision, "vision_placement", "gpu", state=state)
    row = _row(pa.block(_ports(state)), vision["id"])
    assert row["status"] == "custom" and row["status_word"] == CUSTOM, row
    (diff,) = row["diffs"]
    assert (diff["approved_display"], diff["effective_display"], diff["source"]) == \
        ("CPU", "GPU", "override"), diff
    assert row["reset"] == {"entry": vision["id"], "label": "Use approved settings"}, row
    none = _row(pa.block(_ports(state, machine=UNKNOWN)), vision["id"])
    assert none["status"] == "none" and none["status_word"] == "No approved profile", none
    assert none["reset"] is not None, "overrides exist, so they can still be cleared"


def ec13_an_in_use_model_with_no_catalog_entry_is_no_approved_profile():
    block = pa.block(_ports(_state(), in_use={"chat": "other-host-qwen3.6-35b-a3b",
                                              "vision": _approved_vision()["model_key"]}))
    (other,) = block["unlisted"]
    assert other == {"model": "other-host-qwen3.6-35b-a3b", "role": "chat", "status": "none",
                     "status_word": "No approved profile"}, other
    assert not any(r["in_use"] == "chat" for r in block["models"]), block["models"]
    assert CUSTOM not in json.dumps(block["unlisted"])
    # The approved model under its bare key is not the catalog identifier IgorLM loads
    # (catalog slice 3b's one identity said None), so it is not "in use" as the catalog entry.
    bare = pa.block(_ports(_state(), in_use={"chat": _chat()["model_key"], "chat_entry": None,
                                             "vision": None}))
    assert bare["unlisted"][0]["model"] == _chat()["model_key"], bare["unlisted"]
    assert not any(r["in_use"] for r in bare["models"])


def t18_rows_in_use_come_first_and_the_vision_slot_off_is_not_in_use():
    vision = _approved_vision()
    block = pa.block(_ports(_state(), in_use={"chat": _chat()["model_key"],
                                              "chat_entry": _chat()["id"], "vision": None}))
    assert _row(block, vision["id"])["in_use"] is None
    assert block["models"][0]["in_use"] == "chat", [r["entry"] for r in block["models"]]


def t18_a_candidate_gets_a_row_only_while_it_is_in_use():
    """A candidate has no approved profile (FR-4) and stays hidden behind the catalog-candidates
    Setting (D-C7), so the block lists it only while it serves (feature_igorlm_bench OD-C4
    (a): the shipped 64K candidate shares the approved chat entry's file)."""
    chat, vision = _chat(), _approved_vision()
    cand = copy.deepcopy(chat)
    cand.update(id="chat-64k-candidate", status="candidate", tested=[])
    cand["load"]["context_length"] = 65536
    pool = [cand, chat, vision]
    block = pa.block(_ports(_state(), entries=pool))
    assert [r["entry"] for r in block["models"]] == [chat["id"], vision["id"]], block["models"]
    block = pa.block(_ports(_state(), entries=pool, in_use={
        "chat": chat["model_key"], "chat_entry": cand["id"], "vision": None}))
    row = _row(block, cand["id"])
    assert row["in_use"] == "chat" and row["status"] == "none", row


def t18_the_block_says_when_the_gpu_is_not_known_yet():
    block = pa.block(_ports(_state(), machine=None))
    assert block["machine_known"] is False and block["machine_class"] is None
    assert any("not known yet" in n for n in block["notes"]), block["notes"]


def rt_an_untested_runtime_is_custom_with_no_reset_and_a_reason():
    """User decision 2026-11-23: on an untested runtime the chat row is custom, the reason
    names the runtime, and "Use approved settings" is not offered (it cannot change LM
    Studio's runtime); it is offered only while overrides are stored."""
    block = pa.block(_ports(_state(), runtime="2.80.1"))
    row = _row(block, _chat()["id"])
    assert row["status"] == "custom" and row["status_word"] == CUSTOM, row
    assert row["runtime"]["tier"] == "not-approved" and "2.80.1" in row["runtime"]["reason"]
    assert row["reset"] is None, row["reset"]
    lines = pa.doctor_lines(block)
    assert any("fix: " + pa.RUNTIME_FIX in x for x in lines), lines
    assert not any("profile reset " + _chat()["id"] in x for x in lines), lines
    env_row = _row(pa.block(_ports(_state(), runtime="2.31.2")), _chat()["id"])
    assert env_row["status"] == "approved"
    vision = _approved_vision()
    saved = os.environ.get("IGORLM_VISION_PLACEMENT")
    os.environ["IGORLM_VISION_PLACEMENT"] = "gpu"
    try:
        lines = pa.doctor_lines(pa.block(_ports(_state())))
    finally:
        if saved is None:
            os.environ.pop("IGORLM_VISION_PLACEMENT", None)
        else:
            os.environ["IGORLM_VISION_PLACEMENT"] = saved
    assert any("fix: unset IGORLM_VISION_PLACEMENT" in x for x in lines), lines   # gate M3
    assert not any("profile reset " + vision["id"] in x for x in lines), lines
    unknown = pa.block(_ports(_state(), runtime=None))
    assert _row(unknown, _chat()["id"])["status"] == "approved"
    assert any("runtime is not known yet" in n for n in unknown["notes"]), unknown["notes"]


# ---- T-19 (block half) --------------------------------------------------------------------
def t19_applicability_on_a_view_only_host():
    chat, vision = _chat(), _approved_vision()
    block = pa.block(_ports(_state(), applies=False))
    crow, vrow = _row(block, chat["id"]), _row(block, vision["id"])
    assert block["applies"] is False
    assert "managed outside IgorLM" in crow["applicability"]["parallel"], crow["applicability"]
    assert vrow["applicability"]["vision_placement"] is None
    assert vrow["storable"] == ["vision_placement"] and crow["storable"] == [], (vrow, crow)


# ---- the handlers, TM-4 ---------------------------------------------------------------------
def tm4_a_stored_change_kicks_the_change_port_once():
    """TM-4 (FR-14 kick; mock APPROVED by user 2026-11-22): the recorder above."""
    state, vision, rec = _state(), _approved_vision(), Recorder()
    ports = _ports(state, changed=rec)
    status, body = pa.set_value(ports, {"entry": vision["id"], "setting": "vision_placement",
                                        "value": "gpu"})
    assert status == 200 and rec.calls == [vision["id"]], (status, body, rec.calls)
    assert _row(body, vision["id"])["status"] == "custom"
    status, body = pa.reset_entry(ports, {"entry": vision["id"]})
    assert status == 200 and rec.calls == [vision["id"]] * 2, (status, rec.calls)
    assert _row(body, vision["id"])["status"] == "approved"
    for bad in ({"entry": vision["id"], "setting": "vision_placement", "value": "warp"},
                {"entry": "no-such", "setting": "vision_placement", "value": "gpu"},
                {"entry": vision["id"], "setting": "nope", "value": "gpu"},
                {"entry": _chat()["id"], "setting": "parallel", "value": 2},
                {"entry": vision["id"]}, {}):
        status, body = pa.set_value(ports, bad)
        assert status == 400 and body.get("error"), (bad, status, body)
    status, _ = pa.reset_entry(ports, {"entry": "no-such"})
    assert status == 400
    assert rec.calls == [vision["id"]] * 2, "a refused change never kicks"
    assert not mp.read_overrides(state)[0]


def ec15_an_unwritable_state_dir_is_503_and_nothing_changes():
    """The state directory refuses new files for real on either system
    (tests/file_trouble.py: mode 0500 on Linux, a deny entry in its access list on Windows)."""
    state, vision, rec = _state(), _approved_vision(), Recorder()
    with file_trouble.refusing(state) as refused:
        if not refused:                 # root writes anyway: the case cannot be made
            print("  ec15: this user cannot be refused a write (root); not tested here")
            return
        status, body = pa.set_value(_ports(state, changed=rec), {
            "entry": vision["id"], "setting": "vision_placement", "value": "gpu"})
    assert status == 503 and body["error"].startswith("the model overrides could not be "
                                                      "written"), (status, body)
    assert rec.calls == []


# ---- TM-02 (bug_vision_cpu_host_ram FR-8) -------------------------------------------------
def tm02_the_block_carries_the_vision_ram_refusal():
    """TM-02 (FR-8; mock APPROVED by user 2026-12-09): a plain vision_ram port returning a
    fixed vision_ram.state_block(), and one returning None. The block carries what the port
    gives, unchanged; a Ports built without the port carries None."""
    from igorlm import vision_ram as vr
    v = vr.verdict("MemTotal: 63928320 kB\nMemAvailable: 10240000 kB\n", 8192)
    fixed = vr.state_block(v, 1234.5)
    state = _state()
    blk = pa.block(_ports(state)._replace(vision_ram=lambda: fixed))
    assert blk["vision_ram"] == fixed and blk["vision_ram"]["refused"] is True, blk["vision_ram"]
    assert pa.block(_ports(state)._replace(vision_ram=lambda: None))["vision_ram"] is None
    assert pa.block(_ports(state))["vision_ram"] is None, "no port: nothing to show"


# ---- doctor's profile lines (Task 4.4) ------------------------------------------------------
def t44_doctor_lines_name_the_status_and_the_fix():
    state, vision = _state(), _approved_vision()
    lines = pa.doctor_lines(pa.block(_ports(state)))
    vline = next(x for x in lines if vision["id"] in x)
    assert vline.startswith("profile    : ") and "Approved profile" in vline, lines
    mp.set_override(vision, "vision_placement", "gpu", state=state)
    lines = pa.doctor_lines(pa.block(_ports(state)))
    text = "\n".join(lines)
    assert f"{vision['id']} (vision): {CUSTOM}" in text, text
    assert "vision placement CPU -> GPU (override)" in text, text
    assert f"fix: igorlmctl profile reset {vision['id']}" in text, text
    lines = pa.doctor_lines(pa.block(_ports(state, in_use={"chat": "other-host-qwen3.6-35b-a3b",
                                                            "vision": None})))
    assert any("other-host-qwen3.6-35b-a3b (chat): No approved profile" in x for x in lines), lines


TESTS = [t16_the_block_runs_no_subprocess,
         t18_a_candidate_gets_a_row_only_while_it_is_in_use,
         t18_approved_custom_and_none_rows,
         ec13_an_in_use_model_with_no_catalog_entry_is_no_approved_profile,
         t18_rows_in_use_come_first_and_the_vision_slot_off_is_not_in_use,
         t18_the_block_says_when_the_gpu_is_not_known_yet,
         rt_an_untested_runtime_is_custom_with_no_reset_and_a_reason,
         t19_applicability_on_a_view_only_host,
         tm4_a_stored_change_kicks_the_change_port_once,
         ec15_an_unwritable_state_dir_is_503_and_nothing_changes,
         tm02_the_block_carries_the_vision_ram_refusal,
         t44_doctor_lines_name_the_status_and_the_fix]


def main():
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:                                   # report and go on
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        shutil.rmtree(_SANDBOX, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
