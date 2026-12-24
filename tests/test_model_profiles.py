#!/usr/bin/env python3
"""feature_model_profiles Phase 2: the profile layer core (igorlm/model_profiles.py).

Pinned here (the plan's Test Plan IDs):

  * T-6   profiles(): one derived approved profile per approved entry, id `<entry>/<gpu class>`,
          settings from the entry's `load` (vision: vision_placement from load.gpu), bench None;
          a candidate has none. profile_by_id() finds it again.
  * T-7   gpu_class(): 16303 / 16311 / 16000 -> cuda-16gb, 12288 -> cuda-12gb, none -> cpu,
          Metal unified 32768 -> metal-32gb; a pass record with vram_mib null uses the entry's
          requires.min_vram_mib.
  * T-8   approved_profile_for(): the exact class; a larger machine of the same kind falls back
          to the largest class below it (D-2); another kind, or an unknown GPU -> None.
  * T-9   the overrides store (<state>/model-overrides.json): set/read/reset round trip; an
          invalid value writes nothing; a garbage file is a note and nothing applies; an unknown
          setting in the file is ignored with a note; two writers never tear the file (EC-10);
          an unwritable state dir raises OSError and changes nothing (EC-15).
  * T-10  resolve(): override > environment (IGORLM_VISION_PLACEMENT, IGORLM_VISION_CTX) >
          approved profile > default; an override equal to the approved value is `approved`; a
          difference is `custom` with (approved, effective, source); no approved profile is
          `none` with vision placement `auto` (D-5); a garbage env value is a note (EC-12); a
          catalog update that makes an override equal the approved value stops counting it
          (EC-11); a model file other than the pinned one is a diff (EC-6).
  * T-11  reset(entry) -> `approved` on the next resolve(); other entries untouched.
  * T-21  (its Phase 2 half) effective_entry(): a copy whose `load` carries the effective chat
          settings; nothing else changes; a vision entry's load is untouched.
  * T-23  `-s -m igorlm.model_profiles show|set|reset` in a temp HOME on the system's own
          Python (python3 | python, tests/system_python.py), and the module imports under
          its `-I` with no third-party package (NFR-1); a bad value is rc 2 and nothing is
          written.
  * applicability(): a chat setting cannot apply on a view-only host, and every chat setting
    is not changeable until Phase 5 (the catalog loader loads the approved pins meanwhile).

The vision entry is the shipped one, approved since Phase 1. Real files and real subprocesses
only; nothing is mocked (RULE 5).

Run: python3 tests/test_model_profiles.py
"""
import copy
import json
import os
import shutil
import sys
import tempfile
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
_SANDBOX = tempfile.mkdtemp(prefix="igorlm-profiles-")
_HOME = os.path.join(_SANDBOX, "home")
os.makedirs(_HOME)
for _knob in ("IGORLM_VISION_PLACEMENT", "IGORLM_VISION_CTX", "IGORLM_CATALOG_FILE"):
    os.environ.pop(_knob, None)
import system_python  # noqa: E402  the system's own Python, in a throwaway home
os.environ.update(system_python.home_vars(_HOME))   # HOME, and USERPROFILE where `~` reads it
import file_trouble  # noqa: E402  a directory that refuses new files, made for real
import profile_fixtures as pf  # noqa: E402
from igorlm import catalog  # noqa: E402
try:
    from igorlm import model_profiles as mp
except ImportError as _exc:                       # the red phase: each test fails on its own
    print(f"igorlm.model_profiles not importable: {_exc}")
    mp = None

LAPTOP, SERVER, BIG, SMALL, METAL, UNKNOWN = (
    pf.LAPTOP, pf.SERVER, pf.BIG, pf.SMALL, pf.METAL, pf.UNKNOWN)
_shipped, _chat, _record, _approved_vision = pf.shipped, pf.chat, pf.record, pf.approved_vision


def _candidate():
    c = _chat()
    c.update(id="a-candidate", status="candidate", tested=[])
    return c


def _state():
    return tempfile.mkdtemp(prefix="state-", dir=_SANDBOX)


def _put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def _setting(res, key):
    return res["settings"][key]


# ---- T-6: derived profiles ---------------------------------------------------------------
def t6_each_approved_entry_has_one_derived_profile():
    chat = _chat()
    (p,) = mp.profiles(chat)
    assert p["id"] == f"{chat['id']}/cuda-16gb", p["id"]
    assert p["entry"] == chat["id"] and p["role"] == "chat" and p["gpu_class"] == "cuda-16gb"
    assert p["bench"] is None
    load = chat["load"]
    for key in ("context_length", "parallel", "gpu", "flash_attention", "kv_cache",
                "offload_kv_cache_to_gpu"):
        assert p["settings"][key] == load[key], (key, p["settings"][key], load[key])
    assert [t["result"] for t in p["tested"]] == ["pass"] * len(p["tested"]) and p["tested"]
    vision = _approved_vision()
    (pv,) = mp.profiles(vision)
    assert pv["id"] == f"{vision['id']}/cuda-16gb" and pv["role"] == "vision"
    assert pv["settings"]["vision_placement"] == "cpu", pv["settings"]
    assert pv["settings"]["context_length"] == vision["load"]["context_length"]
    assert mp.profiles(_candidate()) == []


def t6_the_shipped_vision_entry_is_approved_on_the_cpu():
    shipped = next(e for e in _shipped() if e["role"] == "vision")
    (p,) = mp.profiles(shipped)
    assert p["settings"]["vision_placement"] == "cpu" and p["gpu_class"] == "cuda-16gb", p


def t6_profile_by_id_finds_the_derived_profile():
    chat, vision = _chat(), _approved_vision()
    entries = [chat, vision, _candidate()]
    p = mp.profile_by_id(f"{vision['id']}/cuda-16gb", entries)
    assert p is not None and p["entry"] == vision["id"], p
    assert mp.profile_by_id(f"{vision['id']}/cuda-24gb", entries) is None
    assert mp.profile_by_id("a-candidate/cuda-16gb", entries) is None
    assert mp.profile_by_id("nothing", entries) is None


def t6_vision_placement_follows_the_gpu_pin():
    vision = _approved_vision()
    vision["load"]["gpu"] = "max"
    assert mp.profiles(vision)[0]["settings"]["vision_placement"] == "gpu"
    vision["load"]["gpu"] = "off"
    assert mp.profiles(vision)[0]["settings"]["vision_placement"] == "cpu"


# ---- T-7: GPU classes --------------------------------------------------------------------
def t7_gpu_class_tiers():
    assert mp.gpu_class(LAPTOP) == "cuda-16gb"
    assert mp.gpu_class(SERVER) == "cuda-16gb"
    assert mp.gpu_class({"kind": "cuda", "vram_mib": 16000}) == "cuda-16gb"
    assert mp.gpu_class(SMALL) == "cuda-12gb"
    assert mp.gpu_class(BIG) == "cuda-24gb"
    assert mp.gpu_class({"kind": "none", "vram_mib": None}) == "cpu"
    assert mp.gpu_class(METAL) == "metal-32gb"
    assert mp.gpu_class(UNKNOWN) is None
    assert mp.gpu_class({"kind": "cuda", "vram_mib": None}) is None
    assert mp.gpu_class({"kind": "cuda", "vram_mib": 2048}) is None      # below the first tier


def t7_a_pass_record_uses_its_accelerator_key_and_the_entry_fallback():
    assert mp.gpu_class(_record(accelerator="cuda", vram_mib=16311)) == "cuda-16gb"
    assert mp.gpu_class(_record(accelerator="none", vram_mib=None)) == "cpu"
    rec = _record(vram_mib=None)
    assert mp.gpu_class(rec) is None
    assert mp.gpu_class(rec, fallback_vram_mib=16000) == "cuda-16gb"     # the chat seed's case


# ---- T-8: which approved profile applies here ---------------------------------------------
def t8_the_exact_class_then_the_largest_below_then_none():
    chat = _chat()
    pid = f"{chat['id']}/cuda-16gb"
    assert mp.approved_profile_for(chat, LAPTOP)["id"] == pid
    assert mp.approved_profile_for(chat, BIG)["id"] == pid           # 24 GB uses the 16 GB one
    assert mp.approved_profile_for(chat, SMALL) is None              # nothing tested below 12
    assert mp.approved_profile_for(chat, METAL) is None              # another kind
    assert mp.approved_profile_for(chat, UNKNOWN) is None
    assert mp.approved_profile_for(chat, None) is None
    assert mp.approved_profile_for(_candidate(), LAPTOP) is None


# ---- T-9: the overrides store -------------------------------------------------------------
def t9_set_read_reset_round_trip():
    state, vision = _state(), _approved_vision()
    assert mp.read_overrides(state) == ({}, [])
    assert mp.set_override(vision, "vision_placement", "gpu", state=state) == "gpu"
    overrides, notes = mp.read_overrides(state)
    assert notes == [], notes
    assert overrides == {vision["id"]: {"vision_placement": "gpu"}}, overrides
    with open(os.path.join(state, mp.FILE)) as f:
        doc = json.load(f)
    assert doc["schema"] == mp.SCHEMA
    assert doc["entries"][vision["id"]]["base"] == f"{vision['id']}/cuda-16gb", doc
    assert mp.reset(vision["id"], state=state) is True
    assert mp.read_overrides(state) == ({}, [])
    assert mp.reset(vision["id"], state=state) is False              # nothing left to clear


def t9_an_invalid_value_writes_nothing():
    state, vision, chat = _state(), _approved_vision(), _chat()
    for entry, key, value in ((vision, "vision_placement", "garbage"),
                              (vision, "vision_placement", ""),
                              (vision, "no_such_setting", "cpu"),
                              (vision, "context_length", 4096),           # read-only in v1
                              (chat, "vision_placement", "cpu")):         # not a chat setting
        try:
            mp.set_override(entry, key, value, state=state)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{key}={value!r} was accepted")
    assert not os.path.exists(os.path.join(state, mp.FILE))


def t9_chat_settings_are_not_stored_by_this_build():
    """Phase 5 applies chat settings through the catalog loader; until then an override would
    say `custom` about settings LM Studio never received, so it is refused."""
    state = _state()
    try:
        mp.set_override(_chat(), "context_length", 65536, state=state)
    except ValueError as e:
        assert "catalog" in str(e), e
    else:
        raise AssertionError("a chat override was stored")
    assert not os.path.exists(os.path.join(state, mp.FILE))


def t9_a_garbage_file_is_a_note_and_applies_nothing():
    state, vision = _state(), _approved_vision()
    for text in ("not json", "[]", json.dumps({"schema": 99, "entries": {}}),
                 json.dumps({"schema": 1, "entries": []})):
        _put(os.path.join(state, mp.FILE), text)
        overrides, notes = mp.read_overrides(state)
        assert overrides == {} and len(notes) == 1 and mp.FILE in notes[0], (text, notes)
        res = mp.resolve(vision, LAPTOP, state=state, env={})
        assert res["status"] == mp.APPROVED and notes[0] in res["notes"], res


def t9_unknown_keys_and_bad_values_in_the_file_are_ignored_with_a_note():
    state, vision = _state(), _approved_vision()
    _put(os.path.join(state, mp.FILE), json.dumps({"schema": 1, "entries": {vision["id"]: {
        "settings": {"vision_placement": "sideways", "warp_drive": True}}}}))
    res = mp.resolve(vision, LAPTOP, state=state, env={})
    assert _setting(res, "vision_placement")["value"] == "cpu"
    assert _setting(res, "vision_placement")["source"] == mp.SRC_PROFILE
    assert res["status"] == mp.APPROVED
    text = " ".join(res["notes"])
    assert "sideways" in text and "warp_drive" in text, res["notes"]


def ec10_two_writers_never_tear_the_file():
    state, vision = _state(), _approved_vision()
    errors = []

    def write(value):
        try:
            for _ in range(15):
                mp.set_override(vision, "vision_placement", value, state=state)
        except Exception as e:                                          # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=write, args=(v,)) for v in ("gpu", "auto", "cpu")]
    for th in threads:
        th.start()
    for th in threads:
        th.join(30)
    assert not errors, errors
    overrides, notes = mp.read_overrides(state)
    assert notes == [] and overrides[vision["id"]]["vision_placement"] in ("gpu", "auto", "cpu")


def ec15_an_unwritable_state_dir_raises_and_changes_nothing():
    state, vision = _state(), _approved_vision()
    mp.set_override(vision, "vision_placement", "gpu", state=state)
    with file_trouble.refusing(state) as refused:
        if not refused:
            print("   (this user is not refused by a directory's permissions (root): the "
                  "case cannot be made here)")
            return
        try:
            mp.set_override(vision, "vision_placement", "auto", state=state)
        except OSError:
            pass
        else:
            raise AssertionError("a write into a read-only state dir succeeded")
    assert mp.read_overrides(state)[0] == {vision["id"]: {"vision_placement": "gpu"}}


# ---- T-10: resolve() ------------------------------------------------------------------------
def t10_the_approved_profile_with_nothing_changed_is_approved():
    vision = _approved_vision()
    res = mp.resolve(vision, LAPTOP, state=_state(), env={})
    assert res["status"] == mp.APPROVED and res["diffs"] == [], res
    assert res["profile_id"] == f"{vision['id']}/cuda-16gb" and res["gpu_class"] == "cuda-16gb"
    vp = _setting(res, "vision_placement")
    assert (vp["value"], vp["source"], vp["approved"]) == ("cpu", mp.SRC_PROFILE, "cpu"), vp


def t10_override_beats_environment_beats_profile():
    state, vision = _state(), _approved_vision()
    env = {"IGORLM_VISION_PLACEMENT": "auto"}
    res = mp.resolve(vision, LAPTOP, state=state, env=env)
    vp = _setting(res, "vision_placement")
    assert (vp["value"], vp["source"]) == ("auto", mp.SRC_ENV), vp
    assert res["status"] == mp.CUSTOM
    mp.set_override(vision, "vision_placement", "gpu", state=state)
    res = mp.resolve(vision, LAPTOP, state=state, env=env)
    vp = _setting(res, "vision_placement")
    assert (vp["value"], vp["source"]) == ("gpu", mp.SRC_OVERRIDE), vp
    assert res["status"] == mp.CUSTOM
    (diff,) = res["diffs"]
    assert diff["key"] == "vision_placement" and diff["approved"] == "cpu", diff
    assert diff["effective"] == "gpu" and diff["source"] == mp.SRC_OVERRIDE, diff


def t10_an_override_equal_to_the_approved_value_is_approved():
    state, vision = _state(), _approved_vision()
    mp.set_override(vision, "vision_placement", "cpu", state=state)
    res = mp.resolve(vision, LAPTOP, state=state, env={})
    assert res["status"] == mp.APPROVED and res["diffs"] == [], res
    assert _setting(res, "vision_placement")["source"] == mp.SRC_OVERRIDE


def t10_the_vision_context_env_knob_makes_it_custom():
    vision = _approved_vision()
    res = mp.resolve(vision, LAPTOP, state=_state(), env={"IGORLM_VISION_CTX": "16384"})
    ctx = _setting(res, "context_length")
    assert (ctx["value"], ctx["source"]) == (16384, mp.SRC_ENV), ctx
    assert res["status"] == mp.CUSTOM and [d["key"] for d in res["diffs"]] == ["context_length"]
    same = mp.resolve(vision, LAPTOP, state=_state(),
                      env={"IGORLM_VISION_CTX": str(vision["load"]["context_length"])})
    assert same["status"] == mp.APPROVED


def ec12_a_garbage_env_value_is_a_note_and_the_next_source_applies():
    vision = _approved_vision()
    res = mp.resolve(vision, LAPTOP, state=_state(), env={"IGORLM_VISION_PLACEMENT": "warp"})
    vp = _setting(res, "vision_placement")
    assert (vp["value"], vp["source"]) == ("cpu", mp.SRC_PROFILE), vp
    assert "warp" in vp["note"] and "IGORLM_VISION_PLACEMENT" in vp["note"], vp
    assert vp["note"] in res["notes"]
    assert res["status"] == mp.APPROVED


def t10_no_approved_profile_is_none_and_placement_defaults_to_auto():
    vision = _approved_vision()
    for machine in (UNKNOWN, METAL, SMALL, None):
        res = mp.resolve(vision, machine, state=_state(), env={})
        assert res["status"] == mp.NONE and res["profile_id"] is None, (machine, res)
        vp = _setting(res, "vision_placement")
        assert (vp["value"], vp["source"]) == ("auto", mp.SRC_DEFAULT), vp
    # a candidate entry (the shipped vision entry before Phase 1) is `none` too
    cand = copy.deepcopy(vision)
    cand.update(status="candidate", tested=[])
    res = mp.resolve(cand, LAPTOP, state=_state(), env={})
    assert res["status"] == mp.NONE and _setting(res, "vision_placement")["value"] == "auto"


def t10_an_override_on_a_model_with_no_profile_is_not_custom():
    state, vision = _state(), _approved_vision()
    mp.set_override(vision, "vision_placement", "gpu", state=state)
    res = mp.resolve(vision, UNKNOWN, state=state, env={})
    assert res["status"] == mp.NONE and res["diffs"] == [], res
    assert _setting(res, "vision_placement")["value"] == "gpu"


def ec11_a_catalog_update_recomputes_against_the_new_profile():
    state, vision = _state(), _approved_vision()
    mp.set_override(vision, "vision_placement", "gpu", state=state)
    assert mp.resolve(vision, LAPTOP, state=state, env={})["status"] == mp.CUSTOM
    updated = copy.deepcopy(vision)
    updated["load"]["gpu"] = "max"                     # a later approved GPU profile
    res = mp.resolve(updated, LAPTOP, state=state, env={})
    assert res["status"] == mp.APPROVED, res
    assert mp.read_overrides(state)[0] == {vision["id"]: {"vision_placement": "gpu"}}


def ec6_another_model_file_is_a_diff():
    vision = _approved_vision()
    res = mp.resolve(vision, LAPTOP, state=_state(), env={}, observed={"quantization": "Q8_0"})
    assert res["status"] == mp.CUSTOM, res
    (diff,) = res["diffs"]
    assert diff["key"] == "model_file" and diff["approved"] == "Q4_K_M", diff
    assert diff["effective"] == "Q8_0", diff
    same = mp.resolve(vision, LAPTOP, state=_state(), env={}, observed={"quantization": "Q4_K_M"})
    assert same["status"] == mp.APPROVED


def t10_chat_settings_resolve_to_the_profile():
    chat = _chat()
    res = mp.resolve(chat, LAPTOP, state=_state(), env={})
    assert res["status"] == mp.APPROVED, res
    for key in ("context_length", "parallel", "gpu", "flash_attention", "kv_cache",
                "offload_kv_cache_to_gpu"):
        s = _setting(res, key)
        assert s["value"] == chat["load"][key] and s["source"] == mp.SRC_PROFILE, (key, s)


def t10_a_stored_chat_override_from_a_later_build_is_not_applied():
    state, chat = _state(), _chat()
    _put(os.path.join(state, mp.FILE), json.dumps({"schema": 1, "entries": {chat["id"]: {
        "settings": {"parallel": 2}}}}))
    res = mp.resolve(chat, LAPTOP, state=state, env={})
    assert _setting(res, "parallel")["value"] == chat["load"]["parallel"]
    assert res["status"] == mp.APPROVED
    assert any("parallel" in n for n in res["notes"]), res["notes"]


# ---- the whole tested combination: runtime (user decision 2026-11-23, FR-7 / IT-4) ----------
RT = "llama.cpp-linux-x86_64-nvidia-cuda12-avx2"


def _host(version, os_name="linux", acc=None):
    """catalog.fit()'s machine facts: the OS, the accelerator and LM Studio's runtime."""
    runtime = {"name": RT, "version": version} if version else None
    return {"os": os_name, "accelerator": acc or LAPTOP, "runtime": runtime}


def rt_an_untested_runtime_makes_the_approved_settings_custom():
    chat = _chat()
    res = mp.resolve(chat, LAPTOP, state=_state(), env={}, host=_host("2.80.1"))
    assert res["status"] == mp.CUSTOM and res["status_word"] == mp.CUSTOM_TEXT, res
    (diff,) = res["diffs"]
    assert diff["key"] == "runtime" and diff["source"] == "LM Studio", diff
    assert diff["effective_display"] == f"{RT} 2.80.1", diff
    assert diff["approved_display"] == f"{RT} 2.31.2", diff
    assert res["runtime"]["tier"] == catalog.TIER_NOT_APPROVED, res["runtime"]
    assert "2.80.1" in res["runtime"]["reason"], res["runtime"]


def rt_the_tested_runtime_is_approved():
    res = mp.resolve(_chat(), LAPTOP, state=_state(), env={}, host=_host("2.31.2"))
    assert res["status"] == mp.APPROVED and res["diffs"] == [], res
    assert res["runtime"]["tier"] == catalog.TIER_APPROVED


def rt_a_runtime_below_the_minimum_is_custom_too():
    res = mp.resolve(_chat(), LAPTOP, state=_state(), env={}, host=_host("2.25.2"))
    assert res["status"] == mp.CUSTOM and res["runtime"]["tier"] == catalog.TIER_TOO_OLD, res
    assert [d["key"] for d in res["diffs"]] == ["runtime"]


def rt_an_unknown_runtime_is_not_judged_and_says_so():
    for host in (_host(None), None):
        res = mp.resolve(_chat(), LAPTOP, state=_state(), env={}, host=host)
        assert res["status"] == mp.APPROVED and res["diffs"] == [], res
    res = mp.resolve(_chat(), LAPTOP, state=_state(), env={}, host=_host(None))
    assert res["runtime"]["tier"] == catalog.TIER_UNKNOWN
    assert any("runtime" in n for n in res["notes"]), res["notes"]


def rt_no_approved_profile_stays_none_whatever_the_runtime():
    res = mp.resolve(_chat(), SMALL, state=_state(), env={}, host=_host("2.80.1", acc=SMALL))
    assert res["status"] == mp.NONE and res["diffs"] == [], res
    assert res["runtime"] is None, "no profile, no runtime verdict on the row (gate M1)"


def rt_vision_runs_its_own_engine_so_lm_studios_runtime_is_not_its_runtime():
    vision = _approved_vision()
    res = mp.resolve(vision, LAPTOP, state=_state(), env={}, host=_host("2.80.1"))
    assert res["status"] == mp.APPROVED and res["runtime"] is None, res


def rt_active_records_feed_s12_and_resolve_alike():
    chat = _chat()
    host = _host("2.80.1")
    assert mp.active_records(chat, host) == catalog.pass_records(chat, host)
    small = _host("2.80.1", acc=SMALL)                 # no approved profile: the catalog's own
    assert mp.active_records(chat, small) == catalog.pass_records(chat, small)
    assert mp.active_records(chat, None) == []


# ---- T-11: reset ----------------------------------------------------------------------------
def t11_reset_clears_one_entry_only():
    state, vision = _state(), _approved_vision()
    other = copy.deepcopy(vision)
    other["id"] = "another-vision-entry"
    mp.set_override(vision, "vision_placement", "gpu", state=state)
    mp.set_override(other, "vision_placement", "auto", state=state)
    assert mp.resolve(vision, LAPTOP, state=state, env={})["status"] == mp.CUSTOM
    mp.reset(vision["id"], state=state)
    assert mp.resolve(vision, LAPTOP, state=state, env={})["status"] == mp.APPROVED
    assert mp.resolve(other, LAPTOP, state=state, env={})["status"] == mp.CUSTOM


# ---- applicability ----------------------------------------------------------------------------
def t_applicability_says_why_a_setting_cannot_apply_here():
    managed = {"applies": True}
    view_only = {"applies": False}
    assert mp.applicability("vision", "vision_placement", managed) is None
    assert mp.applicability("vision", "vision_placement", view_only) is None   # an IgorLM setting
    assert "read-only" in mp.applicability("vision", "context_length", managed)
    why = mp.applicability("chat", "parallel", view_only)
    assert why and "managed outside IgorLM" in why, why
    assert "stored" not in why, "this build stores no chat setting (gate M5)"
    why = mp.applicability("chat", "parallel", managed)
    assert why and "catalog" in why, why
    why = mp.applicability("chat", "flash_attention", managed)
    assert why and "key names" in why, why


# ---- T-21 (Phase 2 half): the effective entry ------------------------------------------------
def t21_effective_entry_replaces_only_load_keys():
    chat = _chat()
    res = mp.resolve(chat, LAPTOP, state=_state(), env={})
    eff = mp.effective_entry(chat, res)
    assert eff == chat and eff is not chat and eff["load"] is not chat["load"]
    res["settings"]["parallel"] = dict(res["settings"]["parallel"], value=2,
                                       source=mp.SRC_OVERRIDE)
    res["settings"]["gpu"] = dict(res["settings"]["gpu"], value="auto", source=mp.SRC_OVERRIDE)
    eff = mp.effective_entry(chat, res)
    assert eff["load"]["parallel"] == 2 and eff["load"]["gpu"] is None   # auto: no --gpu flag
    assert {k: v for k, v in eff.items() if k != "load"} == \
        {k: v for k, v in chat.items() if k != "load"}
    assert chat["load"]["parallel"] == 1                                 # the input is unchanged
    vision = _approved_vision()
    vres = mp.resolve(vision, LAPTOP, state=_state(), env={"IGORLM_VISION_PLACEMENT": "gpu"})
    assert mp.effective_entry(vision, vres) == vision


# ---- T-23: the CLI on the system python3 ------------------------------------------------------
def _cli(args, home, catalog_file):
    # The system's own Python (tests/system_python.py) in an environment built from nothing:
    # no PYTHON* variable but the UTF-8 mode igorlmctl itself sets on Windows, so no -E, which
    # would drop that one too. -s: no user site (-I would also drop the working directory,
    # which `igorlmctl` relies on: it runs the module from the install's root).
    return system_python.run(
        ["-s", "-m", "igorlm.model_profiles", *args], home, PATH=os.environ.get("PATH", ""),
        IGORLM_CATALOG_FILE=catalog_file,
        IGORLM_NVIDIA_SMI=os.path.join(_SANDBOX, "no-such-nvidia-smi"))


def t23_the_cli_shows_sets_and_resets_on_the_system_python():
    home = tempfile.mkdtemp(prefix="home-", dir=_SANDBOX)
    vision = _approved_vision()
    cat = os.path.join(_SANDBOX, "catalog-t23.json")
    with open(cat, "w") as f:
        json.dump({"schema": 1, "entries": [_chat(), vision]}, f)
    overrides = os.path.join(home, ".local", "state", "igorlm", "model-overrides.json")
    r = _cli(["show"], home, cat)
    assert r.returncode == 0, r.stderr
    assert vision["id"] in r.stdout and "No approved profile" in r.stdout, r.stdout
    r = _cli(["set", vision["id"], "vision_placement", "warp"], home, cat)
    assert r.returncode == 2 and "warp" in r.stderr, (r.returncode, r.stderr)
    assert not os.path.exists(overrides)
    r = _cli(["set", "no-such-entry", "vision_placement", "gpu"], home, cat)
    assert r.returncode == 2 and not os.path.exists(overrides), r.stderr
    r = _cli(["set", vision["id"], "vision_placement", "gpu"], home, cat)
    assert r.returncode == 0, r.stderr
    with open(overrides) as f:
        assert json.load(f)["entries"][vision["id"]]["settings"] == {"vision_placement": "gpu"}
    r = _cli(["show", "--json"], home, cat)
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    row = next(m for m in doc["models"] if m["entry"] == vision["id"])
    assert row["settings"]["vision_placement"]["value"] == "gpu"
    assert row["settings"]["vision_placement"]["source"] == "override"
    r = _cli(["reset", vision["id"]], home, cat)
    assert r.returncode == 0, r.stderr
    assert _cli(["show", "--json"], home, cat).returncode == 0
    with open(overrides) as f:
        assert vision["id"] not in json.load(f)["entries"]
    assert _cli(["bogus"], home, cat).returncode == 2


def t23_the_module_imports_with_no_third_party_package():
    r = system_python.run(["-I", "-c",
                           f"import sys; sys.path.insert(0, {ROOT!r}); "
                           "import igorlm.model_profiles as m; "
                           "bad=[n for n in sys.modules if n.split('.')[0] in "
                           "('mcp','anyio','starlette','uvicorn','httpx','pydantic')]; "
                           "print(bad); sys.exit(1 if bad else 0)"], _HOME)
    assert r.returncode == 0, (r.stdout, r.stderr)


def t23_igorlmctl_profile_runs_the_module_on_the_system_python():
    """`igorlmctl profile` (igorlm/ctl.py) runs the module on the system Python, the one the
    command itself runs on (module_run), with `show` when no word is given."""
    with open(os.path.join(ROOT, "igorlm", "ctl.py"), encoding="utf-8") as f:
        text = f.read()
    assert ('    "profile": lambda tree, words: module_run(tree, "model_profiles", '
            '*(words or ["show"])),') in text
    assert 'return [sys.executable, "-m", f"igorlm.{module}", *args]' in text
    assert "igorlmctl profile [show [--json] | set <entry> <setting> <value> | reset <entry>]" \
        in text


TESTS = [t6_each_approved_entry_has_one_derived_profile,
         t6_the_shipped_vision_entry_is_approved_on_the_cpu,
         t6_profile_by_id_finds_the_derived_profile,
         t6_vision_placement_follows_the_gpu_pin,
         t7_gpu_class_tiers,
         t7_a_pass_record_uses_its_accelerator_key_and_the_entry_fallback,
         t8_the_exact_class_then_the_largest_below_then_none,
         t9_set_read_reset_round_trip,
         t9_an_invalid_value_writes_nothing,
         t9_chat_settings_are_not_stored_by_this_build,
         t9_a_garbage_file_is_a_note_and_applies_nothing,
         t9_unknown_keys_and_bad_values_in_the_file_are_ignored_with_a_note,
         ec10_two_writers_never_tear_the_file,
         ec15_an_unwritable_state_dir_raises_and_changes_nothing,
         t10_the_approved_profile_with_nothing_changed_is_approved,
         t10_override_beats_environment_beats_profile,
         t10_an_override_equal_to_the_approved_value_is_approved,
         t10_the_vision_context_env_knob_makes_it_custom,
         ec12_a_garbage_env_value_is_a_note_and_the_next_source_applies,
         t10_no_approved_profile_is_none_and_placement_defaults_to_auto,
         t10_an_override_on_a_model_with_no_profile_is_not_custom,
         ec11_a_catalog_update_recomputes_against_the_new_profile,
         ec6_another_model_file_is_a_diff,
         t10_chat_settings_resolve_to_the_profile,
         t10_a_stored_chat_override_from_a_later_build_is_not_applied,
         rt_an_untested_runtime_makes_the_approved_settings_custom,
         rt_the_tested_runtime_is_approved,
         rt_a_runtime_below_the_minimum_is_custom_too,
         rt_an_unknown_runtime_is_not_judged_and_says_so,
         rt_no_approved_profile_stays_none_whatever_the_runtime,
         rt_vision_runs_its_own_engine_so_lm_studios_runtime_is_not_its_runtime,
         rt_active_records_feed_s12_and_resolve_alike,
         t11_reset_clears_one_entry_only,
         t_applicability_says_why_a_setting_cannot_apply_here,
         t21_effective_entry_replaces_only_load_keys,
         t23_the_cli_shows_sets_and_resets_on_the_system_python,
         t23_the_module_imports_with_no_third_party_package,
         t23_igorlmctl_profile_runs_the_module_on_the_system_python]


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
