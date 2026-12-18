#!/usr/bin/env python3
"""feature_model_profiles Phase 3 (pure half): igorlm/vision_placement.py.

Pinned here (the plan's Test Plan IDs):

  * T-12  decide() over every cell of § Vision placement design: placement cpu / auto / gpu x
          (view-only host, no measurable GPU, chat model required but not resident, room, no
          room), with the refusal texts (free and needed MiB, view-only, no GPU, chat first).
  * T-13  endpoint_policy(): CPU never answers with the LM Studio instance; GPU prefers it when
          it is loaded; Auto keeps today's order (own engine first); an explicit or `off` slot
          is "not placed by IgorLM".
  * T-14  the pure retry gate (at most once per 60 s, never while the chat model loads) and the
          reconcile's stop/unload rules (stop the own CPU engine once the GPU instance answers,
          never while a request is in flight; unload LM Studio's instance under CPU only where
          IgorLM manages LM Studio, never while it answers).
  * T-15  the placement record -> doctor's line and the state block (pure formatters).
  * RT-1  wherever IgorLM manages LM Studio, Auto's target equals today's rule: the truth
          table of server._vision_gpu_ok as it stood at integration/pilot 7ca62b4 (copied
          below as _OLD_GPU_OK, so the comparison never compares the new code with itself).
  * RT-3  (its pure half) an explicit or off slot ignores the placement.

Pure functions only: no daemon, no file, nothing mocked.

Run: python3 tests/test_vision_placement.py
"""
import itertools
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    from igorlm import vision_placement as vp
except ImportError as _exc:                       # the red phase: each test fails on its own
    print(f"igorlm.vision_placement not importable: {_exc}")
    vp = None

NEED, HEADROOM, CHAT = 5000, 1024, "qwen3.6-35b-a3b"


def _old_gpu_ok(free_mb, chat_required, chat_resident, need_mb, headroom_mb):
    """server._vision_gpu_ok at 7ca62b4 (server.py:2799-2804), verbatim."""
    if not chat_required:
        return free_mb >= need_mb
    return bool(chat_resident) and free_mb >= need_mb + headroom_mb


_OLD_GPU_OK = _old_gpu_ok


def _facts(**over):
    base = dict(applies=True, gpu=12000, chat_required=True, chat_resident=True,
                need_mb=NEED, headroom_mb=HEADROOM, chat_model=CHAT)
    base.update(over)
    return vp.Facts(**base)


# The five columns of the table, each with every other fact favourable.
VIEW_ONLY = dict(applies=False)
NO_GPU = dict(gpu=None)
CHAT_NOT_RESIDENT = dict(chat_resident=False)
ROOM = dict(gpu=NEED + HEADROOM)
NO_ROOM = dict(gpu=1300)


# ---- T-12: every cell ------------------------------------------------------------------------
def t12_cpu_is_cpu_in_every_column():
    for column in (VIEW_ONLY, NO_GPU, CHAT_NOT_RESIDENT, ROOM, NO_ROOM):
        d = vp.decide("cpu", _facts(**column))
        assert d.target == vp.CPU and not d.refused, (column, d)


def t12_auto_row():
    d = vp.decide("auto", _facts(**VIEW_ONLY))
    assert d.target == vp.CPU and not d.refused and "does not manage LM Studio" in d.reason, d
    d = vp.decide("auto", _facts(**NO_GPU))
    assert d.target == vp.CPU and not d.refused and "nvidia-smi" in d.reason, d
    d = vp.decide("auto", _facts(**CHAT_NOT_RESIDENT))
    assert (d.target, d.refused) == (vp.CPU, False), d
    assert d.reason == f"the chat model {CHAT} is not resident, and it has the GPU first", d
    d = vp.decide("auto", _facts(**ROOM))
    assert (d.target, d.refused, d.reason) == (vp.GPU, False, f"{NEED + HEADROOM} MiB free"), d
    d = vp.decide("auto", _facts(**NO_ROOM))
    assert (d.target, d.refused) == (vp.CPU, False), d
    assert d.reason == f"1300 MiB VRAM free, {NEED + HEADROOM} MiB needed", d     # today's text


def t12_gpu_row_refuses_with_a_reason_and_serves_on_the_cpu():
    d = vp.decide("gpu", _facts(**VIEW_ONLY))
    assert (d.target, d.refused) == (vp.CPU, True), d
    assert d.reason == ("IgorLM does not manage LM Studio on this host, so it cannot load "
                        "vision on the GPU"), d
    d = vp.decide("gpu", _facts(**NO_GPU))
    assert (d.target, d.refused, d.reason) == (vp.CPU, True, "no GPU that nvidia-smi can measure")
    d = vp.decide("gpu", _facts(**CHAT_NOT_RESIDENT))
    assert (d.target, d.refused) == (vp.CPU, True), d
    assert d.reason == "the chat model has the GPU first and is not loaded yet", d
    d = vp.decide("gpu", _facts(**ROOM))
    assert (d.target, d.refused) == (vp.GPU, False), d
    d = vp.decide("gpu", _facts(**NO_ROOM))
    assert (d.target, d.refused) == (vp.CPU, True), d
    assert d.reason == (f"1300 MiB VRAM free, {NEED + HEADROOM} MiB needed; the chat model is "
                        "never unloaded for vision"), d


def t12_without_a_chat_model_the_need_has_no_headroom():
    d = vp.decide("gpu", _facts(chat_required=False, chat_resident=False, gpu=NEED))
    assert d.target == vp.GPU, d
    d = vp.decide("gpu", _facts(chat_required=False, chat_resident=False, gpu=NEED - 1))
    assert d.refused and d.reason.startswith(f"{NEED - 1} MiB VRAM free, {NEED} MiB needed"), d


def t12_an_unknown_placement_is_refused_loudly():
    try:
        vp.decide("sideways", _facts())
    except ValueError:
        return
    raise AssertionError("an unknown placement was decided")


# ---- RT-1: Auto equals today's rule where IgorLM manages LM Studio ------------------------
def rt1_auto_matches_the_old_truth_table():
    frees = (1, 1300, NEED - 1, NEED, NEED + HEADROOM - 1, NEED + HEADROOM, 20000)
    for free, required, resident in itertools.product(frees, (True, False), (True, False)):
        d = vp.decide("auto", _facts(gpu=free, chat_required=required, chat_resident=resident))
        want = vp.GPU if _OLD_GPU_OK(free, required, resident, NEED, HEADROOM) else vp.CPU
        assert d.target == want, (free, required, resident, d)
        assert vp.gpu_ok(free, required, resident, NEED, HEADROOM) == \
            _OLD_GPU_OK(free, required, resident, NEED, HEADROOM)


# ---- T-13 and RT-3: the endpoint policy --------------------------------------------------------
def t13_cpu_never_answers_with_the_lm_studio_instance():
    assert vp.endpoint_policy("cpu", own_ok=True, lms_loaded=True) == vp.OWN
    assert vp.endpoint_policy("cpu", own_ok=False, lms_loaded=True) is None
    assert vp.endpoint_policy("cpu", own_ok=False, lms_loaded=False) is None


def t13_gpu_prefers_a_loaded_lm_studio_instance():
    assert vp.endpoint_policy("gpu", own_ok=True, lms_loaded=True) == vp.LMSTUDIO
    assert vp.endpoint_policy("gpu", own_ok=True, lms_loaded=False) == vp.OWN
    assert vp.endpoint_policy("gpu", own_ok=False, lms_loaded=False) is None


def t13_auto_keeps_todays_order():
    assert vp.endpoint_policy("auto", own_ok=True, lms_loaded=True) == vp.OWN
    assert vp.endpoint_policy("auto", own_ok=False, lms_loaded=True) == vp.LMSTUDIO
    assert vp.endpoint_policy("auto", own_ok=False, lms_loaded=False) is None


def rt3_an_explicit_or_off_slot_ignores_the_placement():
    for placement in ("cpu", "gpu", "auto"):
        for slot in ("off", "some-loaded-vision-model"):
            assert vp.endpoint_policy(placement, True, True, slot=slot) == vp.SLOT, slot
    assert vp.placement_applies("auto") and not vp.placement_applies("off")
    assert not vp.placement_applies("some-loaded-vision-model")


# ---- T-14: the retry gate and the reconcile rules ----------------------------------------------
def t14_the_gpu_retry_runs_at_most_once_a_minute_and_never_while_chat_loads():
    assert vp.retry_due(now=1000.0, last=None, stack_state="ready")
    assert not vp.retry_due(now=1059.9, last=1000.0, stack_state="ready")
    assert vp.retry_due(now=1060.0, last=1000.0, stack_state="ready")
    assert not vp.retry_due(now=5000.0, last=1000.0, stack_state="loading-chat")
    assert not vp.retry_due(now=5000.0, last=None, stack_state="loading-chat")
    assert vp.RETRY_S == 60


def t14_the_own_engine_stops_for_the_gpu_only_when_idle():
    assert vp.stop_own_for_gpu("gpu", gpu_answers=True, own_running=True, busy=False)
    assert not vp.stop_own_for_gpu("gpu", gpu_answers=True, own_running=True, busy=True)
    assert not vp.stop_own_for_gpu("gpu", gpu_answers=False, own_running=True, busy=False)
    assert not vp.stop_own_for_gpu("gpu", gpu_answers=True, own_running=False, busy=False)
    for placement in ("cpu", "auto"):
        assert not vp.stop_own_for_gpu(placement, gpu_answers=True, own_running=True,
                                       busy=False)


def t14_lm_studios_instance_is_unloaded_for_cpu_only_where_managed_and_idle():
    assert vp.unload_for_cpu("cpu", applies=True, lms_loaded=True, busy=False)
    assert not vp.unload_for_cpu("cpu", applies=True, lms_loaded=True, busy=True)
    assert not vp.unload_for_cpu("cpu", applies=False, lms_loaded=True, busy=False)
    assert not vp.unload_for_cpu("cpu", applies=True, lms_loaded=False, busy=False)
    for placement in ("gpu", "auto"):
        assert not vp.unload_for_cpu(placement, applies=True, lms_loaded=True, busy=False)


# ---- T-15: where vision runs, and why ----------------------------------------------------------
def t15_the_doctor_line_and_the_state_block():
    rec = vp.record("cpu", "approved profile", vp.decide("cpu", _facts()), at=100.0)
    assert vp.doctor_line(rec) == "placement  : CPU (approved profile) — runs on the CPU", \
        vp.doctor_line(rec)
    refused = vp.record("gpu", "override", vp.decide("gpu", _facts(**NO_ROOM)), at=100.0)
    assert vp.doctor_line(refused) == (
        "placement  : GPU (override) — not placed: 1300 MiB VRAM free, 6024 MiB needed; the "
        "chat model is never unloaded for vision; runs on the CPU"), vp.doctor_line(refused)
    on_gpu = vp.record("auto", "default", vp.decide("auto", _facts(**ROOM)), at=100.0)
    assert vp.doctor_line(on_gpu) == "placement  : Auto (default) — runs on the GPU: 6024 MiB free"
    block = vp.state_block(refused)
    assert block == {"placement": "gpu", "placement_label": "GPU", "source": "override",
                     "target": "cpu", "target_label": "CPU", "refused": True,
                     "reason": ("1300 MiB VRAM free, 6024 MiB needed; the chat model is never "
                                "unloaded for vision"), "at": 100.0}, block
    assert vp.state_block(None) is None
    assert vp.doctor_line(None) == "placement  : not decided yet (no vision request since start)"


TESTS = [t12_cpu_is_cpu_in_every_column,
         t12_auto_row,
         t12_gpu_row_refuses_with_a_reason_and_serves_on_the_cpu,
         t12_without_a_chat_model_the_need_has_no_headroom,
         t12_an_unknown_placement_is_refused_loudly,
         rt1_auto_matches_the_old_truth_table,
         t13_cpu_never_answers_with_the_lm_studio_instance,
         t13_gpu_prefers_a_loaded_lm_studio_instance,
         t13_auto_keeps_todays_order,
         rt3_an_explicit_or_off_slot_ignores_the_placement,
         t14_the_gpu_retry_runs_at_most_once_a_minute_and_never_while_chat_loads,
         t14_the_own_engine_stops_for_the_gpu_only_when_idle,
         t14_lm_studios_instance_is_unloaded_for_cpu_only_where_managed_and_idle,
         t15_the_doctor_line_and_the_state_block]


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
