#!/usr/bin/env python3
"""feature_model_profiles Phase 3 (daemon half): vision placement wired through server.py.

Pinned here (the plan's Test Plan IDs):

  * RT-2  the own engine's argv is byte-identical under cpu / gpu / auto (the CPU-hold flags
          stay; placement never reaches the own engine).
  * RT-3  (server half) an explicit slot's endpoint is chosen exactly as before; the placement
          is not asked.
  * T-L   the vision lane counts every in-flight request, LM Studio posts included (register
          3.4 was falsified at 7ca62b4: _engine_request took no ticket for LM Studio), while an
          LM Studio ticket never makes an own-engine request "queued".
  * TM-1  the wiring (FR-12..FR-16): CPU never runs `lms load` and unloads IgorLM's local
          LM Studio instance only when idle; GPU with room loads once and stops the own CPU
          engine only when the lane is idle; GPU without room loads nothing and records the
          refusal; a view-only host never loads or unloads; a change while a ticket is held
          defers the stop or unload; doctor's placement line reads the record.
  * TM-2  the chat OOM interplay (FR-15, EC-4): with vision on the GPU, the chat load's OOM
          evicts it, the chat model loads, vision is placed again, decide() refuses the GPU for
          lack of room and serves on the CPU with the refusal; the GPU retry waits 60 s and
          never runs while the chat model loads; no second eviction.

HERMETIC: before server.py is imported, its documented env knobs point every external
dependency at something absent (as tests/test_gpu_priority.py does): IGORLM_LMS and
IGORLM_NVIDIA_SMI name missing binaries; IGORLM_LMSTUDIO, IGORLM_BALANCER and
IGORLM_VISION_PORT name closed localhost ports; IGORLM_LMSTUDIO_HOME is an empty temp dir.
The placement in force is set through the real overrides file in a temp state dir.

DOUBLES (RULE 5). Only those the user approved on 2026-11-22 for this plan:
  TM-1: stand-ins for `server._lms` (records argv; scripted `ps`/`ls` rows), the tri-state VRAM
        probe `server._gpu_free_tristate`, `server._own_healthy`, `server._ensure_own_vision`,
        `server._stop_own` and `server._lmstudio_applies_here`. The real _VisionLane is used.
  TM-2: a stand-in `server._lms` whose first chat load fails gpu-oom while vision is on the
        GPU, then succeeds, with scripted `ps` rows (plus TM-1's VRAM probe and own-engine
        stand-ins for the re-placement it triggers).
Each test's docstring says which it uses. RT-2, RT-3 and T-L use no double.

Run: .venv/bin/python tests/test_vision_placement_wiring.py (from the repo root)
"""
import contextlib
import copy
import json
import os
import socket
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)


def _closed_port():
    """A localhost port nothing listens on (bound once, then released)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-placement-test")
_cfg = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
_cfg.write(f"""
[engine.local]
url = "http://127.0.0.1:{_closed_port()}"
model = "test-local-model"
context_budget = 8192
""")
_cfg.close()
_LMS_HOME = tempfile.mkdtemp(prefix="igorlm-lms-home-")
os.environ["IGORLM_BACKENDS"] = _cfg.name
os.environ["IGORLM_LMS"] = os.path.join(_NOWHERE, "lms")
os.environ["IGORLM_NVIDIA_SMI"] = os.path.join(_NOWHERE, "nvidia-smi")
os.environ["IGORLM_LMSTUDIO"] = f"http://127.0.0.1:{_closed_port()}/v1"
os.environ["IGORLM_BALANCER"] = f"http://127.0.0.1:{_closed_port()}/v1"
os.environ["IGORLM_VISION_PORT"] = str(_closed_port())
os.environ["IGORLM_DAEMON_PORT"] = str(_closed_port())
os.environ["IGORLM_LMSTUDIO_HOME"] = _LMS_HOME
os.environ["IGORLM_VISION_VRAM_MB"] = "5000"
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_VRAM_HEADROOM_MB", "IGORLM_LMS_WAKE_GATE",
           "IGORLM_LMSTUDIO_AUTOSTART", "IGORLM_VISION_PLACEMENT"):
    os.environ.pop(_k, None)
from igorlm import server  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import model_profiles as mp  # noqa: E402

V = server.VISION_MODEL
FAKE_PID = 2 ** 22 + 12345            # a pid that is never signalled: _stop_own is stood in

# `lms load` of the chat model running out of GPU memory, as journalled 2026-10-18 19:38:55
# (tests/test_gpu_priority.py LMS_OOM_OUT, the error tail verbatim).
LMS_OOM_OUT = ("\x1b[K\x1b[?25hError: Failed to load model.\n"
               "   (X) CAUSE\n"
               "error loading model: unable to allocate CUDA0 buffer")


def _fixture(name):
    with open(os.path.join(FIXTURES, name)) as f:
        return json.load(f)


def _ps_row(identifier, model_key=None, status="idle", vision=False):
    """An `lms ps --json` row shaped like the captured local chat row."""
    row = copy.deepcopy(_fixture("lms_ps_idle_remote.json")[0])
    row.update(identifier=identifier, modelKey=model_key or identifier, deviceIdentifier=None,
               status=status, vision=vision)
    return row


def _ls_rows():
    """The captured `lms ls` rows of the vision model (a local copy is on disk)."""
    return _fixture("lms_ls_vision.json")


def _chat_model():
    return server._autoload_engine()["model"]


class Lms:
    """TM-1/TM-2's `_lms` stand-in: records every argv and answers `ps`/`ls` from the
    scripted state; `load` of the vision model loads it, `unload` unloads it; a chat load
    fails gpu-oom while `oom_left` > 0."""

    def __init__(self, chat=True, vision=False, oom_left=0):
        self.calls, self.chat, self.vision, self.oom_left = [], chat, vision, oom_left

    def rows(self):
        out = [_ps_row(_chat_model())] if self.chat else []
        return out + ([_ps_row(V, vision=True)] if self.vision else [])

    def __call__(self, *args, timeout=120, **_kw):
        self.calls.append(args)
        verb = args[0] if args else ""
        if verb == "ps":
            return 0, json.dumps(self.rows())
        if verb == "ls":
            return 0, json.dumps(_ls_rows())
        if verb == "load" and server._variants.same_model(args[1], V):
            self.vision = True
            return 0, "Model loaded."
        if verb == "load":
            if self.oom_left:
                self.oom_left -= 1
                return 1, LMS_OOM_OUT
            self.chat = True
            return 0, "Model loaded."
        if verb == "unload":
            self.vision = False
            return 0, "Unloaded."
        return 1, "not scripted"

    def verbs(self, verb):
        return [a for a in self.calls if a[:1] == (verb,)]

    def vision_loads(self):
        return [a for a in self.verbs("load") if server._variants.same_model(a[1], V)]


@contextlib.contextmanager
def isolated():
    """State files in a temp dir (the overrides file included); vision, stack, own-engine,
    placement and reconcile state reset and restored; timing knobs off."""
    names = ("LEDGER_DIR", "LEDGER", "_OWN_PIDFILE", "_OWN_ARGSFILE", "STACK_SETTLE_S",
             "VRAM_RELEASE_S")
    saved = {k: getattr(server, k) for k in names}
    saved_stack, saved_vision = dict(server._stack_state), dict(server._vision_state)
    saved_own, saved_hold = dict(server._own), dict(server._chat_hold)
    with tempfile.TemporaryDirectory() as d:
        server.LEDGER_DIR = d
        server.LEDGER = os.path.join(d, "ledger.jsonl")
        server._OWN_PIDFILE = os.path.join(d, "vision-server.pid")
        server._OWN_ARGSFILE = os.path.join(d, "vision-server.args")
        server.STACK_SETTLE_S = 0
        server.VRAM_RELEASE_S = 0
        server._stack_state.update(state="unknown", detail="", ts=0.0)
        server._vision_state.update(state="unknown", detail="", ts=0.0)
        server._own.update(pid=None, last=0.0, stale=False, reaper=True)
        server._chat_hold.update(until=0.0, why="")
        server._placement_reset()
        try:
            yield d
        finally:
            for th in (server._stack_thread, server._vision_thread, server._reconcile_thread):
                if th is not None:
                    th.join(15)
            for k, v in saved.items():
                setattr(server, k, v)
            for live, old in ((server._stack_state, saved_stack),
                              (server._vision_state, saved_vision), (server._own, saved_own),
                              (server._chat_hold, saved_hold)):
                live.clear()
                live.update(old)
            server._placement_reset()


@contextlib.contextmanager
def stubbed(**stubs):
    """Replace module attributes of server for the duration, then restore them."""
    saved = {k: getattr(server, k) for k in stubs}
    for k, v in stubs.items():
        setattr(server, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(server, k, v)


def _place(value):
    """The placement in force, through the real overrides file in the temp state dir."""
    entries, problems = catalog.load()
    assert not problems, problems
    mp.set_override(mp.role_entry(entries, "vision", V), mp.VISION_PLACEMENT, value,
                    state=server.LEDGER_DIR)


def _tm1(lms, free=12000, applies=True, own_ok=False):
    """TM-1's stand-ins: `_lms`, the tri-state VRAM probe, the own engine's health, start and
    stop, and the view-only gate. Returns (stubs, stopped pids)."""
    stopped = []

    def stop(pid):
        stopped.append(pid)
        server._own.update(pid=None, stale=False)
    return dict(_lms=lms, _gpu_free_tristate=lambda: free,
                _own_healthy=lambda timeout=2: own_ok,
                _ensure_own_vision=lambda: (True, "own llama-server started (stand-in)"),
                _stop_own=stop, _lmstudio_applies_here=lambda: applies), stopped


# ---- RT-2, RT-3, T-L: no doubles --------------------------------------------------------------
def rt2_the_own_engine_argv_is_identical_under_every_placement():
    """RT-2: no double. The placement never reaches the own engine's argv."""
    flags = frozenset({"--device", "--no-mmproj-offload", "--no-op-offload"})
    seen = set()
    with isolated():
        for value in ("cpu", "gpu", "auto"):
            _place(value)
            assert server._placement_in_force()[0] == value
            args = server._own_engine_args("/b/llama-server", "/m/w.gguf", "/m/mmproj.gguf",
                                           flags)
            assert ["--device", "none"] == args[args.index("--device"):args.index("--device") + 2]
            assert "--no-mmproj-offload" in args and "--no-op-offload" in args, args
            seen.add(tuple(args))
    assert len(seen) == 1, seen


def rt3_an_explicit_slot_is_routed_as_before():
    """RT-3: no double. _pick_vision_endpoint's explicit path is unchanged."""
    row = _ps_row("some-vision-model", vision=True)
    assert server._pick_vision_endpoint(False, False, "some-vision-model", [row]) == \
        (server.LMSTUDIO, "some-vision-model")
    assert server._pick_vision_endpoint(True, False) == (server._own_base(), V)
    assert server._pick_vision_endpoint(False, True, instance="x@q") == (server.LMSTUDIO, "x@q")


def tl_the_lane_counts_lm_studio_posts_without_queueing_own_requests():
    """T-L: no double. Register 3.4's widening: every endpoint holds a ticket."""
    lane = server._VisionLane()
    lms_ticket = lane.enter(server.LANE_LMSTUDIO)
    assert lane.busy() and lane.busy(server.LANE_LMSTUDIO) and not lane.busy(server.LANE_OWN)
    own = lane.enter()
    assert lane.busy(server.LANE_OWN) and not lane.queued(own), "kinds queue separately"
    lane.leave(lms_ticket)
    assert not lane.busy(server.LANE_LMSTUDIO) and lane.busy()
    lane.leave(own)
    assert not lane.busy()
    with server._engine_request(server.LMSTUDIO) as t:
        assert t is not None and server._vision_lane.busy(server.LANE_LMSTUDIO)
    assert not server._vision_lane.busy(server.LANE_LMSTUDIO)


# llama-server --help lines for flash attention: the value form of current llama.cpp builds and
# the older on-only switch (whose default is disabled).
FA_VALUE_HELP = ("-fa,    --flash-attn [on|off|auto]      set Flash Attention use ('on', 'off', or "
                 "'auto', default: 'auto')\n"
                 "        --device <dev1,dev2,..>         comma-separated list of devices\n")
FA_SWITCH_HELP = ("-fa,    --flash-attn                    enable Flash Attention (default: "
                  "disabled)\n        --device <dev1,dev2,..>         devices\n")


def t_fa_the_own_engine_states_flash_attention_off_when_its_binary_can():
    """Coordinator request (Phase 1 gate, 2026-11-22): the approved vision pin says flash
    attention false, so the own engine passes `--flash-attn off` when its binary takes a value
    (recent builds default to auto); a binary with only the on-switch, or none, gets no flag,
    and the record says "runtime default" instead of claiming off. No double."""
    value_flags = server._help_flags(FA_VALUE_HELP)
    switch_flags = server._help_flags(FA_SWITCH_HELP)
    assert server._FA_VALUE_FORM in value_flags and server._FA_VALUE_FORM not in switch_flags
    args = server._own_engine_args("/b/llama-server", "/m/w.gguf", "/m/mmproj.gguf", value_flags)
    i = args.index("--flash-attn")
    assert args[i + 1] == "off" and args.count("--flash-attn") == 1, args
    for flags in (switch_flags, frozenset(), None):
        args = server._own_engine_args("/b/llama-server", "/m/w.gguf", None, flags)
        assert "--flash-attn" not in args and "-fa" not in args, args
    assert server._own_flash_attn_note(value_flags) == "flash attention off"
    assert server._own_flash_attn_note(switch_flags) == "flash attention: runtime default"
    rec = {"backend": "llama.cpp-x 2.79.0", "kinds": ["cuda"], "hold": ["--device", "none"],
           "smoke_s": 1.3, "flash_attn": "flash attention off"}
    assert server._own_summary(rec).endswith("; flash attention off"), server._own_summary(rec)
    old = dict(rec)
    del old["flash_attn"]
    assert "flash attention" not in server._own_summary(old)


# ---- TM-1 ------------------------------------------------------------------------------------
def tm1_cpu_never_loads_and_unloads_lm_studios_instance_when_idle():
    """TM-1 (FR-12, FR-13, FR-14; mock APPROVED by user 2026-11-22): `_lms`, the VRAM probe,
    the own engine's health/start/stop and the view-only gate stood in."""
    lms = Lms(chat=True, vision=True)
    stubs, _stopped = _tm1(lms, free=12000)
    with isolated(), stubbed(**stubs):
        _place("cpu")
        assert server._resolve_vision(load=True) == "ready"
        assert lms.vision_loads() == [], lms.calls
        rec = server._placement_record()
        assert rec["placement"] == "cpu" and rec["target"] == "cpu" and not rec["refused"]
        server._reconcile_vision_placement()
        assert lms.verbs("unload") == [("unload", V)], lms.calls
        assert lms.vision_loads() == []
    lms = Lms(chat=True, vision=True)
    stubs, _stopped = _tm1(lms, own_ok=True)
    with isolated(), stubbed(**stubs):
        _place("cpu")
        assert server._vision_endpoint() == (server._own_base(), V)


def tm1_gpu_with_room_loads_once_and_stops_the_own_engine_only_when_idle():
    """TM-1 (FR-14; mock APPROVED by user 2026-11-22): as above."""
    lms = Lms(chat=True, vision=False)
    stubs, stopped = _tm1(lms, free=12000, own_ok=True)
    with isolated(), stubbed(**stubs):
        server._own.update(pid=FAKE_PID, last=time.time())
        _place("gpu")
        ticket = server._vision_lane.enter(server.LANE_OWN)       # the own engine is answering
        try:
            server._reconcile_vision_placement()
            assert len(lms.vision_loads()) == 1, lms.calls
            assert stopped == [], "never stopped while it answers"
        finally:
            server._vision_lane.leave(ticket)
        server._reconcile_vision_placement()                          # the reaper tick
        assert stopped == [FAKE_PID], stopped
        assert len(lms.vision_loads()) == 1, "loaded once"
        assert server._vision_endpoint() == (server.LMSTUDIO, V)
        rec = server._placement_record()
        assert (rec["placement"], rec["target"], rec["refused"]) == ("gpu", "gpu", False), rec


def tm1_gpu_without_room_loads_nothing_and_records_the_refusal():
    """TM-1 (FR-12, FR-16, EC-1; mock APPROVED by user 2026-11-22): as above."""
    lms = Lms(chat=True, vision=False)
    stubs, stopped = _tm1(lms, free=1300, own_ok=True)
    with isolated(), stubbed(**stubs):
        server._own.update(pid=FAKE_PID, last=time.time())
        _place("gpu")
        server._reconcile_vision_placement()
        assert lms.vision_loads() == [] and stopped == [], (lms.calls, stopped)
        rec = server._placement_record()
        assert rec["refused"] and rec["target"] == "cpu", rec
        assert "1300 MiB VRAM free" in rec["reason"] and "never unloaded" in rec["reason"], rec
        assert server._vision_endpoint() == (server._own_base(), V)
        line = server._doctor_placement_line()
        assert line.startswith("             placement  : GPU (override) — not placed: 1300"), line


def tm1_a_view_only_host_never_loads_or_unloads():
    """TM-1 (FR-12, EC-3, D-6; mock APPROVED by user 2026-11-22): as above."""
    for value in ("cpu", "gpu", "auto"):
        lms = Lms(chat=True, vision=True)
        stubs, _stopped = _tm1(lms, free=20000, applies=False)
        with isolated(), stubbed(**stubs):
            _place(value)
            server._reconcile_vision_placement()
            lms.vision = False                          # nothing local: _place_vision decides
            server._place_vision()
            assert lms.vision_loads() == [] and lms.verbs("unload") == [], (value, lms.calls)
            rec = server._placement_record()
            assert rec["target"] == "cpu", (value, rec)
            if value == "gpu":
                assert rec["refused"] and "does not manage LM Studio" in rec["reason"], rec


def tm1_a_cpu_switch_while_lm_studio_answers_defers_the_unload():
    """TM-1 (EC-5; mock APPROVED by user 2026-11-22): as above, with an LM Studio ticket."""
    lms = Lms(chat=True, vision=True)
    stubs, _stopped = _tm1(lms)
    with isolated(), stubbed(**stubs):
        _place("cpu")
        ticket = server._vision_lane.enter(server.LANE_LMSTUDIO)
        try:
            server._reconcile_vision_placement()
            assert lms.verbs("unload") == [], "never unloaded while it answers"
        finally:
            server._vision_lane.leave(ticket)
        server._reconcile_vision_placement()                          # the reaper tick
        assert lms.verbs("unload") == [("unload", V)], lms.calls


def tm1_the_reaper_tick_acts_only_on_a_change_or_a_deferred_action():
    """TM-1 (NFR-4; mock APPROVED by user 2026-11-22): the first tick after boot only notes
    the placement in force (a boot is not a change, so nothing is unloaded or loaded); a later
    change is reconciled on the next tick; an unchanged placement is not re-decided every
    minute (the GPU retry stays with vision requests, FR-15)."""
    lms = Lms(chat=True, vision=True)
    stubs, _stopped = _tm1(lms, free=1300)
    with isolated(), stubbed(**stubs):
        _place("cpu")
        server._reconcile_tick()
        assert lms.calls == [] and server._placement_record() is None, lms.calls
        _place("gpu")
        server._reconcile_tick()
        decided = len(lms.verbs("ps"))
        assert decided >= 1 and server._placement_record()["placement"] == "gpu"
        server._reconcile_tick()
        assert len(lms.verbs("ps")) == decided, "an unchanged placement is not re-decided"
        _place("cpu")
        server._reconcile_tick()
        assert server._placement_record()["placement"] == "cpu"
        assert lms.verbs("unload") == [("unload", V)], "the change to CPU unloads"


# ---- the gate's H1 and M1/M2/M7 (python-quality-evaluator, 2026-11-22) -----------------------
def tm1_h1_a_tick_never_runs_beside_a_running_reconcile():
    """TM-1 (mock APPROVED by user 2026-11-22): while a reconcile holds its lock, the tick
    skips; once it is free, the change is reconciled."""
    lms = Lms(chat=True, vision=True)
    stubs, _stopped = _tm1(lms)
    with isolated(), stubbed(**stubs):
        _place("gpu")
        server._reconcile_tick()                                   # the boot seed
        _place("cpu")
        assert server._reconcile_lock.acquire(timeout=5)
        try:
            server._reconcile_tick()
            assert lms.calls == [], "skipped while another reconcile runs"
        finally:
            server._reconcile_lock.release()
        server._reconcile_tick()
        assert lms.verbs("unload") == [("unload", V)], lms.calls


def tm1_h1_a_switch_to_cpu_during_a_gpu_load_unloads_it_again():
    """TM-1 (mock APPROVED by user 2026-11-22): the placement changes to CPU while `lms
    load` runs; the load's owner sees it and unloads, so no GPU instance outlives a switch."""
    lms = Lms(chat=True, vision=False)
    loaded_by = lms.__call__

    def lms_switching(*args, **kw):
        if args[:1] == ("load",) and server._variants.same_model(args[1], V):
            _place("cpu")
        return loaded_by(*args, **kw)
    stubs, _stopped = _tm1(lms, free=12000)
    stubs["_lms"] = lms_switching
    with isolated(), stubbed(**stubs):
        _place("gpu")
        placed, why = server._place_vision_on_gpu()
        assert placed is False and "CPU" in why, (placed, why)
        assert lms.verbs("unload") == [("unload", V)], lms.calls
        assert server._placement_record()["target"] == "cpu"


def tm1_h1_a_busy_gpu_lock_never_overwrites_a_gpu_record():
    """TM-1 (mock APPROVED by user 2026-11-22): a placement that finds the GPU lock busy
    leaves a newer "on the GPU" record alone."""
    lms = Lms(chat=True, vision=True)
    stubs, _stopped = _tm1(lms)
    with isolated(), stubbed(**stubs):
        _place("gpu")
        server._set_placement_record("gpu", "override", server._placement.Decision(
            "gpu", "loaded in LM Studio", False))
        assert server._gpu_thread_lock.acquire(timeout=5)
        try:
            placed, why = server._place_vision_on_gpu()
        finally:
            server._gpu_thread_lock.release()
        assert placed is False and "being placed" in why, why
        assert server._placement_record()["target"] == "gpu", server._placement_record()


def tm1_m1_an_adopted_own_engine_is_stopped_under_gpu():
    """TM-1 (mock APPROVED by user 2026-11-22): an own engine a previous daemon left (known
    only by its pidfile) is stopped once vision is on the GPU."""
    lms = Lms(chat=True, vision=True)
    stubs, stopped = _tm1(lms, own_ok=True)
    with isolated(), stubbed(**stubs):
        with open(server._OWN_PIDFILE, "w") as f:
            f.write(str(FAKE_PID))
        _place("gpu")
        server._reconcile_vision_placement()
        assert stopped == [FAKE_PID], stopped


def tm1_m2_the_gpu_retry_runs_after_a_restart_with_no_record():
    """TM-1 (mock APPROVED by user 2026-11-22): GPU in force, the own engine answering and no
    record yet (a fresh daemon): a request still starts the retry."""
    lms = Lms(chat=True, vision=False)
    stubs, _stopped = _tm1(lms, free=1300, own_ok=True)
    with isolated(), stubbed(**stubs):
        _place("gpu")
        server._stack_state["state"] = "ready"
        assert server._placement_record() is None
        assert server._maybe_retry_gpu(now=1000.0) is True
        server._retry_join()
        assert server._placement_record()["refused"] is True


def tm1_m7_doctor_does_not_call_an_unused_lm_studio_instance_ready():
    """TM-1 (mock APPROVED by user 2026-11-22): under CPU an LM Studio instance is not what
    serves vision, so doctor does not say READY for it and the CLI repair still runs."""
    lms = Lms(chat=True, vision=True)
    stubs, _stopped = _tm1(lms)
    with isolated(), stubbed(**stubs):
        _place("cpu")
        lines = server._doctor_vision_lines(False)
        assert not lines[0].startswith("vision     : READY"), lines
        assert any("not used: the vision placement is CPU" in x for x in lines), lines


# ---- TM-2 ------------------------------------------------------------------------------------
def tm2_a_chat_oom_evicts_vision_then_gpu_is_refused_and_the_retry_waits():
    """TM-2 (FR-15, EC-4; mock APPROVED by user 2026-11-22): `_lms` whose first chat load
    fails gpu-oom while vision is on the GPU, then succeeds; scripted `ps` rows; TM-1's VRAM
    probe (1300 MiB free once the chat model is back) and own-engine stand-ins."""
    lms = Lms(chat=False, vision=True, oom_left=1)
    stubs, _stopped = _tm1(lms, free=1300)
    with isolated(), stubbed(**stubs):
        _place("gpu")
        assert server._load_chat() is True, dict(server._stack_state)
        server._vision_thread.join(15)
        unloads = lms.verbs("unload")
        assert unloads == [("unload", V)], lms.calls
        assert lms.vision_loads() == [], "GPU refused after the eviction: no room"
        rec = server._placement_record()
        assert rec["refused"] and rec["target"] == "cpu" and "1300" in rec["reason"], rec
        assert server._vision_state["state"] == "ready", dict(server._vision_state)
        server._stack_state["state"] = "ready"       # _resolve_stack's step after the chat load
        before = len(lms.calls)
        assert server._maybe_retry_gpu(now=1000.0) is True              # first retry runs
        server._retry_join()
        assert server._maybe_retry_gpu(now=1030.0) is False             # within 60 s: no
        server._stack_state["state"] = "loading-chat"
        assert server._maybe_retry_gpu(now=5000.0) is False             # never while chat loads
        server._stack_state["state"] = "ready"
        assert lms.vision_loads() == [] and lms.verbs("unload") == unloads, lms.calls[before:]


TESTS = [rt2_the_own_engine_argv_is_identical_under_every_placement,
         rt3_an_explicit_slot_is_routed_as_before,
         tl_the_lane_counts_lm_studio_posts_without_queueing_own_requests,
         t_fa_the_own_engine_states_flash_attention_off_when_its_binary_can,
         tm1_cpu_never_loads_and_unloads_lm_studios_instance_when_idle,
         tm1_gpu_with_room_loads_once_and_stops_the_own_engine_only_when_idle,
         tm1_gpu_without_room_loads_nothing_and_records_the_refusal,
         tm1_a_view_only_host_never_loads_or_unloads,
         tm1_a_cpu_switch_while_lm_studio_answers_defers_the_unload,
         tm1_the_reaper_tick_acts_only_on_a_change_or_a_deferred_action,
         tm1_h1_a_tick_never_runs_beside_a_running_reconcile,
         tm1_h1_a_switch_to_cpu_during_a_gpu_load_unloads_it_again,
         tm1_h1_a_busy_gpu_lock_never_overwrites_a_gpu_record,
         tm1_m1_an_adopted_own_engine_is_stopped_under_gpu,
         tm1_m2_the_gpu_retry_runs_after_a_restart_with_no_record,
         tm1_m7_doctor_does_not_call_an_unused_lm_studio_instance_ready,
         tm2_a_chat_oom_evicts_vision_then_gpu_is_refused_and_the_retry_waits]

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
