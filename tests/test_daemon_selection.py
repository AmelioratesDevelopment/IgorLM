#!/usr/bin/env python3
"""feature_lmstudio_multi_engine Phase 3 (Tasks 3.1, 3.2, 3.3, 3.5): the daemon's routing
policy, healer, vision and doctor once a models.json selection is saved, and their d665c05
behaviour before it.

Covers T-16, T-17, T-18, T-19, T-29, T-46, T-47 (policy part), T-48, RT-5, RT-6, RT-10, TM-4,
TM-5 and the Task 3.1 / 3.2 / 3.5 behaviours the plan names without an ID.

HERMETIC: `balancer_stage.stage()` points HOME, IGORLM_BACKENDS, IGORLM_MODELS_FILE and the
mode file into a throwaway directory before anything is imported. IGORLM_LMS and
IGORLM_NVIDIA_SMI name missing binaries (no real `lms` can ever run: the plan's lms safety rule),
IGORLM_LMSTUDIO and IGORLM_VISION_PORT name closed ports, IGORLM_LMSTUDIO_HOME is an empty
temp dir (no LM Studio install is detected, so the `lms` wake gate stays shut). The balancer is
the REAL igorlm/balancer.py, in-process on an ephemeral port. That is configuration.

MOCKING (RULE 5). Only doubles approved for this plan are used, each named where it is used:
  - TM-4 (APPROVED 2026-11-09, plan D3): recording stubs for the healer's command seams,
    `server._lms` and `server._launcher_cmd`. So that the healer's LM Studio API probe
    (GET <LMSTUDIO>/models) answers without another double, TM-4 points LMSTUDIO at the REAL
    in-process balancer's OpenAI listing (/v1/models): real project code, no scripted behaviour.
  - TM-5 (APPROVED 2026-11-09, plan D3): a scripted LM Studio endpoint (stdlib http.server)
    answering /v1/chat/completions, plus a fixture `lms ps` fed through TM-3's stand-in kind
    (APPROVED, D3): a fake `lms` executable printing fixture JSON, installed via LMS_BIN, with
    IGORLM_LMS_WAKE_GATE=0 in that test only (TM-3's own provision).
  - T-48's answering connection URL is a plain stdlib HTTP listener that must receive NOTHING;
    the plan lists T-48 as no-mock.

Run: .venv/bin/python tests/test_daemon_selection.py (from the repo root)
"""
import ast
import contextlib
import copy
import http.server
import json
import os
import stat
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("igorlm-p3-selection-")
LOCAL_URL, REMOTE_URL, PEER_URL = st.closed_url(), st.closed_url(), st.closed_url()
LOCAL_MODEL, REMOTE_MODEL = "box-test-local", "remote-test-model"
TWO_ENGINES = (st.toml_engine("local", LOCAL_URL, LOCAL_MODEL, budget=65536)
               + st.toml_engine("remote", REMOTE_URL, REMOTE_MODEL, budget=32768))
FILES.write_toml(TWO_ENGINES)
_NOWHERE = os.path.join(tempfile.gettempdir(), "no-such-dir-igorlm-p3-test")
_LMS_HOME = tempfile.mkdtemp(prefix="igorlm-p3-lms-home-")
os.environ.update({
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
    "IGORLM_VISION_PORT": st.closed_url().rsplit(":", 1)[1],
    "IGORLM_DAEMON_PORT": st.closed_url().rsplit(":", 1)[1],   # doctor's bind probe
    "IGORLM_LMSTUDIO_HOME": _LMS_HOME,
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
    "IGORLM_AUTORESOLVE": "0",
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
for _k in ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_CTX", "IGORLM_CHAT_PARALLEL",
           "IGORLM_LMS_WAKE_GATE", "IGORLM_MAX_INPUT_TOKENS", "IGORLM_LMSTUDIO_AUTOSTART"):
    os.environ.pop(_k, None)
from igorlm import backends  # noqa: E402
from igorlm import balancer as bal  # noqa: E402
from igorlm import routing_mode  # noqa: E402
from igorlm import server  # noqa: E402

BAL_SRV, BAL_BASE = st.serve(bal.Handler)
server.BALANCER = BAL_BASE + "/v1"
DOCTOR = getattr(server.doctor, "fn", server.doctor)
DESCRIBE = getattr(server.describe_image, "fn", server.describe_image)
SERVER_PY = os.path.join(ROOT, "igorlm", "server.py")
REMOTE_HASH = "0123456789abcdef0123456789abcdef"


# ---- helpers ------------------------------------------------------------------------------
def ref(name, enabled=True, autoload=False, location="unknown"):
    return {"name": name, "enabled": enabled, "autoload": autoload, "location": location}


def peer(name, model, enabled=True, autoload=False, budget=65536, location="link:9f3a", **extra):
    """A discovered (LM Link) entry."""
    return dict({"name": name, "model": model, "url": PEER_URL, "enabled": enabled,
                 "parallel": 1, "context_budget": budget, "autoload": autoload,
                 "location": location}, **extra)


def selection(*entries, spread="fill-first", vision="auto", connection=None, version=3):
    return {"schema": 1, "version": version, "connection": connection or {}, "spread": spread,
            "vision": vision, "entries": list(entries)}


@contextlib.contextmanager
def saved(doc, reload_balancer=False):
    """`doc` as the saved models.json for the duration (the balancer reloaded when asked)."""
    FILES.write_models(doc)
    if reload_balancer:
        bal.reload()
    try:
        yield
    finally:
        FILES.remove_models()
        if reload_balancer:
            bal.reload()


@contextlib.contextmanager
def env(**changes):
    saved_env = {k: os.environ.get(k) for k in changes}
    for k, v in changes.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def stubbed(**stubs):
    """Replace module attributes of server for the duration, then restore them."""
    before = {k: getattr(server, k) for k in stubs}
    for k, v in stubs.items():
        setattr(server, k, v)
    try:
        yield
    finally:
        for k, v in before.items():
            setattr(server, k, v)


@contextlib.contextmanager
def isolated():
    """Temp ledger/state dir; stack and vision state reset and restored; the settle wait off
    (a timing knob, not a double); any resolver thread joined before the next test."""
    names = ("LEDGER_DIR", "LEDGER", "STACK_SETTLE_S", "VRAM_RELEASE_S")
    before = {k: getattr(server, k) for k in names}
    stack, vision = dict(server._stack_state), dict(server._vision_state)
    with tempfile.TemporaryDirectory() as d:
        server.LEDGER_DIR, server.LEDGER = d, os.path.join(d, "ledger.jsonl")
        server.STACK_SETTLE_S = server.VRAM_RELEASE_S = 0
        server._stack_state.update(state="unknown", detail="", ts=0.0, cause="")
        try:
            yield d
        finally:
            for th in (server._stack_thread, server._vision_thread):
                if th is not None:
                    th.join(15)
            for k, v in before.items():
                setattr(server, k, v)
            server._stack_state.clear()
            server._stack_state.update(stack)
            server._vision_state.clear()
            server._vision_state.update(vision)


def ps_row(identifier, model_key=None, device=None, status="idle", vision=False):
    """An `lms ps --json` row shaped like the captured fixture row."""
    with open(os.path.join(FIXTURES, "lms_ps_idle_remote.json")) as f:
        row = copy.deepcopy(json.load(f)[0])
    row.update(identifier=identifier, modelKey=model_key or identifier, deviceIdentifier=device,
               status=status, vision=vision)
    return row


def ledger_rows(d):
    path = os.path.join(d, "ledger.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ---- T-16: the autoload accessor --------------------------------------------------------
def t16_autoload_engine_in_the_migrated_view_equals_todays_constants():
    """d665c05: CHAT_MODEL = env or [engine.local].model or ""; CHAT_CTX = int(env or
    context_budget or 0); CHAT_PARALLEL = env or str(parallel or 1), all read ONCE at import:
    a backends.toml edited or broken mid-session changes nothing (NFR-1, H2-6)."""
    assert backends.selection_source() == "migrated"
    want = {"name": "local", "model": LOCAL_MODEL, "ctx": 65536, "parallel": 1}
    assert server._autoload_engine() == want, server._autoload_engine()
    with env(IGORLM_CHAT_MODEL="env-model", IGORLM_CHAT_CTX="4096",
             IGORLM_CHAT_PARALLEL="3"):
        got = server._chat_engine("local", LOCAL_MODEL, 65536, 1)
    assert (got["model"], got["ctx"], got["parallel"]) == ("env-model", 4096, 3), got
    assert server._chat_engine("local", None, None, None) is None, "no local, no env: none"
    with env(IGORLM_CHAT_MODEL="env-model"):
        assert server._chat_engine("local", None, None, None)["model"] == "env-model"
    with env(IGORLM_CHAT_PARALLEL="two"):
        assert server._chat_engine("local", LOCAL_MODEL, 65536, 4)["parallel"] == 4, \
            "a non-integer parallel override is ignored, never a crash"
    for text in (st.toml_engine("local", LOCAL_URL, "edited-model"), "[engine.local\nbroken"):
        FILES.write_toml(text)
        try:
            assert server._autoload_engine() == want, "read once, as the balancer reads it"
        finally:
            FILES.write_toml(TWO_ENGINES)


def t16_autoload_engine_in_the_saved_view():
    """All-LM Link → None; a disabled autoload entry → None; an enabled one → its engine;
    env overrides its fields but never invents an autoload entry (FR-9)."""
    with saved(selection(peer("peer-a", "peer-a-model"), peer("peer-b", "peer-b-model"))):
        assert server._autoload_engine() is None
        with env(IGORLM_CHAT_MODEL="env-model"):
            assert server._autoload_engine() is None, "FR-9: no autoload entry, no lms load"
    with saved(selection(ref("local", enabled=False, autoload=True), ref("remote"))):
        assert server._autoload_engine() is None, "a disabled autoload entry"
    with saved(selection(ref("remote"), ref("local", autoload=True, location="local"))):
        assert server._autoload_engine() == {"name": "local", "model": LOCAL_MODEL,
                                             "ctx": 65536, "parallel": 1}
        with env(IGORLM_CHAT_CTX="2048", IGORLM_CHAT_PARALLEL="2"):
            got = server._autoload_engine()
        assert (got["ctx"], got["parallel"]) == (2048, 2), got
    with saved(selection(peer("box-a", "box-a-model", autoload=True, location="local",
                              budget=40000))):
        assert server._autoload_engine() == {"name": "box-a", "model": "box-a-model",
                                             "ctx": 40000, "parallel": 1}


# ---- T-17 / RT-5: the healer's step plan and its failure text ----------------------------
TODAY_STEPS = ("reap", "lmstudio", "load-chat", "balancer", "settle")


def t17_rt5_the_heal_plan_leaves_out_load_chat_only_without_an_autoload_entry():
    plan = server._heal_plan
    assert plan({"model": "m"}, "migrated") == TODAY_STEPS, "RT-5"
    assert plan(None, "migrated") == TODAY_STEPS, "migrated, no model: d665c05 still tried"
    assert plan({"model": "m"}, "saved") == TODAY_STEPS
    assert plan(None, "saved") == ("reap", "lmstudio", "balancer", "settle")
    assert plan(server._autoload_engine(), backends.selection_source()) == TODAY_STEPS
    with saved(selection(peer("peer-a", "peer-a-model"))):
        assert "load-chat" not in plan(server._autoload_engine(), backends.selection_source())


def t17_heal_failure_names_the_selected_models():
    with isolated(), saved(selection(peer("peer-a", "peer-a-model"),
                                     peer("peer-b", "peer-b-model"),
                                     peer("peer-c", "peer-c-model", enabled=False))):
        server._stack_state.update(state="failed", detail="balancer did not come up", cause="")
        failure = server._heal_failure()
        text = str(failure)
        assert failure is not None and "peer-a-model" in text and "peer-b-model" in text, text
        assert "peer-c-model" not in text, "a disabled entry is not selected"
        assert "no local chat model" not in text, text
        server._stack_state.update(cause="lmstudio", detail="LM Studio is not running: x")
        failure = server._heal_failure()
        assert isinstance(failure, server.StackDown), failure
        assert "LM Studio is not running" in str(failure) and "peer-a-model" in str(failure)
    with isolated():                                       # migrated: d665c05's answers
        server._stack_state.update(state="failed", detail="d", cause="")
        assert server._heal_failure() is None
        server._stack_state.update(cause="gpu")
        assert isinstance(server._heal_failure(), server.StackDown)


# ---- TM-4: the healer's recorded commands ----------------------------------------------
def recording_lms(chat_model):
    """TM-4 (APPROVED 2026-11-09, plan D3): `server._lms` stand-in recording every command; a
    load makes the next `lms ps` list `chat_model` locally."""
    calls, loaded = [], []

    def lms(*args, timeout=120, wake=False, launching=False):
        calls.append(args)
        if args[:1] == ("ps",):
            return 0, json.dumps([ps_row(chat_model)] if loaded else [])
        if args[:1] == ("load",):
            loaded.append(args[1])
            return 0, "Model loaded."
        return 0, ""
    return lms, calls


def recording_launcher():
    """TM-4 (APPROVED, D3): `server._launcher_cmd` stand-in; any call is recorded."""
    calls = []

    def launcher(argv, timeout):
        calls.append(list(argv))
        return 1, "not run"
    return launcher, calls


def heal(lms, launcher):
    """One healer run as a stack failure starts it (_post_chat's _kick + _wait). LM Studio's
    API answers: LMSTUDIO is the REAL in-process balancer's OpenAI listing (/v1/models)."""
    with stubbed(_lms=lms, _launcher_cmd=launcher, LMSTUDIO=BAL_BASE + "/v1"):
        assert server._kick_stack_resolution() == "started"
        assert server._wait_stack(30), dict(server._stack_state)


def tm4_healer_commands_migrated_equal_todays_and_all_link_never_loads():
    with isolated():
        lms, calls = recording_lms(LOCAL_MODEL)
        launcher, launches = recording_launcher()
        heal(lms, launcher)
        assert calls == [("ps", "--json"), ("ps", "--json"),
                         ("load", LOCAL_MODEL, "--yes", "--context-length", "65536",
                          "--parallel", "1"),
                         ("ps", "--json")], calls
        assert launches == [], launches
    with isolated(), saved(selection(peer("peer-a", "peer-a-model"),
                                     peer("peer-b", "peer-b-model")), reload_balancer=True):
        lms, calls = recording_lms("peer-a-model")
        launcher, launches = recording_launcher()
        heal(lms, launcher)
        assert not [c for c in calls if c[:1] == ("load",)], calls
        assert calls == [] and launches == [], (calls, launches)


def t3_2_chat_load_settings_read_the_autoload_entrys_row():
    """`_chat_load_settings` reads the balancer row of the autoload entry's NAME (was the
    literal 'local'); the migrated view still reads 'local'."""
    assert server._chat_load_settings() == (65536, 1)
    with saved(selection(peer("box-a", "box-a-model", autoload=True, location="local",
                              budget=40000)), reload_balancer=True):
        assert server._chat_load_settings() == (40000, 1)


# ---- Task 3.1: the policy -------------------------------------------------------------
def facts_of(fn):
    """The call facts `fn` notes inside a tracked call (no ledger row needed)."""
    out = {}

    @server._tracked
    def probe(question: str) -> str:
        try:
            out["value"] = fn()
        except Exception as e:                       # the caller asserts on it
            out["error"] = e
        out["facts"] = dict(server._current_call.get().facts)
        return "ok"
    with isolated():
        probe("q")
    return out


def t3_1_saved_view_routes_ordered_and_records_the_spread():
    with saved(selection(ref("local", location="local", autoload=True), ref("remote"),
                         spread="least-busy")):
        got = facts_of(lambda: server._resolve_policy("smart"))
        assert got["value"] == ("ordered", "ordered-fast", True), got
        assert got["facts"]["mode"] == "ordered:least-busy", got["facts"]
        assert server._resolve_policy("fast") == ("ordered-fast", "ordered-fast", False)
        assert server._resolve_policy("commit") == ("ordered-fast", "ordered-fast", False)
        assert server._resolve_policy("smart", base="http://x/v1")[2] is False
        assert server._resolve_policy(None, model_id="vl") == ("vl", None, False)


def t3_1_saved_view_refuses_before_posting_and_names_settings():
    with saved(selection(ref("local", enabled=False), ref("remote", enabled=False))):
        got = facts_of(lambda: server._resolve_policy("fast"))
        e = got.get("error")
        assert isinstance(e, server.PolicyUnavailable), got
        assert "models.json" in str(e) or FILES.models in str(e), str(e)
        text = server._err_text(e)
        assert "Settings" in text and "fix backends.toml" not in text, text
    smart_only = peer("peer-a", "peer-a-model", suppresses_reasoning=False)
    with saved(selection(smart_only)):
        assert server._resolve_policy("smart") == ("ordered", None, True)
        try:
            server._resolve_policy("fast")
        except server.PolicyUnavailable as e:
            assert "fast" in str(e), str(e)
        else:
            raise AssertionError("fast work with no fast-capable entry must be refused")
    with saved(selection(ref("local"))), open(FILES.models, "w") as f:
        f.write("{garbage")                                # fail-closed: [engine.local] alone
        f.flush()
        assert server._resolve_policy("fast")[0] == "ordered-fast"


def t47_saved_policy_keeps_the_last_good_selection_when_backends_toml_breaks():
    with saved(selection(ref("remote"), ref("local", autoload=True, location="local"))):
        before = server._resolve_policy("smart")
        FILES.write_toml("[engine.local\nbroken")
        try:
            assert server._resolve_policy("smart") == before
            assert server._autoload_engine()["model"] == LOCAL_MODEL, "last good, too"
        finally:
            FILES.write_toml(TWO_ENGINES)
    doc = selection(ref("remote"), ref("local", autoload=True, location="local"), version=3)
    with saved(doc):
        assert server._resolve_policy("smart")[0] == "ordered"        # a good read, kept
        FILES.write_toml("[engine.local\nbroken")
        try:
            for later in (selection(ref("remote"), ref("local", location="local"), version=4),
                          selection(ref("remote"), ref("local", enabled=False, autoload=True,
                                                       location="local"), version=5)):
                FILES.write_models(later)                 # a save while the TOML is broken
                assert server._autoload_engine() is None, later
                plan = server._heal_plan(server._autoload_engine(), backends.selection_source())
                assert "load-chat" not in plan, "FR-9: never load what a save unflagged"
        finally:
            FILES.write_toml(TWO_ENGINES)
    before = server._resolve_policy("fast")                 # migrated: d665c05's handling
    FILES.write_toml("[engine.local\nbroken")
    try:
        assert server._resolve_policy("fast") == before
        assert server._autoload_engine()["model"] == LOCAL_MODEL
    finally:
        FILES.write_toml(TWO_ENGINES)


def rt10_a_config_without_local_routes_balanced_in_the_migrated_view():
    FILES.write_toml(st.toml_engine("box2", REMOTE_URL, "box2-model"))
    try:
        bal.reload()
        assert server._resolve_policy("fast")[0] == "balanced-fast"
        assert server._resolve_policy("smart")[0] == "balanced"
        assert routing_mode.available(backends.load())["local-first"] is True
        b, spec = bal.admit(bal.DEFAULT_POLICY_MODEL, 10, {"messages": []}, timeout=2)
        assert isinstance(b, dict) and b["name"] == "box2", (b, spec)
        bal.release(b, need_tokens=10)
    finally:
        FILES.write_toml(TWO_ENGINES)
        bal.reload()


# ---- T-29: rank -----------------------------------------------------------------------
class _Headers(dict):
    def get(self, k, default=None):
        return super().get(k, default)


def t29_served_facts_read_the_rank_and_a_call_keeps_the_maximum():
    reply = {"usage": {}}
    facts = server._served_facts(_Headers({"X-Balancer-Backend": "local",
                                           "X-Balancer-Rank": "1"}), reply)
    assert facts["rank"] == 1, facts
    facts = server._served_facts(_Headers({"X-Balancer-Backend": "local"}), reply)
    assert "rank" not in facts, "an older balancer sends no rank"
    facts = server._served_facts(_Headers({"X-Balancer-Backend": "local",
                                           "X-Balancer-Rank": "x"}), reply)
    assert "rank" not in facts
    assert "rank" in server._ROW_FACTS

    @server._tracked
    def two(question: str) -> str:
        for rank in (0, 1, 0):
            server._note_served({"engine": "local", "suppression": None,
                                 "reasoning_tokens": None, "rank": rank})
        server._ledger("digest", 100, {}, 10, 1)
        return "ok"

    @server._tracked
    def unranked(question: str) -> str:
        server._note_served({"engine": "local", "suppression": None, "reasoning_tokens": None})
        server._ledger("digest", 100, {}, 10, 1)
        return "ok"
    with isolated() as d:
        two("q")
        unranked("q")
        rows = ledger_rows(d)
    assert rows[0]["rank"] == 1, rows[0]
    assert "rank" not in rows[1], rows[1]


# ---- T-18 / T-19 / RT-6: the vision slot --------------------------------------------------
VL = "peer-qwen3-vl-8b"


def t18_rt6_pick_vision_endpoint_with_the_slot():
    pick = server._pick_vision_endpoint
    assert pick(True, False) == (server._own_base(), server.VISION_MODEL), "RT-6"
    assert pick(False, True) == (server.LMSTUDIO, server.VISION_MODEL), "RT-6"
    assert pick(False, False) is None, "RT-6"
    assert pick(True, True, "auto", None) == (server._own_base(), server.VISION_MODEL)
    rows = [ps_row(LOCAL_MODEL), ps_row(VL, device=REMOTE_HASH, vision=True)]
    assert pick(False, False, VL, rows) == (server.LMSTUDIO, VL), "an LM Link instance"
    assert pick(True, True, "local-vl", [ps_row("local-vl", vision=True)]) == \
        (server.LMSTUDIO, "local-vl"), "a local instance; own engine never used for a slot"
    for bad_rows, why in ((None, "lms ps failed"), ([ps_row(LOCAL_MODEL)], "absent"),
                          ([ps_row(VL, device=REMOTE_HASH, status="loading")], "in flight")):
        try:
            pick(False, True, VL, bad_rows)
        except server._VisionFailure as f:
            assert f.kind == "VisionUnavailable" and VL in f.msg, (why, f.kind, f.msg)
            assert f.msg.startswith("IGORLM ERROR"), f.msg
        else:
            raise AssertionError(f"{why}: an unloaded slot model must be refused")
    try:
        pick(True, True, "off", rows)
    except server._VisionFailure as f:
        assert f.kind == "VisionOff" and "Settings" in f.msg, (f.kind, f.msg)
    else:
        raise AssertionError("vision off must refuse")


def t19_only_the_auto_slot_starts_vision_resolution():
    assert server._vision_auto("auto") is True
    assert server._vision_auto("off") is False and server._vision_auto(VL) is False
    assert server._vision_slot() == "auto", "migrated view"
    with saved(selection(ref("local"), vision=VL)):
        assert server._vision_slot() == VL
        with isolated():
            before = server._vision_thread
            server._boot_vision_resolution(delays=())
            assert server._vision_thread is before, "no boot resolution for an explicit slot"
            assert server._vision_state["state"] == "unknown"
    with saved(selection(ref("local"), vision="off")):
        assert server._vision_slot() == "off"
    with saved(selection(ref("local"), vision=VL)), open(FILES.models, "w") as f:
        f.write("not json")
        f.flush()
        assert server._vision_slot() == "auto", "fail-closed selection: vision auto"


# ---- TM-5: describe_image with an explicit slot ---------------------------------------
class ScriptedLMStudio:
    """TM-5 (APPROVED 2026-11-09, plan D3): a scripted LM Studio endpoint answering
    /v1/chat/completions for the LM Link vision identifier; it records every request. T-48
    and TM-5 also bind one on another loopback address (127.0.0.2) as the saved connection
    URL, which must receive nothing."""

    def __init__(self, host="127.0.0.1"):
        self.seen, self.lock = [], threading.Lock()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                with outer.lock:
                    outer.seen.append(("GET", self.path, {}, None))
                self._send(404, {})

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                with outer.lock:
                    outer.seen.append(("POST", self.path, dict(self.headers.items()),
                                       json.loads(raw)))
                self._send(200, {"choices": [{"message": {"role": "assistant",
                                                          "content": "a red square"},
                                              "finish_reason": "stop"}], "usage": {}})

        try:
            self.httpd = http.server.ThreadingHTTPServer((host, 0), Handler)
        except OSError:                    # macOS configures 127.0.0.1 alone by default
            host = "127.0.0.1"
            self.httpd = http.server.ThreadingHTTPServer((host, 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://{host}:{self.httpd.server_address[1]}"

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@contextlib.contextmanager
def fake_lms(ps_rows):
    """TM-3's stand-in kind (APPROVED, D3), used as TM-5's fixture `lms ps`: an executable
    printing `ps_rows` as JSON for `ps --json` and recording every argv it is run with."""
    with tempfile.TemporaryDirectory() as d:
        fixture, log, exe = (os.path.join(d, n) for n in ("ps.json", "argv.log", "lms"))
        with open(fixture, "w") as f:
            json.dump(ps_rows, f)
        with open(exe, "w") as f:
            f.write(f"#!{sys.executable}\nimport sys\n"
                    f"open({log!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
                    f"print(open({fixture!r}).read() if sys.argv[1:2] == ['ps'] else '')\n")
        os.chmod(exe, os.stat(exe).st_mode | stat.S_IEXEC)
        with stubbed(LMS_BIN=exe), env(IGORLM_LMS_WAKE_GATE="0"):
            yield lambda: _lines(log)


def _lines(path):
    """The lines of `path`, [] when it does not exist."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return f.read().split("\n")[:-1]


def tm5_describe_image_with_an_explicit_slot_posts_that_identifier_and_nothing_else():
    lmstudio, conn = ScriptedLMStudio(), ScriptedLMStudio("127.0.0.2")
    try:
        with tempfile.TemporaryDirectory() as d, isolated():
            img = os.path.join(d, "x.png")
            with open(img, "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
            doc = selection(ref("local"), vision=VL, connection={"url": conn.base})
            loaded = [ps_row(LOCAL_MODEL), ps_row(VL, device=REMOTE_HASH, vision=True)]
            with saved(doc), stubbed(LMSTUDIO=lmstudio.base + "/v1"), fake_lms(loaded) as argv:
                out = DESCRIBE(img, "what is it?")
                assert "a red square" in out, out
                posts = [s for s in lmstudio.seen if s[0] == "POST"]
                assert len(posts) == 1 and posts[0][3]["model"] == VL, lmstudio.seen
                assert posts[0][1] == "/v1/chat/completions", posts[0][1]
                headers = {k.lower() for k in posts[0][2]}
                assert "x-igorlm-refit" not in headers, "no refit opt-in to an explicit base"
                assert all(not a.startswith(("load", "get", "unload")) for a in argv()), argv()
            lmstudio.seen.clear()
            with saved(doc), stubbed(LMSTUDIO=lmstudio.base + "/v1"), \
                    fake_lms([ps_row(LOCAL_MODEL)]) as argv:
                t0 = time.monotonic()
                out = DESCRIBE(img, "what is it?")
                assert out.startswith("IGORLM ERROR") and VL in out, out
                assert time.monotonic() - t0 < 5, "fails fast, never waits on a resolution"
                assert lmstudio.seen == [], "no POST at all: never a JIT load"
                assert all(not a.startswith(("load", "get")) for a in argv()), argv()
            assert conn.seen == [], "the connection URL is never vision's endpoint (T-48)"
    finally:
        lmstudio.stop()
        conn.stop()


# ---- T-48: the wake gate keeps LMSTUDIO ---------------------------------------------------
def t48_the_lms_gate_never_probes_a_saved_connection_url():
    conn = ScriptedLMStudio("127.0.0.2")
    try:
        doc = selection(ref("local"), connection={"url": conn.base})
        with saved(doc), env(IGORLM_LMS_WAKE_GATE=None):
            rc, out = server._lms("ps", "--json")
            assert (rc, out) == (server.LMS_GATE_RC, server.LMS_GATE_MSG), (rc, out)
            assert conn.base not in server._lmstudio_urls()
        assert conn.seen == [], conn.seen
    finally:
        conn.stop()


def t3_3_lmstudio_urls_follow_the_effective_engines():
    assert server._lmstudio_urls()[:2] == [LOCAL_URL, REMOTE_URL], "migrated: load()'s order"
    with saved(selection(ref("remote"), ref("local", enabled=False))):
        assert server._lmstudio_urls()[0] == REMOTE_URL
        assert LOCAL_URL not in server._lmstudio_urls(), "a disabled entry serves nothing"


# ---- T-46: no bare chat constants --------------------------------------------------------
def t46_no_bare_chat_constant_is_left_in_server_py():
    with open(SERVER_PY) as f:
        tree = ast.parse(f.read())
    bad = []

    def walk(node, func):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                else func
            if isinstance(child, ast.Name) and child.id in (
                    "CHAT_MODEL", "CHAT_CTX", "CHAT_PARALLEL") and func != "_autoload_engine":
                bad.append((child.id, child.lineno))
            walk(child, inner)
    walk(tree, None)
    assert not bad, bad


# ---- Task 3.5: doctor ----------------------------------------------------------------
# d665c05's doctor(fix=False) head for this suite's migrated two-engine config, balancer UP
# (captured from the unchanged d665c05 server.py, before Phase 3 was written: NFR-1).
# One deliberate change since (bug_dashboard_followups FR-A3): both engine URLs are closed
# ports, and the migrated view's probe reads BACKENDS[0] only, so `local` is named unreachable
# and left out of the healthy list; `remote` has no reading and stays listed (EC-C3).
MIGRATED_DOCTOR_HEAD = [
    "engines    : local (box-test-local, ctx=65,536, fast: reasoning-effort), "
    "remote (remote-test-model, ctx=32,768, fast: reasoning-effort)",
    "balancer   : UP — healthy backends: remote; unreachable: local",
    "mode       : local-first — Local first, overflow → the remote engine "
    "(fast→balanced-fast, smart→balanced)",
]


def t3_5_doctor_migrated_head_is_byte_identical():
    with isolated():
        out = DOCTOR(fix=False).split("\n")
    assert out[:3] == MIGRATED_DOCTOR_HEAD, out[:3]
    assert out[5].startswith("chat       : NOT LOADED — box-test-local"), out[5]


def t3_5_doctor_saved_lists_each_model_in_rank_order():
    doc = selection(ref("remote"), ref("local", autoload=True, location="local"),
                    peer("peer-a", "peer-a-model", enabled=False), spread="least-busy")
    with isolated(), saved(doc, reload_balancer=True):
        out = DOCTOR(fix=False)
    lines = out.split("\n")
    assert lines[0].startswith("models     : saved"), lines[0]
    assert FILES.models in lines[0] and "least-busy" in lines[0], lines[0]
    entry = [ln for ln in lines if ln.lstrip().startswith(("1.", "2.", "3."))]
    assert len(entry) == 3, lines
    assert "remote" in entry[0] and REMOTE_MODEL in entry[0] and "unknown" in entry[0], entry[0]
    assert "healthy" in entry[0] and "32,768" in entry[0] and "enabled" in entry[0], entry[0]
    assert "local" in entry[1] and "this machine" in entry[1] and "autoload" in entry[1], entry
    assert "peer-a-model" in entry[2] and "LM Link" in entry[2] and "disabled" in entry[2]
    assert "fast: reasoning-effort" in entry[0], entry[0]
    mode = next(ln for ln in lines if ln.startswith("mode       :"))
    assert "ordered:least-busy" in mode and "Settings" in mode, mode
    assert "lacks policy" not in mode, mode
    assert "chat       : NOT LOADED — box-test-local" in out, out
    link = selection(peer("peer-a", "peer-a-model"))
    with isolated(), saved(link, reload_balancer=True):
        out = DOCTOR(fix=False)
    assert "leave this machine" in out and "peer-a" in out, out
    assert "no enabled model has autoload" in out, out


def t3_5_doctor_saved_flags_a_balancer_behind_the_file():
    with isolated(), saved(selection(ref("local"), ref("remote"), version=3),
                           reload_balancer=True):
        FILES.write_models(selection(ref("local"), ref("remote"), version=4))
        out = DOCTOR(fix=False)
    assert "igorlmctl reload" in out and "3" in out and "4" in out, out


TESTS = [
    t16_autoload_engine_in_the_migrated_view_equals_todays_constants,
    t16_autoload_engine_in_the_saved_view,
    t17_rt5_the_heal_plan_leaves_out_load_chat_only_without_an_autoload_entry,
    t17_heal_failure_names_the_selected_models,
    tm4_healer_commands_migrated_equal_todays_and_all_link_never_loads,
    t3_2_chat_load_settings_read_the_autoload_entrys_row,
    t3_1_saved_view_routes_ordered_and_records_the_spread,
    t3_1_saved_view_refuses_before_posting_and_names_settings,
    t47_saved_policy_keeps_the_last_good_selection_when_backends_toml_breaks,
    rt10_a_config_without_local_routes_balanced_in_the_migrated_view,
    t29_served_facts_read_the_rank_and_a_call_keeps_the_maximum,
    t18_rt6_pick_vision_endpoint_with_the_slot,
    t19_only_the_auto_slot_starts_vision_resolution,
    tm5_describe_image_with_an_explicit_slot_posts_that_identifier_and_nothing_else,
    t48_the_lms_gate_never_probes_a_saved_connection_url,
    t3_3_lmstudio_urls_follow_the_effective_engines,
    t46_no_bare_chat_constant_is_left_in_server_py,
    t3_5_doctor_migrated_head_is_byte_identical,
    t3_5_doctor_saved_lists_each_model_in_rank_order,
    t3_5_doctor_saved_flags_a_balancer_behind_the_file,
]

if __name__ == "__main__":
    st.run(TESTS, cleanup=(BAL_SRV.shutdown,))
