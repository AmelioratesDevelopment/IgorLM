#!/usr/bin/env python3
"""Tests for IgorLM routing modes (2026-08-31).

One shared daemon serves every Claude session, so the routing mode is a DAEMON-WIDE
setting: a state file written by igorlmctl (and the dashboard) and read on every call, so
switching never needs a restart. These pin: the mode table, the resolution order
(state file > IGORLM_MODE env > default), loud fallback on garbage, BOTH ways a mode
can be unavailable (an engine that is not configured; no engine that can suppress
reasoning) each refusing with its own correct fix, and that _chat really sends the
mode's balancer policy id with the right token budget.

Run: .venv/bin/python tests/test_routing_mode.py
"""
import io
import json
import os
import socket
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import routing_mode as rm
from igorlm import server

# doctor's bind probe connects to <LAN address>:<IGORLM_DAEMON_PORT or 1236>. This suite runs
# doctor in-process, so the probe gets a port nothing listens on, never the live daemon's.
with socket.socket() as _s:
    _s.bind(("127.0.0.1", 0))
    os.environ["IGORLM_DAEMON_PORT"] = str(_s.getsockname()[1])

# A two-engine config so write_mode()/available() (default engines=None, sourced from
# backends.toml) find every mode available — mirrors the real machine's config shape
# without depending on it. isolate() writes this per test; never touches ~/.config.
TWO_ENGINE_BACKENDS = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "test-local-model"
context_budget = 8192

[engine.remote]
url = "http://127.0.0.1:1238"
model = "test-remote-model"
context_budget = 8192
"""


# A LEGAL single-engine config that derives NO fast policy id: README invites
# suppresses_reasoning = false whenever a runtime ignores reasoning_effort, and nothing
# stops it being set on the only engine.
NO_FAST_BACKENDS = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "test-local-model"
context_budget = 8192
suppresses_reasoning = false
"""


def isolate(d):
    rm.STATE_FILE = os.path.join(d, "mode")
    os.environ.pop("IGORLM_MODE", None)
    cfg = os.path.join(d, "backends.toml")
    with open(cfg, "w") as f:
        f.write(TWO_ENGINE_BACKENDS)
    os.environ["IGORLM_BACKENDS"] = cfg


def mode_table_covers_routing_and_pinned_choices():
    assert list(rm.MODES) == ["local-first", "remote-first", "balanced", "local-only", "remote-only"]
    assert rm.policies("local-first") == {"fast": "balanced-fast", "smart": "balanced"}
    assert rm.policies("remote-first") == {"fast": "balanced-remote-fast", "smart": "balanced-remote"}
    assert rm.policies("balanced") == {"fast": "balanced-rr-fast", "smart": "balanced-rr"}
    assert rm.policies("local-only") == {"fast": "local-fast", "smart": "local"}
    assert rm.policies("remote-only") == {"fast": "remote-fast", "smart": "remote"}
    assert rm.DEFAULT == "local-first"
    for m in rm.MODES:
        assert rm.label(m), f"{m} needs a menu label"


def default_is_local_first():
    with tempfile.TemporaryDirectory() as d:
        isolate(d)
        assert rm.read_mode() == ("local-first", "")


def env_sets_the_boot_default():
    with tempfile.TemporaryDirectory() as d:
        isolate(d)
        os.environ["IGORLM_MODE"] = "remote-first"
        try:
            assert rm.read_mode() == ("remote-first", "")
        finally:
            os.environ.pop("IGORLM_MODE", None)


def state_file_wins_over_env_and_is_read_live():
    with tempfile.TemporaryDirectory() as d:
        isolate(d)
        os.environ["IGORLM_MODE"] = "remote-first"
        try:
            rm.write_mode("balanced")
            assert rm.read_mode() == ("balanced", "")
            with open(rm.STATE_FILE, "w") as f:      # another process writes the file; no restart
                f.write("local-only\n")
            assert rm.read_mode() == ("local-only", "")
        finally:
            os.environ.pop("IGORLM_MODE", None)


def garbage_falls_back_loudly():
    with tempfile.TemporaryDirectory() as d:
        isolate(d)
        with open(rm.STATE_FILE, "w") as f:
            f.write("turbo")
        mode, note = rm.read_mode()
        assert mode == "local-first" and "turbo" in note, (mode, note)
        os.remove(rm.STATE_FILE)
        os.environ["IGORLM_MODE"] = "nope"
        try:
            mode, note = rm.read_mode()
            assert mode == "local-first" and "nope" in note, (mode, note)
        finally:
            os.environ.pop("IGORLM_MODE", None)
        try:
            rm.write_mode("turbo")
            raise AssertionError("write_mode must reject unknown modes")
        except ValueError:
            pass


def remote_only_is_unavailable_without_a_remote_engine():
    avail = rm.available(engines=[{"name": "local"}])
    assert avail == {"local-first": True, "remote-first": False, "balanced": False,
                     "local-only": True, "remote-only": False}, avail


def selecting_an_unavailable_mode_is_refused_with_the_fix():
    try:
        rm.write_mode("remote-only", engines=[{"name": "local"}])
    except ValueError as e:
        assert "engine.remote" in str(e), str(e)
    else:
        raise AssertionError("an unavailable mode must be refused")


def a_config_with_no_fast_policy_refuses_naming_the_real_cause():
    """suppresses_reasoning = false on the ONLY engine (2026-09-03).

    policies_for() then emits no '*-fast' id at all, so every mode — local-only
    included — is unavailable, while read_mode() still returns local-first and _chat
    would send 'balanced-fast'. That reached the balancer as a raw 400 `unknown model`
    on every chat-path tool. Refusing is right (silently falling back to a reasoning
    policy is the degradation NFR-4 forbids); what this pins is that the refusal names
    the cause a reader can act on — and never "add [engine.remote]", which cannot
    create a fast id."""
    no_fast = [{"name": "local", "suppresses_reasoning": False}]
    assert rm.available(no_fast) == {m: False for m in rm.MODES}, rm.available(no_fast)
    for mode in ("local-only", "local-first"):
        try:
            rm.write_mode(mode, engines=no_fast)
        except ValueError as e:
            assert "suppresses_reasoning" in str(e), str(e)
            # It may MENTION [engine.remote] to say adding one cannot help; what it
            # must never do is advise adding one as the fix.
            assert "add [engine.remote]" not in str(e), f"{mode}: wrong fix offered: {e}"
        else:
            raise AssertionError(f"{mode} must be refused when no engine suppresses")
    # ...and the daemon refuses the same way, before any HTTP: FakeOpener has no
    # scripted replies, so reaching the balancer at all would fail the test.
    real = server._OPENER
    with tempfile.TemporaryDirectory() as d:
        rm.STATE_FILE = os.path.join(d, "mode")
        cfg = os.path.join(d, "backends.toml")
        with open(cfg, "w") as f:
            f.write(NO_FAST_BACKENDS)
        os.environ["IGORLM_BACKENDS"] = cfg
        server._OPENER = FakeOpener([])
        try:
            server._chat("fast", [{"role": "user", "content": "hi"}], 100)
        except server.PolicyUnavailable as e:
            assert "balanced-fast" in str(e) and "suppresses_reasoning" in str(e), str(e)
            assert "IGORLM ERROR" in server._err_text(e), server._err_text(e)
        else:
            raise AssertionError("_chat must refuse an underivable policy id")
        finally:
            server._OPENER = real


class FakeOpener:
    """Stands in for server._OPENER: records each request body, answers from a script."""
    def __init__(self, replies):
        self.replies, self.bodies = list(replies), []

    def open(self, req, timeout=None):
        assert self.replies, "more requests than scripted replies"
        self.bodies.append(json.loads(req.data))
        return io.BytesIO(json.dumps(self.replies.pop(0)).encode())


def reply(content, reasoning=""):
    return {"choices": [{"message": {"content": content, "reasoning_content": reasoning},
                         "finish_reason": "stop" if content else "length"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def chat_in_mode(mode, model_key, replies, **kw):
    real = server._OPENER
    with tempfile.TemporaryDirectory() as d:
        isolate(d)
        rm.write_mode(mode)
        fake = server._OPENER = FakeOpener(replies)
        try:
            out = server._chat(model_key, [{"role": "user", "content": "hi"}], 500, **kw)
        finally:
            server._OPENER = real
    return out, fake.bodies


def fast_call_sends_the_modes_fast_policy_without_think_budget():
    (text, usage, _ms, _fin), bodies = chat_in_mode("remote-first", "fast", [reply("ok")])
    assert text == "ok"
    assert bodies[0]["model"] == "balanced-remote-fast", bodies[0]["model"]
    assert bodies[0]["max_tokens"] == 500, bodies[0]["max_tokens"]


def smart_call_sends_the_modes_smart_policy_with_think_budget():
    (text, _u, _ms, _fin), bodies = chat_in_mode("remote-only", "smart", [reply("ok")])
    assert text == "ok"
    assert bodies[0]["model"] == "remote", bodies[0]["model"]
    assert bodies[0]["max_tokens"] == 500 + server.THINK_BUDGET, bodies[0]["max_tokens"]


def empty_smart_answer_retries_on_the_modes_fast_policy():
    (text, usage, _ms, _fin), bodies = chat_in_mode(
        "balanced", "smart", [reply("", reasoning="thinking…"), reply("late but here")])
    assert text == "late but here"
    assert [b["model"] for b in bodies] == ["balanced-rr", "balanced-rr-fast"], bodies
    assert "WITHOUT reasoning" in usage.get("igorlm_note", ""), usage


def explicit_model_id_bypasses_the_mode():
    # The vision path names its engine and model directly; modes must not touch it.
    (text, _u, _ms, _fin), bodies = chat_in_mode(
        "remote-only", "fast", [reply("a cat")], base="http://127.0.0.1:1234/v1",
        model_id="qwen3-vl-4b-instruct")
    assert text == "a cat"
    assert bodies[0]["model"] == "qwen3-vl-4b-instruct" and bodies[0]["max_tokens"] == 500, bodies[0]


def doctor_honours_its_fix_flag_when_a_policy_id_is_underivable():
    """doctor(fix=false) is documented as inspect-only (bin/igorlmctl, the tool's own
    docstring); doctor(fix=true) must actually repair.

    The diagnosis added above for the underivable-policy case originally unpacked into
    a local named `fix`, shadowing doctor()'s boolean PARAMETER of that name — so on the
    very config that diagnosis exists to explain, the truthy advice string made
    --no-fix spawn background model downloads and loads, and an empty advice string
    (a mode that IS available) silently suppressed a repair the caller asked for.

    This drives the REAL doctor() through that exact branch. Only doctor's SENSORS are
    stubbed — the network, `lms`, the process table — because the alternative is
    touching a live stack; the two repair KICKERS are what is asserted on, and they are
    the only things doctor() can set in motion. The thread targets are neutered too, so
    a stub that failed to take could still not start a model load."""
    balancer_status = {
        "backends": [{"name": "local", "healthy": True, "suppresses_reasoning": False}],
        # 'balanced-fast' deliberately absent: with suppresses_reasoning = false it is
        # not derivable, which is what sends doctor() into the diagnosis branch.
        "policies": {"balanced": {}, "local": {}},
    }

    class DoctorOpener:
        def open(self, req, timeout=None):
            if req.full_url.endswith("/status"):
                return io.BytesIO(json.dumps(balancer_status).encode())
            raise OSError("stubbed: nothing else is reachable from a test")

    kicked = []
    stubs = {
        "_OPENER": DoctorOpener(),
        "_chat_model_loaded": lambda: False,
        "_orphan_engines": lambda: [],
        "_vision_probe": lambda: (False, False),
        "_vision_fallback_model": lambda: None,
        "_clew_available": lambda: False,
        # Belt and braces: even an un-stubbed kicker would start an inert thread.
        "_resolve_stack": lambda *a, **k: "ready",
        "_resolve_vision": lambda *a, **k: "ready",
        "_kick_stack_resolution": lambda *a, **k: kicked.append("stack") or "started",
        "_kick_vision_resolution": lambda *a, **k: kicked.append("vision") or "started",
    }
    saved = {k: getattr(server, k) for k in stubs}
    saved["LEDGER_DIR"] = server.LEDGER_DIR
    saved_vision = dict(server._vision_state)
    try:
        with tempfile.TemporaryDirectory() as d:
            isolate(d)
            with open(os.environ["IGORLM_BACKENDS"], "w") as f:
                f.write(NO_FAST_BACKENDS)
            server.LEDGER_DIR = d                  # never the real state directory
            for k, v in stubs.items():
                setattr(server, k, v)
            server._vision_state.update(state="unknown", detail="")
            # Host safety: prove the kickers really are stubs before doctor can call them.
            assert server._kick_stack_resolution is stubs["_kick_stack_resolution"]
            assert server._kick_vision_resolution is stubs["_kick_vision_resolution"]

            out = server.doctor(fix=False)
            assert kicked == [], f"doctor(fix=False) must repair nothing, kicked {kicked}"
            assert "suppresses_reasoning" in out, f"diagnosis missing from report:\n{out}"

            kicked.clear()
            out = server.doctor(fix=True)
            assert sorted(kicked) == ["stack", "vision"], (
                f"doctor(fix=True) must repair what it can, kicked {kicked}")

            # The INVERSE half of the same bug: a config that DOES derive the id while
            # the balancer is missing it (a stale balancer) yields empty advice, which
            # as `fix` was falsy and silently suppressed a repair the caller requested.
            with open(os.environ["IGORLM_BACKENDS"], "w") as f:
                f.write(TWO_ENGINE_BACKENDS)
            kicked.clear()
            out = server.doctor(fix=True)
            assert sorted(kicked) == ["stack", "vision"], (
                f"an empty diagnosis must not suppress repairs, kicked {kicked}")
            assert "restart" in out, f"a stale balancer should be told to restart:\n{out}"
    finally:
        for k, v in saved.items():
            setattr(server, k, v)
        server._vision_state.clear()
        server._vision_state.update(saved_vision)


PREFILL_REMOTE_BACKENDS = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "test-local-model"
context_budget = 8192

[engine.remote]
url = "http://127.0.0.1:1234"
model = "peer-test-model"
context_budget = 8192
suppresses_reasoning = false
suppression = "assistant-prefill"
suppression_prefill = "<think>\\n\\n</think>\\n\\n"
"""


def t07_a_prefill_remote_makes_every_mode_available_and_the_fix_names_both_methods():
    """T-07 / FR-5 / FR-10 (feature_fast_overflow_remote): a remote whose runtime ignores
    reasoning_effort but declares an assistant prefill serves fast work, so all five modes,
    remote-only included, are available. A mode that still has no fast id names BOTH ways
    to make an engine fast-capable, and still never advises adding [engine.remote]."""
    from igorlm import backends
    with tempfile.TemporaryDirectory() as d:
        cfg = os.path.join(d, "backends.toml")
        with open(cfg, "w") as f:
            f.write(PREFILL_REMOTE_BACKENDS)
        engines = backends.load(cfg)
    assert rm.available(engines) == {m: True for m in rm.MODES}, rm.available(engines)
    assert rm.unavailable_reason("remote-only", engines) == ("", "")
    no_fast = [{"name": "local", "suppresses_reasoning": False}]
    for mode in ("local-only", "local-first"):
        short, fix = rm.unavailable_reason(mode, no_fast)
        assert short == "needs a fast method", short
        assert "suppresses_reasoning" in fix and 'suppression = "assistant-prefill"' in fix, fix
        assert "add [engine.remote]" not in fix, fix
    pinned = [{"name": "local"}, {"name": "remote", "suppresses_reasoning": False}]
    short, fix = rm.unavailable_reason("remote-only", pinned)
    assert short == "needs a fast method", short
    assert "[engine.remote]" in fix and "suppresses_reasoning" in fix, fix
    assert 'suppression = "assistant-prefill"' in fix and "add [engine.remote]" not in fix, fix


def t_c20_balanced_is_the_users_choice_and_no_code_switches_the_mode():
    """T-C20 (feature_igorlm_share_boost FR-24, C.4): the README's Speed section and the
    doctrine's routing paragraph present `balanced` as the user's runtime choice for
    queue-bound latency, and the only code that writes the mode is the user's own
    `igorlmctl mode set` (routing_mode.main) and the dashboard Home tab's mode selector
    (feature_dashboard FR-2: POST /settings/api/mode, dashboard_api.Dashboard.set_mode)."""
    import ast
    import glob
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    assert "\n## Speed\n" in readme, "the README has a Speed section"
    speed = readme.split("\n## Speed\n", 1)[1].split("\n## ", 1)[0]
    for phrase in ("`balanced`", "heartbeat", "never switches"):
        assert phrase in speed, phrase
    with open(os.path.join(root, "docs", "claude-instructions.md"), encoding="utf-8") as f:
        routing = f.read().split("**Routing modes:**", 1)[1].split("\n\n", 1)[0]
    assert "`balanced`" in routing and "queue" in routing, routing
    callers = set()
    sources = glob.glob(os.path.join(root, "igorlm", "**", "*.py"), recursive=True)
    for path in sources:        # igorlm/describe.py, the igorlm-describe command, is among them
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                name = getattr(getattr(node, "func", None), "attr", None) or \
                    getattr(getattr(node, "func", None), "id", None)
                if isinstance(node, ast.Call) and name == "write_mode":
                    callers.add((os.path.basename(path), fn.name))
    assert callers == {("routing_mode.py", "main"), ("dashboard_api.py", "set_mode")}, callers


TESTS = [t_c20_balanced_is_the_users_choice_and_no_code_switches_the_mode, mode_table_covers_routing_and_pinned_choices, default_is_local_first,
         env_sets_the_boot_default, state_file_wins_over_env_and_is_read_live,
         garbage_falls_back_loudly, remote_only_is_unavailable_without_a_remote_engine,
         selecting_an_unavailable_mode_is_refused_with_the_fix,
         a_config_with_no_fast_policy_refuses_naming_the_real_cause,
         fast_call_sends_the_modes_fast_policy_without_think_budget,
         smart_call_sends_the_modes_smart_policy_with_think_budget,
         empty_smart_answer_retries_on_the_modes_fast_policy, explicit_model_id_bypasses_the_mode,
         doctor_honours_its_fix_flag_when_a_policy_id_is_underivable,
         t07_a_prefill_remote_makes_every_mode_available_and_the_fix_names_both_methods]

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
