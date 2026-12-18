#!/usr/bin/env python3
"""Tests for the LM Studio balancer's routing-policy contract.

IgorLM's routing modes (igorlm/routing_mode.py) need, for EVERY routing, a reasoning
("smart") policy and a no-reasoning ("fast") twin that routes identically. A fast twin for
a pinned/preferred engine can exist only while that engine's suppresses_reasoning is true
(A1.3) — an engine whose runtime ignores reasoning_effort must never serve a "fast" policy,
or it would silently return full-reasoning answers under a no-reasoning id.

Run: python3 tests/test_lmstudio_balancer.py
"""
import json
import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import backends

TWO_ENGINE_CONFIG = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "qwen3.6-35b-a3b"
context_budget = 172032
parallel = 1
suppresses_reasoning = true

[engine.remote]
url = "http://127.0.0.1:1238"
model = "remote-qwen3.6-35b-a3b"
context_budget = 172032
parallel = 1
suppresses_reasoning = true
"""

LOCAL_ONLY_CONFIG = """
[engine.local]
url = "http://127.0.0.1:1234"
model = "qwen3.6-35b-a3b"
context_budget = 172032
parallel = 1
suppresses_reasoning = true
"""


def _write(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
    f.write(text)
    f.close()
    return f.name


# IGORLM_BACKENDS must be set BEFORE importing the module: balancer.py loads BACKENDS
# at module level (the controller ruling — a bad/missing config must fail loud at
# startup, not lazily), so the tests depend on load-at-import exactly like the module
# they exercise.
os.environ["IGORLM_BACKENDS"] = _write(TWO_ENGINE_CONFIG)
from igorlm import balancer as bal


def by_name(n):
    return next(b for b in bal.BACKENDS if b["name"] == n)


def every_routing_has_a_fast_twin():
    pairs = (("balanced", "balanced-fast"), ("balanced-remote", "balanced-remote-fast"),
             ("balanced-rr", "balanced-rr-fast"), ("local", "local-fast"), ("remote", "remote-fast"))
    for smart, fast in pairs:
        assert smart in bal.POLICIES, f"missing policy {smart}"
        assert fast in bal.POLICIES, f"missing fast policy {fast}"
        s, f = bal.POLICIES[smart], bal.POLICIES[fast]
        assert s["reasoning"] is None, f"{smart} must reason"
        assert f["reasoning"] == "none", f"{fast} must suppress reasoning"
        for k in ("route", "pin", "prefer"):
            assert s.get(k) == f.get(k), f"{fast} must route like {smart}: {k} {s.get(k)!r} != {f.get(k)!r}"


def single_engine_config_offers_no_remote_policies():
    # A local-only config must not merely omit the remote-pinned policy ids — pinning to
    # "remote" against such a config must fail fast and clearly, never queue until
    # timeout or silently fall back to local.
    engines = backends.load(_write(LOCAL_ONLY_CONFIG))
    pol = backends.policies_for(engines)
    assert set(pol) == {"local", "local-fast", "balanced", "balanced-fast"}, sorted(pol)
    assert "remote" not in pol and "remote-fast" not in pol

    # Pinning to an engine the config never declared must fail FAST and CLEARLY — never
    # sit in the queue for QUEUE_TIMEOUT, never silently serve from a different engine.
    # acquire()'s "ever"/"sized" checks (preserved exactly, per the binding admission-
    # control constraint) filter by `pin` matching a REAL backend name first; "UNSATISFIABLE"
    # is reserved for a pin that matches a real, budget-fitting backend which merely lacks
    # suppression. A pin matching no configured backend at all falls out of `sized` empty
    # and returns "TOO_LARGE" (HTTP 413) instead — matching the original design comment,
    # "pinned policies naming a disabled backend become unsatisfiable (413) by design".
    saved_backends, saved_inflight, saved_tokens, saved_down = (
        bal.BACKENDS, bal._inflight, bal._inflight_tokens, bal._down_until)
    bal.BACKENDS = engines
    bal._inflight = {b["name"]: 0 for b in engines}
    bal._inflight_tokens = {b["name"]: 0 for b in engines}
    bal._down_until = {b["name"]: 0.0 for b in engines}
    try:
        t0 = time.monotonic()
        r = bal.acquire("least-busy", timeout=5, need_tokens=100, need_suppression=False, pin="remote")
        assert time.monotonic() - t0 < 1.0, "must not wait on the queue"
        assert r == "TOO_LARGE", r
    finally:
        bal.BACKENDS, bal._inflight, bal._inflight_tokens, bal._down_until = (
            saved_backends, saved_inflight, saved_tokens, saved_down)


def pinned_fast_on_non_suppressing_backend_fails_fast_and_clearly():
    # A regression on the remote engine (runtime downgrade) must not make `remote-fast`
    # sit in the queue for QUEUE_TIMEOUT and then 503, nor 413 "prompt too large" — it is
    # neither.
    remote = by_name("remote")
    saved = remote["suppresses_reasoning"]
    remote["suppresses_reasoning"] = False
    try:
        t0 = time.monotonic()
        r = bal.acquire("least-busy", timeout=5, need_tokens=100, need_suppression=True, pin="remote")
        assert time.monotonic() - t0 < 1.0, "must not wait on the queue"
        assert r == "UNSATISFIABLE", r
    finally:
        remote["suppresses_reasoning"] = saved


def pinned_fast_on_suppressing_backend_is_admitted():
    r = bal.acquire("least-busy", timeout=5, need_tokens=100, need_suppression=True, pin="remote")
    assert isinstance(r, dict) and r["name"] == "remote", r
    bal.release(r, failed=False, need_tokens=100)


def oversized_prompt_is_still_too_large():
    r = bal.acquire("least-busy", timeout=5, need_tokens=10_000_000, need_suppression=False)
    assert r == "TOO_LARGE", r


def status_exposes_suppression_per_backend():
    # IgorLM's doctor() reads this to warn when a mode's fast policy cannot reach a backend.
    p = bal._status_payload()
    assert p["policies"] is bal.POLICIES
    for b in p["backends"]:
        assert "suppresses_reasoning" in b, b
        assert b["suppresses_reasoning"] == by_name(b["name"])["suppresses_reasoning"]


# ---- feature_fast_overflow_remote: capability-based admission, the prefill after routing ----
# The real acquire()/release() and the real module state, swapped to a real loaded config
# exactly as single_engine_config_offers_no_remote_policies does above. No doubles.
PREFILL = "<think>\n\n</think>\n\n"
PREFILL_REMOTE_CONFIG = LOCAL_ONLY_CONFIG + """
[engine.remote]
url = "http://127.0.0.1:1234"
model = "peer-qwen3.6-35b-a3b"
context_budget = 172032
parallel = 1
suppresses_reasoning = false
suppression = "assistant-prefill"
suppression_prefill = "<think>\\n\\n</think>\\n\\n"
"""
PLAIN = {"model": "balanced-fast", "max_tokens": 100,
         "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]}
LAST_ASSISTANT = dict(PLAIN, messages=PLAIN["messages"] + [{"role": "assistant",
                                                             "content": "Sure,"}])
TOOLS = dict(PLAIN, tools=[{"type": "function", "function": {"name": "search"}}])


class Swapped:
    """Run with bal.BACKENDS (and its per-backend state) loaded from `config`."""

    def __init__(self, config):
        self.engines = backends.load(_write(config))
        self.policies = backends.policies_for(self.engines)

    def __enter__(self):
        self.saved = (bal.BACKENDS, bal._inflight, bal._inflight_tokens, bal._down_until,
                      bal._CONFIGURED_BUDGET)
        bal.BACKENDS = self.engines
        bal._inflight = {b["name"]: 0 for b in self.engines}
        bal._inflight_tokens = {b["name"]: 0 for b in self.engines}
        bal._down_until = {b["name"]: 0.0 for b in self.engines}
        bal._CONFIGURED_BUDGET = {b["name"]: b["context_budget"] for b in self.engines}
        return self

    def __exit__(self, *exc):
        (bal.BACKENDS, bal._inflight, bal._inflight_tokens, bal._down_until,
         bal._CONFIGURED_BUDGET) = self.saved
        return False

    def by_name(self, n):
        return next(b for b in self.engines if b["name"] == n)


def fast(request=PLAIN, timeout=5, pin=None, prefer="local"):
    """acquire() as do_POST calls it for a balanced-fast request, timed."""
    t0 = time.monotonic()
    r = bal.acquire("least-busy", timeout=timeout, need_tokens=100, need_suppression=True,
                    pin=pin, prefer=prefer, request=request)
    return r, time.monotonic() - t0


def name(r):
    return r["name"] if isinstance(r, dict) else r


def t08_a_second_fast_request_overflows_to_an_idle_prefill_remote():
    """T-08 / FR-1: the user's case. Request 1 holds local; request 2 is admitted to the
    remote at once instead of waiting in the local queue. Before the change it waited: the
    remote's suppresses_reasoning = false kept it out of every fast policy."""
    with Swapped(PREFILL_REMOTE_CONFIG):
        first, _ = fast()
        assert name(first) == "local", first
        second, waited = fast()
        assert name(second) == "remote" and waited < 2.0, (second, waited)
        bal.release(second, need_tokens=100)
        bal.release(first, need_tokens=100)


def t09_a_second_smart_request_already_overflows():
    """T-09 / FR-1 (characterisation, green before the change): smart calls overflow today."""
    with Swapped(PREFILL_REMOTE_CONFIG):
        first = bal.acquire("least-busy", timeout=5, need_tokens=100, prefer="local")
        t0 = time.monotonic()
        second = bal.acquire("least-busy", timeout=5, need_tokens=100, prefer="local")
        assert name(first) == "local" and name(second) == "remote", (first, second)
        assert time.monotonic() - t0 < 2.0
        bal.release(second, need_tokens=100)
        bal.release(first, need_tokens=100)


def _third_waiter(results, request=PLAIN):
    results.append(fast(request))


def t10_with_both_busy_the_first_engine_to_free_is_taken():
    """T-10 / EC-07: a waiting fast request takes whichever engine frees first."""
    for freed in ("remote", "local"):
        with Swapped(PREFILL_REMOTE_CONFIG) as s:
            held = {name(r): r for r in (fast()[0], fast()[0])}
            assert set(held) == {"local", "remote"}, held
            results = []
            t = threading.Thread(target=_third_waiter, args=(results,))
            t.start()
            time.sleep(0.3)
            bal.release(held.pop(freed), need_tokens=100)
            t.join(timeout=5)
            got, waited = results[0]
            assert name(got) == freed and waited < 3.0, (freed, got, waited)
            bal.release(got, need_tokens=100)
            bal.release(next(iter(held.values())), need_tokens=100)
            assert s.engines and all(v == 0 for v in bal._inflight.values()), bal._inflight


def t11_with_both_idle_fast_work_stays_local():
    """T-11 / FR-1: the tie goes to local."""
    with Swapped(PREFILL_REMOTE_CONFIG):
        r, _ = fast()
        assert name(r) == "local", r
        bal.release(r, need_tokens=100)


def t12_a_trailing_assistant_request_never_gets_the_prefill_engine():
    """T-12 / FR-4 / EC-04: it waits for local (None at the timeout, never remote), and
    pinned to the prefill engine it is refused at once, not queued."""
    with Swapped(PREFILL_REMOTE_CONFIG):
        held, _ = fast()
        r, waited = fast(LAST_ASSISTANT, timeout=0.5)
        assert r is None and 0.4 < waited < 3.0, (r, waited)
        r, waited = fast(LAST_ASSISTANT, pin="remote", prefer=None)
        assert r == "UNSATISFIABLE" and waited < 2.0, (r, waited)
        bal.release(held, need_tokens=100)


def t13_a_tools_request_follows_d2():
    """T-13 / FR-4 / EC-05: IT-02 found tool calls parse after the prefill (D-2 eligible),
    so with local held a tools request goes to the remote."""
    assert backends.TOOLS_ON_PREFILL is True
    with Swapped(PREFILL_REMOTE_CONFIG):
        held, _ = fast()
        r, waited = fast(TOOLS)
        assert name(r) == "remote" and waited < 2.0, (r, waited)
        bal.release(r, need_tokens=100)
        bal.release(held, need_tokens=100)


def ec03_a_cooling_remote_makes_fast_work_wait_never_413():
    """EC-03: remote in cooldown, local held: wait (None at the timeout), never TOO_LARGE
    or UNSATISFIABLE (the 2026-08-20 incident shape)."""
    with Swapped(PREFILL_REMOTE_CONFIG):
        held, _ = fast()
        bal._down_until["remote"] = time.time() + 60
        r, waited = fast(timeout=0.5)
        assert r is None and waited >= 0.4, (r, waited)
        bal.release(held, need_tokens=100)


def ec08_a_waiter_that_cannot_use_the_freed_engine_does_not_block_one_that_can():
    """EC-08: both busy; waiter A can use only local (it ends with an assistant message),
    waiter B can use either. Freeing the remote reaches B within a poll (<= 1 s) whichever
    waiter release() notified, and A still gets local when local frees."""
    with Swapped(PREFILL_REMOTE_CONFIG):
        held = {name(r): r for r in (fast()[0], fast()[0])}
        a, b = [], []
        ta = threading.Thread(target=_third_waiter, args=(a, LAST_ASSISTANT))
        ta.start()
        time.sleep(0.1)
        tb = threading.Thread(target=_third_waiter, args=(b,))
        tb.start()
        time.sleep(0.2)
        t0 = time.monotonic()
        bal.release(held["remote"], need_tokens=100)
        tb.join(timeout=5)
        assert name(b[0][0]) == "remote" and time.monotonic() - t0 < 2.5, b
        assert not a, "A must not take the prefill engine"
        bal.release(held["local"], need_tokens=100)
        ta.join(timeout=5)
        assert name(a[0][0]) == "local", a
        bal.release(a[0][0], need_tokens=100)
        bal.release(b[0][0], need_tokens=100)


def legacy_forward(payload, spec, backend):
    """The body do_POST forwarded at a12a731: inject reasoning_effort, remap model, dump."""
    p = json.loads(json.dumps(payload))
    if spec["reasoning"] is not None:
        p["reasoning_effort"] = spec["reasoning"]
    p["model"] = backend["model"]
    return json.dumps(p).encode()


def rt04_a_one_engine_config_admits_and_forwards_exactly_as_before():
    """RT-04 / NFR-1 / EC-13: a one-engine config (a remote machine's own IgorLM). Every
    request is admitted to local, and the forwarded JSON bytes equal the pre-change
    construction."""
    with Swapped(LOCAL_ONLY_CONFIG) as s:
        local = s.by_name("local")
        kilo = dict(PLAIN, reasoning_effort="low", stream=True)
        no_model = {k: v for k, v in PLAIN.items() if k != "model"}
        for req in (PLAIN, TOOLS, LAST_ASSISTANT, kilo, no_model):
            for pid in ("balanced-fast", "balanced", "local-fast", "local"):
                spec = s.policies[pid]
                r = bal.acquire(spec["route"], timeout=1, need_tokens=100,
                                need_suppression=spec["reasoning"] is not None,
                                pin=spec["pin"], prefer=spec["prefer"], request=req)
                assert name(r) == "local", (pid, req, r)
                bal.release(r, need_tokens=100)
                got = json.dumps(bal.upstream_payload(req, spec, local)).encode()
                assert got == legacy_forward(req, spec, local), (pid, got)


def t14_upstream_payload_appends_the_prefill_only_for_fast_work_on_a_prefill_engine():
    """T-14 / FR-3: model remapped and reasoning_effort set as today; the prefill is the
    last message only for a fast spec on a prefill backend; the caller's dict unchanged."""
    with Swapped(PREFILL_REMOTE_CONFIG) as s:
        remote, local = s.by_name("remote"), s.by_name("local")
        before = json.dumps(PLAIN)
        out = bal.upstream_payload(PLAIN, s.policies["balanced-fast"], remote)
        assert json.dumps(PLAIN) == before, "the request must not be mutated"
        assert out["model"] == "peer-qwen3.6-35b-a3b" and out["reasoning_effort"] == "none"
        assert out["messages"] == PLAIN["messages"] + [{"role": "assistant", "content": PREFILL}]
        got = json.dumps(bal.upstream_payload(PLAIN, s.policies["balanced-fast"], local)).encode()
        assert got == legacy_forward(PLAIN, s.policies["balanced-fast"], local)
        smart = bal.upstream_payload(PLAIN, s.policies["balanced"], remote)
        assert smart["messages"] == PLAIN["messages"] and "reasoning_effort" not in smart
        assert smart["model"] == "peer-qwen3.6-35b-a3b"


def t15_served_headers_and_status_name_the_fast_method():
    """T-15 / FR-6 / FR-7: what the server records, and what doctor reads."""
    with Swapped(PREFILL_REMOTE_CONFIG) as s:
        pol = s.policies
        assert bal.served_headers(s.by_name("remote"), pol["balanced-fast"]) == {
            "X-Balancer-Backend": "remote", "X-Balancer-Suppression": "assistant-prefill"}
        assert bal.served_headers(s.by_name("local"), pol["balanced-fast"]) == {
            "X-Balancer-Backend": "local", "X-Balancer-Suppression": "reasoning-effort"}
        assert bal.served_headers(s.by_name("remote"), pol["balanced"]) == {
            "X-Balancer-Backend": "remote", "X-Balancer-Suppression": "none"}
        p = bal._status_payload()
        for b in p["backends"]:
            assert b["fast_method"] == backends.fast_method(s.by_name(b["name"])), b
            assert b["suppresses_reasoning"] == s.by_name(b["name"])["suppresses_reasoning"]


def _poll(predicate, seconds=3.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def t5c_status_reports_the_queue_as_a_top_level_waiting_count():
    """feature_offset_gaps_phase5 (FR-4, 2.2): /status gains `waiting`, the number of acquire()
    calls blocked for a slot right now: 0 when idle, 1 while one request queues behind a held
    slot, back to 0 once it is admitted, and back to 0 for a waiter that gives up (timeout)."""
    with Swapped(LOCAL_ONLY_CONFIG):
        assert bal._status_payload()["waiting"] == 0
        assert isinstance(bal._status_payload()["backends"][0]["inflight"], int)
        held = bal.acquire("least-busy", timeout=5, need_tokens=100, prefer="local")
        assert bal._status_payload()["waiting"] == 0, "a held slot is not a waiter"
        got = []
        t = threading.Thread(target=lambda: got.append(
            bal.acquire("least-busy", timeout=5, need_tokens=100, prefer="local")))
        t.start()
        assert _poll(lambda: bal._status_payload()["waiting"] == 1), bal._status_payload()
        bal.release(held, need_tokens=100)
        t.join(timeout=5)
        assert name(got[0]) == "local" and bal._status_payload()["waiting"] == 0
        started = time.monotonic()
        assert bal.acquire("least-busy", timeout=0.3, need_tokens=100, prefer="local") is None
        assert time.monotonic() - started < 2.0
        assert bal._status_payload()["waiting"] == 0, "a waiter that timed out is gone"
        bal.release(got[0], need_tokens=100)


# IT-08 (2026-10-14): LM Studio's answer for a model id it cannot serve, as recorded through
# :1234 for an id shaped like an LM Link id (renamed here). A peer machine going offline
# removes its id the same way.
MODEL_NOT_FOUND_BODY = json.dumps({"error": {
    "message": 'Invalid model identifier "peer-igorlm-unavailable-probe". Please specify a '
               "valid downloaded model (e.g., qwen3.6-35b-a3b, qwen3-vl-4b-instruct, "
               "gemma-4-26b-a4b-it-qat@q4_k_xl).",
    "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}, indent=4)
OVERFLOW_BODY = ('Engine protocol predict request returned 400: {"error":{"code":400,"message":'
                 '"request (185919 tokens) exceeds the available context size (172032 tokens), '
                 'try increasing it","type":"exceed_context_size_error","n_prompt_tokens":185919,'
                 '"n_ctx":172032}}')


def t22_the_unavailable_model_answer_is_recognised():
    """T-22 / FR-11: IT-08's body is recognised; an overflow 400 and a generic 500 are not."""
    assert bal.model_unavailable(MODEL_NOT_FOUND_BODY) is True
    assert bal.model_unavailable(MODEL_NOT_FOUND_BODY[:120] + ' "code": "model_not_found"') is True
    assert bal.model_unavailable(OVERFLOW_BODY) is False
    assert bal.model_unavailable('{"error":{"message":"Internal Server Error"}}') is False
    assert bal.model_unavailable("") is False and bal.model_unavailable("model_not_found") is False


# Live, 2026-10-15 13:00:45: LM Studio's 400 body when the LM Link connection to the peer
# timed out mid-session. The peer machine stayed up; the mesh link recovered on its own.
LM_LINK_DOWN_BODY = '{"error":"LM Link connection entered error state peer_keepalive_timeout"}'


def rt12_an_lm_link_connection_error_counts_as_unavailable():
    """RT-12 (2026-10-15): an LM Link connection error is an unreachable remote, like
    model_not_found, so the balancer cools it down and the server retries on the other
    engine instead of failing the call (one live call was lost to it). Any error state
    counts, including a body cut short; other string errors and the overflow 400 do not."""
    assert bal.model_unavailable(LM_LINK_DOWN_BODY) is True
    assert bal.model_unavailable(LM_LINK_DOWN_BODY.replace("peer_keepalive_timeout",
                                                           "peer_unreachable")) is True
    assert bal.model_unavailable('{"error":"LM Link connection entered error state') is True
    assert bal.model_unavailable('{"error":"Context size has been exceeded."}') is False
    # The phrase echoed in another field (e.g. client text in a message) is not the error.
    assert bal.model_unavailable('{"error":{"message":"quoted: LM Link connection entered error state x"}}') is False
    assert bal.model_unavailable(OVERFLOW_BODY) is False


TESTS = [every_routing_has_a_fast_twin, single_engine_config_offers_no_remote_policies,
         pinned_fast_on_non_suppressing_backend_fails_fast_and_clearly,
         pinned_fast_on_suppressing_backend_is_admitted, oversized_prompt_is_still_too_large,
         status_exposes_suppression_per_backend,
         t08_a_second_fast_request_overflows_to_an_idle_prefill_remote,
         t09_a_second_smart_request_already_overflows,
         t10_with_both_busy_the_first_engine_to_free_is_taken,
         t11_with_both_idle_fast_work_stays_local,
         t12_a_trailing_assistant_request_never_gets_the_prefill_engine,
         t13_a_tools_request_follows_d2, ec03_a_cooling_remote_makes_fast_work_wait_never_413,
         ec08_a_waiter_that_cannot_use_the_freed_engine_does_not_block_one_that_can,
         rt04_a_one_engine_config_admits_and_forwards_exactly_as_before,
         t14_upstream_payload_appends_the_prefill_only_for_fast_work_on_a_prefill_engine,
         t15_served_headers_and_status_name_the_fast_method,
         t5c_status_reports_the_queue_as_a_top_level_waiting_count,
         t22_the_unavailable_model_answer_is_recognised,
         rt12_an_lm_link_connection_error_counts_as_unavailable]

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
