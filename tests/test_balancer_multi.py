#!/usr/bin/env python3
"""feature_lmstudio_multi_engine Phase 2, in-process: N engines, rank and spread, the scope
helper, per-URL budgets, the cooldown cause and the model-unavailable mark, and RT-2/RT-3.

Every test drives the REAL balancer module: admission through `bal.admit()` / `bal.acquire()`
as do_POST and the existing suites call them, state changes through the real `bal.reload()`
over files this suite writes (`tests/balancer_stage.py` points HOME, IGORLM_BACKENDS and
IGORLM_MODELS_FILE into a throwaway directory before the import). Engine URLs are closed
127.0.0.1 ports: the reload's probe of a new identity is refused at once and the entry keeps
its configured budget (EC-22). No test double is used here, except RT-2/RT-3's capture
subprocess, which runs TM-1's scripted engines (APPROVED 2026-11-09, D3; see
tests/balancer_capture.py).

Run: python3 tests/test_balancer_multi.py
"""
import ast
import json
import os
import socket
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("balancer-multi-")
URL = {n: st.closed_url() for n in ("a", "b", "c", "d")}
FILES.write_toml(st.toml_engine("a", URL["a"]) + st.toml_engine("b", URL["b"]))
from igorlm import balancer as bal  # noqa: E402

PLAIN = {"messages": st.MESSAGES, "max_tokens": 10}


def three(budgets=(32768, 32768, 32768), limits=(1, 1, 1), extras=("", "", "")):
    """backends.toml with engines a, b, c."""
    return "".join(st.toml_engine(n, URL[n], budget=bb, parallel=lim, extra=x)
                   for n, bb, lim, x in zip("abc", budgets, limits, extras))


def saved(toml, *entries, spread="fill-first", version=1):
    """Write backends.toml and models.json, reload for real, and zero every counter."""
    FILES.write_toml(toml)
    FILES.write_models(st.selection(*entries, spread=spread, version=version))
    return _reloaded()


def migrated(toml):
    FILES.write_toml(toml)
    FILES.remove_models()
    return _reloaded()


def _reloaded():
    ack = bal.reload()
    _zero()
    return ack


def _zero():
    """Every counter, cooldown, cause and mark back to idle (the reload keeps them by name)."""
    with bal._lock:
        for d in (bal._inflight, bal._inflight_tokens):
            for k in d:
                d[k] = 0
        for k in bal._down_until:
            bal._down_until[k] = 0.0
        bal._down_cause.clear()
        bal._model_mark.clear()
        bal._live_ctx.clear()                  # readings persist by identity across tests
        bal._rr_cursor = 0


def name(r):
    return r["name"] if isinstance(r, dict) else r


def admit(policy="ordered", need=100, request=PLAIN, timeout=0.0, refit_ok=False):
    """bal.admit() as do_POST calls it; the backend name (or result) and the spec used."""
    result, spec = bal.admit(policy, need, request, refit_ok=refit_ok, timeout=timeout)
    return result, spec


def release_all(*results, need=100):
    for r in results:
        if isinstance(r, dict):
            bal.release(r, need_tokens=need)


# ---- T-7 / T-8 / T-9 / T-10: rank and spread -------------------------------------------------
def t7_fill_first_lands_in_rank_order_and_the_fourth_waits():
    """T-7 / FR-4: three engines at limit 1, ranked c, a, b (not TOML order): requests 1..3
    land in rank order and request 4 waits until a release, then takes the freed engine."""
    saved(three(), st.ref("c"), st.ref("a"), st.ref("b"))
    got = [admit()[0] for _ in range(3)]
    assert [name(r) for r in got] == ["c", "a", "b"], got
    out = []
    waiter = threading.Thread(target=lambda: out.append(admit(timeout=5)[0]))
    waiter.start()
    time.sleep(0.3)
    assert not out, f"request 4 must wait for a slot: {out}"
    bal.release(got[1], need_tokens=100)                       # a frees
    waiter.join(5)
    assert [name(r) for r in out] == ["a"], out
    release_all(got[0], got[2], out[0])


def t8_least_busy_overflows_at_once_fill_first_fills_rank_0():
    """T-8 / FR-4: rank 0 has limit 2. least-busy sends request 2 to rank 1 (today's
    semantics: fewest in flight wins); fill-first keeps it on rank 0 while it has a slot."""
    for spread, want in (("least-busy", ["a", "b"]), ("fill-first", ["a", "a"])):
        saved(three(limits=(2, 1, 1)), st.ref("a"), st.ref("b"), spread=spread)
        got = [admit()[0] for _ in range(2)]
        assert [name(r) for r in got] == want, (spread, got)
        release_all(*got)


def t9_round_robin_walks_only_the_enabled_scope():
    """T-9 / FR-4: round-robin alternates among in-scope (enabled) engines only; the
    disabled b is never chosen, even when it is the next engine in BACKENDS order."""
    saved(three(), st.ref("a"), st.ref("b", enabled=False), st.ref("c"), spread="round-robin")
    seq = []
    for _ in range(6):
        r, _spec = admit()
        seq.append(name(r))
        bal.release(r, need_tokens=100)
    assert seq == ["a", "c", "a", "c", "a", "c"], seq


def t10_size_skips_to_the_entry_that_holds_it_and_cooling_never_413s():
    """T-10 / FR-4: too big for rank 0 and 1, fits rank 2 -> rank 2; too big for all ->
    TOO_LARGE; everything that could hold it cooling -> None (503), never TOO_LARGE (the
    2026-08-20 phantom-413 rule)."""
    saved(three(budgets=(8192, 16384, 131072)), st.ref("a"), st.ref("b"), st.ref("c"))
    r, spec = admit(need=60_000)
    assert name(r) == "c" and spec["route"] == "fill-first", (r, spec)
    bal.release(r, need_tokens=60_000)
    assert admit(need=200_000)[0] == "TOO_LARGE"
    with bal._lock:
        for n in "abc":
            bal._down_until[n] = bal._clock() + 30
    t0 = time.monotonic()
    assert admit(need=60_000, timeout=5)[0] is None, "all cooling -> 503, never 413"
    assert admit(need=100, timeout=5)[0] is None
    assert time.monotonic() - t0 < 1.0, "the all-cooling answer does not wait"


# ---- T-12, RT-8: the LM Link rules and the unfiltered scope ----------------------------------
def t12_model_unavailable_bodies_and_the_scope_size_rule():
    """T-12 / FR-6: model_unavailable() reads LM Studio's literal bodies as before; the
    cooldown decision is true only for an (unfiltered) scope of more than one engine."""
    assert bal.model_unavailable(st.MODEL_NOT_FOUND)
    assert bal.model_unavailable(st.MODEL_NOT_FOUND[:200] + '"code": "model_not_found"')
    assert bal.model_unavailable('{"error": {"code": "model_not_found", "message": "Inval')
    assert bal.model_unavailable(st.LINK_DOWN)
    assert not bal.model_unavailable('{"error":{"code":400,"message":"request (9000 tokens) '
                                     'exceeds the available context size (8192 tokens)"}}')
    # Only a can suppress reasoning: ordered-fast's scope still holds both (unfiltered).
    saved(three(extras=("", st.NO_FAST, "")), st.ref("a"), st.ref("b"), st.ref("c", False))
    fast = bal.POLICIES["ordered-fast"]
    assert [b["name"] for b in bal._scope(fast)] == ["a", "b"], bal._scope(fast)
    assert bal._model_cooldown(fast, st.MODEL_NOT_FOUND)
    assert not bal._model_cooldown(fast, '{"error":"other"}')
    assert not bal._model_cooldown(bal.POLICIES["engine-a"], st.MODEL_NOT_FOUND), "a pin"
    saved(three(), st.ref("a"), st.ref("b", False), st.ref("c", False))
    assert not bal._model_cooldown(bal.POLICIES["ordered"], st.MODEL_NOT_FOUND), "one entry"


def rt8_an_unpinned_fast_twin_keeps_the_two_engine_scope():
    """RT-8: migrated two-engine config where only local can suppress: balanced-fast and
    balanced-rr-fast still cool down on model_not_found from local (scope unfiltered), as at
    d665c05's `pin is None and len(BACKENDS) > 1`."""
    migrated(st.toml_engine("local", URL["a"]) + st.toml_engine("remote", URL["b"],
                                                                extra=st.NO_FAST))
    for pid in ("balanced-fast", "balanced-rr-fast", "balanced", "balanced-remote-fast"):
        assert bal._model_cooldown(bal.POLICIES[pid], st.MODEL_NOT_FOUND), pid
    for pid in ("local-fast", "local", "remote"):
        assert not bal._model_cooldown(bal.POLICIES[pid], st.MODEL_NOT_FOUND), pid


# ---- T-15: per-URL live budgets ---------------------------------------------------------------
def t15_the_live_merge_matches_url_and_model():
    """T-15 / FR-7: two distinct URLs' /api/v0/models payloads update only the entries whose
    (url, model) match: a model listed at the wrong URL changes nothing, an unreachable URL
    keeps its last known budget, a listed-but-larger context admits against the configured
    budget (min rule, backends.effective_budget)."""
    saved(three(budgets=(65536, 65536, 65536)), st.ref("a"), st.ref("b"), st.ref("c"))
    bal._apply_live({
        URL["a"]: bal._live_from_payload({"data": [
            {"id": "a-model", "state": "loaded", "loaded_context_length": 16384},
            {"id": "b-model", "state": "loaded", "loaded_context_length": 8192}]}),
        URL["b"]: bal._live_from_payload({"data": [
            {"id": "b-model", "state": "loaded", "loaded_context_length": 131072}]}),
        URL["c"]: None})
    rows = {r["name"]: r for r in bal._status_payload()["backends"]}
    assert rows["a"]["context_budget"] == 16384 and rows["a"]["budget_source"] == "live", rows
    assert rows["b"]["context_budget"] == 65536 and rows["b"]["budget_source"] == "min", rows
    assert rows["c"]["context_budget"] == 65536 and rows["c"]["budget_source"] == "configured"


def t15_a_reload_between_probe_and_apply_stays_consistent():
    """T-15: results probed for a's OLD url, applied after a reload moved a to another URL,
    leave the new a at its configured budget; b (unchanged identity) takes its reading."""
    saved(three(budgets=(65536, 65536, 65536)), st.ref("a"), st.ref("b"))
    old_url = URL["a"]
    results = {old_url: {"a-model": 4096}, URL["b"]: {"b-model": 8192}}
    moved = three(budgets=(65536, 65536, 65536)).replace(old_url, URL["d"], 1)
    saved(moved, st.ref("a"), st.ref("b"))
    bal._apply_live(results)
    rows = {r["name"]: r for r in bal._status_payload()["backends"]}
    assert rows["a"]["context_budget"] == 65536, rows["a"]
    assert rows["b"]["context_budget"] == 8192, rows["b"]


def t15_a_saved_view_status_never_waits_for_a_hung_probe():
    """T-15 / NFR-3: in the saved view the per-URL probe runs in one short-lived thread with a
    1 s timeout per URL; /status and admission return at once while an engine URL accepts
    the connection and never answers, and a second refresh does not start a second probe."""
    hung = socket.socket()
    hung.bind(("127.0.0.1", 0))
    hung.listen(8)                                  # accepts (backlog), never answers
    try:
        hung_url = f"http://127.0.0.1:{hung.getsockname()[1]}"
        saved(three().replace(URL["a"], hung_url, 1), st.ref("a"), st.ref("b"))
        bal._budget_checked_at = 0.0
        t0 = time.monotonic()
        bal._refresh_budgets()
        payload = bal._status_payload()
        r, _spec = admit()
        took = time.monotonic() - t0
        assert took < 0.3, f"/status and admission waited {took:.2f}s on a probe"
        assert bal._probe_running, "the probe runs in its own thread"
        bal._budget_checked_at = 0.0
        bal._refresh_budgets()
        probes = [t for t in threading.enumerate() if t.name == "budget-probe"]
        assert len(probes) == 1, f"one probe at a time: {probes}"
        assert payload["selection_source"] == "saved" and name(r) == "a"
        bal.release(r, need_tokens=100)
        deadline = time.monotonic() + 4
        while bal._probe_running and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not bal._probe_running, "the probe gives up after its 1 s timeout"
    finally:
        hung.close()


def t15_a_malformed_listing_reads_as_no_reading():
    """T-15 (evaluator H1, N1): d665c05 caught every exception around the probe and kept the
    last known budgets, so a malformed /api/v0/models answer must never escape onto the
    request or reload path and must not reset a reading: it is None (keep the last known),
    and inside a well-formed list, rows without a string id or not dicts are skipped."""
    good = {"data": [{"id": ["x"], "state": "loaded"}, 7,
                     {"id": "ok", "state": "loaded", "loaded_context_length": 9}]}
    assert bal._live_from_payload(good) == {"ok": 9}
    for doc in ({"data": None}, {"data": 5}, [], None):
        assert bal._live_from_payload(doc) is None, doc
    migrated(three())
    bal._apply_live({URL["a"]: {"a-model": 8192}})
    bal._apply_live({URL["a"]: bal._live_from_payload({"data": None})})
    assert bal._status_payload()["backends"][0]["context_budget"] == 8192, "kept the last"


def t15_the_migrated_view_probes_only_the_first_engine():
    """T-15 / H2-7: the migrated view keeps d665c05's BACKENDS[0]-only probe on the request
    path; there is no per-URL probe thread (RT-3 pins a Path 2 engine's configured budget)."""
    migrated(three())
    bal._budget_checked_at = 0.0
    bal._refresh_budgets()
    assert not bal._probe_running
    assert bal._status_payload()["selection_source"] == "migrated"


# ---- T-45: the cooldown cause and the model-unavailable mark ---------------------------------
def _ib():
    return bal._status_payload()["input_budget"]


def t45_release_writes_the_cause_with_the_cooldown():
    """T-45 / D6: release(failed) with no cause means `connection` (today's callers); a
    `model` cause is recorded; the cause expires with the cooldown."""
    saved(three(), st.ref("a"), st.ref("b"))
    r, _ = admit()
    bal.release(r, failed=True, need_tokens=100)
    assert bal._cooling_cause("a") == "connection", bal._down_cause
    with bal._lock:
        bal._down_until["a"] = 0.0
    r, _ = admit()
    bal.release(r, failed=True, need_tokens=100, cause="model")
    assert bal._cooling_cause("a") == "model"
    with bal._lock:
        bal._down_until["a"] = bal._clock() - 1                   # the clock moved past it
    assert bal._cooling_cause("a") is None, "the cause expires with the cooldown"


def t45_connection_is_sticky_over_model():
    """T-45: a model failure on an entry cooling for connection extends the cooldown and keeps
    connection; a connection failure on a model-cooled entry turns it into connection; two
    threads releasing both causes at once leave _down_until and the cause consistent."""
    saved(three(limits=(2, 1, 1)), st.ref("a"), st.ref("b"))
    r1, r2 = admit()[0], admit()[0]
    assert name(r1) == name(r2) == "a", (r1, r2)
    bal.release(r1, failed=True, need_tokens=100, cause="connection")
    first = bal._down_until["a"]
    time.sleep(0.05)        # more than one tick of the coarsest clock (15.6 ms on Windows)
    bal.release(r2, failed=True, need_tokens=100, cause="model")
    assert bal._cooling_cause("a") == "connection" and bal._down_until["a"] > first
    _zero()
    r1, r2 = admit()[0], admit()[0]
    bal.release(r1, failed=True, need_tokens=100, cause="model")
    assert bal._cooling_cause("a") == "model"
    bal.release(r2, failed=True, need_tokens=100, cause="connection")
    assert bal._cooling_cause("a") == "connection"
    for _ in range(100):
        _zero()
        with bal._lock:
            bal._inflight["a"] = 2
        go = threading.Barrier(2)
        threads = [threading.Thread(target=lambda c=c: (go.wait(), bal.release(
            by("a"), failed=True, cause=c))) for c in ("model", "connection")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert bal._inflight["a"] == 0 and bal._down_until["a"] > bal._clock()
        assert bal._cooling_cause("a") == "connection", bal._down_cause


def by(n):
    return next(b for b in bal.BACKENDS if b["name"] == n)


def t45_the_mark_outlives_the_cooldown_and_steers_the_published_budget():
    """T-45 / round 3 F1: a model-cause cooldown sets the mark; the published input_budget
    stays at the next entry after the cooldown expires; the next answer from that entry
    that is not model-unavailable clears it; admission never reads it."""
    saved(three(budgets=(131072, 32768, 65536)), st.ref("a"), st.ref("b"), st.ref("c"))
    assert _ib() == {"smart": 131072, "fast": 131072}, _ib()
    r, _ = admit()
    bal.release(r, failed=True, need_tokens=100, cause="model")
    rows = {x["name"]: x for x in bal._status_payload()["backends"]}
    assert rows["a"]["model_unavailable"] is True and rows["a"]["healthy"] is False
    assert _ib()["smart"] == 32768
    with bal._lock:
        bal._down_until["a"] = bal._clock() - 1                   # past COOLDOWN
    rows = {x["name"]: x for x in bal._status_payload()["backends"]}
    assert rows["a"]["healthy"] is True and rows["a"]["model_unavailable"] is True
    assert _ib() == {"smart": 32768, "fast": 32768}, "the mark keeps the budget at b"
    r, _ = admit()
    assert name(r) == "a", "admission ignores the mark: rank 0 is retried (the recovery probe)"
    bal.release(r, need_tokens=100, model_found=True)
    assert _ib()["smart"] == 131072, "an answer from a clears the mark"
    r, _ = admit()
    bal.release(r, failed=True, need_tokens=100, cause="connection")
    assert bal._status_payload()["backends"][0]["model_unavailable"] is False, \
        "a connection failure never sets the mark"


def t45_an_identity_changing_reload_clears_cooldown_cause_and_mark():
    """T-45 / EC-21: a reload that changes a's (url, model) clears its cooldown, cause and
    mark and starts its budget from configured (the probe was refused); its in-flight count
    carries over; a reload that keeps the identity keeps all three."""
    saved(three(limits=(2, 1, 1)), st.ref("a"), st.ref("b"))
    held, r = admit()[0], admit()[0]
    assert name(held) == name(r) == "a"
    bal.release(held, failed=True, need_tokens=100, cause="model")
    assert bal._cooling_cause("a") == "model"
    bal.reload()                                               # same identity
    assert bal._cooling_cause("a") == "model" and bal._model_mark.get("a")
    FILES.write_toml(three().replace(URL["a"], URL["d"], 1))
    bal.reload()
    assert bal._down_until["a"] == 0.0 and bal._cooling_cause("a") is None
    assert not bal._status_payload()["backends"][0]["model_unavailable"]
    assert bal._inflight["a"] == 1, "the in-flight count carries over"
    release_all(r)
    assert bal._inflight["a"] == 0


def t45_a_release_from_before_an_identity_change_cools_nothing():
    """T-45 / round 3 F4: a request admitted to a at (u1, m1); a reload moves a to (u2, m2);
    release(old_b, failed, model) decrements the counters and writes no cooldown, cause or
    mark on the new a."""
    saved(three(), st.ref("a"), st.ref("b"))
    old, _ = admit(need=500)
    assert bal._inflight["a"] == 1 and bal._inflight_tokens["a"] == 500
    FILES.write_toml(three().replace(URL["a"], URL["d"], 1))
    bal.reload()
    bal.release(old, failed=True, need_tokens=500, cause="model")
    assert bal._inflight["a"] == 0 and bal._inflight_tokens["a"] == 0
    assert bal._down_until["a"] == 0.0 and bal._cooling_cause("a") is None
    assert not bal._model_mark.get("a")


# ---- the published /status additions (Task 2.5) -----------------------------------------------
def t32_a_broken_toml_during_a_first_save_keeps_the_migrated_view_honest():
    """T-32 / round 3 F7 (evaluator M1): from the migrated tables, a first save made while
    backends.toml is broken can only subtract: the disabled engine leaves, the published
    source stays `migrated` (no `ordered` exists to admit to), the ack says `degraded`, and
    the legacy ids keep serving what is left."""
    migrated(st.toml_engine("local", URL["a"]) + st.toml_engine("remote", URL["b"]))
    FILES.write_toml("[engine.local\nnot toml")
    FILES.write_models(st.selection(st.ref("local"), st.ref("remote", enabled=False),
                                    version=3))
    ack = bal.reload()
    p = bal._status_payload()
    assert "degraded" in ack and ack["selection_source"] == "migrated", ack
    assert (p["selection_source"], p["selection_version"]) == ("migrated", None), p
    assert [r["name"] for r in p["backends"]] == ["local"] and "ordered" not in p["policies"]
    assert "remote" not in p["policies"], p
    assert p["disabled"] == [{"name": "remote", "model": "remote-model", "location": "unknown"}]
    r, _spec = admit("balanced")
    assert name(r) == "local", r
    bal.release(r, need_tokens=100)
    migrated(three())


def t25_status_rows_are_enabled_entries_and_disabled_ones_are_listed_apart():
    """Task 2.5 / H2-9: `backends` lists only enabled snapshot entries (rank order, with
    rank/location/budget_source/model_unavailable added to today's fields); disabled entries
    are under `disabled`; selection_source/selection_version/generation are published."""
    ack = saved(three(), st.ref("c"), st.ref("a", location="local"),
                st.ref("b", enabled=False), version=7)
    p = bal._status_payload()
    assert [r["name"] for r in p["backends"]] == ["c", "a"], p["backends"]
    assert [r["rank"] for r in p["backends"]] == [0, 1]
    assert p["backends"][1]["location"] == "local"
    assert p["disabled"] == [{"name": "b", "model": "b-model", "location": "unknown"}]
    assert (p["selection_source"], p["selection_version"]) == ("saved", 7)
    assert p["generation"] == ack["generation"] and ack["selection_version"] == 7
    assert set(p["input_budget"]) == {"smart", "fast"}


# ---- T-36(c): the published value and the refusal come from backends.input_budget -------------
def t36c_the_balancer_sizes_only_through_backends_input_budget():
    """T-36(c) / FR-18: balancer.py derives the published input_budget and the refusal's
    budget through backends.input_budget (one helper), and aggregates no row budgets itself;
    server.py's and view_policy.py's sizing paths never call effective() or name models.json."""
    tree = ast.parse(open(os.path.join(ROOT, "igorlm", "balancer.py")).read())
    funcs = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
    callers = {n for n, f in funcs.items() for c in ast.walk(f) if isinstance(c, ast.Call)
               and isinstance(c.func, ast.Attribute) and c.func.attr == "input_budget"}
    assert callers == {"_input_budgets"}, callers
    for user in ("_status_payload", "_refit_refusal"):
        assert any(isinstance(c, ast.Call) and getattr(c.func, "id", None) == "_input_budgets"
                   for c in ast.walk(funcs[user])), user
    for path, names in (("server.py", ("_max_input_chars",)),
                        ("view_policy.py", ("budget_tokens", "_fetch_budget"))):
        src = open(os.path.join(ROOT, "igorlm", path)).read()
        mod = ast.parse(src)
        for f in (n for n in ast.walk(mod) if isinstance(n, ast.FunctionDef) and n.name in names):
            text = ast.get_source_segment(src, f)
            assert "effective(" not in text and "models.json" not in text \
                and "models_path" not in text and "IGORLM_MODELS_FILE" not in text, (path, f.name)


# ---- RT-2 / RT-3: today's configs, byte for byte (TM-1 engines in a subprocess) --------------
def rt2_rt3_todays_configs_forward_and_report_exactly_as_d665c05():
    """RT-2 (upstream bytes and headers), RT-3 (/status keys and values, `policies` included,
    and a Path 2 engine's configured budget, H2-7), plus the 400/413 texts, the policy ids,
    /v1/models and the served headers, for three of today's configs, against a capture taken
    from d665c05's code (tests/fixtures/rt23_balancer_capture.json). New /status keys and the
    new X-Balancer-Rank header are the only differences allowed; the X-IgorLM-Refit header
    changes nothing in the migrated view and never reaches an engine."""
    with open(os.path.join(ROOT, "tests", "fixtures", "rt23_balancer_capture.json")) as f:
        want = json.load(f)
    for config, before in want.items():
        out = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "balancer_capture.py"),
                              ROOT, config], capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, (config, out.stderr[-2000:])
        got = json.loads(out.stdout)
        assert got["posts"] == before["posts"], (config, _first_diff(got["posts"],
                                                                     before["posts"]))
        assert got["v1_models"] == before["v1_models"], config
        for key in ("status_before", "status_after"):
            _assert_superset(got[key], before[key], f"{config}.{key}")
        for post in got["posts"]:
            for seen in post["upstream"] or ():
                assert "x-igorlm-refit" not in seen["headers"], (config, seen)


def _assert_superset(got, want, where):
    for key, value in want.items():
        if key == "backends":
            assert len(got[key]) == len(value), where
            for g, w in zip(got[key], value):
                assert {k: g.get(k) for k in w} == w, (where, g, w)
        else:
            assert got.get(key) == value, (where, key, got.get(key), value)


def _first_diff(got, want):
    for i, (g, w) in enumerate(zip(got, want)):
        if g != w:
            return i, g, w
    return len(got), len(want)


def rt_a_wall_clock_stepped_back_does_not_keep_an_engine_cooling():
    """A cooldown ends COOLDOWN seconds after the failure whatever the wall clock does.
    Measured 2026-12-20 on Windows 11: the system time was corrected by five hours after a
    restart, and an engine whose 30 s cooldown had long expired stayed "unhealthy", so every
    call was refused until the balancer was restarted. The balancer's timers read a clock
    that starts at the wall clock and never steps (bal._clock)."""
    class SteppedBack:
        """The time module with its wall clock five hours behind."""
        def __getattr__(self, name):
            return getattr(time, name)

        @staticmethod
        def time():
            return time.time() - 5 * 3600

    saved(three(), st.ref("a"), st.ref("b"))
    real_time, real_cooldown = bal.time, bal.COOLDOWN
    bal.COOLDOWN = 0.3
    try:
        r, _ = admit()
        bal.release(r, failed=True, need_tokens=100)
        assert bal._cooling_cause("a") == "connection", bal._down_cause
        bal.time = SteppedBack()                   # the system time is corrected
        assert bal._cooling_cause("a") == "connection", "the step did not end it early"
        time.sleep(0.4)
        assert bal._cooling_cause("a") is None, "the cooldown outlived COOLDOWN"
        with bal._lock:
            row = {r["name"]: r for r in bal._rows(bal._clock())}["a"]
        assert row["healthy"] is True, row
    finally:
        bal.time, bal.COOLDOWN = real_time, real_cooldown
        _zero()


TESTS = [t7_fill_first_lands_in_rank_order_and_the_fourth_waits,
         t8_least_busy_overflows_at_once_fill_first_fills_rank_0,
         t9_round_robin_walks_only_the_enabled_scope,
         t10_size_skips_to_the_entry_that_holds_it_and_cooling_never_413s,
         t12_model_unavailable_bodies_and_the_scope_size_rule,
         rt8_an_unpinned_fast_twin_keeps_the_two_engine_scope,
         t15_the_live_merge_matches_url_and_model,
         t15_a_reload_between_probe_and_apply_stays_consistent,
         t15_a_saved_view_status_never_waits_for_a_hung_probe,
         t15_a_malformed_listing_reads_as_no_reading,
         t15_the_migrated_view_probes_only_the_first_engine,
         t45_release_writes_the_cause_with_the_cooldown,
         t45_connection_is_sticky_over_model,
         t45_the_mark_outlives_the_cooldown_and_steers_the_published_budget,
         t45_an_identity_changing_reload_clears_cooldown_cause_and_mark,
         t45_a_release_from_before_an_identity_change_cools_nothing,
         t32_a_broken_toml_during_a_first_save_keeps_the_migrated_view_honest,
         t25_status_rows_are_enabled_entries_and_disabled_ones_are_listed_apart,
         t36c_the_balancer_sizes_only_through_backends_input_budget,
         rt2_rt3_todays_configs_forward_and_report_exactly_as_d665c05,
         rt_a_wall_clock_stepped_back_does_not_keep_an_engine_cooling]

if __name__ == "__main__":
    st.run(TESTS)
