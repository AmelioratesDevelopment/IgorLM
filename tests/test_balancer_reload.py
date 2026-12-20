#!/usr/bin/env python3
"""feature_lmstudio_multi_engine Phase 2 over HTTP: overflow down the list, the LM Link rules
per scope, the reload endpoint and its acknowledgement, and the refittable overflow refusal.

MOCKING (RULE 5), only the two stand-ins the user approved:
  TM-1 (APPROVED 2026-11-09, plan D3): scripted upstream engines, stdlib http.server on
       ephemeral 127.0.0.1 ports (tests/balancer_stage.ScriptedEngine), in place of LM Studio
       instances and LM Link peers: one can be slow, one can answer model_not_found or the LM
       Link error state.
  TM-2 (APPROVED 2026-11-09, D3; assertions restated around the reload acknowledgement, D7):
       the same stand-in as a slow engine, so a save can land while a request is in flight.
The balancer is REAL: its Handler on an ephemeral port, admit()/release(), its module state
built by its own reload from a temp backends.toml and models.json (HOME, IGORLM_BACKENDS and
IGORLM_MODELS_FILE point into a throwaway directory before the import). Every reload here is
`POST /admin/reload`, called as the Settings writer will call it (Task 4.1 adds the writer).
Nothing here can reach the live stack: every URL is a 127.0.0.1 port this file opened.

Run: python3 tests/test_balancer_reload.py
"""
import json
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import balancer_stage as st  # noqa: E402

FILES = st.stage("balancer-reload-")
A, B, C, D = (st.ScriptedEngine(n) for n in ("A", "B", "C", "D"))
FILES.write_toml(st.toml_engine("a", A.base) + st.toml_engine("b", B.base))
from igorlm import balancer as bal  # noqa: E402
from igorlm import context_fit  # noqa: E402

SERVER, URL = st.serve(bal.Handler)
REFIT = {"X-IgorLM-Refit": "1"}
MARGIN = 15_000                  # server.py BUDGET_MARGIN_TOKENS: a typical digest attempt


def engines(**spec):
    """backends.toml from name=(engine, budget[, parallel]) pairs, in the order given."""
    return "".join(st.toml_engine(n, e.base, budget=v[0], parallel=v[1] if len(v) > 1 else 1)
                   for n, (e, *v) in spec.items())


def reset():
    for e in (A, B, C, D):
        e.reset()
        e.delay, e.models = 0.0, {}
    with bal._lock:
        for k in bal._down_until:
            bal._down_until[k] = 0.0
        bal._down_cause.clear()
        bal._model_mark.clear()


def save(toml, *entries, spread="fill-first", version=1):
    """Write the files, then reload as the Settings writer will; the acknowledgement."""
    reset()
    if toml is not None:
        FILES.write_toml(toml)
    FILES.write_models(st.selection(*entries, spread=spread, version=version))
    code, ack = st.admin_reload(URL)
    assert code == 200, (code, ack)
    return ack


def rows():
    return {r["name"]: r for r in st.get(URL, "/status")["backends"]}


def settled(seconds=3.0):
    """Wait until every admitted request has been released. do_POST releases its slot (and
    writes any cooldown) in a `finally` AFTER the answer is written, as at d665c05, so a
    client can read the answer a moment before the cooldown exists."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        with bal._lock:
            if not any(bal._inflight.values()):
                return
        time.sleep(0.01)
    raise AssertionError(f"still in flight: {bal._inflight}")


def served(headers):
    return headers.get("X-Balancer-Backend"), headers.get("X-Balancer-Rank")


def message(body):
    return body["error"]["message"] if isinstance(body, dict) else str(body)


def chars_for(tokens):
    """User content whose balancer estimate is about `tokens` (estimate_tokens: chars / 4.2)."""
    return "x" * int(tokens * 4.2)


def in_threads(*calls, gap=0.15):
    """Start each call in its own thread, `gap` seconds apart; their results, in order."""
    out = [None] * len(calls)
    threads = []
    for i, call in enumerate(calls):
        t = threading.Thread(target=lambda i=i, call=call: out.__setitem__(i, call()))
        t.start()
        threads.append(t)
        time.sleep(gap)
    return threads, out


# ---- TM-1 --------------------------------------------------------------------------------------
def tm1_requests_overflow_down_the_list_with_their_rank():
    """TM-1 / FR-4 / FR-17: three busy-at-once requests on `ordered` (fill-first, limit 1 each)
    land on ranks 0, 1, 2 with X-Balancer-Rank, and the X-IgorLM-Refit header the daemon
    sends is never forwarded upstream (RT-2)."""
    save(engines(a=(A, 32768), b=(B, 32768), c=(C, 32768)), st.ref("a"), st.ref("b"),
         st.ref("c"))
    for e in (A, B, C):
        e.delay = 1.0
    threads, out = in_threads(*[lambda: st.post(URL, "ordered", headers=REFIT)] * 3)
    for t in threads:
        t.join(10)
    got = [(code, served(h), h.get("X-Balancer-Policy")) for code, h, _b in out]
    assert got == [(200, ("a", "0"), "fill-first"), (200, ("b", "1"), "fill-first"),
                   (200, ("c", "2"), "fill-first")], got
    for e in (A, B, C):
        assert e.seen and all("x-igorlm-refit" not in s["headers"] for s in e.seen), e.name
    reset()


def tm1_an_unavailable_model_cools_with_cause_model_and_sets_the_mark():
    """TM-1 / FR-6 / T-45: in a multi-engine scope a relayed model_not_found (and the LM Link
    error state) cools that entry with cause `model`, answers 502 with the served headers,
    and sets the mark; the next call goes down the list; the published budget stays at the
    next entry after the cooldown expires, and the first answer from the entry clears it."""
    save(engines(a=(A, 65536), b=(B, 32768)), st.ref("a"), st.ref("b"))
    for body in (st.MODEL_NOT_FOUND, st.LINK_DOWN):
        reset()
        A.errors = [(400, body)]
        code, headers, answer = st.post(URL, "ordered")
        assert code == 502 and served(headers) == ("a", "0"), (code, answer)
        assert "cannot serve its model" in message(answer), answer
        settled()
        r = rows()["a"]
        assert r["healthy"] is False and r["model_unavailable"] is True, r
        assert bal._cooling_cause("a") == "model"
        code, headers, _ = st.post(URL, "ordered")
        assert code == 200 and served(headers) == ("b", "1"), dict(headers)
    assert st.get(URL, "/status")["input_budget"] == {"smart": 32768, "fast": 32768}
    with bal._lock:
        bal._down_until["a"] = bal._clock() - 1                   # past COOLDOWN
    assert st.get(URL, "/status")["input_budget"]["smart"] == 32768, "the mark holds"
    code, headers, _ = st.post(URL, "ordered")
    assert code == 200 and served(headers) == ("a", "0"), "the recovery probe is admitted"
    settled()
    assert st.get(URL, "/status")["input_budget"]["smart"] == 65536, "an answer clears it"
    reset()


def tm1_a_connection_failure_cools_with_cause_connection():
    """TM-1 / T-45: a refused connection is a 502 with the served headers and a `connection`
    cooldown, which neither sets nor clears the mark."""
    save(engines(a=(A, 32768), b=(B, 32768)).replace(A.base, st.closed_url()),
         st.ref("a"), st.ref("b"))
    code, headers, answer = st.post(URL, "ordered")
    assert code == 502 and served(headers)[0] == "a", (code, answer)
    settled()
    assert bal._cooling_cause("a") == "connection", bal._down_cause
    assert not rows()["a"]["model_unavailable"], rows()
    code, headers, _ = st.post(URL, "ordered")
    assert code == 200 and served(headers)[0] == "b", (code, dict(headers))
    reset()


def rt4_a_single_engine_scope_relays_the_engines_400():
    """RT-4 / FR-6: a pin (engine-c), and an `ordered` whose scope holds one entry, have no
    other engine to land on: LM Studio's 400 is relayed as before and nothing cools down."""
    save(engines(a=(A, 32768), b=(B, 32768), c=(C, 32768)), st.ref("a"), st.ref("b"),
         st.ref("c"))
    C.errors = [(400, st.MODEL_NOT_FOUND)]
    code, headers, answer = st.post(URL, "engine-c")
    assert code == 400 and "model_not_found" in message(answer), (code, answer)
    settled()
    assert served(headers) == ("c", "0") and rows()["c"]["healthy"] is True
    save(None, st.ref("a"), st.ref("b", enabled=False), version=2)
    A.errors = [(400, st.MODEL_NOT_FOUND)]
    code, headers, answer = st.post(URL, "ordered")
    assert code == 400 and "model_not_found" in message(answer), (code, answer)
    settled()
    assert rows()["a"]["healthy"] is True and bal._cooling_cause("a") is None
    reset()


def rt7_saved_names_and_a_disabled_link_entry():
    """RT-7 / FR-5 / FR-16: a saved list with a non-legacy discovered name first, `local`
    second and `remote` (an LM Link entry) disabled: `balanced` and a body with no model are
    served by an enabled entry, `remote` and `remote-fast` get a 400 naming Settings, and the
    disabled entry's engine is never sent anything."""
    save(engines(local=(A, 32768), remote=(B, 32768)),
         st.discovered("peer", "peer-model", C.base), st.ref("local", location="local"),
         st.ref("remote", enabled=False, location="link:9f3a"))
    for model in ("balanced", None, "ordered", "balanced-rr"):
        code, headers, _ = st.post(URL, model)
        assert code == 200 and served(headers) == ("peer", "0"), (model, code)
    for model in ("remote", "remote-fast"):
        code, _h, answer = st.post(URL, model)
        assert code == 400 and "disabled in IgorLM Settings" in message(answer), answer
        assert "remote" in message(answer)
    code, headers, _ = st.post(URL, "local")
    assert code == 200 and served(headers)[0] == "local"
    assert not B.seen, "the disabled entry is never admitted"
    assert [d["name"] for d in st.get(URL, "/status")["disabled"]] == ["remote"]
    reset()


# ---- TM-2 --------------------------------------------------------------------------------------
def tm2_a_save_lands_while_requests_are_in_flight_and_queued():
    """TM-2 / FR-8 / FR-16 / EC-11 / EC-12 (restated around the ack, D7): s and p are busy
    (slow), a request on `ordered` and one pinned to engine-s are queued; the save disables s,
    enables r first and changes the spread. Once the ack returns: the queued `ordered` request
    is admitted to r at once (the reload's wake-up is the only trigger), with the NEW spec's
    rank and policy headers; the queued engine-s request gets 400 "policy removed" (never 413);
    the in-flight request on s completes and releases cleanly; every later request avoids s."""
    save(engines(s=(A, 32768), p=(B, 32768), r=(C, 32768)), st.ref("s"), st.ref("p"),
         st.ref("r", enabled=False))
    A.delay = B.delay = 3.0
    threads, out = in_threads(lambda: st.post(URL, "ordered"), lambda: st.post(URL, "ordered"),
                              lambda: st.post(URL, "ordered"), lambda: st.post(URL, "engine-s"))
    # The queued request started waiting ~0.3 s in and re-checks on its own every 1.0 s; the
    # save lands mid-way between two of those (~1.8 s), so only the reload's notify_all can
    # admit it within 0.3 s of the acknowledgement.
    time.sleep(1.2)
    assert out[2] is None and out[3] is None, "both must be queued at save time"
    FILES.write_models(st.selection(st.ref("r"), st.ref("p"), st.ref("s", enabled=False),
                                    spread="least-busy", version=2))
    code, ack = st.admin_reload(URL)
    t_ack = time.monotonic()
    assert code == 200 and ack["selection_version"] == 2, ack
    threads[2].join(5)
    threads[3].join(5)
    woke = time.monotonic() - t_ack
    code, headers, _ = out[2]
    assert code == 200 and served(headers) == ("r", "0"), (code, dict(headers))
    assert headers.get("X-Balancer-Policy") == "least-busy", "the new spec's route"
    assert woke < 0.3, f"the queued request waited {woke:.2f}s after the ack"
    code, _h, answer = out[3]
    assert code == 400 and "policy removed" in message(answer), (code, answer)
    for t in threads[:2]:
        t.join(10)
    assert [(c, served(h)[0]) for c, h, _b in out[:2]] == [(200, "s"), (200, "p")], out[:2]
    settled()
    assert bal._inflight["s"] == 0 and bal._inflight_tokens["s"] == 0, "released by name"
    A.delay = B.delay = 0.0
    for _ in range(4):
        code, headers, _ = st.post(URL, "ordered")
        assert code == 200 and served(headers)[0] != "s", dict(headers)
    assert len(A.seen) == 1, "s served only the request admitted before the save"
    reset()


def tm2_the_first_admission_to_a_new_identity_uses_its_live_budget():
    """TM-2 / FR-7: two clients keep sending a ~20K-token request on `ordered` while a save
    replaces the list with one new identity n, configured 65,536 but loaded at 8,192. The
    reload probes n before the rebind, so no request is ever admitted to n (it fits only the
    configured budget): every answer after the ack is today's 413."""
    toml = engines(p=(B, 32768), n=(D, 65536))
    save(toml, st.ref("p"))
    D.models = {"n-model": 8192}
    stop, results = threading.Event(), []

    def client():
        while not stop.is_set():
            sent = time.monotonic()
            code, _h, _b = st.post(URL, "ordered", messages=[
                {"role": "user", "content": chars_for(20_000)}])
            results.append((sent, code))

    clients = [threading.Thread(target=client) for _ in range(2)]
    for t in clients:
        t.start()
    time.sleep(0.2)
    FILES.write_models(st.selection(st.ref("n"), version=2))
    code, ack = st.admin_reload(URL)
    t_ack = time.monotonic()
    time.sleep(0.5)
    stop.set()
    for t in clients:
        t.join(10)
    assert code == 200, ack
    after = [c for t, c in results if t > t_ack]          # sent after the ack
    assert after and set(after) == {413}, results
    assert not D.seen, "nothing was admitted to n against its configured budget"
    r = rows()["n"]
    assert r["context_budget"] == 8192 and r["budget_source"] == "live", r
    reset()


# ---- T-32 --------------------------------------------------------------------------------------
def t32_admission_never_stats_or_reads_the_selection():
    """T-32 / NFR-3: over 100 admit/release cycles nothing on the admission path stats, opens
    or parses a file (profiled: no os.stat/open call), and a models.json replaced by garbage
    in the meantime changes nothing until a reload is called."""
    save(engines(a=(A, 32768), b=(B, 32768)), st.ref("a"), st.ref("b"))
    with open(FILES.models, "w") as f:
        f.write("{ not json")
    calls = []
    watched = {os.stat, os.lstat, open, os.open}

    def profile(_frame, event, arg):
        if event == "c_call" and arg in watched:
            calls.append(arg)

    sys.setprofile(profile)
    try:
        for _ in range(100):
            b, spec = bal.admit("ordered", 100, {"messages": st.MESSAGES}, timeout=0)
            bal.release(b, need_tokens=100)
    finally:
        sys.setprofile(None)
    assert not calls, calls
    assert b["name"] == "a" and spec["order"] == ["a", "b"], (b, spec)
    reset()


def t32_after_the_ack_the_next_admit_uses_the_new_tables():
    """T-32 / FR-8: the very next admit after the ack resolves against the saved list."""
    save(engines(a=(A, 32768), b=(B, 32768)), st.ref("a"), st.ref("b"))
    save(None, st.ref("b"), st.ref("a"), version=2)
    b, spec = bal.admit("ordered", 100, {"messages": st.MESSAGES}, timeout=0)
    assert b["name"] == "b" and spec["order"] == ["b", "a"], (b, spec)
    bal.release(b, need_tokens=100)
    reset()


def t32_a_waiter_is_woken_and_re_resolved_before_choosing():
    """T-32 / EC-12 / H2-2: a waiter blocked in admit when the reload lands is woken by it and
    re-resolves `ordered` before choosing: it never takes the entry the save disabled, even
    though that entry frees right after."""
    save(engines(a=(A, 32768), b=(B, 32768)), st.ref("a"), st.ref("b", enabled=False))
    held, _ = bal.admit("ordered", 100, {"messages": st.MESSAGES}, timeout=0)
    out = []
    waiter = threading.Thread(target=lambda: out.append(
        bal.admit("ordered", 100, {"messages": st.MESSAGES}, timeout=5)))
    waiter.start()
    time.sleep(0.3)
    FILES.write_models(st.selection(st.ref("b"), st.ref("a", enabled=False), version=2))
    t0 = time.monotonic()
    st.admin_reload(URL)
    waiter.join(5)
    bal.release(held, need_tokens=100)
    (b, spec), = out
    assert b["name"] == "b" and spec["order"] == ["b"], (b, spec)
    assert time.monotonic() - t0 < 0.6
    bal.release(b, need_tokens=100)
    reset()


def t32_two_concurrent_reloads_both_ack_and_the_later_carries_the_later_version():
    """T-32 / D5: reloads run one at a time and each reads the latest file."""
    save(engines(a=(A, 32768), b=(B, 32768)), st.ref("a"), st.ref("b"))
    acks = []
    FILES.write_models(st.selection(st.ref("a"), st.ref("b"), version=5))
    t1 = threading.Thread(target=lambda: acks.append(st.admin_reload(URL)))
    t1.start()
    FILES.write_models(st.selection(st.ref("b"), st.ref("a"), version=6))
    t2 = threading.Thread(target=lambda: acks.append(st.admin_reload(URL)))
    t2.start()
    t1.join(10)
    t2.join(10)
    assert [c for c, _a in acks] == [200, 200], acks
    gens = sorted((a["generation"], a["selection_version"]) for _c, a in acks)
    assert gens[0][0] < gens[1][0] and gens[1][1] == 6, gens
    assert st.get(URL, "/status")["selection_version"] == 6
    reset()


def t32_the_refusal_path_reloads_once_and_a_known_id_is_never_delayed():
    """T-32 / H2-3: with models.json written and no reload called, a request for `ordered`
    (unknown to the migrated tables) runs one stat-and-reload and is served; afterwards, with
    the file rewritten again, a request for a known id is served by the current tables and
    triggers no reload."""
    reset()
    FILES.write_toml(engines(a=(A, 32768), b=(B, 32768)))
    FILES.remove_models()
    assert st.admin_reload(URL)[1]["selection_source"] == "migrated"
    gen = st.get(URL, "/status")["generation"]
    FILES.write_models(st.selection(st.ref("b"), st.ref("a"), version=3))
    code, headers, _ = st.post(URL, "ordered")
    assert code == 200 and served(headers) == ("b", "0"), (code, dict(headers))
    status = st.get(URL, "/status")
    assert status["generation"] == gen + 1 and status["selection_version"] == 3, status
    FILES.write_models(st.selection(st.ref("a"), st.ref("b"), version=4))
    code, headers, _ = st.post(URL, "balanced")
    assert code == 200 and served(headers)[0] == "b", "served by the tables it has"
    assert st.get(URL, "/status")["generation"] == gen + 1, "a known id never reloads"
    reset()


def t32_disable_wins_while_backends_toml_is_broken():
    """T-32 / FR-16 / round 3 F7: with backends.toml invalid, a reload that disables entries
    removes them, keeps the rest and acknowledges `degraded`; a save then that disables the
    last live entry and enables a new one X leaves `ordered` empty, and a request for it gets
    a 400 naming backends.toml (no ValueError, no dropped connection); X is never admitted."""
    save(engines(a=(A, 32768), b=(B, 32768), c=(C, 32768)), st.ref("a"), st.ref("b"),
         st.ref("c"))
    good = open(FILES.toml).read()
    FILES.write_toml("[engine.a\nnot toml")
    ack = save(None, st.ref("a"), st.ref("b", enabled=False), st.ref("c", enabled=False),
               version=2)
    assert "degraded" in ack and ack["selection_version"] == 2, ack
    assert list(rows()) == ["a"]
    code, headers, _ = st.post(URL, "ordered")
    assert code == 200 and served(headers)[0] == "a"
    ack = save(None, st.discovered("x", "x-model", D.base), st.ref("a", enabled=False),
               st.ref("b", enabled=False), st.ref("c", enabled=False), version=3)
    assert "degraded" in ack, ack
    code, _h, answer = st.post(URL, "ordered")
    assert code == 400 and "backends.toml" in message(answer), (code, answer)
    assert "igorlmctl reload" in message(answer)
    assert not D.seen and rows() == {}
    FILES.write_toml(good)
    ack = save(None, st.ref("a"), st.ref("b"), version=4)
    assert "degraded" not in ack and list(rows()) == ["a", "b"], ack
    reset()


def t32_admin_reload_is_loopback_only():
    """T-32 / D5: a non-loopback Host is refused before anything reloads; loopback names
    with any port are accepted."""
    save(engines(a=(A, 32768), b=(B, 32768)), st.ref("a"), st.ref("b"))
    gen = st.get(URL, "/status")["generation"]
    code, _ = st.admin_reload(URL, host="evil.example:1235")
    assert code == 403 and st.get(URL, "/status")["generation"] == gen
    for host in ("localhost:9", "127.0.0.1", "[::1]:1235"):
        code, ack = st.admin_reload(URL, host=host)
        assert code == 200 and "generation" in ack, (host, code, ack)
    reset()


def t32_status_never_mixes_generations_across_50_reloads():
    """T-32 / round 3 F5: /status polled from two threads across 50 reloads that add and remove
    names never fails and never publishes an input_budget that disagrees with its own rows
    (every engine is healthy and fast-capable, so both kinds equal the rank-0 row's budget)."""
    toml = engines(a=(A, 65536), b=(B, 32768), c=(C, 16384))
    lists = ([st.ref("a"), st.ref("b")], [st.ref("c"), st.ref("a")], [st.ref("b")],
             [st.ref("c"), st.ref("b", enabled=False), st.ref("a")])
    save(toml, *lists[0])
    stop, bad, seen = threading.Event(), [], [0]

    def poll():
        while not stop.is_set():
            try:
                p = st.get(URL, "/status")
                top = p["backends"][0]["context_budget"]
                if p["input_budget"] != {"smart": top, "fast": top}:
                    bad.append(p)
                seen[0] += 1
            except Exception as e:                                   # any failure is a finding
                bad.append(repr(e))

    pollers = [threading.Thread(target=poll) for _ in range(2)]
    for t in pollers:
        t.start()
    for i in range(50):
        FILES.write_models(st.selection(*lists[i % len(lists)], version=10 + i))
        assert st.admin_reload(URL)[0] == 200
    stop.set()
    for t in pollers:
        t.join(10)
    assert not bad and seen[0] > 50, (bad[:3], seen)
    reset()


# ---- T-43: the refittable overflow refusal (D6) ------------------------------------------------
BIG, SMALL = 131072, 32768
SMALL_CTX = int(SMALL * bal.BUDGET_SAFETY)


def big_small(*cooling):
    """Saved [big, small] fill-first; each (name, cause) in `cooling`, in rank order, is
    admitted for real (`ordered` takes the first healthy entry) and released as failed."""
    save(engines(big=(A, BIG), small=(B, SMALL)), st.ref("big"), st.ref("small"))
    for n, cause in cooling:
        b, _ = bal.admit("ordered", 0, {"messages": st.MESSAGES}, timeout=0)
        assert b["name"] == n, (b, n)
        bal.release(b, failed=True, cause=cause)
    return {n: rows()[n]["healthy"] for n in ("big", "small")}


def digest_request(fed_chars, system="You answer from the input below. " * 20, max_tokens=2000):
    """A typical digest attempt: a fixed system/question part and a shrinkable input."""
    return [{"role": "system", "content": system},
            {"role": "user", "content": "INPUT:\n" + "y" * fed_chars}], max_tokens


def t43_a_model_cooled_top_entry_is_refused_refittably_and_the_refit_is_admitted():
    """T-43 / D6 / EC-24: big cooled for `model` by a real model_not_found, a prompt only big
    could hold, the opt-in header: a 400 in llama.cpp's overflow shape that parse_overflow
    reads, with n_prompt the balancer's estimate and n_ctx small's budget x BUDGET_SAFETY;
    refit_chars over those counts gives a budget the balancer then admits (to small)."""
    save(engines(big=(A, BIG), small=(B, SMALL)), st.ref("big"), st.ref("small"))
    A.errors = [(400, st.MODEL_NOT_FOUND)]
    assert st.post(URL, "ordered", headers=REFIT)[0] == 502
    settled()
    messages, max_tokens = digest_request(int(40_000 * 4.2))
    code, _h, answer = st.post(URL, "ordered", messages=messages, max_tokens=max_tokens,
                               headers=REFIT)
    est = bal.estimate_tokens({"messages": messages})
    assert code == 400, (code, answer)
    counts = context_fit.parse_overflow(json.dumps(answer))
    assert counts == (est, SMALL_CTX), (counts, est, SMALL_CTX, answer)
    assert answer["error"]["n_prompt_tokens"] == est and answer["error"]["n_ctx"] == SMALL_CTX
    fixed = len(messages[0]["content"]) + len("INPUT:\n")
    fed = len(messages[1]["content"]) - len("INPUT:\n")
    keep = context_fit.refit_chars(fixed + fed, fixed, fed, *counts, max_tokens, MARGIN)
    assert keep is not None, counts
    refit, _ = digest_request(keep, max_tokens=max_tokens)
    code, headers, _ = st.post(URL, "ordered", messages=refit, max_tokens=max_tokens,
                               headers=REFIT)
    assert code == 200 and served(headers) == ("small", "1"), (code, dict(headers))
    assert not A.seen[1:], "big is never sent the refused or the refit request"
    reset()


def t43_max_tokens_can_decide_the_fit():
    """T-43 / round 3 F10: estimate 20K + max_tokens 18K = 38K > 0.85 x 32K: the refusal (not
    the all-cooling 503), n_prompt the estimate WITHOUT max_tokens, and the refit with the
    same max_tokens lands under what admission accepts."""
    assert big_small(("big", "model")) == {"big": False, "small": True}
    messages, max_tokens = digest_request(int(20_000 * 4.2), max_tokens=18_000)
    code, _h, answer = st.post(URL, "ordered", messages=messages, max_tokens=max_tokens,
                               headers=REFIT)
    est = bal.estimate_tokens({"messages": messages})
    assert code == 400 and context_fit.parse_overflow(json.dumps(answer)) == (est, SMALL_CTX), \
        (code, answer)
    fixed = len(messages[0]["content"]) + len("INPUT:\n")
    fed = len(messages[1]["content"]) - len("INPUT:\n")
    keep = context_fit.refit_chars(fixed + fed, fixed, fed, est, SMALL_CTX, max_tokens, MARGIN)
    refit, _ = digest_request(keep, max_tokens=max_tokens)
    code, headers, _ = st.post(URL, "ordered", messages=refit, max_tokens=max_tokens,
                               headers=REFIT)
    assert code == 200 and served(headers)[0] == "small", (code, keep)
    reset()


def t43_no_entry_can_hold_it_is_refused_refittably_only_with_the_header():
    """T-43 / D9(a): a prompt no entry could ever hold gets the refittable 400 when opted in,
    today's 413 without the header (Kilo)."""
    big_small()
    messages, _ = digest_request(int(200_000 * 4.2))
    code, _h, answer = st.post(URL, "ordered", messages=messages, headers=REFIT)
    assert code == 400 and context_fit.parse_overflow(json.dumps(answer)), (code, answer)
    assert context_fit.parse_overflow(json.dumps(answer))[1] == int(BIG * bal.BUDGET_SAFETY)
    code, _h, answer = st.post(URL, "ordered", messages=messages)
    assert code == 413 and "exceeds every backend" in message(answer), (code, answer)
    reset()


def t43_every_other_case_keeps_todays_answer():
    """T-43: no header -> today's all-cooling 503; big cooling for `connection` -> 503 (wait,
    heal); both cooling for `model` while the prompt fits the first candidate's configured
    budget -> 503 (the phantom-413 rule); the migrated view with the header -> 413 / 503."""
    messages, _ = digest_request(int(40_000 * 4.2))
    big_small(("big", "model"))
    assert st.post(URL, "ordered", messages=messages)[0] == 503
    big_small(("big", "connection"))
    assert st.post(URL, "ordered", messages=messages, headers=REFIT)[0] == 503
    big_small(("big", "model"), ("small", "model"))
    assert st.post(URL, "ordered", messages=messages, headers=REFIT)[0] == 503
    reset()
    FILES.write_toml(engines(big=(A, BIG), small=(B, SMALL)))
    FILES.remove_models()
    assert st.admin_reload(URL)[1]["selection_source"] == "migrated"
    huge, _ = digest_request(int(200_000 * 4.2))
    assert st.post(URL, None, messages=huge, headers=REFIT)[0] == 413
    b, _ = bal.admit("balanced", 0, {"messages": st.MESSAGES}, timeout=0)
    bal.release(b, failed=True, cause="model")
    code, _h, answer = st.post(URL, None, messages=messages, headers=REFIT)
    assert code == 503, (code, answer)
    reset()


TESTS = [tm1_requests_overflow_down_the_list_with_their_rank,
         tm1_an_unavailable_model_cools_with_cause_model_and_sets_the_mark,
         tm1_a_connection_failure_cools_with_cause_connection,
         rt4_a_single_engine_scope_relays_the_engines_400,
         rt7_saved_names_and_a_disabled_link_entry,
         tm2_a_save_lands_while_requests_are_in_flight_and_queued,
         tm2_the_first_admission_to_a_new_identity_uses_its_live_budget,
         t32_admission_never_stats_or_reads_the_selection,
         t32_after_the_ack_the_next_admit_uses_the_new_tables,
         t32_a_waiter_is_woken_and_re_resolved_before_choosing,
         t32_two_concurrent_reloads_both_ack_and_the_later_carries_the_later_version,
         t32_the_refusal_path_reloads_once_and_a_known_id_is_never_delayed,
         t32_disable_wins_while_backends_toml_is_broken,
         t32_admin_reload_is_loopback_only,
         t32_status_never_mixes_generations_across_50_reloads,
         t43_a_model_cooled_top_entry_is_refused_refittably_and_the_refit_is_admitted,
         t43_max_tokens_can_decide_the_fit,
         t43_no_entry_can_hold_it_is_refused_refittably_only_with_the_header,
         t43_every_other_case_keeps_todays_answer]

if __name__ == "__main__":
    st.run(TESTS, cleanup=[SERVER.shutdown] + [e.stop for e in (A, B, C, D)])
