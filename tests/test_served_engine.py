#!/usr/bin/env python3
"""Tests for the server's side of feature_fast_overflow_remote.

When local is busy the balancer now sends a fast call to the remote engine, which reasons
unless the balancer appends an empty think block as an assistant prefill. The server cannot
see the route before it sends, so it learns it afterwards, from the balancer's response
headers. Pinned:

  * T-16: the served facts (X-Balancer-Backend, X-Balancer-Suppression and
    usage.completion_tokens_details.reasoning_tokens, the key path IT-03 found) are read
    from real HTTP headers; no balancer header means no facts (EC-11, the vision path),
  * T-17: a call's completions accumulate: `engine` distinct and `+`-joined in first-served
    order, `reasoning_tokens` summed, and the row with every fact still fits 2 KB (FR-6),
  * T-18: the FR-9 retry budget: answer + THINK_BUDGET only when a prefill engine reasoned,
  * T-19: a leading think block is stripped from a fast answer (FR-8),
  * T-21: doctor's engines line names each engine's fast method and warns only about an
    engine with none, falling back to suppresses_reasoning for an older balancer (FR-7),
  * TM-02: the wiring end to end through `digest`: the served facts reach the one ledger row,
    FR-9's retry is sent with the bigger budget and announced, a refit spanning two engines
    records both, and a failure row still names the engine (FR-6, FR-9, EC-10, EC-12),
  * the post-#19 cleanup (2026-10-15): RT-09 (double-free) pins _note_served's edges; RTM-10
    and RTM-11, through TM-02, pin the smart-to-fast empty-answer retry and its note, and a
    retry that is empty too.

MOCKING (RULE 5): TM-02 only, APPROVED by the user on 2026-10-14 (the plan's "User decisions
(2026-10-14)", D-6): a scripted local HTTP endpoint (stdlib http.server on 127.0.0.1, an
ephemeral port) of test_context_overflow.py's StandIn shape, in place of the balancer, LM
Studio and the model. It answers each chat request from a script of (status, reply, headers)
and sends X-Balancer-Backend / X-Balancer-Suppression as the real balancer does. RTM-10 and
RTM-11 drive the same stand-in, unchanged. feature_performance_report re-approved TM-02 on
2026-10-19 (its "User decisions (2026-10-19)") for tm02f, the routing mode on the row (D-4,
FR-17), through the same stand-in. No other double: the T-* tests and RT-09 use real
http.client headers, real reply dicts, the real _tracked/_Call and the real ledger code.
IGORLM_BALANCER and IGORLM_LMSTUDIO name the stand-in, IGORLM_LMS and
IGORLM_BALANCER_UNIT name things that do not exist, the mode file and the ledger are temp
paths: nothing here can reach the live stack.

Run: .venv/bin/python tests/test_served_engine.py
"""
import contextlib
import http.client
import http.server
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PREFILL_REMOTE_CONFIG = """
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
STAND_IN_CTX = 8192
STAND_IN_CPT = 2.0
FOOTER = re.compile(r"\[ms:([0-9a-f]{12})\]")


def served(engine, suppression=None):
    """The headers the balancer sends with a completion it admitted (Task 3.3)."""
    h = {"X-Balancer-Backend": engine}
    if suppression is not None:
        h["X-Balancer-Suppression"] = suppression
    return h


def completion(content, reasoning="", reasoning_tokens=0, finish="stop"):
    return {"choices": [{"message": {"role": "assistant", "content": content,
                                     "reasoning_content": reasoning},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 9 + reasoning_tokens,
                      "total_tokens": 59 + reasoning_tokens,
                      "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}}


def overflow(body):
    """The balancer's relay of the engine's overflow 400 for this request (PR #17's E2)."""
    chars = sum(len(m["content"]) for m in body["messages"] if isinstance(m.get("content"), str))
    n = math.ceil(chars / STAND_IN_CPT)
    engine = ('{"error":{"code":400,"message":"request (%d tokens) exceeds the available '
              'context size (%d tokens), try increasing it","type":"exceed_context_size_error",'
              '"n_prompt_tokens":%d,"n_ctx":%d}}' % (n, STAND_IN_CTX, n, STAND_IN_CTX))
    return {"error": {"message": "Engine protocol predict request returned 400: " + engine,
                      "backend": "remote"}}


class ScriptedBalancer:
    """TM-02 (APPROVED by the user 2026-10-14): a scripted local HTTP endpoint in place of
    the balancer + LM Studio + model. Each chat request takes the next script entry, a
    (status, reply, headers) tuple or a callable of the request body returning one; it records
    every request body. An exhausted script answers 500, never 502/503, and it never refuses a
    connection, so the server's stack healer has no reason to run."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def reset(self, script=()):
        with self.lock:
            self.script, self.requests = list(script), []

    @property
    def base(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def answer(self, body):
        with self.lock:
            self.requests.append(body)
            step = self.script.pop(0) if self.script else (
                500, {"error": {"message": "stand-in: script exhausted"}}, {})
        return step(body) if callable(step) else step

    def _handler(self):
        stand_in = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, obj, headers=None):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.rstrip("/") == "/status":
                    return self._send(200, {"backends": [
                        {"name": n, "context_budget": STAND_IN_CTX, "limit": 1, "healthy": True}
                        for n in ("local", "remote")]})
                self._send(400, {"error": {"message": f"stand-in: no GET {self.path}"}})

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path.rstrip("/") != "/v1/chat/completions":
                    return self._send(400, {"error": {"message": f"stand-in: no {self.path}"}})
                self._send(*stand_in.answer(json.loads(raw)))

        return Handler


STAND_IN = ScriptedBalancer()
SAFE = tempfile.mkdtemp(prefix="igorlm-served-engine-test-")
with open(os.path.join(SAFE, "backends.toml"), "w") as _f:
    _f.write(PREFILL_REMOTE_CONFIG)
os.environ.update({
    "IGORLM_BACKENDS": os.path.join(SAFE, "backends.toml"),
    "IGORLM_MAX_INPUT_TOKENS": "100000",
    "IGORLM_BALANCER": STAND_IN.base + "/v1",
    "IGORLM_LMSTUDIO": STAND_IN.base + "/v1",
    "IGORLM_LMS": os.path.join(SAFE, "no-lms"),
    "IGORLM_BALANCER_UNIT": "igorlm-test-no-such-unit.service",
    "IGORLM_MODE_FILE": os.path.join(SAFE, "mode"),
    "IGORLM_EVIDENCE_HOLDOUT": "0",
})
os.environ.pop("IGORLM_MODE", None)
from igorlm import backends  # noqa: E402
from igorlm import server  # noqa: E402

server.LEDGER_DIR, server.LEDGER = SAFE, os.path.join(SAFE, "ledger.jsonl")


@contextlib.contextmanager
def isolated(script=()):
    """A temp ledger; the stand-in loaded with `script`."""
    saved = (server.LEDGER_DIR, server.LEDGER)
    with tempfile.TemporaryDirectory() as d:
        server.LEDGER_DIR, server.LEDGER = d, os.path.join(d, "ledger.jsonl")
        STAND_IN.reset(script)
        try:
            yield d
        finally:
            server.LEDGER_DIR, server.LEDGER = saved


def rows(d):
    path = os.path.join(d, "ledger.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def http_headers(text):
    """A real http.client.HTTPMessage, as urllib hands one to _post_json."""
    return http.client.parse_headers(io.BytesIO(text.encode() + b"\r\n"))


# ---- T-16: the served facts, from real headers -------------------------------------------
def t16_served_facts_come_from_the_balancer_headers_and_usage():
    h = http_headers("X-Balancer-Backend: remote\r\nX-Balancer-Suppression: assistant-prefill\r\n")
    facts = server._served_facts(h, completion("ok", reasoning_tokens=7))
    assert facts == {"engine": "remote", "suppression": "assistant-prefill",
                     "reasoning_tokens": 7}, facts
    # EC-12: an older balancer sends only X-Balancer-Backend. The engine is still known;
    # no suppression is, so FR-9 can never fire.
    old = server._served_facts(http_headers("X-Balancer-Backend: local\r\n"), completion("ok"))
    assert old == {"engine": "local", "suppression": None, "reasoning_tokens": 0}, old
    # An error reply has no usage: the engine without a count.
    err = server._served_facts(h, None)
    assert err == {"engine": "remote", "suppression": "assistant-prefill",
                   "reasoning_tokens": None}, err
    # EC-11: the vision path talks to LM Studio directly; no balancer header, no facts.
    assert server._served_facts(http_headers("Content-Type: application/json\r\n"),
                                completion("a cat", reasoning_tokens=3)) == {}
    assert server._served_facts(None, completion("ok")) == {}
    # The row stays bounded whatever a balancer sends: a name is clipped.
    long = server._served_facts(http_headers("X-Balancer-Backend: " + "n" * 500 + "\r\n"),
                                completion("ok"))
    assert long["engine"] == "n" * server.ROW_ENGINE_CHARS, long
    # A usage that is not a dict never costs the answer (bookkeeping must not raise).
    assert server._served_facts(h, {"usage": "odd"})["reasoning_tokens"] is None
    assert server._served_facts(h, {"usage": {"completion_tokens_details": "odd"}}) == \
        {"engine": "remote", "suppression": "assistant-prefill", "reasoning_tokens": None}


# ---- T-17: one call, several completions --------------------------------------------------
def t17_completions_accumulate_into_one_rows_facts():
    @server._tracked
    def two(question: str) -> str:
        server._note_served({"engine": "local", "suppression": "reasoning-effort",
                             "reasoning_tokens": 0})
        server._note_served({"engine": "remote", "suppression": "assistant-prefill",
                             "reasoning_tokens": 5})
        server._note_served({"engine": "local", "suppression": "reasoning-effort",
                             "reasoning_tokens": None})
        server._ledger("digest", 100, {}, 10, 1)
        return "ok"

    @server._tracked
    def same(question: str) -> str:
        for _ in range(3):
            server._note_served({"engine": "local", "suppression": "reasoning-effort",
                                 "reasoning_tokens": 0})
        server._ledger("digest", 100, {}, 10, 1)
        return "ok"

    @server._tracked
    def worst(paths: list[str], question: str, max_answer_tokens: int = 2000) -> str:
        server._call_facts(overflow_tokens=999_999_999, overflow_ctx=999_999_999,
                           refit_chars=server.ROW_INT_MAX - 1, hits_partial=True,
                           raw_path="/" + "r" * 300, nlines=10 ** 9, hits_total=10 ** 9,
                           hit_files=10 ** 9, finish_reason="length")
        for n in ("local", "remote", "x" * 500, "y" * 500, "z" * 500, "w"):
            server._note_served({"engine": n, "suppression": "assistant-prefill",
                                 "reasoning_tokens": 10 ** 9})
        return server._err(ValueError("é" * 600), tool="digest")

    with isolated() as d:
        two(question="q")
        same(question="q")
        worst(paths=["/" + "p" * 300 for _ in range(12)], question="q" * 5000)
        r = rows(d)
        assert (r[0]["engine"], r[0]["reasoning_tokens"]) == ("local+remote", 5), r[0]
        assert (r[1]["engine"], r[1]["reasoning_tokens"]) == ("local", 0), r[1]
        with open(os.path.join(d, "ledger.jsonl")) as f:
            last = f.read().splitlines()[-1]
        assert len(last.encode()) <= server.LEDGER_ROW_MAX_BYTES, len(last.encode())
        engine = json.loads(last)["engine"]
        assert engine.startswith("local+remote+"), engine
        assert engine.count("+") == server.ROW_ENGINES - 1, "at most ROW_ENGINES names"
        assert len(engine) <= server.ROW_ENGINES * (server.ROW_ENGINE_CHARS + 1) - 1, engine


# ---- T-18: the FR-9 retry budget ----------------------------------------------------------
def t18_only_a_prefill_engine_that_reasoned_gets_the_think_budget():
    """FR-9: (retry max_tokens, note). The reasoning count is the reply's reasoning chars,
    else the balancer's reported reasoning_tokens; only a prefill engine that reasoned gets
    the think budget, and only then is there a note naming the engine."""
    tb = server.THINK_BUDGET
    for suppression, chars, tokens, want in (("assistant-prefill", 40, None, 1500 + tb),
                                             ("assistant-prefill", 0, 12, 1500 + tb),
                                             ("assistant-prefill", 0, 0, 1500),
                                             ("reasoning-effort", 40, 40, 1500),
                                             ("none", 40, 40, 1500),
                                             (None, 40, 40, 1500)):
        served = {"engine": "remote", "suppression": suppression, "reasoning_tokens": tokens}
        n, note = server._empty_retry(1500, served, chars, "finish=length")
        assert n == want, (suppression, chars, tokens, n, want)
        if n == 1500:
            assert note == "", note
        else:
            assert note.startswith("⚠ engine remote reasoned despite its assistant-prefill "
                                   "suppression (finish=length)"), note
    assert server._empty_retry(1500, {}, 40, "d") == (1500, ""), "an old balancer: no facts"


# ---- T-19: a leading think block never reaches the answer ---------------------------------
def t19_unpack_reply_strips_a_leading_think_block():
    for content, want in (("<think>\n\n</think>\n\nOK", "OK"), ("  OK \n", "OK"),
                          ("<think>unterminated", ""), (None, ""),
                          ("Say <think> literally", "Say <think> literally")):
        d = completion(content, reasoning="r" * 4)
        text, usage, finish, reasoning = server._unpack_reply(d)
        assert text == want, (content, text)
        assert (finish, reasoning, usage["prompt_tokens"]) == ("stop", 4, 50)


# ---- T-21: doctor's engines line and warning -----------------------------------------------
def t21_doctor_names_each_fast_method_and_warns_only_without_one():
    engines = backends.load(os.environ["IGORLM_BACKENDS"])
    line = server._doctor_engines(engines)
    assert line == ("engines    : local (test-local-model, ctx=8,192, fast: reasoning-effort), "
                    "remote (peer-test-model, ctx=8,192, fast: assistant-prefill)"), line
    none = [dict(engines[0], suppresses_reasoning=False)]
    assert "fast: none" in server._doctor_engines(none)
    status = [{"name": "local", "suppresses_reasoning": True, "fast_method": "reasoning-effort"},
              {"name": "remote", "suppresses_reasoning": False,
               "fast_method": "assistant-prefill"}]
    assert server._doctor_fast_warning(status) == ""
    status[1]["fast_method"] = None
    warn = server._doctor_fast_warning(status)
    assert "remote does not suppress reasoning" in warn and "local" not in warn, warn
    legacy = [{"name": "local", "suppresses_reasoning": True},
              {"name": "remote", "suppresses_reasoning": False}]
    assert "remote does not suppress reasoning" in server._doctor_fast_warning(legacy)
    assert server._doctor_fast_warning([{"name": "local"}]) == ""


# ---- TM-02: the wiring, through digest ----------------------------------------------------
def footer_id(out):
    m = FOOTER.fullmatch(out.splitlines()[-1])
    assert m, out[-200:]
    return m.group(1)


def the_server_never_sends_a_prefill():
    for body in STAND_IN.requests:
        assert body["messages"][-1]["role"] != "assistant", "the balancer applies the prefill"


def tm02a_the_row_names_the_engine_that_served():
    with isolated([(200, completion("See the file."), served("remote", "assistant-prefill"))]) as d:
        f = write(os.path.join(d, "a.txt"), "alpha\nbeta\n")
        out = server.digest(paths=[f], question="what?")
        cid = footer_id(out)
        assert "reasoned despite" not in out, out
        r = rows(d)
        assert len(r) == 1 and r[0]["call_id"] == cid, r
        assert (r[0]["engine"], r[0]["reasoning_tokens"], r[0]["model"]) == \
            ("remote", 0, "fast"), r[0]
        the_server_never_sends_a_prefill()


def tm02b_a_prefill_engine_that_reasoned_is_retried_with_the_think_budget():
    """FR-9: the empty answer came from an assistant-prefill engine that reasoned anyway, so
    the one retry may reason: answer + THINK_BUDGET, announced with a ⚠ line."""
    empty = completion("", reasoning="thinking " * 20, reasoning_tokens=40, finish="length")
    with isolated([(200, empty, served("remote", "assistant-prefill")),
                   (200, completion("Found it."), served("remote", "assistant-prefill"))]) as d:
        f = write(os.path.join(d, "a.txt"), "alpha\nbeta\n")
        out = server.digest(paths=[f], question="what?")
        sent = [b["max_tokens"] for b in STAND_IN.requests]
        assert sent == [2000, 2000 + server.THINK_BUDGET], sent
        assert "⚠ engine remote reasoned despite its assistant-prefill suppression" in out, out
        assert "Found it." in out
        r = rows(d)
        assert (r[0]["engine"], r[0]["reasoning_tokens"], r[0]["ok"]) == ("remote", 40, True), r[0]
        the_server_never_sends_a_prefill()


def tm02c_a_reasoning_effort_or_older_balancer_keeps_todays_retry():
    """FR-9 / EC-12: a reasoning-effort engine, or a balancer that sends no suppression
    header, retries exactly as before: the same budget, no note."""
    empty = completion("", reasoning="thinking", reasoning_tokens=40, finish="length")
    for headers in (served("local", "reasoning-effort"), served("local")):
        with isolated([(200, empty, headers), (200, completion("Found it."), headers)]) as d:
            f = write(os.path.join(d, "a.txt"), "alpha\nbeta\n")
            out = server.digest(paths=[f], question="what?")
            assert [b["max_tokens"] for b in STAND_IN.requests] == [2000, 2000], headers
            assert "reasoned despite" not in out and "Found it." in out, out
            assert rows(d)[0]["engine"] == "local", rows(d)


def tm02d_a_refit_across_two_engines_records_both():
    """EC-10: the overflow 400 came from remote, the refit was served by local."""
    with isolated([lambda b: (400, overflow(b), served("remote", "assistant-prefill")),
                   (200, completion("See row 3."), served("local", "reasoning-effort"))]) as d:
        big = write(os.path.join(d, "big.txt"), "".join(f"row {i} marker-{i:05d}\n"
                                                         for i in range(1, 3001)))
        out = server.digest(paths=[big], question="where?")
        assert len(STAND_IN.requests) == 2 and "INPUT TRUNCATED" in out, out[:300]
        row = rows(d)[0]
        assert (row["ok"], row["engine"], row["reasoning_tokens"]) == \
            (True, "remote+local", 0), row
        assert row["overflow_ctx"] == STAND_IN_CTX, row


def tm02e_a_failure_row_still_names_the_engine():
    """FR-6: the refit overflowed again; the failure row carries the admitted engine."""
    with isolated([lambda b: (400, overflow(b), served("remote", "assistant-prefill"))] * 2) as d:
        big = write(os.path.join(d, "big.txt"), "".join(f"row {i}\n" for i in range(5000)))
        out = server.digest(paths=[big], question="q")
        assert out.startswith("IGORLM ERROR: input too large"), out[:200]
        row = rows(d)[0]
        assert (row["ok"], row["kind"], row["engine"]) == (False, "ContextOverflow", "remote"), row
        assert "reasoning_tokens" not in row, "an error reply has no count to record"


# ---- post-#19 cleanup (2026-10-15): edges pinned before _note_served and _chat were split --
def rt09_note_served_edges():
    """RT-09: what T-17 leaves open. Outside a tracked call nothing is noted and nothing leaks
    into the next call; {} (no balancer header) adds nothing; facts without a reasoning count
    add the engine only; past ROW_ENGINES a new name is dropped but its count still sums, and
    a name already in the row is never repeated. Double-free, as T-17."""
    server._note_served({"engine": "stray", "suppression": None, "reasoning_tokens": 3})

    @server._tracked
    def nothing(question: str) -> str:
        server._note_served({})
        server._ledger("digest", 100, {}, 10, 1)
        return "ok"

    @server._tracked
    def uncounted(question: str) -> str:
        server._note_served({})
        server._note_served({"engine": "remote"})
        server._note_served({"engine": "local", "suppression": "reasoning-effort",
                             "reasoning_tokens": None})
        server._note_served({"engine": "remote", "suppression": None, "reasoning_tokens": None})
        server._ledger("digest", 100, {}, 10, 1)
        return "ok"

    @server._tracked
    def capped(question: str) -> str:
        for n in ("a", "b", "c", "d", "e", "b", "a"):
            server._note_served({"engine": n, "suppression": None, "reasoning_tokens": 1})
        server._ledger("digest", 100, {}, 10, 1)
        return "ok"

    with isolated() as d:
        nothing(question="q")
        uncounted(question="q")
        capped(question="q")
        r = rows(d)
        assert len(r) == 3, r
        assert "engine" not in r[0] and "reasoning_tokens" not in r[0], r[0]
        assert r[1]["engine"] == "remote+local" and "reasoning_tokens" not in r[1], r[1]
        assert (r[2]["engine"], r[2]["reasoning_tokens"]) == ("a+b+c+d", 7), r[2]


EMPTY_DIAG = "finish=length, completion_tokens=49, reasoning_chars=180"


def empty_reasoned():
    """An empty answer whose budget went on thinking: EMPTY_DIAG is its diagnostic."""
    return completion("", reasoning="thinking " * 20, reasoning_tokens=40, finish="length")


def rtm10_an_empty_smart_answer_is_retried_on_the_fast_twin_and_announced():
    """RTM-10 (TM-02, approved under D-6): _chat's other empty-answer retry, end to end. A
    reasoning policy that came back empty is retried once on the mode's fast policy with the
    plain budget, and the answer carries the WITHOUT-reasoning note word for word."""
    policy, fast, reasoning_on = server._resolve_policy("smart")
    assert reasoning_on and fast, (policy, fast, reasoning_on)
    with isolated([(200, empty_reasoned(), served("local", "none")),
                   (200, completion("Found it."), served("remote", "assistant-prefill"))]) as d:
        f = write(os.path.join(d, "a.txt"), "alpha\nbeta\n")
        out = server.digest(paths=[f], question="what?", model="smart")
        sent = [(b["model"], b["max_tokens"]) for b in STAND_IN.requests]
        assert sent == [(policy, 2000 + server.THINK_BUDGET), (fast, 2000)], sent
        assert (f"⚠ answered WITHOUT reasoning — the reasoning model returned nothing "
                f"({EMPTY_DIAG}); retried on the no-reasoning policy") in out, out
        assert "Found it." in out and "reasoned despite" not in out, out
        r = rows(d)[0]
        assert (r["ok"], r["engine"], r["reasoning_tokens"]) == (True, "local+remote", 40), r
        the_server_never_sends_a_prefill()


def rtm11_a_retry_that_is_also_empty_fails_loud_without_a_note():
    """RTM-11 (TM-02, approved under D-6): when the one retry is empty too, either retry fails
    with EmptyAnswer naming the first reply's diagnostic, and the error carries no retry note,
    FR-9's included (its retry was still sent with the think budget). The failure row keeps
    both counts."""
    tb = server.THINK_BUDGET
    for model, headers, budgets in (("fast", served("remote", "assistant-prefill"),
                                     [2000, 2000 + tb]),
                                    ("smart", served("local", "none"), [2000 + tb, 2000])):
        with isolated([(200, empty_reasoned(), headers)] * 2) as d:
            f = write(os.path.join(d, "a.txt"), "alpha\nbeta\n")
            out = server.digest(paths=[f], question="what?", model=model)
            assert [b["max_tokens"] for b in STAND_IN.requests] == budgets, (model, out)
            assert out.startswith("IGORLM ERROR") and \
                f"{EMPTY_DIAG}; retry also empty" in out, out
            assert "reasoned despite" not in out and "WITHOUT reasoning" not in out, out
            row = rows(d)[0]
            assert (row["ok"], row["kind"], row["engine"], row["reasoning_tokens"]) == \
                (False, "EmptyAnswer", headers["X-Balancer-Backend"], 80), row


# ---- feature_performance_report (D-4, FR-17): the routing mode on the row ------------------
def t33_resolve_policy_notes_the_mode_and_the_vision_path_none():
    """T-33: _resolve_policy notes the mode the call was routed in; "mode" is a row fact;
    the vision path (a model id of its own) notes none. Real _Call, real mode file."""
    assert "mode" in server._ROW_FACTS
    mode_file = os.environ["IGORLM_MODE_FILE"]
    for written, expected in ((None, "local-first"), ("balanced", "balanced")):
        if written:
            write(mode_file, written + "\n")
        call = server._Call("digest", {}, early_row=False)
        token = server._current_call.set(call)
        try:
            server._resolve_policy("fast")
            assert call.facts.get("mode") == expected, (written, call.facts)
            vision = server._Call("describe_image", {}, early_row=False)
            server._current_call.set(vision)
            server._resolve_policy("fast", model_id="some-vision-model")
            assert "mode" not in vision.facts, vision.facts
        finally:
            server._current_call.reset(token)
            if os.path.exists(mode_file):
                os.remove(mode_file)


def tm02f_the_row_records_the_engine_and_the_mode():
    """TM-02 (re-approved 2026-10-19): through digest and the stand-in, the one ledger row
    carries both the engine that served the call and the mode it was routed in."""
    mode_file = os.environ["IGORLM_MODE_FILE"]
    write(mode_file, "balanced\n")
    try:
        with isolated([(200, completion("See the file."),
                        served("remote", "assistant-prefill"))]) as d:
            f = write(os.path.join(d, "a.txt"), "alpha\nbeta\n")
            server.digest(paths=[f], question="what?")
            r = rows(d)
            assert len(r) == 1 and (r[0]["engine"], r[0]["mode"]) == ("remote", "balanced"), r
    finally:
        os.remove(mode_file)


def the_stack_healer_never_ran():
    """Safety tripwire: no request here ever looked like a stack outage."""
    assert server._stack_state["state"] == "unknown", server._stack_state


TESTS = [t16_served_facts_come_from_the_balancer_headers_and_usage,
         t17_completions_accumulate_into_one_rows_facts,
         t18_only_a_prefill_engine_that_reasoned_gets_the_think_budget,
         t19_unpack_reply_strips_a_leading_think_block,
         t21_doctor_names_each_fast_method_and_warns_only_without_one,
         tm02a_the_row_names_the_engine_that_served,
         tm02b_a_prefill_engine_that_reasoned_is_retried_with_the_think_budget,
         tm02c_a_reasoning_effort_or_older_balancer_keeps_todays_retry,
         tm02d_a_refit_across_two_engines_records_both,
         tm02e_a_failure_row_still_names_the_engine,
         rt09_note_served_edges,
         rtm10_an_empty_smart_answer_is_retried_on_the_fast_twin_and_announced,
         rtm11_a_retry_that_is_also_empty_fails_loud_without_a_note,
         t33_resolve_policy_notes_the_mode_and_the_vision_path_none,
         tm02f_the_row_records_the_engine_and_the_mode,
         the_stack_healer_never_ran]

if __name__ == "__main__":
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        STAND_IN.httpd.shutdown()
        STAND_IN.httpd.server_close()
        shutil.rmtree(SAFE, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
