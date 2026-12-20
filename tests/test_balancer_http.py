#!/usr/bin/env python3
"""The balancer's HTTP wiring for feature_fast_overflow_remote, through its real Handler.

T-08..T-15 in test_lmstudio_balancer.py pin the admission and payload logic. What only HTTP
can show is do_POST's wiring: the prefill appended after acquire() on the body the remote
engine receives (and never on local's), the served headers on the streamed success, the
relayed error and the connection-failure 502, an SSE stream passed through unchanged, and an
unavailable model cooling its backend down (FR-1, FR-3, FR-4, FR-6, FR-11, EC-06).

MOCKING (RULE 5): TM-01 only, APPROVED by the user on 2026-10-14 (the plan's "User decisions
(2026-10-14)", D-6): two scripted upstream engines, stdlib http.server on 127.0.0.1 ephemeral
ports, in place of LM Studio, LM Link and both models. "local" sleeps before answering and
"remote" answers at once; each records the bodies it receives, and "remote" can be set to
answer a 400 with a given body. The balancer is REAL: its Handler, acquire()/release(), its
module state loaded from a real temp backends.toml naming the two engines. Nothing here can
reach the live stack: every URL is an ephemeral 127.0.0.1 port this file opened.

Run: python3 tests/test_balancer_http.py
"""
import http.server
import json
import os
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PREFILL = "<think>\n\n</think>\n\n"
LOCAL_DELAY = 1.5
SSE = [b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
       b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
       b'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n',
       b"data: [DONE]\n\n"]
MODEL_NOT_FOUND = json.dumps({"error": {
    "message": 'Invalid model identifier "peer-test-model". Please specify a valid downloaded '
               "model (e.g., test-local-model).",
    "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}, indent=4)
OVERFLOW = ('{"error":{"code":400,"message":"request (9000 tokens) exceeds the available context '
            'size (8192 tokens), try increasing it","type":"exceed_context_size_error",'
            '"n_prompt_tokens":9000,"n_ctx":8192}}')


class ScriptedEngine:
    """TM-01 (APPROVED by the user 2026-10-14): one scripted upstream engine. It records every
    chat body it receives, waits `delay` seconds, then answers a completion naming itself
    (an SSE stream when the body asks for one), or the scripted error when one is set."""

    def __init__(self, name, delay):
        self.name, self.delay = name, delay
        self.lock = threading.Lock()
        self.bodies, self.error = [], None
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def _handler(self):
        engine = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, data, ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(404, b'{"error":"scripted engine: no GET"}')

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                with engine.lock:
                    engine.bodies.append(body)
                    error = engine.error
                if error:
                    return self._send(error[0], error[1].encode())
                time.sleep(engine.delay)
                if body.get("stream"):
                    return self._send(200, b"".join(SSE), "text/event-stream")
                reply = {"choices": [{"message": {"role": "assistant",
                                                  "content": f"{engine.name} answer"},
                                      "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 5, "completion_tokens": 2,
                                   "completion_tokens_details": {"reasoning_tokens": 0}}}
                self._send(200, json.dumps(reply).encode())

        return Handler


LOCAL = ScriptedEngine("local", LOCAL_DELAY)
REMOTE = ScriptedEngine("remote", 0.0)
_CFG = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
_CFG.write(f"""
[engine.local]
url = "{LOCAL.base}"
model = "test-local-model"
context_budget = 172032
parallel = 1

[engine.remote]
url = "{REMOTE.base}"
model = "peer-test-model"
context_budget = 172032
parallel = 1
suppresses_reasoning = false
suppression = "assistant-prefill"
suppression_prefill = "<think>\\n\\n</think>\\n\\n"
""")
_CFG.close()
os.environ["IGORLM_BACKENDS"] = _CFG.name    # balancer.py loads it at import
from igorlm import balancer as bal  # noqa: E402

BALANCER = http.server.ThreadingHTTPServer(("127.0.0.1", 0), bal.Handler)
BALANCER.daemon_threads = True
threading.Thread(target=BALANCER.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{BALANCER.server_address[1]}"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]


def post(model, messages=MESSAGES, **extra):
    """(status, headers, raw body bytes, seconds) of one POST through the real balancer."""
    body = json.dumps(dict({"model": model, "messages": messages, "max_tokens": 50},
                           **extra)).encode()
    req = urllib.request.Request(f"{URL}/v1/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with _OPENER.open(req, timeout=30) as r:
            return r.status, r.headers, r.read(), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read(), time.monotonic() - t0


def status():
    with _OPENER.open(f"{URL}/status", timeout=5) as r:
        return {b["name"]: b for b in json.load(r)["backends"]}


def reset():
    for e in (LOCAL, REMOTE):
        with e.lock:
            e.bodies, e.error = [], None
    for name in bal._down_until:
        bal._down_until[name] = 0.0


def served(headers):
    return headers.get("X-Balancer-Backend"), headers.get("X-Balancer-Suppression")


def tm01a_a_concurrent_fast_request_overflows_with_the_prefill_on_remote_only():
    """FR-1 / FR-3 / FR-6: request 1 holds local for 1.5 s; request 2, sent 0.2 s later, is
    served by the remote and answered while request 1 is still running. Only the body the
    remote received ends with the prefill."""
    reset()
    out = {}

    def call(tag):
        out[tag] = post("balanced-fast")
        out[tag + "_end"] = time.monotonic()

    first = threading.Thread(target=call, args=("first",))
    first.start()
    time.sleep(0.2)
    call("second")
    first.join(timeout=10)
    assert out["first"][0] == 200 and out["second"][0] == 200, out
    assert served(out["first"][1]) == ("local", "reasoning-effort"), dict(out["first"][1])
    assert served(out["second"][1]) == ("remote", "assistant-prefill"), dict(out["second"][1])
    assert out["second_end"] < out["first_end"], "request 2 must not wait for request 1"
    assert out["first"][1].get("X-Balancer-Policy") == "least-busy"
    assert json.loads(out["second"][2])["choices"][0]["message"]["content"] == "remote answer"
    (lbody,), (rbody,) = LOCAL.bodies, REMOTE.bodies
    assert lbody["messages"] == MESSAGES and lbody["model"] == "test-local-model", lbody
    assert lbody["reasoning_effort"] == "none" and rbody["reasoning_effort"] == "none"
    assert rbody["model"] == "peer-test-model", rbody
    assert rbody["messages"] == MESSAGES + [{"role": "assistant", "content": PREFILL}], rbody


def tm01b_a_smart_request_gets_no_prefill_and_says_none():
    reset()
    code, headers, _raw, _s = post("remote")
    assert code == 200 and served(headers) == ("remote", "none"), dict(headers)
    (rbody,) = REMOTE.bodies
    assert rbody["messages"] == MESSAGES and "reasoning_effort" not in rbody, rbody


def tm01c_a_stream_passes_through_unchanged_with_the_prefill_applied():
    """EC-06: another client's stream: the prefill is applied the same way, and the SSE
    bytes reach the client unchanged."""
    reset()
    code, headers, raw, _s = post("remote-fast", stream=True)
    assert code == 200 and served(headers) == ("remote", "assistant-prefill"), dict(headers)
    assert raw == b"".join(SSE), raw
    assert REMOTE.bodies[0]["messages"][-1] == {"role": "assistant", "content": PREFILL}


def tm01d_a_relayed_upstream_error_carries_the_served_headers():
    """FR-6: an engine's own 400 (here an overflow) is relayed as before, now with the served
    headers, so the server can record the engine on a failure row. No cooldown."""
    reset()
    REMOTE.error = (400, OVERFLOW)
    code, headers, raw, _s = post("remote-fast")
    assert code == 400 and served(headers) == ("remote", "assistant-prefill"), dict(headers)
    err = json.loads(raw)["error"]
    assert err["backend"] == "remote" and "exceeds the available context size" in err["message"]
    assert status()["remote"]["healthy"] is True, "an overflow is not the engine's fault"


def tm01e_a_trailing_assistant_request_pinned_to_the_prefill_engine_is_refused():
    """FR-4 / EC-04: 400 at once, naming the cause; no engine is sent anything."""
    reset()
    code, headers, raw, secs = post("remote-fast",
                                    messages=MESSAGES + [{"role": "assistant", "content": "So"}])
    assert code == 400 and secs < 2.0, (code, secs)
    assert "X-Balancer-Backend" not in headers, "nothing was admitted"
    assert "already ends with an assistant message" in json.loads(raw)["error"]["message"], raw
    assert not REMOTE.bodies and not LOCAL.bodies


def tm01f_an_unavailable_model_cools_its_backend_down_and_answers_502():
    """FR-11 / D-5: IT-08's model_not_found from the remote, on an UNPINNED policy (both
    idle, so balanced-remote-fast's tie goes to remote), becomes a 502 with the served
    headers, the remote cools down, and the next fast request goes to local."""
    reset()
    REMOTE.error = (400, MODEL_NOT_FOUND)
    code, headers, raw, _s = post("balanced-remote-fast")
    assert code == 502 and served(headers) == ("remote", "assistant-prefill"), (code, raw)
    assert "model_not_found" in json.loads(raw)["error"]["message"], raw
    assert status()["remote"]["healthy"] is False, "the remote must be in cooldown"
    code, headers, _raw, _s = post("balanced-fast")
    assert code == 200 and served(headers) == ("local", "reasoning-effort"), dict(headers)
    reset()


def tm01f3_a_pinned_request_keeps_its_precise_400():
    """FR-11 scoping: a pinned policy (remote-only mode's remote-fast) has no other engine to
    land on, so a cooldown would only turn the engine's precise 400 into a 502, start the
    server's local stack healer, and refuse every pinned call for 30 s. Relayed as before."""
    reset()
    REMOTE.error = (400, MODEL_NOT_FOUND)
    for pid in ("remote-fast", "remote"):
        code, headers, raw, _s = post(pid)
        assert code == 400 and "model_not_found" in json.loads(raw)["error"]["message"], raw
        assert served(headers)[0] == "remote", dict(headers)
        assert bal._down_until["remote"] == 0.0, f"{pid}: no cooldown for a pinned request"
    reset()


def tm01f2_with_one_engine_an_unavailable_model_keeps_its_precise_400():
    """NFR-1: with no other engine to fail over to, a cooldown would only turn the engine's
    actionable 400 into a 502 and a 30 s outage, so the 400 is relayed as before."""
    reset()
    saved = bal.BACKENDS
    bal.BACKENDS = [b for b in saved if b["name"] == "remote"]
    REMOTE.error = (400, MODEL_NOT_FOUND)
    try:
        code, headers, raw, _s = post("remote-fast")
        assert code == 400 and "model_not_found" in json.loads(raw)["error"]["message"], raw
        assert served(headers) == ("remote", "assistant-prefill"), dict(headers)
        assert bal._down_until["remote"] == 0.0, "no cooldown with a single engine"
    finally:
        bal.BACKENDS = saved
        reset()


def rt08_v1_models_lists_every_policy_and_reaches_no_engine():
    """RT-08 (post-#19 cleanup, 2026-10-15): do_GET's model list, pinned before an unused
    local was removed from it. Double-free: the real balancer answers from its POLICIES, and
    neither scripted engine is sent anything."""
    reset()
    for path in ("/v1/models", "/v1/models/"):
        with _OPENER.open(URL + path, timeout=5) as r:
            code, body = r.status, json.load(r)
        assert code == 200, (path, code)
        assert body["object"] == "list" and [m["id"] for m in body["data"]] == list(bal.POLICIES)
        assert all(m == {"id": m["id"], "object": "model", "owned_by": "igorlm-balancer"}
                   for m in body["data"]), body
    assert set(bal.POLICIES) == {"local", "local-fast", "balanced", "balanced-fast", "remote",
                                 "remote-fast", "balanced-remote", "balanced-remote-fast",
                                 "balanced-rr", "balanced-rr-fast"}, sorted(bal.POLICIES)
    assert not LOCAL.bodies and not REMOTE.bodies


def rt_a_client_that_gave_up_waiting_does_not_cool_the_engine():
    """A caller that closes its connection before the engine answers (the daemon does at a
    tool's time budget, a user does with Esc) is not the engine's failure: no cooldown, and
    the next request is served. Measured 2026-12-20 on Windows 11: the write to the closed
    connection fails there with ConnectionAbortedError (WinError 10053), which was read as an
    engine failure, so each call that ran past its budget cooled the one engine for 30 s
    and the calls after it were refused."""
    reset()
    body = json.dumps({"model": "local", "messages": MESSAGES, "max_tokens": 50}).encode()
    head = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode()
    for _ in range(3):                      # each one closes while the engine still works
        with socket.create_connection(BALANCER.server_address, timeout=5) as client:
            client.sendall(head + body)
            time.sleep(0.3)
    deadline = time.monotonic() + 3 * LOCAL_DELAY + 10
    while time.monotonic() < deadline and status()["local"]["inflight"]:
        time.sleep(0.1)                     # the three answers have been written, or not
    row = status()["local"]
    assert row["inflight"] == 0 and row["healthy"] is True, row
    code, headers, raw, _s = post("local")
    assert code == 200 and served(headers)[0] == "local", (code, raw)


def tm01g_a_connection_failure_502_carries_the_served_headers():
    """FR-6: the third send point. Run last: it stops the remote engine for good."""
    reset()
    REMOTE.httpd.shutdown()
    REMOTE.httpd.server_close()
    code, headers, raw, _s = post("remote-fast")
    assert code == 502 and served(headers) == ("remote", "assistant-prefill"), (code, raw)
    assert status()["remote"]["healthy"] is False


TESTS = [tm01a_a_concurrent_fast_request_overflows_with_the_prefill_on_remote_only,
         tm01b_a_smart_request_gets_no_prefill_and_says_none,
         tm01c_a_stream_passes_through_unchanged_with_the_prefill_applied,
         tm01d_a_relayed_upstream_error_carries_the_served_headers,
         tm01e_a_trailing_assistant_request_pinned_to_the_prefill_engine_is_refused,
         tm01f_an_unavailable_model_cools_its_backend_down_and_answers_502,
         tm01f2_with_one_engine_an_unavailable_model_keeps_its_precise_400,
         tm01f3_a_pinned_request_keeps_its_precise_400,
         rt08_v1_models_lists_every_policy_and_reaches_no_engine,
         rt_a_client_that_gave_up_waiting_does_not_cool_the_engine,
         tm01g_a_connection_failure_502_carries_the_served_headers]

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
        for httpd in (BALANCER, LOCAL.httpd):
            httpd.shutdown()
            httpd.server_close()
        os.unlink(_CFG.name)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
