#!/usr/bin/env python3
"""Capture what the balancer does for today's configs, for RT-2 and RT-3 (not a suite).

feature_lmstudio_multi_engine Phase 2 must not change, before a first save, the bytes an
engine receives (RT-2) or any /status key and value that exists today (RT-3, H2-7). This
helper runs ONE config against the balancer found under a given source root and prints
what it saw as JSON. tests/fixtures/rt23_balancer_capture.json holds its output taken from
d665c05's code; test_balancer_multi.py runs it again against the working tree and
compares, field for field (new /status keys are allowed, changed ones are not).

MOCKING (RULE 5): TM-1 only, APPROVED by the user on 2026-11-09 (plan D3): scripted upstream
engines, stdlib http.server on ephemeral 127.0.0.1 ports, stand in for LM Studio and LM Link.
They record each chat body's raw bytes and the request headers, and list their models at
/api/v0/models. The balancer is REAL (its Handler on an ephemeral port, its module state
from a temp backends.toml). Nothing here reaches the live stack.

Run: python3 tests/balancer_capture.py <source root> <config name>
"""
import http.server
import json
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request

PREFILL = 'suppresses_reasoning = false\nsuppression = "assistant-prefill"\n' \
          'suppression_prefill = "<think>\\n\\n</think>\\n\\n"\n'
MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "q é"}]
TAIL = MESSAGES + [{"role": "assistant", "content": "Sure,"}]
TOOLS = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
BODIES = (("plain", {"messages": MESSAGES, "max_tokens": 50}),
          ("tools", {"messages": MESSAGES, "max_tokens": 70, "tools": TOOLS,
                     "reasoning_effort": "low", "temperature": 0.2, "stream": False}),
          ("tail", {"messages": TAIL, "max_tokens": 30}))


SEEN = []          # every chat request any scripted engine received, in arrival order


class Engine:
    """TM-1 (APPROVED 2026-11-09, D3): a scripted upstream engine. Records raw chat bodies
    and request headers; answers a fixed completion; lists `models` at /api/v0/models."""

    def __init__(self, name, models):
        self.name, self.models = name, models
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

            def _send(self, code, data):
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/api/v0/models":
                    rows = [{"id": m, "state": "loaded", "loaded_context_length": ctx}
                            for m, ctx in engine.models.items()]
                    return self._send(200, json.dumps({"data": rows}).encode())
                if self.path == "/v1/models":
                    rows = [{"id": m} for m in engine.models]
                    return self._send(200, json.dumps({"data": rows}).encode())
                self._send(404, b"{}")

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                headers = sorted(k.lower() for k in self.headers.keys() if k.lower() != "host")
                SEEN.append({"engine": engine.name, "path": self.path,
                                    "body": raw.decode("utf-8"), "headers": headers})
                reply = {"choices": [{"message": {"role": "assistant", "content": "ok"},
                                      "finish_reason": "stop"}]}
                self._send(200, json.dumps(reply).encode())

        return Handler


def _toml(name, url, model, budget, parallel=1, extra=""):
    return (f'\n[engine.{name}]\nurl = "{url}"\nmodel = "{model}"\ncontext_budget = {budget}\n'
            f"parallel = {parallel}\n{extra}")


def configs():
    """{name: (engines to start {name: models}, toml builder over their bases)}."""
    local_models = {"local-model": 98304}
    return {
        "local_only": ({"local": local_models},
                       lambda u: _toml("local", u["local"], "local-model", 172032)),
        "path1_effort": ({"local": dict(local_models, **{"remote-model": 65536})},
                         lambda u: _toml("local", u["local"], "local-model", 172032)
                         + _toml("remote", u["local"], "remote-model", 150016, 2)),
        "path2_prefill": ({"local": local_models, "remote": {"remote-model": 32768}},
                          lambda u: _toml("local", u["local"], "local-model", 172032)
                          + _toml("remote", u["remote"], "remote-model", 150016, 1, PREFILL)),
    }


def _request(url, data=None, headers=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=data, headers=headers or {},
                                 method="POST" if data is not None else "GET")
    try:
        with opener.open(req, timeout=10) as r:
            return r.status, dict(r.headers), r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode("utf-8")


def _balancer_headers(headers):
    return {k: v for k, v in sorted(headers.items()) if k.lower().startswith("x-balancer-")
            and k.lower() != "x-balancer-rank"}


def capture(root, config):
    """What the balancer under `root` does for `config`, as a JSON-able dict."""
    starts, toml = configs()[config]
    engines = {n: Engine(n, models) for n, models in starts.items()}
    bases = {n: e.base for n, e in engines.items()}
    bases.setdefault("remote", bases["local"])
    with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
        f.write(toml(bases))
    os.environ["IGORLM_BACKENDS"] = f.name
    os.environ["IGORLM_MODELS_FILE"] = os.path.join(tempfile.mkdtemp(), "absent.json")
    sys.path.insert(0, root)
    from igorlm import balancer as bal
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), bal.Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    out = {"status_before": json.loads(_request(url + "/status")[2]),
           "v1_models": json.loads(_request(url + "/v1/models")[2]), "posts": []}
    posts = [(pid, label, dict(body, model=pid)) for pid in sorted(bal.POLICIES)
             for label, body in BODIES]
    posts += [("<none>", "plain", dict(BODIES[0][1])), ("nope", "plain",
                                                      dict(BODIES[0][1], model="nope")),
              ("balanced", "huge", dict(BODIES[0][1], model="balanced", max_tokens=10_000_000)),
              ("local", "huge", dict(BODIES[0][1], model="local", max_tokens=10_000_000))]
    for refit in (False, True):
        for pid, label, body in posts:
            before = len(SEEN)
            headers = {"Content-Type": "application/json"}
            if refit:
                headers["X-IgorLM-Refit"] = "1"
            code, got, text = _request(url + "/v1/chat/completions",
                                       json.dumps(body).encode(), headers)
            seen = list(SEEN)
            out["posts"].append({"policy": pid, "body": label, "refit_header": refit,
                                 "code": code, "headers": _balancer_headers(got),
                                 "answer": text if code != 200 else None,
                                 "upstream": seen[before:] if len(seen) > before else None})
    out["status_after"] = json.loads(_request(url + "/status")[2])
    srv.shutdown()
    for e in engines.values():
        e.httpd.shutdown()
    os.unlink(f.name)
    return out


if __name__ == "__main__":
    print(json.dumps(capture(sys.argv[1], sys.argv[2]), indent=1, sort_keys=True))
