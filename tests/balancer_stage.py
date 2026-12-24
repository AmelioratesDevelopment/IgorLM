#!/usr/bin/env python3
"""Shared staging for the balancer suites of feature_lmstudio_multi_engine Phase 2 (not a suite).

`stage()` points HOME, the engine config and the models file into a throwaway directory
BEFORE the balancer is imported (it loads its tables at import), so no test can reach the
user's real `backends.toml`, `models.json` or mode file. `Files` writes those two files the
way a hand edit or the Settings writer (Task 4.1) will, and the suites then call the balancer's
real reload (`bal.reload()` in-process, or `POST /admin/reload`).

MOCKING (RULE 5): `ScriptedEngine` is TM-1 (APPROVED by the user 2026-11-09, plan D3) and the
slow engine of TM-2 (APPROVED 2026-11-09, D3; restated around the reload acknowledgement, D7):
a stdlib http.server on an ephemeral 127.0.0.1 port standing in for an LM Studio / LM Link
instance. It records each chat request (parsed body, raw bytes, header names), answers after
`delay` seconds with a completion naming itself, or with the next scripted error, and lists
its models with their loaded context at /api/v0/models. Nothing else is doubled: the
balancer under test is always the real one.
"""
import atexit
import http.server
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
MODEL_NOT_FOUND = json.dumps({"error": {
    "message": 'Invalid model identifier "peer-model". Please specify a valid downloaded model.',
    "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}, indent=4)
LINK_DOWN = '{"error":"LM Link connection entered error state peer_keepalive_timeout"}'
EFFORT = ""                                            # load()'s default: reasoning_effort works
NO_FAST = "suppresses_reasoning = false\n"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def stage(prefix):
    """A throwaway directory with HOME, IGORLM_BACKENDS and IGORLM_MODELS_FILE pointed
    into it (the models file absent: the migrated view). Call before importing the balancer.
    Where the system names the home in USERPROFILE (Windows, where that is what `~` reads and
    HOME is not), that variable names the throwaway home too: otherwise everything the code
    under test keeps under `~` would be the real user's."""
    root = tempfile.mkdtemp(prefix=prefix)
    atexit.register(shutil.rmtree, root, True)
    home = os.path.join(root, "home")
    os.makedirs(home)
    files = Files(root)
    os.environ.update({"HOME": home, "IGORLM_BACKENDS": files.toml,
                       "IGORLM_MODELS_FILE": files.models,
                       "IGORLM_MODE_FILE": os.path.join(root, "mode")})
    if "USERPROFILE" in os.environ:
        os.environ["USERPROFILE"] = home
    os.environ.pop("IGORLM_MODE", None)
    # T-39: nothing here saves through the writer, but should anything reach for the
    # balancer by address it finds a closed port, never the live one on :1235.
    os.environ["IGORLM_BALANCER"] = closed_url() + "/v1"
    return files


class Files:
    """backends.toml and models.json in one throwaway directory."""

    def __init__(self, root):
        self.toml = os.path.join(root, "backends.toml")
        self.models = os.path.join(root, "models.json")

    def write_toml(self, text):
        with open(self.toml + ".tmp", "w") as f:
            f.write(text)
        _replace(self.toml + ".tmp", self.toml)

    def write_models(self, doc):
        """Atomic, as statefile's write is: a reader sees the old file or the new one."""
        with open(self.models + ".tmp", "w") as f:
            json.dump(doc, f)
        _replace(self.models + ".tmp", self.models)

    def remove_models(self):
        remove(self.models)


def _replace(src, dst):
    """os.replace as IgorLM's own writers do it (igorlm.hostos.files.replace): the balancer
    under test reads these files in its own threads, and Windows refuses to replace a file
    for the instant in which it is open. Imported here, at the first write: a suite stages
    its environment (stage()) before it imports anything of igorlm's, and a suite that only
    starts the balancer as a program never puts the repo root on its path at all."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    from igorlm.hostos import files as hostfiles
    hostfiles.replace(src, dst)


def remove(path, wait_s=5.0):
    """Unlink `path` if it is there. A reader that has it open for an instant (the balancer
    under test, finishing a reload in its own thread) is waited out: Windows does not remove
    a file that is open."""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            os.unlink(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def toml_engine(name, url, model=None, budget=32768, parallel=1, extra=EFFORT):
    """One [engine.<name>] table."""
    return (f'\n[engine.{name}]\nurl = "{url}"\nmodel = "{model or name + "-model"}"\n'
            f"context_budget = {budget}\nparallel = {parallel}\n{extra}")


def ref(name, enabled=True, location="unknown"):
    """A models.json TOML-reference entry."""
    return {"name": name, "enabled": enabled, "autoload": False, "location": location}


def discovered(name, model, url, budget=65536, parallel=1, enabled=True):
    """A models.json discovered entry (an LM Link instance identifier)."""
    return {"name": name, "model": model, "url": url, "enabled": enabled, "parallel": parallel,
            "context_budget": budget, "autoload": False, "location": "link:9f3a"}


def selection(*entries, version=1, spread="fill-first"):
    """A schema-1 models.json document."""
    return {"schema": 1, "version": version, "connection": {}, "spread": spread,
            "vision": "auto", "entries": list(entries)}


def closed_url():
    """http://127.0.0.1:<a port nothing listens on>: a connect there is refused at once."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}"


class ScriptedEngine:
    """TM-1 / TM-2 stand-in (APPROVED 2026-11-09, D3 and D7): one scripted upstream engine."""

    def __init__(self, name, delay=0.0, models=None):
        self.name, self.delay = name, delay
        self.models = dict(models or {})              # {identifier: loaded_context_length}
        self.lock = threading.Lock()
        self.seen, self.errors = [], []               # errors: [(code, body)], used in order
        self.sticky_error = None                      # (code, body) answered every time
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def reset(self):
        with self.lock:
            self.seen, self.errors, self.sticky_error = [], [], None

    def bodies(self):
        with self.lock:
            return [s["body"] for s in self.seen]

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _next_error(self):
        with self.lock:
            return self.errors.pop(0) if self.errors else self.sticky_error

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
                    return self._send(200, json.dumps(
                        {"data": [{"id": m} for m in engine.models]}).encode())
                self._send(404, b"{}")

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                with engine.lock:
                    engine.seen.append({"body": json.loads(raw), "raw": raw,
                                        "headers": sorted(k.lower() for k in self.headers)})
                error = engine._next_error()
                if error:
                    return self._send(error[0], error[1].encode())
                time.sleep(engine.delay)
                reply = {"choices": [{"message": {"role": "assistant",
                                                  "content": f"{engine.name} answer"},
                                      "finish_reason": "stop"}]}
                self._send(200, json.dumps(reply).encode())

        return Handler


def post(base, model, messages=MESSAGES, headers=None, timeout=30, **extra):
    """(status, headers, parsed-or-raw body) of one chat POST to the balancer at `base`."""
    body = dict({"messages": messages, "max_tokens": 50}, **extra)
    if model is not None:
        body["model"] = model
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
                                 method="POST",
                                 headers=dict({"Content-Type": "application/json"},
                                              **(headers or {})))
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return r.status, r.headers, _parse(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.headers, _parse(e.read())


def get(base, path, timeout=10):
    with _OPENER.open(f"{base}{path}", timeout=timeout) as r:
        return json.load(r)


def admin_reload(base, host=None, timeout=10):
    """POST /admin/reload as the Settings writer will (no body); (status, parsed body)."""
    req = urllib.request.Request(f"{base}/admin/reload", data=b"", method="POST")
    if host:
        req.add_header("Host", host)
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return r.status, _parse(r.read())
    except urllib.error.HTTPError as e:
        return e.code, _parse(e.read())


def _parse(raw):
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def serve(handler):
    """The real balancer Handler on an ephemeral 127.0.0.1 port: (server, base URL)."""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def run(tests, cleanup=()):
    """The suites' runner: PASS/FAIL per test, a count, and exit 1 on any failure."""
    import sys
    failed = 0
    try:
        for t in tests:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:                                   # report and go on
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        for stop in cleanup:
            stop()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
