#!/usr/bin/env python3
"""Asking a local service that is down costs a quarter of a second, not two, on both systems.

IgorLM asks LM Studio, its balancer and its daemon "are you up" on this machine's loopback
from many places outside the daemon: the model list's discovery and health reads, the catalog
panel, the launcher, the Settings client, the updater's health check. Linux refuses a
connection to a closed loopback port in a tenth of a millisecond. Windows takes two seconds
over the same refusal, so with LM Studio down every dashboard answer and every `igorlmctl`
call waited seconds for nothing (measured: 4.0 s for discovery's two listings, 2.0 s for the
launcher's probe, 4.0 s for one round of the updater's health check).

Each of those reads now asks the host layer first (hostos.ports.port_open, and
hostos.net.loopback_down for the address in a URL: one probe, about a millisecond on both
systems). Pinned, with the same assertions on both systems:

  * DOWN: against a loopback port nothing listens on, every read gives the answer it always
    gave for a refused connection (the same error class, "pending" for a stopped balancer,
    `down` for the client) within BOUND_S;
  * UP: against a real HTTP server on loopback, every read gets the server's answer, exactly
    as before the probe was put in front;
  * NOT LOOPBACK: a URL on another address is handed to the request untouched (no probe).

Real sockets and a real http.server on 127.0.0.1; nothing is mocked. No test reaches
LM Studio, the live balancer or the live daemon: every port is one this suite opened or
closed itself.

Run: python3 tests/test_local_probes.py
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# Hermetic before any igorlm import: no file of the user's is read, and the balancer and
# the daemon are ports this suite controls.
_STAGE = tempfile.mkdtemp(prefix="igorlm-local-probes-")
atexit.register(shutil.rmtree, _STAGE, True)
os.environ.update({"IGORLM_MODELS_FILE": os.path.join(_STAGE, "absent", "models.json"),
                   "IGORLM_BACKENDS": os.path.join(_STAGE, "absent", "backends.toml")})
for _name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_name, None)
from igorlm import launch  # noqa: E402
from igorlm import model_select as ms  # noqa: E402
from igorlm import settings_client as sc  # noqa: E402
from igorlm import setup_facts  # noqa: E402
from igorlm.hostos import net as hostnet  # noqa: E402
from igorlm.release import health  # noqa: E402

# One "is it up" read of a closed loopback port: the probe's own bound plus room for a loaded
# machine. Windows' own refusal takes 2.0 s, so a read that skipped the probe fails this.
BOUND_S = hostnet.PROBE_TIMEOUT_S + 1.0
ANSWERS = {"/v1/models": {"data": [{"id": "model-a"}]},
           "/api/v0/models": {"data": [{"id": "model-a", "state": "loaded"}]},
           "/api/v1/models": {"models": [{"key": "model-a"}]},
           "/status": {"selection_source": "migrated", "engines": []},
           "/settings/api/home": {"daemon": {"repo": "/somewhere"}},
           "/settings/api/state": {"ok": True}}


class _Service(http.server.BaseHTTPRequestHandler):
    """A real local HTTP service: fixed JSON for the paths above, 404 for the rest."""

    def do_GET(self):               # noqa: N802  (http.server's name)
        body = ANSWERS.get(self.path)
        raw = json.dumps(body if body is not None else {"error": "no such path"}).encode()
        self.send_response(200 if body is not None else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


def serving():
    """(server, base URL, port) of a _Service on a free loopback port, in a thread."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    return server, f"http://127.0.0.1:{port}", port


def closed():
    """(base URL, port) of a loopback port nothing listens on."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}", port


def timed(call):
    """(what `call` returned or the exception it raised, seconds it took)."""
    started = time.monotonic()
    try:
        out = call()
    except Exception as e:                     # the caller asserts which one it expected
        out = e
    return out, time.monotonic() - started


def with_env(values, call):
    saved = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        return call()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---- down ----------------------------------------------------------------------------------
def a_closed_port_fails_the_model_lists_reads_as_a_refusal_at_once():
    base, _port = closed()
    out, took = timed(lambda: ms.get_json(base + "/v1/models"))
    assert isinstance(out, urllib.error.URLError), repr(out)
    assert isinstance(out.reason, ConnectionRefusedError), repr(out.reason)
    assert "Connection refused" in str(out), str(out)
    assert took < BOUND_S, f"one read of a closed port took {took:.2f} s"
    errors = []
    out, took = timed(lambda: [ms._http_listing(ms._get_json, base + path, "data", errors)
                               for path in ("/api/v0/models", "/v1/models")])
    assert out == [None, None] and len(errors) == 2, (out, errors)
    assert all(base in e and "Connection refused" in e for e in errors), errors
    assert took < 2 * BOUND_S, f"discovery's two listings took {took:.2f} s"
    out, took = timed(lambda: ms.probe_connection(base))
    assert out == {"ok": False, "url": base, "error": out["error"]} and \
        "Connection refused" in out["error"], out
    assert took < BOUND_S, took
    out, took = timed(lambda: setup_facts.compat_api_up(base))
    assert out is False and took < BOUND_S, (out, took)


def a_stopped_balancer_is_pending_and_its_health_is_unknown_at_once():
    base, _port = closed()
    env = {"IGORLM_BALANCER": base + "/v1"}
    out, took = timed(lambda: with_env(env, lambda: ms._commit(3)))
    assert isinstance(out, ms.Outcome) and out.status == "pending" and out.version == 3, out
    assert took < BOUND_S, f"the reload of a stopped balancer took {took:.2f} s"
    out, took = timed(lambda: with_env(env, ms.balancer_health))
    assert out is None and took < BOUND_S, (out, took)
    out, took = timed(lambda: with_env(env, ms._precheck))
    assert out is None and took < BOUND_S, (out, took)      # unreachable: it does not block


def a_closed_port_is_down_for_the_launcher_the_client_and_the_health_check_at_once():
    base, port = closed()
    out, took = timed(lambda: launch.probe(base))
    assert out == launch.Answer(False) and took < BOUND_S, (out, took)
    out, took = timed(lambda: sc.Client(port=port, timeout=30.0).get("/settings/api/state"))
    assert out.down and not out.ok, out
    assert out.error == f"IgorLM is not answering on 127.0.0.1:{port} (Connection refused)", \
        out.error
    assert took < BOUND_S, f"the client took {took:.2f} s over a closed port"
    out, took = timed(lambda: health._once(port, port))
    assert not out.ok and "not listening" in out.detail and "not answering" in out.detail, out
    assert took < 2 * BOUND_S, f"one round of the health check took {took:.2f} s"


# ---- up ------------------------------------------------------------------------------------
def a_service_that_is_up_answers_every_read_as_before():
    server, base, port = serving()
    try:
        assert ms.get_json(base + "/v1/models") == ANSWERS["/v1/models"]
        assert ms.get_json(base + "/api/v1/models", 0.75) == ANSWERS["/api/v1/models"]
        errors = []
        rows = ms._http_listing(ms._get_json, base + "/api/v0/models", "data", errors)
        assert rows == ANSWERS["/api/v0/models"]["data"] and errors == [], (rows, errors)
        assert ms.probe_connection(base) == {"ok": True, "url": base, "models": 1}
        assert setup_facts.compat_api_up(base) is True
        env = {"IGORLM_BALANCER": base + "/v1"}
        assert with_env(env, ms.balancer_health) is not None, "the balancer's /status was read"
        assert launch.probe(base) == launch.Answer(True, "/somewhere")
        got = sc.Client(port=port, timeout=30.0).get("/settings/api/state")
        assert got.status == 200 and not got.down, got
        assert health._once(port, port).ok, health._once(port, port)
        # an HTTP error from a live service is still that error, not "down"
        out, _took = timed(lambda: ms.get_json(base + "/no/such/path"))
        assert isinstance(out, urllib.error.HTTPError) and out.code == 404, repr(out)
        out.close()
    finally:
        server.shutdown()
        server.server_close()


# ---- not loopback --------------------------------------------------------------------------
def an_address_that_is_not_loopback_is_never_probed():
    """ms._refuse_if_down is the one place the model list's reads ask the probe: for a URL
    elsewhere it returns at once and raises nothing, leaving the answer to the request."""
    started = time.monotonic()
    for url in ("http://192.0.2.1:1234/v1/models", "https://example.invalid/v1/models",
                "http://[2001:db8::1]:1234/"):
        assert ms._refuse_if_down(url) is None, url
        assert hostnet.loopback_down(url) is False, url
    assert time.monotonic() - started < 0.2, "a non-loopback address was probed"


TESTS = [a_closed_port_fails_the_model_lists_reads_as_a_refusal_at_once,
         a_stopped_balancer_is_pending_and_its_health_is_unknown_at_once,
         a_closed_port_is_down_for_the_launcher_the_client_and_the_health_check_at_once,
         a_service_that_is_up_answers_every_read_as_before,
         an_address_that_is_not_loopback_is_never_probed]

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
