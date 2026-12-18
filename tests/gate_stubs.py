"""TM-A1 / RTM-A1 (APPROVED by the user 2026-10-19, feature_igorlm_share_boost D-14) and
TM-5A (APPROVED 2026-11-06, feature_offset_gaps_phase5: the payload gains inflight and waiting):
a throwaway stand-in for the IgorLM daemon and the balancer, for the gate suites.

Every gate denies only while "the daemon and balancer are up". A test must never depend on
or touch the real daemon on 1236 or the balancer on 1235, so the gates are pointed at these
stubs through IGORLM_DAEMON_PORT / IGORLM_BALANCER_PORT, the same override the bash-gate
suite has used since its first version (tests/test_igorlm_bash_gate.py:32-83):

  * the daemon stub is a bare listening socket that accepts and drops connections (the gates
    only probe liveness with a TCP connect),
  * the balancer stub answers GET /status with the real balancer's shape, one backend with a
    chosen context_budget by default, or the backends a test lists; each carries `inflight`
    and the payload a top-level `waiting` count (feature_offset_gaps_phase5, TM-5A: the
    capacity footer reads them).

Not a suite: run-tests.sh runs tests/test_*.py only.
"""
import http.server
import json
import socket
import threading


def start_stub_daemon():
    """(socket, port): a listening socket on an ephemeral port, accepting in the background."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(64)

    def _accept_loop():
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            conn.close()

    threading.Thread(target=_accept_loop, daemon=True).start()
    return sock, sock.getsockname()[1]


def stub_backend(name="local", context_budget=172032, limit=1, healthy=True, inflight=0):
    """One backend entry as the real balancer's /status lists it (the fields the daemon and the
    gates read: context_budget, limit, healthy, inflight)."""
    return {"name": name, "context_budget": context_budget, "limit": limit, "healthy": healthy,
            "inflight": inflight}


def start_stub_balancer(context_budget=172032, backends=None, waiting=0):
    """(server, port): GET /status -> {"backends": [{... context_budget, limit, healthy,
    inflight}], "waiting": N}, the real balancer's shape (feature_offset_gaps_phase5 adds
    `inflight` and `waiting`, TM-5A). `backends` replaces the one default engine; the payload
    is `server.payload`, a dict a test may change between requests (`waiting` None drops the
    key, as a balancer older than the field answers); `server.requests` lists the paths it was
    asked, so a test can say a call did or did not reach it."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.server.requests.append(self.path)
            if self.path != "/status":
                self.send_response(404)
                self.end_headers()
                return
            body = dict(self.server.payload)
            if body.get("waiting") is None:
                body.pop("waiting", None)
            raw = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.payload = {"backends": backends or [stub_backend(context_budget=context_budget)],
                     "waiting": waiting}
    httpd.requests = []                       # the paths asked of it, in order
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]


def free_port():
    """A port nothing listens on (bound once to learn a free number, then released)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    assert port not in (1235, 1236)
    return port
