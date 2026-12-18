"""The real daemon app on an ephemeral port (127.0.0.1 unless a test binds elsewhere), and
exact-header requests to it.

Shared by the Settings suites (test_settings_api, test_catalog_api). Import it only after the
suite has staged its environment (balancer_stage.stage() and the IGORLM_* overrides): the
daemon app is igorlm/server.py's own `streamable_http_app`, served by uvicorn in a thread.
Nothing here is a stand-in: it is the real app, the real HTTP stack and real sockets.

uvicorn's proxy handling is pinned to what production gets from mcp's own launch
(feature_settings_peer_guard Task 1.3): proxy_headers on, only 127.0.0.1 trusted. A request
from 127.0.0.1 carrying X-Forwarded-For therefore reaches the app with the forwarded address
as its peer, exactly as it would on the live daemon, whatever FORWARDED_ALLOW_IPS says.
"""
import http.client
import socket
import threading
import time

START_TIMEOUT_S = 15


class Daemon:
    """server.server's streamable HTTP app under uvicorn, on `bind` and a port the OS picks
    (or on `port`, for a suite that must see the port closed before the daemon starts).
    `bind` is an IPv4 or IPv6 literal (an IPv6 one gets an AF_INET6 socket)."""

    def __init__(self, mcp_server, bind="127.0.0.1", port=0):
        import uvicorn                                 # the venv suites only
        self.bind = bind
        self.sock = socket.socket(socket.AF_INET6 if ":" in bind else socket.AF_INET)
        # A chosen port may have just been probed closed (balancer_stage.closed_url()); reuse
        # lets the bind succeed while that probe's socket lingers in TIME_WAIT.
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((bind, port))
        self.port = self.sock.getsockname()[1]
        app = mcp_server.streamable_http_app(stateless_http=True)
        self.srv = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on",
                                                 proxy_headers=True,
                                                 forwarded_allow_ips="127.0.0.1"))
        self.th = threading.Thread(target=self.srv.run, kwargs={"sockets": [self.sock]},
                                   daemon=True)
        self.th.start()
        deadline = time.monotonic() + START_TIMEOUT_S
        while not self.srv.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert self.srv.started, "the daemon app did not start"

    @property
    def host(self):
        """The Host header a same-machine browser sends to the bind address."""
        return f"[{self.bind}]:{self.port}" if ":" in self.bind else f"{self.bind}:{self.port}"

    def stop(self):
        self.srv.should_exit = True
        self.th.join(10)


def _send_chunked(conn, method, path, headers, chunks):
    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    for k, v in dict(headers, **{"Transfer-Encoding": "chunked"}).items():
        conn.putheader(k, v)
    conn.endheaders()
    try:
        for c in chunks:
            conn.send(b"%x\r\n%s\r\n" % (len(c), c))
        conn.send(b"0\r\n\r\n")
    except (BrokenPipeError, ConnectionResetError):
        pass                                # the server answered and closed mid-body


def request(port, method, path, host, origin=None, ctype=None, token=None, body=None,
            chunks=None, headers=None, timeout=30, connect="127.0.0.1"):
    """(status, headers dict lower-cased, body bytes) of one request with exact headers, sent
    over a connection to `connect`:`port` (the Host header is `host`, whatever `connect` is)."""
    conn = http.client.HTTPConnection(connect, port, timeout=timeout)
    h = {"Host": host}
    if origin:
        h["Origin"] = origin
    if ctype:
        h["Content-Type"] = ctype
    if token:
        h["X-IgorLM-Token"] = token
    h.update(headers or {})
    try:
        if chunks is not None:
            _send_chunked(conn, method, path, h, chunks)
        else:
            conn.request(method, path, body=body, headers=h)
        r = conn.getresponse()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
    finally:
        conn.close()
