#!/usr/bin/env python3
"""Tests for igorlm/release/transport.py: the one HTTP path for the release channel and the
maintainer's publish (feature_release_updates NFR-5, FR-5; the rules spike 0.1 set for Task 1.6).

  * only https:, or http: to a loopback host (tests), is accepted;
  * the token travels as `Authorization: token <t>` and nowhere else;
  * a redirect to the SAME host is followed with the token; a redirect to ANOTHER host is refused
    (spike 0.1: Forgejo serves /releases/download/<tag>/<name> with no redirect at all, so a
    cross-host one is unexpected and is not followed) unless the caller allowlisted that host
    (feature_open_source_release FR-3: GitHub's download route answers 302 to its asset host);
    then it is followed only to https (http only between loopback test servers), without
    credentials in the target, at most MAX_REDIRECTS hops, and with no Authorization header on
    any hop outside the token's origin, ever again (T-6..T-8, EC-1..EC-4);
  * no error and no Response names a redirect target's URL (it can carry signed parameters):
    errors name the requested URL (NFR-2);
  * an HTTP error status is returned, not raised; a body over the cap and a timeout are
    TransportErrors.

The servers are real loopback HTTP servers (the plan's Test Environment: loopback serving is a
real server, not a mock). ScriptedServer is TM-1 of feature_open_source_release (APPROVED by the
user 2026-11-24): it answers scripted 302s and statuses.

Run: python3 tests/test_release_transport.py
"""
import http.server
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_client_fixture import ScriptedServer  # noqa: E402
from release_fixture import ROOT  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm.release import transport  # noqa: E402


class Recorder(http.server.ThreadingHTTPServer):
    """A loopback server that records (method, path, Authorization) and answers from `routes`:
    path -> (status, headers, body) or a callable(handler) for special cases."""

    daemon_threads = True

    def __init__(self, routes: dict) -> None:
        self.routes, self.seen = routes, []
        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # quiet
        pass

    def _answer(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        self.server.seen.append((self.command, self.path, self.headers.get("Authorization"), body))
        route = self.server.routes.get(self.path, (404, {}, b"not found"))
        if callable(route):
            route(self)
            return
        status, headers, data = route
        self.send_response(status)
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_DELETE = _answer


def refused(fn, *words: str) -> None:
    try:
        fn()
    except transport.TransportError as e:
        for w in words:
            assert w in str(e), (w, str(e))
        return
    raise AssertionError(f"not refused; expected {words}")


def t_only_https_or_loopback_http_is_accepted():
    for ok in ("https://releases.example.com/x", "http://127.0.0.1:8080/x", "http://localhost/x",
               "http://[::1]:9/x"):
        transport.check_url(ok)
    for bad in ("http://releases.example.com/x", "ftp://127.0.0.1/x", "file:///etc/passwd",
                "https:///nohost", "releases.example.com/x"):
        refused(lambda: transport.check_url(bad), "refused")


def t_the_token_is_an_authorization_header():
    srv = Recorder({"/a": (200, {}, b"bytes")})
    try:
        r = transport.request("GET", srv.url + "/a", token="s3cret")
        assert (r.status, r.body) == (200, b"bytes"), r
        assert srv.seen[0][2] == "token s3cret", srv.seen
        transport.request("GET", srv.url + "/a")
        assert srv.seen[1][2] is None, "a request without a token sent one"
    finally:
        srv.stop()


def t_a_same_host_redirect_is_followed_with_the_token():
    srv = Recorder({"/old": (302, {"Location": "/new"}, b""), "/new": (200, {}, b"moved")})
    try:
        r = transport.request("GET", srv.url + "/old", token="t")
        assert (r.status, r.body, r.url) == (200, b"moved", srv.url + "/new"), r
        assert [s[2] for s in srv.seen] == ["token t", "token t"], srv.seen
    finally:
        srv.stop()


def t_a_redirect_to_another_host_is_refused_and_the_token_never_leaves():
    other = Recorder({"/x": (200, {}, b"elsewhere")})
    # "localhost" on another port is loopback too, but another origin: the refusal is about the
    # host and port, not the scheme.
    away = other.url.replace("127.0.0.1", "localhost") + "/x"
    srv = Recorder({"/go": (302, {"Location": away}, b"")})
    try:
        refused(lambda: transport.request("GET", srv.url + "/go", token="t"), "another host")
        assert other.seen == [], "the request reached the other host"
    finally:
        srv.stop()
        other.stop()


def t_an_error_status_is_returned_not_raised():
    srv = Recorder({"/gone": (404, {}, b"Not found.\n")})
    try:
        r = transport.request("GET", srv.url + "/gone", token="t")
        assert (r.status, r.body) == (404, b"Not found.\n"), r
    finally:
        srv.stop()


def t_post_sends_the_body_and_headers():
    srv = Recorder({"/up": (201, {"Content-Type": "application/json"}, b'{"id": 4}')})
    try:
        r = transport.request("POST", srv.url + "/up", token="t", data=b'{"a": 1}',
                              headers={"Content-Type": "application/json"})
        assert r.status == 201 and r.json() == {"id": 4}, r
        assert srv.seen[0][0] == "POST" and srv.seen[0][3] == b'{"a": 1}', srv.seen
    finally:
        srv.stop()


def t_a_body_over_the_cap_is_refused():
    srv = Recorder({"/big": (200, {}, b"x" * 2048)})
    try:
        refused(lambda: transport.request("GET", srv.url + "/big", max_bytes=1024), "1024")
        assert transport.request("GET", srv.url + "/big", max_bytes=2048).body == b"x" * 2048
    finally:
        srv.stop()


def t_a_timeout_is_a_transport_error():
    def slow(handler) -> None:
        time.sleep(2)

    srv = Recorder({"/slow": slow})
    try:
        refused(lambda: transport.request("GET", srv.url + "/slow", timeout=0.3), "did not answer")
    finally:
        srv.stop()


def t_a_refused_connection_is_a_transport_error():
    srv = Recorder({})
    url = srv.url
    srv.stop()
    refused(lambda: transport.request("GET", url + "/x", timeout=2), "127.0.0.1")


def t_a_credential_in_the_url_is_refused_without_echoing_it():
    for bad in ("https://owner:SECRET123@releases.example.com/o/r",
                "https://SECRET123@releases.example.com/o/r"):
        try:
            transport.check_url(bad)
        except transport.TransportError as e:
            assert "SECRET123" not in str(e) and "credentials" in str(e), str(e)
        else:
            raise AssertionError(f"accepted {bad}")
        try:
            transport.request("GET", bad)
        except transport.TransportError as e:
            assert "SECRET123" not in str(e), str(e)
        else:
            raise AssertionError("request accepted a URL with credentials")


def t_a_malformed_url_is_a_transport_error_not_a_crash():
    for bad in ("https://releases.example.com:notaport/x", "https://[::1/x",
                "https://example.invalid:SECRET123/b/r"):
        try:
            transport.request("GET", bad)
        except transport.TransportError as e:
            assert "refused" in str(e) and "SECRET123" not in str(e), str(e)
        else:
            raise AssertionError(f"accepted {bad}")


def t_a_body_shorter_than_its_content_length_is_an_error():
    def short(handler) -> None:
        handler.send_response(200)
        handler.send_header("Content-Length", "1000")
        handler.end_headers()
        handler.wfile.write(b"short")
        handler.wfile.flush()
        handler.close_connection = True

    srv = Recorder({"/short": short})
    try:
        refused(lambda: transport.request("GET", srv.url + "/short", timeout=5), "1000")
    finally:
        srv.stop()


def t_loopback_requests_never_go_through_a_proxy():
    srv = Recorder({"/a": (200, {}, b"direct")})
    saved = {k: os.environ.get(k) for k in ("http_proxy", "HTTP_PROXY", "no_proxy", "NO_PROXY")}
    try:
        for k in saved:
            os.environ.pop(k, None)
        os.environ["http_proxy"] = os.environ["HTTP_PROXY"] = "http://127.0.0.1:9"   # nothing there
        assert transport.request("GET", srv.url + "/a", token="t", timeout=5).body == b"direct"
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
        srv.stop()

def t_an_invalid_header_value_never_echoes_the_token():
    """Phase 2's note: a ValueError from http.client (an invalid header value) carries the
    value itself; the error says what failed without it."""
    secret = "tok-secret-0123\nX-Evil: 1"
    try:
        transport.request("GET", "http://127.0.0.1:9/x", token=secret, timeout=2)
    except transport.TransportError as e:
        assert "tok-secret" not in str(e) and "Evil" not in str(e), str(e)
        assert "127.0.0.1:9" in str(e), str(e)
        return
    raise AssertionError("an invalid header value was sent")


# ---- allowlisted cross-origin redirects (feature_open_source_release FR-3, NFR-2, Task 1.1) ----
# A and B are ScriptedServer (TM-1, APPROVED 2026-11-24): A is 127.0.0.1, B is "localhost" on
# another port, so a hop from A to B changes origin.
def _pair() -> tuple[ScriptedServer, ScriptedServer]:
    return ScriptedServer("127.0.0.1"), ScriptedServer("localhost")


def _stop(*servers) -> None:
    for s in servers:
        s.stop()


def t6_an_allowlisted_cross_origin_redirect_is_followed_without_the_token():
    a, b = _pair()
    a.route("/dl", 302, Location=b.url + "/asset?sig=SIGNED")
    b.route("/asset", 200, b"asset bytes")
    try:
        r = transport.request("GET", a.url + "/dl", token="t0ken",
                              redirect_hosts=frozenset({"localhost"}))
        assert (r.status, r.body) == (200, b"asset bytes"), r
        assert a.authorizations() == ["token t0ken"], a.seen
        assert b.authorizations() == [None], f"the token reached the other origin: {b.seen}"
        assert "SIGNED" not in r.url and r.url == a.url + "/dl", \
            "Response.url carries the other origin's signed URL"
    finally:
        _stop(a, b)


def t6_the_token_is_never_regained_after_leaving_its_origin():
    a, b = _pair()
    a.route("/dl", 302, Location=b.url + "/hop")
    b.route("/hop", 302, Location=a.url + "/back")
    a.route("/back", 200, b"home again")
    try:
        r = transport.request("GET", a.url + "/dl", token="t0ken",
                              redirect_hosts=frozenset({"localhost", "127.0.0.1"}))
        assert r.body == b"home again", r
        assert a.authorizations() == ["token t0ken", None], a.seen
        assert b.authorizations() == [None], b.seen
    finally:
        _stop(a, b)


def t6_an_error_status_from_the_other_origin_does_not_carry_its_url():
    a, b = _pair()
    a.route("/dl", 302, Location=b.url + "/gone?sig=SIGNED")
    b.route("/gone", 403, b"expired")
    try:
        r = transport.request("GET", a.url + "/dl", redirect_hosts=frozenset({"localhost"}))
        assert r.status == 403 and "SIGNED" not in r.url, r
    finally:
        _stop(a, b)


def t7_ec2_a_redirect_to_an_unlisted_host_is_refused_naming_the_requested_url():
    a, b = _pair()
    target = b.url + "/x"
    a.route("/go", 302, Location=target)
    b.route("/x", 200, b"elsewhere")
    try:
        for hosts in (frozenset(), frozenset({"releases.example.com"})):
            try:
                transport.request("GET", a.url + "/go", token="t", redirect_hosts=hosts)
            except transport.TransportError as e:
                assert a.url + "/go" in str(e), str(e)
                assert target not in str(e) and f":{b.server_address[1]}" not in str(e), str(e)
                assert "another host" in str(e), str(e)
            else:
                raise AssertionError("a redirect to an unlisted host was followed")
        assert b.seen == [], "the request reached the unlisted host"
    finally:
        _stop(a, b)


def t7_ec4_a_redirect_target_with_credentials_is_refused():
    a, b = _pair()
    a.route("/go", 302, Location=b.url.replace("://", "://u:pw-SECRET@") + "/x")
    b.route("/x", 200, b"x")
    try:
        refused(lambda: transport.request("GET", a.url + "/go",
                                          redirect_hosts=frozenset({"localhost"})), "credentials")
        try:
            transport.request("GET", a.url + "/go", redirect_hosts=frozenset({"localhost"}))
        except transport.TransportError as e:
            assert "pw-SECRET" not in str(e), str(e)
        assert b.seen == [], b.seen
    finally:
        _stop(a, b)


def t7_ec1_a_redirect_to_plain_http_off_loopback_is_refused():
    a = ScriptedServer()
    a.route("/go", 302, Location="http://releases.example.com/x")
    try:
        refused(lambda: transport.request("GET", a.url + "/go",
                                          redirect_hosts=frozenset({"releases.example.com"})),
                a.url + "/go", "http")
    finally:
        a.stop()


def t7_ec3_a_chain_longer_than_three_hops_is_refused():
    a = ScriptedServer()
    for n in range(1, 5):
        a.route(f"/{n}", 302, Location=f"/{n + 1}")
    a.route("/5", 200, b"end")
    a.route("/9", 302, Location="/9")                       # a loop
    try:
        assert transport.request("GET", a.url + "/2").body == b"end", "3 hops must be followed"
        refused(lambda: transport.request("GET", a.url + "/1"), a.url + "/1",
                f"more than {transport.MAX_REDIRECTS}")
        refused(lambda: transport.request("GET", a.url + "/9"), "more than")
    finally:
        a.stop()


def t8_a_signed_query_in_a_refused_redirect_is_never_echoed():
    a, b = _pair()
    a.route("/go", 302, Location=b.url + "/x?sig=SECRET-SIG")
    try:
        try:
            transport.request("GET", a.url + "/go", token="t")
        except transport.TransportError as e:
            assert "SECRET-SIG" not in str(e), str(e)
        else:
            raise AssertionError("not refused")
    finally:
        _stop(a, b)


def t8_m1_a_redirect_urllib_will_not_follow_never_puts_its_url_in_an_answer():
    """A Location with another scheme is refused by urllib before our handler sees it; the
    answer must not become a Response naming that target."""
    a = ScriptedServer()
    a.route("/weird", 302, Location="gopher://evil.example/x?sig=SECRET-SIG")
    a.route("/weird-big", 302, b"x" * 100, Location="gopher://evil.example/x?sig=SECRET-SIG")
    try:
        for path, cap in (("/weird", None), ("/weird-big", 10)):
            try:
                r = transport.request("GET", a.url + path, token="t", max_bytes=cap)
            except transport.TransportError as e:
                assert "SECRET-SIG" not in str(e) and a.url + path in str(e), str(e)
                assert e.kind == transport.KIND_REDIRECT, e.kind
                assert e.__cause__ is None and e.__suppress_context__, "the target is chained"
            else:
                raise AssertionError(f"answered {r.status} {r.url}")
    finally:
        a.stop()


def t_errors_carry_a_kind_not_just_text():
    a = ScriptedServer()
    a.route("/redirect-named/big", 200, b"x" * 100)
    try:
        try:
            transport.request("GET", a.url + "/redirect-named/big", max_bytes=10)
        except transport.TransportError as e:
            assert e.kind == transport.KIND_TOO_LARGE, e.kind
        else:
            raise AssertionError("not capped")
    finally:
        a.stop()


def t_l1_leaving_the_origin_drops_proxy_credentials_too():
    import urllib.request
    handler = transport._AllowlistRedirect("http://127.0.0.1:9/a", frozenset({"localhost"}))
    req = urllib.request.Request("http://127.0.0.1:9/a", headers={
        "Authorization": "token t", "Proxy-Authorization": "Basic cHJveHk6cHc="})
    new = handler.redirect_request(req, None, 302, "Found", {}, "http://localhost:9/b")
    assert new is not None and handler.left_origin
    assert not new.has_header("Authorization") and not new.has_header("Proxy-authorization"), \
        new.header_items()
    same = transport._AllowlistRedirect("http://127.0.0.1:9/a", frozenset())
    kept = same.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:9/b")
    assert kept.get_header("Authorization") == "token t", "a same-origin hop keeps the token"


def t_the_redirect_decision_is_a_pure_rule():
    """Task 1.1's pure helper: None to follow, else the reason (never the target URL)."""
    rule = transport.redirect_refusal
    gh = frozenset({"release-assets.githubusercontent.com"})
    src = "https://github.com/o/r/releases/download/v1/a.zip"
    assert rule(src, "https://release-assets.githubusercontent.com/x?sig=1", gh, 1) is None
    assert rule(src, "https://github.com/o/r/other", frozenset(), 1) is None   # same origin
    for target, words in (("https://evil.example/x", "another host"),
                          ("http://release-assets.githubusercontent.com/x", "http"),
                          ("https://u:p@release-assets.githubusercontent.com/x", "credentials"),
                          ("https://release-assets.githubusercontent.com:bad/x", "malformed"),
                          ("https://RELEASE-ASSETS.githubusercontent.com.evil.example/",
                           "another")):
        why = rule(src, target, gh, 1)
        assert why is not None and words in why, (target, why)
        assert "u:p" not in why and "?" not in why, why
    assert rule(src, "https://release-assets.githubusercontent.com/x", gh,
                transport.MAX_REDIRECTS + 1) is not None
    assert rule("https://h.example/a", "http://localhost:9/x", frozenset({"localhost"}), 1), \
        "https -> http (even loopback) is a downgrade"
    assert rule("http://127.0.0.1:9/a", "http://localhost:9/x", frozenset({"localhost"}), 1) \
        is None, "a loopback test chain may stay on http"


if __name__ == "__main__":
    fx.run([t6_an_allowlisted_cross_origin_redirect_is_followed_without_the_token,
            t6_the_token_is_never_regained_after_leaving_its_origin,
            t6_an_error_status_from_the_other_origin_does_not_carry_its_url,
            t7_ec2_a_redirect_to_an_unlisted_host_is_refused_naming_the_requested_url,
            t7_ec4_a_redirect_target_with_credentials_is_refused,
            t7_ec1_a_redirect_to_plain_http_off_loopback_is_refused,
            t7_ec3_a_chain_longer_than_three_hops_is_refused,
            t8_a_signed_query_in_a_refused_redirect_is_never_echoed,
            t_the_redirect_decision_is_a_pure_rule,
            t8_m1_a_redirect_urllib_will_not_follow_never_puts_its_url_in_an_answer,
            t_errors_carry_a_kind_not_just_text,
            t_l1_leaving_the_origin_drops_proxy_credentials_too,
            t_an_invalid_header_value_never_echoes_the_token,
            t_only_https_or_loopback_http_is_accepted, t_the_token_is_an_authorization_header,
            t_a_same_host_redirect_is_followed_with_the_token,
            t_a_redirect_to_another_host_is_refused_and_the_token_never_leaves,
            t_an_error_status_is_returned_not_raised, t_post_sends_the_body_and_headers,
            t_a_body_over_the_cap_is_refused, t_a_timeout_is_a_transport_error,
            t_a_refused_connection_is_a_transport_error,
            t_a_credential_in_the_url_is_refused_without_echoing_it,
            t_a_malformed_url_is_a_transport_error_not_a_crash,
            t_a_body_shorter_than_its_content_length_is_an_error,
            t_loopback_requests_never_go_through_a_proxy])
