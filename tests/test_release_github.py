#!/usr/bin/env python3
"""Tests for the `github` channel source (feature_open_source_release Phase 1, Tasks 1.2/1.3):
igorlm/release/github.py (URL shapes) and channel.py's github head and rate-limit answers.

  * T-1   https://github.com/<o>/<r>: API on api.github.com, assets on the download route,
          the asset hosts allowlisted for the redirect;
  * T-2   any other https host (or a loopback test server) is GitHub Enterprise: API under
          <host>/api/v3, no redirect host allowed;
  * T-3 / EC-12  a URL that is not https://<host>/<owner>/<repo> is refused naming the shape,
          never echoing userinfo or a query;
  * T-10  the head is the highest v<semver> non-draft release carrying manifest.<channel>.json;
  * T-11 / EC-10  an empty list is "not-found" naming the channel;
  * T-12 / NFR-5  a list shorter than a page costs exactly one API request; the API request
          carries GitHub's API headers;
  * EC-11 a full first page reads page 2 and stops at GITHUB_MAX_PAGES;
  * T-9 / EC-8 / EC-9  a 403 with x-ratelimit-remaining 0, or a 429/403 with retry-after, is
          "rate-limited" naming when to retry and that the anonymous limit is per network
          address; a plain 403 stays "http"; a Forgejo 429 is classified the same way.

StaticServer serves a directory laid out in GitHub Enterprise's route shapes (test data, not a
stub). ScriptedServer is TM-1 (APPROVED by the user 2026-11-24): scripted rate-limit answers.

Run: python3 tests/test_release_github.py
"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_client_fixture import (Published, ScriptedServer, StaticServer,  # noqa: E402
                                    write_github)
from release_fixture import ROOT  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm.release import channel, github  # noqa: E402

API_PATH = "/api/v3/repos/o/r/releases"


def refused(fn, reason: str, *words: str) -> channel.ChannelError:
    try:
        fn()
    except channel.ChannelError as e:
        assert e.reason == reason, (e.reason, str(e))
        for w in words:
            assert w in str(e), (w, str(e))
        return e
    raise AssertionError(f"not refused; expected {reason}")


def repo_refused(url: str) -> str:
    try:
        github.parse_repo_url(url)
    except github.RepoUrlError as e:
        return str(e)
    raise AssertionError(f"{url!r} was accepted")


def rel(version: str) -> Published:
    """A release's three files as bytes (the head lookup never verifies them)."""
    return Published(version, b"zip " + version.encode(), b"manifest " + version.encode(),
                     b"sig " + version.encode())


def cfg(url: str, ch: str = "stable") -> channel.ChannelConfig:
    return channel.ChannelConfig(channel=ch, url=url, source=channel.GITHUB)


# ---- T-1..T-3: URL shapes -------------------------------------------------------------------
def t1_github_com_maps_to_the_api_host_and_the_download_route():
    repo = github.parse_repo_url("https://github.com/o/r")
    assert repo.api("/releases?per_page=100&page=1") == \
        "https://api.github.com/repos/o/r/releases?per_page=100&page=1", repo
    assert repo.download("v1.2.3", "a.zip") == \
        "https://github.com/o/r/releases/download/v1.2.3/a.zip"
    assert repo.redirect_hosts == github.REDIRECT_HOSTS
    assert "release-assets.githubusercontent.com" in github.REDIRECT_HOSTS   # spike 1.0
    assert github.parse_repo_url("https://GitHub.com/o/r/").api("") == \
        "https://api.github.com/repos/o/r"
    assert github.API_HEADERS["Accept"] == "application/vnd.github+json"
    assert github.API_HEADERS["X-GitHub-Api-Version"] == "2022-11-28"


def t2_any_other_host_is_github_enterprise_with_no_redirect_host():
    repo = github.parse_repo_url("http://127.0.0.1:8123/o/r")
    assert repo.api("/releases") == "http://127.0.0.1:8123/api/v3/repos/o/r/releases", repo
    assert repo.download("v1.0.0", "m.json") == \
        "http://127.0.0.1:8123/o/r/releases/download/v1.0.0/m.json"
    assert repo.redirect_hosts == frozenset(), repo.redirect_hosts
    ghe = github.parse_repo_url("https://ghe.example.com/team/igorlm")
    assert ghe.api("") == "https://ghe.example.com/api/v3/repos/team/igorlm", ghe
    assert ghe.redirect_hosts == frozenset()


def t3_ec12_a_url_that_is_not_owner_repo_is_refused_without_echoing_secrets():
    for bad in ("http://github.com/o/r", "https://github.com/o", "https://github.com/o/r/x",
                "https://github.com/o/r.git", "https://github.com/o/r?tab=SECRETQ",
                "https://github.com/o/r#frag", "https://github.com/../r",
                "https://github.com/o/r b", "https://www.github.com/o/r",
                "ftp://github.com/o/r", "github.com/o/r"):
        msg = repo_refused(bad)
        assert "SECRETQ" not in msg, msg
    msg = repo_refused("https://u:pw-SECRET@github.com/o/r")
    assert "pw-SECRET" not in msg and "credentials" in msg, msg
    msg = repo_refused("https://github.com/o/r/x")
    assert "https://github.com/<owner>/<repo>" in msg, msg


# ---- T-10..T-12, EC-10, EC-11: the head over a GitHub-shaped StaticServer -----------------------
class _Served:
    """A GitHub-shaped directory (write_github) served by StaticServer; removed on close."""

    def __init__(self, releases, **kw) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="gh-shape-")
        write_github(self._tmp.name, releases, **kw)
        self.srv = StaticServer(self._tmp.name)

    def close(self) -> None:
        self.srv.stop()
        self._tmp.cleanup()


def _serve(releases, **kw) -> tuple[StaticServer, "_Served"]:
    served = _Served(releases, **kw)
    return served.srv, served


def _api_calls(srv: StaticServer) -> list[str]:
    return [p for p, _a in srv.seen if p.startswith(API_PATH)]


def t10_the_head_is_the_highest_non_draft_release_carrying_the_manifest():
    odd = [{"tag_name": "v9.9.9", "draft": False, "assets": [{"name": "igorlm-9.9.9.zip"}]},
           {"tag_name": "nightly", "draft": False, "assets": [{"name": "manifest.stable.json"}]}]
    srv, served = _serve([(rel("1.0.0"), False), (rel("1.10.0"), False), (rel("1.9.0"), False),
                        (rel("2.0.0"), True)], extra=odd)
    try:
        head = channel.find_head(cfg(srv.url + "/o/r"))
        assert (head.tag, head.version) == ("v1.10.0", "1.10.0"), head
        assert head.manifest_url == srv.url + "/o/r/releases/download/v1.10.0/manifest.stable.json"
        assert head.signature_url == head.manifest_url + ".minisig"
        assert channel.fetch(cfg(srv.url + "/o/r"), head.manifest_url, max_bytes=100) == \
            b"manifest 1.10.0"
    finally:
        served.close()


def t11_ec10_an_empty_list_is_not_found_naming_the_channel():
    srv, served = _serve([])
    try:
        refused(lambda: channel.find_head(cfg(srv.url + "/o/r")), "not-found", "stable")
        refused(lambda: channel.find_head(cfg(srv.url + "/o/r", ch="beta")), "not-found", "beta")
    finally:
        served.close()


def t12_a_short_list_costs_one_api_request_with_the_api_headers():
    srv, served = _serve([(rel("1.0.0"), False), (rel("1.1.0"), False), (rel("1.2.0"), False)])
    hdrs = ScriptedServer()
    hdrs.route(API_PATH, 200, b"[]")
    try:
        channel.find_head(cfg(srv.url + "/o/r"))
        calls = _api_calls(srv)
        assert len(calls) == 1, srv.seen
        assert f"per_page={channel.GITHUB_PAGE_SIZE}" in calls[0] and "page=1" in calls[0], calls
        refused(lambda: channel.find_head(cfg(hdrs.url + "/o/r")), "not-found")
        sent = hdrs.seen[0][1]
        assert sent.get("accept") == "application/vnd.github+json", sent
        assert sent.get("x-github-api-version") == "2022-11-28", sent
        assert sent.get("user-agent") == github.USER_AGENT, sent
        assert "authorization" not in sent, sent
    finally:
        served.close()
        hdrs.stop()


def ec11_a_full_first_page_reads_page_two_and_stops_at_the_page_cap():
    full = [{"tag_name": f"v0.0.{n}", "draft": False, "assets": []}
            for n in range(channel.GITHUB_PAGE_SIZE - 1)]
    srv, served = _serve([(rel("1.4.0"), False)], extra=full)
    try:
        head = channel.find_head(cfg(srv.url + "/o/r"))
        assert head.version == "1.4.0", head
        calls = _api_calls(srv)
        assert len(calls) == channel.GITHUB_MAX_PAGES == 2, calls
        assert "page=2" in calls[1], calls
    finally:
        served.close()


def t_a_list_that_is_not_a_list_of_releases_is_a_listing_error():
    srv = ScriptedServer()
    srv.route(API_PATH, 200, b'{"message": "Not Found"}')
    try:
        refused(lambda: channel.find_head(cfg(srv.url + "/o/r")), "listing")
    finally:
        srv.stop()


# ---- T-9, EC-8, EC-9: rate limits (ScriptedServer, TM-1) -----------------------------------
def t9_ec8_a_used_up_primary_limit_is_rate_limited_with_the_reset_time():
    reset = int(time.time()) + 1800
    srv = ScriptedServer()
    srv.route(API_PATH, 403, b'{"message": "API rate limit exceeded"}',
              x_ratelimit_limit="60", x_ratelimit_remaining="0", x_ratelimit_reset=str(reset))
    try:
        e = refused(lambda: channel.find_head(cfg(srv.url + "/o/r")), "rate-limited",
                    time.strftime("%H:%M", time.localtime(reset)), "network address")
        assert srv.url + API_PATH in str(e), str(e)
        assert len(srv.seen) == 1, "a rate-limited answer was retried"
    finally:
        srv.stop()


def t9_ec9_a_secondary_limit_with_retry_after_is_rate_limited():
    srv = ScriptedServer()
    srv.route(API_PATH, 429, b"slow down", retry_after="120")
    srv.route("/o/r/releases/download/v1.0.0/manifest.stable.json", 403, b"", retry_after="60")
    try:
        refused(lambda: channel.find_head(cfg(srv.url + "/o/r")), "rate-limited", "120 s")
        refused(lambda: channel.fetch(cfg(srv.url + "/o/r"),
                                      srv.url + "/o/r/releases/download/v1.0.0/"
                                                "manifest.stable.json", max_bytes=100),
                "rate-limited", "60 s")
    finally:
        srv.stop()


def t9_a_plain_403_stays_http_and_a_forgejo_429_is_rate_limited_too():
    srv = ScriptedServer()
    srv.route(API_PATH, 403, b"forbidden")
    srv.route("/api/v1/repos/o/r/releases", 429, b"", retry_after="30")
    try:
        refused(lambda: channel.find_head(cfg(srv.url + "/o/r")), "http", "403")
        forgejo = channel.ChannelConfig(channel="pilot", url=srv.url + "/o/r",
                                        source=channel.FORGEJO)
        refused(lambda: channel.find_head(forgejo), "rate-limited", "30 s")
    finally:
        srv.stop()


def t9_the_rate_limit_rule_is_a_pure_function():
    rule = channel.rate_limit_message
    assert rule(403, {}) is None and rule(500, {"retry-after": "5"}) is None
    assert rule(403, {"x-ratelimit-remaining": "12", "x-ratelimit-reset": "1"}) is None
    assert "5 s" in rule(429, {"retry-after": "5"})
    assert "later" in rule(429, {"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"})
    assert "later" in rule(403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "soon"})
    at = rule(403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "2000000000"})
    assert time.strftime("%H:%M", time.localtime(2000000000)) in at, at
    for odd in ("9" * 30, "9" * 5000, "\xb2", "-5", " "):      # never a traceback (H1)
        assert "later" in rule(403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": odd})
        assert "later" in rule(429, {"retry-after": odd})


def t_a_github_com_channel_allows_only_githubs_asset_hosts():
    gh = channel.ChannelConfig(channel="stable", url="https://github.com/o/r",
                               source=channel.GITHUB, token="leaked")
    token, hosts, headers = channel._request_options(gh, "https://github.com/o/r/x")
    assert (token, hosts) == (None, github.REDIRECT_HOSTS), (token, hosts)
    assert headers == {"User-Agent": github.USER_AGENT}, headers
    fj = channel.ChannelConfig(channel="pilot", url="https://git.example/o/r",
                               source=channel.FORGEJO, token="t")
    assert channel._request_options(fj, "https://git.example/x")[:2] == ("t", frozenset())


def t_the_github_list_json_is_read_with_the_documented_fields():
    """The three fields the head rule reads are the ones spike 1.0 saw on GitHub's list."""
    doc = [{"tag_name": "v1.0.0", "draft": False, "prerelease": True,
            "assets": [{"name": "manifest.stable.json"}]}]
    assert channel._best_release(doc, "manifest.stable.json") == ("v1.0.0", "1.0.0")


if __name__ == "__main__":
    fx.run([t1_github_com_maps_to_the_api_host_and_the_download_route,
            t2_any_other_host_is_github_enterprise_with_no_redirect_host,
            t3_ec12_a_url_that_is_not_owner_repo_is_refused_without_echoing_secrets,
            t10_the_head_is_the_highest_non_draft_release_carrying_the_manifest,
            t11_ec10_an_empty_list_is_not_found_naming_the_channel,
            t12_a_short_list_costs_one_api_request_with_the_api_headers,
            ec11_a_full_first_page_reads_page_two_and_stops_at_the_page_cap,
            t_a_list_that_is_not_a_list_of_releases_is_a_listing_error,
            t9_ec8_a_used_up_primary_limit_is_rate_limited_with_the_reset_time,
            t9_ec9_a_secondary_limit_with_retry_after_is_rate_limited,
            t9_a_plain_403_stays_http_and_a_forgejo_429_is_rate_limited_too,
            t9_the_rate_limit_rule_is_a_pure_function,
            t_a_github_com_channel_allows_only_githubs_asset_hosts,
            t_the_github_list_json_is_read_with_the_documented_fields])
