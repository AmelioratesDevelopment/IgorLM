#!/usr/bin/env python3
"""Tests for igorlm/release/check.py: the update check (feature_release_updates FR-6, FR-10;
Task 2.9's `check`).

  * T-12  a channel with a newer version answers `available 0.9.4`;
  * T-13  equal answers `current`; lower is refused `downgrade`; a min_version above the running
          version is refused `min-version`; a requires_python above the interpreter is refused
          `python`;
  * T-14  a manifest whose channel differs from the configured one, or whose product is not
          igorlm, is refused and named;
  * EC-4  a manifest older (`published`) than the newest seen for the channel is refused `replay`;
  * EC-5  a manifest listed but answering 404 (withdrawn between list and download): the listing
          is retried once, then FAILED "channel is being published, try again"; a manifest that
          is back on the retry is used;
  * EC-11 pilot 0.9.6 -> stable 0.9.4: "stable is at 0.9.4, you have 0.9.6";
  * a signature by an unknown key, a tampered manifest, and a release tag that does not match the
    signed version are refused before anything else is believed;
  * feature_open_source_release T-13: a github channel (a GitHub-shaped StaticServer, test data)
    answers `available`, with the archive on the download route and one API request; T-14 /
    EC-5: a token in the environment (and a stored one) is never sent to it.

The keys are real Ed25519 keys; the static channel is a real loopback server; ForgejoReleases is
TM-2 (APPROVED 2026-11-23).

Run: <venv>/bin/python tests/test_release_check.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_client_fixture import (ForgejoReleases, StaticServer, publish,  # noqa: E402
                                    write_github, write_static)
from release_fixture import ROOT, MinisignKey  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm.release import channel, check, tree, verify  # noqa: E402

KEY = MinisignKey()
RING = verify.keyring([KEY.public_text()])
PY = (3, 12)


def forgejo(*releases, ch: str = "pilot") -> ForgejoReleases:
    srv = ForgejoReleases()
    for rel in releases:
        srv.add(rel, ch)
    return srv


def run(srv, *, current="0.9.3", seen=None, ch="pilot", ring=RING, python=PY) -> check.Answer:
    cfg = channel.ChannelConfig(channel=ch, url=srv.url, source="forgejo", token="t")
    return check.check(cfg, current=current, seen=seen, ring=ring, python=python, timeout=5)


def t12_a_newer_version_is_available():
    srv = forgejo(publish(KEY, "0.9.3"), publish(KEY, "0.9.4"))
    try:
        a = run(srv)
        assert (a.status, a.version) == ("available", "0.9.4"), a
        assert a.line() == "available 0.9.4", a.line()
        assert a.manifest is not None and a.manifest.version == "0.9.4"
        assert a.manifest_url.endswith("/releases/download/v0.9.4/manifest.pilot.json")
    finally:
        srv.stop()


def t13_equal_is_current_and_the_refusals_are_typed():
    srv = forgejo(publish(KEY, "0.9.4"))
    try:
        assert run(srv, current="0.9.4").line() == "current 0.9.4"
        low = run(srv, current="0.9.6")
        assert (low.status, low.reason) == ("refused", "downgrade"), low
    finally:
        srv.stop()
    srv = forgejo(publish(KEY, "0.9.5", min_version="0.9.4"))
    try:
        a = run(srv, current="0.9.3")
        assert (a.status, a.reason) == ("refused", "min-version"), a
        assert "0.9.4" in a.message, a.message
    finally:
        srv.stop()
    srv = forgejo(publish(KEY, "0.9.5", requires_python="3.99"))
    try:
        a = run(srv)
        assert (a.status, a.reason) == ("refused", "python"), a
        assert "3.99" in a.message and "3.12" in a.message, a.message
    finally:
        srv.stop()


def t14_another_channel_or_product_is_refused_and_named():
    srv = forgejo(publish(KEY, "0.9.4", channel="stable"), ch="pilot")
    try:
        a = run(srv)
        assert (a.status, a.reason) == ("refused", "channel"), a
        assert "stable" in a.message and "pilot" in a.message, a.message
    finally:
        srv.stop()
    srv = forgejo(publish(KEY, "0.9.4", product="notigorlm"))
    try:
        a = run(srv)
        assert (a.status, a.reason) == ("refused", "product"), a
        assert "notigorlm" in a.message
    finally:
        srv.stop()


def ec4_an_older_published_than_seen_is_a_replay():
    srv = forgejo(publish(KEY, "0.9.4", published="2026-11-20T00:00:00Z"))
    try:
        a = run(srv, seen="2026-11-21T00:00:00Z")
        assert (a.status, a.reason) == ("refused", "replay"), a
        ok = run(srv, seen="2026-11-20T00:00:00Z")
        assert ok.status == "available", ok
        assert ok.published == "2026-11-20T00:00:00Z"
    finally:
        srv.stop()


def ec5_a_withdrawn_manifest_is_retried_once_then_failed():
    srv = forgejo(publish(KEY, "0.9.4"))
    srv.withdrawn.add(("v0.9.4", "manifest.pilot.json"))
    try:
        a = run(srv)
        assert a.status == "failed", a
        assert "channel is being published, try again" in a.message, a.message
        assert srv.list_pages.count(1) == 2, srv.list_pages
    finally:
        srv.stop()


def ec5_a_manifest_withdrawn_once_is_found_on_the_retry():
    srv = forgejo(publish(KEY, "0.9.4"))
    srv.withdrawn_once.add(("v0.9.4", "manifest.pilot.json"))
    try:
        a = run(srv)
        assert a.line() == "available 0.9.4", a
        assert srv.list_pages.count(1) == 2, srv.list_pages
    finally:
        srv.stop()


def ec11_switching_to_a_lower_channel_explains_and_changes_nothing():
    srv = forgejo(publish(KEY, "0.9.4", channel="stable"), ch="stable")
    try:
        a = run(srv, current="0.9.6", ch="stable")
        assert (a.status, a.reason) == ("refused", "downgrade"), a
        assert "stable is at 0.9.4, you have 0.9.6" in a.message, a.message
    finally:
        srv.stop()


def t_an_unknown_key_or_a_tampered_manifest_is_refused():
    other = MinisignKey()
    srv = forgejo(publish(other, "0.9.4"))
    try:
        a = run(srv)
        assert (a.status, a.reason) == ("refused", "signature"), a
        assert other.key_id_hex in a.message, a.message
    finally:
        srv.stop()
    rel = publish(KEY, "0.9.4")
    rel.manifest = rel.manifest.replace(b'"0.9.4"', b'"0.9.5"', 1)
    srv = forgejo(rel)
    try:
        a = run(srv)
        assert (a.status, a.reason) == ("refused", "signature"), a
    finally:
        srv.stop()


def t_a_tag_that_does_not_match_the_signed_version_is_refused():
    srv = ForgejoReleases()
    rel = publish(KEY, "0.9.3")
    srv.releases["v0.9.9"] = {"manifest.pilot.json": rel.manifest,
                              "manifest.pilot.json.minisig": rel.signature}
    try:
        a = run(srv, current="0.9.2")
        assert (a.status, a.reason) == ("refused", "tag"), a
    finally:
        srv.stop()


def t_a_static_channel_is_checked_the_same_way():
    with tempfile.TemporaryDirectory() as tmp:
        write_static(tmp, publish(KEY, "0.9.4"))
        srv = StaticServer(tmp)
        try:
            cfg = channel.ChannelConfig(channel="pilot", url=srv.url + "/", source="static",
                                        token=None)
            a = check.check(cfg, current="0.9.3", seen=None, ring=RING, python=PY, timeout=5)
            assert a.line() == "available 0.9.4", a
        finally:
            srv.stop()


def t_an_empty_channel_fails_plainly():
    srv = ForgejoReleases()
    try:
        a = run(srv)
        assert a.status == "failed" and "pilot" in a.message, a
    finally:
        srv.stop()


# ---- the github source (feature_open_source_release T-13, T-14 / EC-5) ----------------------
def _github_check(tmp: str, env: dict) -> tuple[check.Answer, StaticServer]:
    """Check a GitHub-shaped StaticServer (test data, no stub) holding signed 1.0.0 and 1.1.0
    stable releases, as a 1.0.0 install whose channel is resolved from `env` and a config dir
    that holds a stored token too."""
    site, config = os.path.join(tmp, "site"), os.path.join(tmp, "config")
    os.makedirs(config)
    write_github(site, [(publish(KEY, "1.0.0", channel="stable"), False),
                        (publish(KEY, "1.1.0", channel="stable"), False)])
    srv = StaticServer(site)
    channel.write_token(config, "stored-throwaway")
    info = tree.ReleaseInfo("1.0.0", "", 1, "3.11", "stable", "github", srv.url + "/o/r")
    cfg = channel.resolve(info, config, env)
    return check.check(cfg, current="1.0.0", seen=None, ring=RING, python=PY, timeout=5), srv


def t13_a_github_channel_is_checked_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        a, srv = _github_check(tmp, {})
        try:
            assert a.line() == "available 1.1.0", a
            assert a.manifest is not None and a.manifest_url is not None
            archive = channel.resolve_url(a.manifest_url, a.manifest.archive.url)
            assert archive == srv.url + "/o/r/releases/download/v1.1.0/igorlm-1.1.0.zip", archive
            api = [p for p, _a in srv.seen if p.startswith("/api/v3/")]
            assert len(api) == 1, srv.seen
        finally:
            srv.stop()


def t14_ec5_a_token_in_the_environment_is_never_sent_to_a_github_channel():
    with tempfile.TemporaryDirectory() as tmp:
        a, srv = _github_check(tmp, {"IGORLM_RELEASE_TOKEN": "secret"})
        try:
            assert a.line() == "available 1.1.0", a
            assert srv.seen and all(auth is None for _p, auth in srv.seen), srv.seen
        finally:
            srv.stop()


if __name__ == "__main__":
    fx.run([t12_a_newer_version_is_available, t13_equal_is_current_and_the_refusals_are_typed,
            t14_another_channel_or_product_is_refused_and_named,
            ec4_an_older_published_than_seen_is_a_replay,
            ec5_a_withdrawn_manifest_is_retried_once_then_failed,
            ec5_a_manifest_withdrawn_once_is_found_on_the_retry,
            ec11_switching_to_a_lower_channel_explains_and_changes_nothing,
            t_an_unknown_key_or_a_tampered_manifest_is_refused,
            t_a_tag_that_does_not_match_the_signed_version_is_refused,
            t_a_static_channel_is_checked_the_same_way, t_an_empty_channel_fails_plainly,
            t13_a_github_channel_is_checked_end_to_end,
            t14_ec5_a_token_in_the_environment_is_never_sent_to_a_github_channel])
