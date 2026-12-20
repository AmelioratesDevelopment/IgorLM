#!/usr/bin/env python3
"""Tests for igorlm/release/channel.py: channel configuration and every network read of the
client (feature_release_updates FR-5, NFR-5, D-A11; Task 2.2).

  * T-10  resolution order per field: RELEASE.json defaults < <config>/release-channel.json <
          IGORLM_RELEASE_URL / _CHANNEL / _TOKEN;
  * T-11  a fetch from a loopback server carries the token as `Authorization: token`; a URL on
          another host than the channel's never gets it; a redirect to another host is refused
          before the token can travel; `http:` to a non-loopback host is refused;
  * EC-2  a token file readable by group or others is refused with how to fix it (POSIX); on
          Windows the same file is accepted; the built-in token (shipped in the version tree)
          that is readable by others is made 0600 instead, since it is IgorLM's own file;
  * FR-5  token order: IGORLM_RELEASE_TOKEN, then <config>/release-token ("set"), then the
          token built into the running version's tree ("built in"), else "not set"; clearing
          the stored token falls back to the built-in; the built-in goes only to the built-in
          channel's own origin (a channel URL moved to another host gets no token);
  * EC-3  a server that never answers fails with "did not answer within N s";
  * the Forgejo head lookup (D-A11) picks the highest v<ver> release carrying the channel's
    manifest, skipping drafts, other channels and non-version tags, across pages (TM-2);
  * the static source reads <base>/manifest.<channel>.json from a loopback server or a local
    directory (file:// URL or plain path), never sending the token to a file;
  * feature_open_source_release: _best_release is the one head rule (T-4, EC-7: drafts, odd tags,
    releases without the manifest skipped, a prerelease eligible); a github channel never has a
    token, whatever the environment, the stored file or the built-in one says, and its state is
    "not used (public channel)" (T-5, EC-6); check_source_url is the one per-source URL rule;
  * write_settings / write_token write atomically, the token file 0600, and the config's repr
    never shows the token; a malformed token (a line break, from the environment or the file) is
    refused without quoting it; a channel URL carrying credentials is refused.

The servers are real loopback HTTP servers; ForgejoReleases is TM-2 (APPROVED 2026-11-23).

Run: python3 tests/test_release_channel.py
"""
import os
import pathlib
import socket
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_client_fixture import ForgejoReleases, StaticServer, release_json  # noqa: E402
from release_fixture import ROOT, symlink  # noqa: E402
from test_release_transport import Recorder  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.release import channel, tree  # noqa: E402

TOKEN = "s3cret-token-value"


def defaults(url: str = "https://git.example/o/r", ch: str = "pilot",
             source: str = "forgejo") -> tree.ReleaseInfo:
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "RELEASE.json"), "wb") as f:
            f.write(release_json("0.9.3", channel=ch, url=url, source=source))
        info = tree.read_info(tmp)
    assert info is not None
    return info


def cfg(url: str, source: str = "static", token: str | None = TOKEN,
        ch: str = "pilot") -> channel.ChannelConfig:
    return channel.ChannelConfig(channel=ch, url=url, source=source, token=token)


def refused(fn, reason: str, *words: str) -> channel.ChannelError:
    try:
        fn()
    except channel.ChannelError as e:
        assert e.reason == reason, (e.reason, str(e))
        for w in words:
            assert w in str(e), (w, str(e))
        assert TOKEN not in str(e), "an error quoted the token"
        return e
    raise AssertionError(f"not refused; expected {reason}")


def t10_resolution_order_per_field():
    with tempfile.TemporaryDirectory() as tmp:
        d = defaults()
        c = channel.resolve(d, tmp, {})
        assert (c.channel, c.url, c.source, c.token) == ("pilot", "https://git.example/o/r",
                                                         "forgejo", None), c
        channel.write_settings(tmp, channel="stable")
        c = channel.resolve(d, tmp, {})
        assert (c.channel, c.url) == ("stable", "https://git.example/o/r"), c
        channel.write_settings(tmp, url="https://mirror.example/o/r")
        c = channel.resolve(d, tmp, {})
        assert (c.channel, c.url) == ("stable", "https://mirror.example/o/r"), c
        channel.write_token(tmp, "from-file")
        env = {"IGORLM_RELEASE_CHANNEL": "pilot", "IGORLM_RELEASE_URL": "https://e.example/a/b"}
        c = channel.resolve(d, tmp, env)
        assert (c.channel, c.url, c.token) == ("pilot", "https://e.example/a/b", "from-file"), c
        c = channel.resolve(d, tmp, {**env, "IGORLM_RELEASE_TOKEN": "from-env"})
        assert c.token == "from-env"
        assert "from-env" not in repr(c) and "from-env" not in str(c)


def t10_bad_settings_are_refused_not_guessed():
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, channel.SETTINGS_FILE), "w") as f:
            f.write("{not json")
        refused(lambda: channel.resolve(defaults(), tmp, {}), "config", channel.SETTINGS_FILE)
        os.unlink(os.path.join(tmp, channel.SETTINGS_FILE))
        refused(lambda: channel.resolve(defaults(), tmp, {"IGORLM_RELEASE_CHANNEL": "Bad Name"}),
                "config", "channel")
        refused(lambda: channel.resolve(None, tmp, {}), "config", "no channel")
        refused(lambda: channel.write_settings(tmp, source="ftp"), "config", "source")


def t_the_token_file_is_0600_and_written_atomically():
    with tempfile.TemporaryDirectory() as tmp:
        channel.write_token(tmp, TOKEN)
        path = os.path.join(tmp, channel.TOKEN_FILE)
        if hostfiles.MODES_ENFORCED:      # Windows: private by its place in the profile, no mode
            assert os.stat(path).st_mode & 0o777 == 0o600, oct(os.stat(path).st_mode)
        assert sorted(os.listdir(tmp)) == [channel.TOKEN_FILE], os.listdir(tmp)
        assert channel.read_token(tmp, {}) == TOKEN
        channel.clear_token(tmp)
        assert channel.read_token(tmp, {}) is None
        refused(lambda: channel.write_token(tmp, "two\nlines"), "config", "one line")


def t_a_malformed_token_is_refused_without_quoting_it():
    with tempfile.TemporaryDirectory() as tmp:
        e = refused(lambda: channel.read_token(tmp, {"IGORLM_RELEASE_TOKEN": TOKEN + "\r"}),
                    "config", "IGORLM_RELEASE_TOKEN", "malformed")
        assert TOKEN not in str(e)
        path = os.path.join(tmp, channel.TOKEN_FILE)
        with open(path, "w") as f:
            f.write(TOKEN + "\nsecond-line\n")
        os.chmod(path, 0o600)
        e = refused(lambda: channel.read_token(tmp, {}), "config", path, "malformed")
        assert "second-line" not in str(e)


def t_a_channel_url_with_credentials_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        e = refused(lambda: channel.write_settings(tmp, url="https://u:pw@git.example/o/r"),
                    "config", "credentials")
        assert "pw" not in str(e)


def ec2_a_world_readable_token_file_is_refused_on_posix_only():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, channel.TOKEN_FILE)
        with open(path, "w") as f:
            f.write(TOKEN + "\n")
        os.chmod(path, 0o644)
        refused(lambda: channel.read_token(tmp, {}, system="linux"), "token-permissions",
                "chmod 600", path)
        assert channel.read_token(tmp, {}, system="windows") == TOKEN


BUILT_IN = "built-in-throwaway-0123"


def built_in_tree(tmp: str, token: str = BUILT_IN, mode: int = 0o600) -> str:
    """A version tree holding only the embedded channel token (what release.py build ships at
    tree.EMBEDDED_TOKEN); its root."""
    root = os.path.join(tmp, "versions", "0.9.3")
    path = tree.embedded_token_path(root)
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as f:
        f.write(token + "\n")
    os.chmod(path, mode)
    return root


def fr5_token_order_is_environment_then_set_then_built_in():
    with tempfile.TemporaryDirectory() as tmp:
        config = os.path.join(tmp, "config")
        os.makedirs(config)
        root, d = built_in_tree(tmp), defaults()
        c = channel.resolve(d, config, {}, release_root=root)
        assert (c.token, c.token_state) == (BUILT_IN, "built in"), c
        assert BUILT_IN not in repr(c) and BUILT_IN not in str(c), str(c)
        assert "token built in" in str(c), str(c)
        channel.write_token(config, TOKEN)
        c = channel.resolve(d, config, {}, release_root=root)
        assert (c.token, c.token_state) == (TOKEN, "set"), c.token_state
        c = channel.resolve(d, config, {"IGORLM_RELEASE_TOKEN": "env-throwaway"},
                            release_root=root)
        assert (c.token, c.token_state) == ("env-throwaway", "set"), c.token_state
        channel.clear_token(config)
        c = channel.resolve(d, config, {}, release_root=root)
        assert (c.token, c.token_state) == (BUILT_IN, "built in"), c.token_state
        assert os.path.isfile(tree.embedded_token_path(root)), "clearing removed the built-in"
        c = channel.resolve(d, config, {})
        assert (c.token, c.token_state) == (None, "not set"), "no release root, no built-in"


def fr5_the_built_in_token_is_only_for_the_built_in_channel_origin():
    with tempfile.TemporaryDirectory() as tmp:
        config = os.path.join(tmp, "config")
        os.makedirs(config)
        root, d = built_in_tree(tmp), defaults()
        env = {"IGORLM_RELEASE_URL": "https://git.example/other/repo"}
        assert channel.resolve(d, config, env, release_root=root).token == BUILT_IN
        channel.write_settings(config, url="https://mirror.example/o/r")
        c = channel.resolve(d, config, {}, release_root=root)
        assert (c.token, c.token_state) == (None, "not set"), "the built-in went to a mirror"
        c = channel.resolve(d, config, {"IGORLM_RELEASE_URL": "http://git.example/o/r"},
                            release_root=root)
        assert c.token is None, "the built-in went to another scheme"


def ec2_a_loose_built_in_token_is_made_private_not_refused():
    with tempfile.TemporaryDirectory() as tmp:
        root = built_in_tree(tmp, mode=0o644)
        c = channel.resolve(defaults(), tmp, {}, release_root=root)     # this system's rule
        assert c.token == BUILT_IN, c.token_state
        mode = os.stat(tree.embedded_token_path(root)).st_mode & 0o777
        assert mode == 0o600 or not hostfiles.MODES_ENFORCED, oct(mode)
        # the POSIX rule asked for by name takes the token on any host too (never a refusal)
        assert channel.resolve(defaults(), tmp, {}, system="linux",
                               release_root=root).token == BUILT_IN


def t_a_built_in_token_that_is_a_link_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        root = built_in_tree(tmp)
        path = tree.embedded_token_path(root)
        os.rename(path, os.path.join(tmp, "elsewhere"))
        symlink(os.path.join(tmp, "elsewhere"), path)
        refused(lambda: channel.resolve(defaults(), tmp, {}, release_root=root), "config", "link")


def t_a_malformed_built_in_token_is_refused_without_quoting_it():
    with tempfile.TemporaryDirectory() as tmp:
        root = built_in_tree(tmp, token="two " + TOKEN)
        refused(lambda: channel.resolve(defaults(), tmp, {}, release_root=root), "config",
                "malformed")


def t11_the_token_goes_to_the_channel_host_only():
    srv = Recorder({"/o/r/a": (200, {}, b"A")})
    other = Recorder({"/b": (200, {}, b"B")})
    try:
        c = cfg(srv.url + "/o/r", source="forgejo")
        assert channel.fetch(c, srv.url + "/o/r/a", max_bytes=10) == b"A"
        assert srv.seen[-1][2] == f"token {TOKEN}", srv.seen
        other_url = other.url.replace("127.0.0.1", "localhost") + "/b"
        assert channel.fetch(c, other_url, max_bytes=10) == b"B"
        assert other.seen[-1][2] is None, "the token went to another host"
    finally:
        srv.stop()
        other.stop()


def t11_a_redirect_to_another_host_is_refused_before_the_token_travels():
    other = Recorder({"/x": (200, {}, b"elsewhere")})
    srv = Recorder({"/o/r/go": (302, {"Location": other.url.replace("127.0.0.1", "localhost")
                                      + "/x"}, b"")})
    try:
        c = cfg(srv.url + "/o/r", source="forgejo")
        refused(lambda: channel.fetch(c, srv.url + "/o/r/go", max_bytes=10), "network",
                "another host")
        assert other.seen == []
        refused(lambda: channel.fetch(c, "http://git.example/o/r/a", max_bytes=10), "network",
                "only https")
    finally:
        srv.stop()
        other.stop()


def ec3_a_silent_server_times_out_with_a_plain_reason():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    try:
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/o/r"
        refused(lambda: channel.fetch(cfg(url), url + "/m", max_bytes=10, timeout=0.5),
                "network", "did not answer within 0.5 s")
    finally:
        sock.close()


def t_a_missing_file_is_not_found_and_an_error_status_is_http():
    srv = Recorder({"/o/r/boom": (500, {}, b"x")})
    try:
        c = cfg(srv.url + "/o/r")
        refused(lambda: channel.fetch(c, srv.url + "/o/r/absent", max_bytes=10), "not-found")
        refused(lambda: channel.fetch(c, srv.url + "/o/r/boom", max_bytes=10), "http", "500")
    finally:
        srv.stop()


def t_static_head_over_loopback_and_from_a_directory():
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "manifest.pilot.json"), "w") as f:
            f.write("{}")
        srv = StaticServer(tmp)
        try:
            head = channel.find_head(cfg(srv.url + "/", source="static"))
            assert head.manifest_url == srv.url + "/manifest.pilot.json", head
            assert head.signature_url == srv.url + "/manifest.pilot.json.minisig", head
            assert head.version is None
        finally:
            srv.stop()
        for base in (tmp, pathlib.Path(tmp).as_uri()):          # file:///tmp/x, file:///C:/x
            c = cfg(base, source="static")
            head = channel.find_head(c)
            assert channel.fetch(c, head.manifest_url, max_bytes=10) == b"{}", base
            sig, man = head.signature_url, head.manifest_url
            refused(lambda c=c, u=sig: channel.fetch(c, u, max_bytes=10), "not-found")
            refused(lambda c=c, u=man: channel.fetch(c, u, max_bytes=1), "too-large")


def t_static_relative_paths_cannot_leave_the_channel_directory():
    with tempfile.TemporaryDirectory() as tmp:
        chan = os.path.join(tmp, "chan")
        os.makedirs(chan)
        with open(os.path.join(tmp, "secret"), "w") as f:
            f.write("x")
        c = cfg(chan, source="static")
        refused(lambda: channel.fetch(c, os.path.join(chan, "..", "secret"), max_bytes=10),
                "config", "outside")


def _forgejo_with(srv: ForgejoReleases, tags: dict) -> None:
    for tag, names in tags.items():
        srv.releases[tag] = {n: b"x" for n in names}


def t_forgejo_head_is_the_highest_version_carrying_the_channel_manifest():
    srv = ForgejoReleases()
    try:
        _forgejo_with(srv, {
            "v0.9.3": ["igorlm-0.9.3.zip", "manifest.pilot.json", "manifest.pilot.json.minisig",
                       "manifest.stable.json", "manifest.stable.json.minisig"],
            "v0.9.10": ["igorlm-0.9.10.zip", "manifest.pilot.json",
                        "manifest.pilot.json.minisig"],
            "v0.9.9": ["igorlm-0.9.9.zip", "manifest.pilot.json", "manifest.pilot.json.minisig"],
            "v0.9.11": ["igorlm-0.9.11.zip"],                    # mid-publish: no manifest yet
            "v1.0.0": ["igorlm-1.0.0.zip", "manifest.pilot.json"],
            "nightly": ["manifest.pilot.json"],
        })
        srv.drafts.add("v1.0.0")
        c = cfg(srv.url, source="forgejo")
        head = channel.find_head(c, page_size=2)
        assert (head.tag, head.version) == ("v0.9.10", "0.9.10"), head
        assert head.manifest_url == srv.url + "/releases/download/v0.9.10/manifest.pilot.json"
        assert head.signature_url == head.manifest_url + ".minisig"
        stable = channel.find_head(cfg(srv.url, source="forgejo", ch="stable"), page_size=2)
        assert stable.version == "0.9.3", stable
        pages = [p for p, _ in srv.calls if p.endswith("/releases")]
        assert len(pages) >= 3, srv.calls
        assert all(a == f"token {TOKEN}" for _, a in srv.calls), srv.calls
        refused(lambda: channel.find_head(cfg(srv.url, source="forgejo", ch="beta")),
                "not-found", "beta")
    finally:
        srv.stop()


def t_forgejo_needs_an_owner_repo_url_and_a_list():
    refused(lambda: channel.find_head(cfg("https://git.example/only-owner", source="forgejo")),
            "config", "<owner>/<repo>")
    srv = Recorder({"/api/v1/repos/o/r/releases?limit=50&page=1": (200, {}, b'{"not": "a list"}')})
    try:
        refused(lambda: channel.find_head(cfg(srv.url + "/o/r", source="forgejo")), "listing")
    finally:
        srv.stop()


# ---- the github source (feature_open_source_release FR-1, FR-2, Task 1.3) --------------------
def t4_ec7_best_release_skips_drafts_odd_tags_and_releases_without_the_manifest():
    m = "manifest.stable.json"
    doc = [{"tag_name": "v2.0.0", "draft": True, "assets": [{"name": m}]},
           {"tag_name": "nightly", "draft": False, "assets": [{"name": m}]},
           {"tag_name": "v1.2", "draft": False, "assets": [{"name": m}]},
           {"tag_name": "1.9.0", "draft": False, "assets": [{"name": m}]},
           {"tag_name": "v1.10.0", "draft": False, "assets": [{"name": "igorlm-1.10.0.zip"}]},
           {"tag_name": "v1.3.0", "draft": False, "prerelease": True, "assets": [{"name": m}]},
           {"tag_name": "v1.2.9", "draft": False, "assets": [{"name": m}]},
           {"tag_name": "v1.4.0", "draft": False, "assets": "not a list"},
           {"tag_name": 7, "draft": False, "assets": [{"name": m}]}]
    assert channel._best_release(doc, m) == ("v1.3.0", "1.3.0"), "a prerelease is eligible"
    assert channel._best_release(doc, "manifest.pilot.json") is None
    assert channel._best_release([], m) is None


def t5_ec6_a_github_channel_never_has_a_token():
    with tempfile.TemporaryDirectory() as tmp:
        config = os.path.join(tmp, "config")
        os.makedirs(config)
        root = built_in_tree(tmp)
        channel.write_token(config, TOKEN)
        url = "https://github.com/o/r"
        for d in (defaults(url=url, ch="stable", source="github"),
                  defaults(url=url, ch="pilot", source="forgejo")):      # built in, then moved
            channel.write_settings(config, channel="stable", source="github", url=url)
            c = channel.resolve(d, config, {"IGORLM_RELEASE_TOKEN": "env-throwaway"},
                                release_root=root)
            assert (c.source, c.token, c.token_built_in) == ("github", None, False), c
            assert c.token_state == channel.TOKEN_NOT_USED == "not used (public channel)", c
            assert "token not used" in str(c), str(c)
        os.chmod(os.path.join(config, channel.TOKEN_FILE), 0o644)    # never even read
        assert channel.resolve(None, config, {}).token is None


def t5_a_github_fetch_sends_no_authorization_even_with_a_token_in_the_config():
    srv = StaticServer(os.path.dirname(os.path.abspath(__file__)))
    try:
        c = channel.ChannelConfig(channel="stable", url=srv.url + "/o/r", source="github",
                                  token=TOKEN)                  # a token that slipped through
        channel.fetch(c, srv.url + "/release_fixture.py", max_bytes=1 << 20)
        assert [a for _p, a in srv.seen] == [None], srv.seen
    finally:
        srv.stop()


def t_check_source_url_is_the_one_per_source_url_rule():
    ok = (("github", "https://github.com/o/r"), ("github", "https://ghe.example/o/r"),
          ("forgejo", "https://git.example/o/r"), ("static", "https://cdn.example/rel/"),
          ("static", "/srv/igorlm"), ("static", "file:///srv/igorlm"))
    for source, url in ok:
        channel.check_source_url(source, url)
    for source, url in (("github", "https://github.com/o/r.git"),
                        ("github", "https://github.com/o"),
                        ("forgejo", "https://git.example/only-owner"),
                        ("static", "http://cdn.example/rel"), ("gitlab", "https://x.example/o/r")):
        refused(lambda: channel.check_source_url(source, url), "config")
    refused(lambda: channel.check_source_url("static", "/srv/igorlm", local_ok=False), "config")
    for source in ("forgejo", "github", "static"):              # the URL is never echoed (M3)
        e = refused(lambda: channel.check_source_url(source, "http://h.example/o?k=QSECRET"),
                    "config", source)
        assert "QSECRET" not in str(e) and e.__cause__ is None, str(e)
        e = refused(lambda: channel.check_source_url(source, "http://u:PWSECRET@h.example/o/r"),
                    "config", "credentials")
        assert "PWSECRET" not in str(e), str(e)
    with tempfile.TemporaryDirectory() as tmp:
        refused(lambda: channel.write_settings(tmp, source="github",
                                               url="https://github.com/o/r/tree/main"),
                "config", "<owner>/<repo>")
        assert not os.path.exists(os.path.join(tmp, channel.SETTINGS_FILE)), "written anyway"
    assert channel.GITHUB in channel.SOURCES


if __name__ == "__main__":
    fx.run([t4_ec7_best_release_skips_drafts_odd_tags_and_releases_without_the_manifest,
            t5_ec6_a_github_channel_never_has_a_token,
            t5_a_github_fetch_sends_no_authorization_even_with_a_token_in_the_config,
            t_check_source_url_is_the_one_per_source_url_rule,
            t10_resolution_order_per_field, t10_bad_settings_are_refused_not_guessed,
            t_the_token_file_is_0600_and_written_atomically,
            t_a_malformed_token_is_refused_without_quoting_it,
            t_a_channel_url_with_credentials_is_refused,
            ec2_a_world_readable_token_file_is_refused_on_posix_only,
            fr5_token_order_is_environment_then_set_then_built_in,
            fr5_the_built_in_token_is_only_for_the_built_in_channel_origin,
            ec2_a_loose_built_in_token_is_made_private_not_refused,
            t_a_malformed_built_in_token_is_refused_without_quoting_it,
            t_a_built_in_token_that_is_a_link_is_refused,
            t11_the_token_goes_to_the_channel_host_only,
            t11_a_redirect_to_another_host_is_refused_before_the_token_travels,
            ec3_a_silent_server_times_out_with_a_plain_reason,
            t_a_missing_file_is_not_found_and_an_error_status_is_http,
            t_static_head_over_loopback_and_from_a_directory,
            t_static_relative_paths_cannot_leave_the_channel_directory,
            t_forgejo_head_is_the_highest_version_carrying_the_channel_manifest,
            t_forgejo_needs_an_owner_repo_url_and_a_list])
