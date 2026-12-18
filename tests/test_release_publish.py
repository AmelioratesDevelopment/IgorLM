#!/usr/bin/env python3
"""Tests for tools/release/publish.py and `release.py publish|promote` (feature_release_updates
FR-4, Task 1.6 as rebuilt after spike 0.1: T-9 and TM-2).

Spike 0.1 (Forgejo 15, 2026-11-23) found that replacing a release asset leaves a 404 gap of about
2.5 s, and that Forgejo ALLOWS two assets with one name and keeps serving the older one. So a
release is immutable once published (D-A11): every version is its own release `v<ver>` carrying
the archive and one signed manifest per channel (`manifest.<channel>.json` + `.minisig`), and
nothing is ever replaced or deleted by the tool.

  * T-9   `publish --dry-run` prints the asset set and the planned API calls, archive first and
          the manifest last, without any network;
  * TM-2  (APPROVED by the user, 2026-11-23) a loopback stub of the Forgejo routes publish uses
          (get release by tag, create release, upload asset, and the download route it verifies
          through) records the calls:
            - a fresh publish creates the release and uploads archive -> signature -> manifest,
              downloading each back and checking its sha256 before the next;
            - a re-run uploads nothing (same bytes: already published);
            - an asset already there with DIFFERENT bytes is refused, never replaced;
            - duplicate names already on the release are refused before any upload;
            - bytes served back that differ from what was uploaded stop the publish before the
              manifest, so a client never sees a manifest whose archive is wrong;
            - promote to stable adds manifest.stable.json(+sig) to the same release only;
            - the token is sent only as `Authorization: token` and never printed;
  * publish refuses, before any network, a manifest that does not verify with the tag's keyring,
    and an archive URL that is not the archive's own name on the same release.

Run: <venv>/bin/python tests/test_release_publish.py
"""
import contextlib
import hashlib
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_fixture import CONFIG, ROOT, MinisignKey, make_repo  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm.release import manifest as mf  # noqa: E402
from tools.release import publish  # noqa: E402
from tools.release import release  # noqa: E402

TOKEN = "good-token-0123456789"
OWNER, REPO = "o", "igorlm-releases"
ARCHIVE, SIG, MANIFEST = "igorlm-0.9.4.zip", "manifest.pilot.json.minisig", "manifest.pilot.json"


# ---- TM-2: the approved loopback stub of the Forgejo routes ------------------------------------
class ForgejoStub(http.server.ThreadingHTTPServer):
    """TM-2 (approved 2026-11-23). Releases by tag, each a list of assets that, like Forgejo 15
    in spike 0.1, may hold two assets with one name (the download route serves the older one).
    `corrupt` names an asset whose download is served altered."""

    daemon_threads = True

    def __init__(self) -> None:
        self.releases: dict[str, dict] = {}
        self.calls: list[tuple[str, str]] = []
        self.auth: list[str | None] = []
        self.created: list[dict] = []
        self.corrupt: set[str] = set()
        self.fail: dict[str, int] = {}          # "create" / "upload" -> HTTP status to answer
        self.bad_release_doc = False           # answer get-release with a JSON list
        self._next_id = 1
        super().__init__(("127.0.0.1", 0), StubHandler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/{OWNER}/{REPO}"

    def new_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def add_release(self, tag: str, assets: list[tuple[str, bytes]] = ()) -> dict:
        rel = {"id": self.new_id(), "tag_name": tag, "assets": []}
        for name, data in assets:
            rel["assets"].append({"id": self.new_id(), "name": name, "data": data})
        self.releases[tag] = rel
        return rel

    def names(self, tag: str) -> list[str]:
        return [a["name"] for a in self.releases[tag]["assets"]]

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


def _multipart_file(content_type: str, body: bytes) -> bytes:
    """The bytes of the `attachment` part of a multipart/form-data body."""
    boundary = content_type.split("boundary=", 1)[1].strip('"').encode()
    for part in body.split(b"--" + boundary):
        head, _sep, data = part.partition(b"\r\n\r\n")
        if b'name="attachment"' in head:
            return data[:-2] if data.endswith(b"\r\n") else data
    raise ValueError("no attachment part")


class StubHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def _send(self, status: int, data: bytes, ctype: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status: int, doc) -> None:
        self._send(status, json.dumps(doc).encode())

    @staticmethod
    def _public(rel: dict) -> dict:
        return {"id": rel["id"], "tag_name": rel["tag_name"],
                "assets": [{"id": a["id"], "name": a["name"], "size": len(a["data"])}
                           for a in rel["assets"]]}

    def _route(self) -> None:
        srv: ForgejoStub = self.server
        url = urllib.parse.urlsplit(self.path)
        srv.calls.append((self.command, url.path + (f"?{url.query}" if url.query else "")))
        srv.auth.append(self.headers.get("Authorization"))
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.headers.get("Authorization") != f"token {TOKEN}":
            return self._send(404, b"Not found.\n", "text/plain")      # private repo, no token
        api = f"/api/v1/repos/{OWNER}/{REPO}"
        parts = url.path.split("/")
        if self.command == "GET" and url.path.startswith(f"{api}/releases/tags/"):
            rel = srv.releases.get(urllib.parse.unquote(parts[-1]))
            if rel and srv.bad_release_doc:
                return self._json(200, [])
            return self._json(200, self._public(rel)) if rel else self._json(404, {"message": "nf"})
        if self.command == "POST" and url.path == f"{api}/releases":
            if "create" in srv.fail:
                return self._json(srv.fail["create"], {"message": f"token {TOKEN} is not allowed"})
            doc = json.loads(body)
            srv.created.append(doc)
            return self._json(201, self._public(srv.add_release(doc["tag_name"])))
        is_upload = url.path.endswith("/assets") and url.path.startswith(f"{api}/releases/")
        if self.command == "POST" and is_upload:
            if "upload" in srv.fail:
                return self._json(srv.fail["upload"], {"message": "internal error"})
            rid = int(parts[-2])
            rel = next(r for r in srv.releases.values() if r["id"] == rid)
            name = urllib.parse.parse_qs(url.query)["name"][0]
            asset = {"id": srv.new_id(), "name": name,
                     "data": _multipart_file(self.headers["Content-Type"], body)}
            rel["assets"].append(asset)                                # duplicates allowed
            return self._json(201, {"id": asset["id"], "name": name, "size": len(asset["data"])})
        prefix = f"/{OWNER}/{REPO}/releases/download/"
        if self.command == "GET" and url.path.startswith(prefix):
            tag, name = (urllib.parse.unquote(p) for p in url.path[len(prefix):].split("/", 1))
            rel = srv.releases.get(tag)
            hit = next((a for a in rel["assets"] if a["name"] == name), None) if rel else None
            if hit is None:
                return self._send(404, b"Not found.\n", "text/plain")
            data = hit["data"] + (b"!" if name in srv.corrupt else b"")
            return self._send(200, data, "application/octet-stream")
        return self._json(404, {"message": "no such route in the stub"})

    do_GET = do_POST = do_DELETE = _route


# ---- helpers ----------------------------------------------------------------------------------
def signed_release(tmp: str, key: MinisignKey | None = None, trusted: MinisignKey | None = None):
    """A tagged repo, its build in tmp/dist and the manifest signed by `key` (trusted by the tag
    unless `trusted` names another key)."""
    key = key or MinisignKey()
    repo = make_repo(tmp, trusted or key)
    res = release.build(repo, "v0.9.4", os.path.join(tmp, "dist"), published="2026-11-23T16:00:00Z")
    sign(res.manifest_path, key)
    return repo, res, key


def sign(manifest_path: str, key: MinisignKey) -> None:
    with open(manifest_path, "rb") as f:
        sig = key.sign(f.read(), "igorlm 0.9.4")
    with open(manifest_path + ".minisig", "wb") as f:
        f.write(sig)


def run_cli(argv: list[str], token: str | None = TOKEN) -> tuple[int, str]:
    """release.main(argv) with the publish token in the environment; (exit code, all output)."""
    out = io.StringIO()
    old = os.environ.pop(publish.TOKEN_ENV, None)
    if token is not None:
        os.environ[publish.TOKEN_ENV] = token
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = release.main(argv)
    finally:
        os.environ.pop(publish.TOKEN_ENV, None)
        if old is not None:
            os.environ[publish.TOKEN_ENV] = old
    return rc, out.getvalue()


def publish_argv(repo: str, res, url: str, *extra: str) -> list[str]:
    return ["publish", "--repo", repo, "--tag", "v0.9.4", "--manifest", res.manifest_path,
            "--archive", res.zip_path, "--repo-url", url, *extra]


def read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


# ---- T-9 --------------------------------------------------------------------------------------
def t9_dry_run_prints_the_asset_set_and_calls_without_network():
    with tempfile.TemporaryDirectory() as tmp:
        repo, res, _key = signed_release(tmp)
        # git.example does not resolve: any network attempt would fail the run.
        rc, out = run_cli(publish_argv(repo, res, "https://git.example/o/igorlm-releases",
                                       "--dry-run"), token=None)
        assert rc == 0, out
        lines = out.splitlines()
        uploads = [ln for ln in lines if ln.lstrip().startswith("POST") and "assets?name=" in ln]
        assert [u.split("?name=")[1].split()[0] for u in uploads] == [ARCHIVE, SIG, MANIFEST], out
        assert any("GET https://git.example/api/v1/repos/o/igorlm-releases/releases/tags/v0.9.4"
                   in ln for ln in lines), out
        assert any(f"https://git.example/o/igorlm-releases/releases/download/v0.9.4/{ARCHIVE}"
                   in ln for ln in lines), out
        sha = hashlib.sha256(read(res.zip_path)).hexdigest()
        assert any(ARCHIVE in ln and sha in ln for ln in lines), out
        assert "dry run" in out.lower(), out


# ---- TM-2 -------------------------------------------------------------------------------------
def tm2_a_fresh_publish_uploads_archive_then_signature_then_manifest():
    srv = ForgejoStub()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            repo, res, _key = signed_release(tmp)
            rc, out = run_cli(publish_argv(repo, res, srv.url))
            assert rc == 0, out
            api = f"/api/v1/repos/{OWNER}/{REPO}"
            dl = f"/{OWNER}/{REPO}/releases/download/v0.9.4/"
            rid = srv.releases["v0.9.4"]["id"]
            assert srv.calls == [
                ("GET", f"{api}/releases/tags/v0.9.4"), ("POST", f"{api}/releases"),
                ("POST", f"{api}/releases/{rid}/assets?name={ARCHIVE}"), ("GET", dl + ARCHIVE),
                ("POST", f"{api}/releases/{rid}/assets?name={urllib.parse.quote(SIG)}"),
                ("GET", dl + urllib.parse.quote(SIG)),
                ("POST", f"{api}/releases/{rid}/assets?name={MANIFEST}"), ("GET", dl + MANIFEST),
            ], srv.calls
            assert srv.names("v0.9.4") == [ARCHIVE, SIG, MANIFEST]
            assert srv.created[0]["tag_name"] == "v0.9.4" and srv.created[0]["prerelease"] is True
            assert srv.created[0]["draft"] is False and "0.9.4" in srv.created[0]["name"]
            assert set(srv.auth) == {f"token {TOKEN}"}, srv.auth
            assert TOKEN not in out, "the token was printed"
            stored = {a["name"]: a["data"] for a in srv.releases["v0.9.4"]["assets"]}
            assert stored[ARCHIVE] == read(res.zip_path)
            assert stored[MANIFEST] == read(res.manifest_path)
            assert stored[SIG] == read(res.manifest_path + ".minisig")
    finally:
        srv.stop()


def tm2_a_rerun_uploads_nothing_and_says_already_published():
    srv = ForgejoStub()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            repo, res, _key = signed_release(tmp)
            assert run_cli(publish_argv(repo, res, srv.url))[0] == 0
            srv.calls.clear()
            rc, out = run_cli(publish_argv(repo, res, srv.url))
            assert rc == 0, out
            assert not any(m == "POST" for m, _p in srv.calls), srv.calls
            assert out.count("already on v0.9.4") == 3, out
            assert srv.names("v0.9.4") == [ARCHIVE, SIG, MANIFEST]
    finally:
        srv.stop()


def tm2_a_partial_publish_resumes_after_the_archive():
    srv = ForgejoStub()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            repo, res, _key = signed_release(tmp)
            srv.add_release("v0.9.4", [(ARCHIVE, read(res.zip_path))])
            rc, out = run_cli(publish_argv(repo, res, srv.url))
            assert rc == 0, out
            posts = [p for m, p in srv.calls if m == "POST"]
            names = [p.rsplit("=", 1)[1] for p in posts]
            assert names == [urllib.parse.quote(SIG), MANIFEST], posts
            assert srv.names("v0.9.4") == [ARCHIVE, SIG, MANIFEST]
    finally:
        srv.stop()


def tm2_an_asset_with_different_bytes_is_refused_never_replaced():
    srv = ForgejoStub()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            repo, res, _key = signed_release(tmp)
            srv.add_release("v0.9.4", [(ARCHIVE, b"an older build")])
            rc, out = run_cli(publish_argv(repo, res, srv.url))
            assert rc == 1 and "never replaced" in out and ARCHIVE in out, out
            assert not any(m in ("POST", "DELETE") for m, _p in srv.calls), srv.calls
            assert srv.names("v0.9.4") == [ARCHIVE]
    finally:
        srv.stop()


def tm2_duplicate_names_on_the_release_are_refused_before_any_upload():
    srv = ForgejoStub()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            repo, res, _key = signed_release(tmp)
            data = read(res.zip_path)
            srv.add_release("v0.9.4", [(ARCHIVE, data), (ARCHIVE, data)])
            rc, out = run_cli(publish_argv(repo, res, srv.url))
            assert rc == 1 and "two assets named" in out and ARCHIVE in out, out
            assert not any(m == "POST" for m, _p in srv.calls), srv.calls
    finally:
        srv.stop()


def tm2_bytes_served_back_wrong_stop_before_the_manifest():
    srv = ForgejoStub()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            repo, res, _key = signed_release(tmp)
            srv.corrupt.add(ARCHIVE)
            rc, out = run_cli(publish_argv(repo, res, srv.url))
            assert rc == 1 and "serves" in out and ARCHIVE in out, out
            assert MANIFEST not in srv.names("v0.9.4") and SIG not in srv.names("v0.9.4"), \
                srv.names("v0.9.4")
    finally:
        srv.stop()


def tm2_promote_adds_the_stable_manifest_to_the_same_release():
    srv = ForgejoStub()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            repo, res, key = signed_release(tmp)
            assert run_cli(publish_argv(repo, res, srv.url))[0] == 0
            stable_dir = os.path.join(tmp, "stable")
            rc, out = run_cli(["promote", "--manifest", res.manifest_path, "--to", "stable",
                               "--out", stable_dir, "--published", "2026-11-30T09:00:00Z"])
            assert rc == 0, out
            stable = os.path.join(stable_dir, "manifest.json")
            m_pilot, m_stable = mf.parse(read(res.manifest_path)), mf.parse(read(stable))
            assert (m_stable.channel, m_stable.published) == ("stable", "2026-11-30T09:00:00Z")
            assert m_stable.archive == m_pilot.archive and m_stable.version == m_pilot.version
            sign(stable, key)
            srv.calls.clear()
            rc, out = run_cli(["publish", "--repo", repo, "--tag", "v0.9.4", "--manifest", stable,
                               "--archive", res.zip_path, "--repo-url", srv.url])
            assert rc == 0, out
            assert ("POST", f"/api/v1/repos/{OWNER}/{REPO}/releases") not in srv.calls, srv.calls
            assert srv.names("v0.9.4") == [ARCHIVE, SIG, MANIFEST, "manifest.stable.json.minisig",
                                           "manifest.stable.json"], srv.names("v0.9.4")
    finally:
        srv.stop()


def tm2_a_stable_release_is_not_a_prerelease():
    srv = ForgejoStub()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            repo, res, key = signed_release(tmp)
            stable_dir = os.path.join(tmp, "stable")
            assert run_cli(["promote", "--manifest", res.manifest_path, "--to", "stable",
                            "--out", stable_dir])[0] == 0
            stable = os.path.join(stable_dir, "manifest.json")
            sign(stable, key)
            rc, out = run_cli(["publish", "--repo", repo, "--tag", "v0.9.4", "--manifest", stable,
                               "--archive", res.zip_path, "--repo-url", srv.url])
            assert rc == 0, out
            assert srv.created[0]["prerelease"] is False, srv.created
    finally:
        srv.stop()


def tm2_same_size_different_bytes_is_found_by_downloading_and_refused():
    srv = ForgejoStub()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            repo, res, _key = signed_release(tmp)
            data = read(res.zip_path)
            srv.add_release("v0.9.4", [(ARCHIVE, bytes([data[0] ^ 1]) + data[1:])])
            rc, out = run_cli(publish_argv(repo, res, srv.url))
            assert rc == 1 and "never replaced" in out, out
            assert ("GET", f"/{OWNER}/{REPO}/releases/download/v0.9.4/{ARCHIVE}") in srv.calls
            assert not any(m == "POST" for m, _p in srv.calls), srv.calls
    finally:
        srv.stop()


def tm2_a_server_refusal_is_a_refused_line_without_the_token():
    for knob, status in (("create", 403), ("upload", 500)):
        srv = ForgejoStub()
        try:
            srv.fail[knob] = status
            with tempfile.TemporaryDirectory() as tmp:
                repo, res, _key = signed_release(tmp)
                rc, out = run_cli(publish_argv(repo, res, srv.url))
                assert rc == 1 and "refused:" in out and f"HTTP {status}" in out, out
                assert TOKEN not in out, f"the token was printed:\n{out}"
                assert "Traceback" not in out, out
        finally:
            srv.stop()


def tm2_an_unexpected_release_document_is_refused():
    srv = ForgejoStub()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            repo, res, _key = signed_release(tmp)
            srv.add_release("v0.9.4")
            srv.bad_release_doc = True
            rc, out = run_cli(publish_argv(repo, res, srv.url))
            assert rc == 1 and "unexpected release document" in out, out
            assert "Traceback" not in out and not any(m == "POST" for m, _p in srv.calls), out
    finally:
        srv.stop()


def t9_a_dry_run_sends_nothing_even_to_a_live_host():
    srv = ForgejoStub()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            repo, res, _key = signed_release(tmp)
            rc, out = run_cli(publish_argv(repo, res, srv.url, "--dry-run"))
            assert rc == 0 and srv.calls == [], (out, srv.calls)
    finally:
        srv.stop()


def publish_refuses_a_credential_in_the_repo_url_without_printing_it():
    with tempfile.TemporaryDirectory() as tmp:
        repo, res, _key = signed_release(tmp)
        rc, out = run_cli(publish_argv(repo, res, "https://blake:SECRET123@git.example/o/r",
                                       "--dry-run"))
        assert rc == 1 and "SECRET123" not in out and "credentials" in out, out


# ---- refusals before any network ---------------------------------------------------------------
def publish_refuses_an_untrusted_manifest_before_any_network():
    srv = ForgejoStub()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            stranger = MinisignKey()
            repo, res, _key = signed_release(tmp, key=stranger, trusted=MinisignKey())
            rc, out = run_cli(publish_argv(repo, res, srv.url))
            assert rc == 1 and "unknown-key" in out and stranger.key_id_hex in out, out
            assert srv.calls == [], srv.calls
    finally:
        srv.stop()


def publish_refuses_an_archive_url_off_the_release():
    with tempfile.TemporaryDirectory() as tmp:
        key = MinisignKey()
        repo = make_repo(tmp, key)
        res = release.build(repo, "v0.9.4", os.path.join(tmp, "dist"),
                            archive_url="https://cdn.example/igorlm-0.9.4.zip")
        sign(res.manifest_path, key)
        rc, out = run_cli(publish_argv(repo, res, "https://git.example/o/r", "--dry-run"))
        assert rc == 1 and "archive.url" in out, out


def publish_needs_a_token_and_reads_the_repo_url_from_the_tag():
    with tempfile.TemporaryDirectory() as tmp:
        repo, res, _key = signed_release(tmp)
        rc, out = run_cli(["publish", "--repo", repo, "--tag", "v0.9.4", "--manifest",
                           res.manifest_path, "--archive", res.zip_path, "--dry-run"], token=None)
        assert rc == 0 and CONFIG["channel_url"] + "/releases/download/v0.9.4/" in out, out
        rc, out = run_cli(publish_argv(repo, res, "https://git.example/o/r"), token=None)
        assert rc == 2 and publish.TOKEN_ENV in out, out


def publish_refuses_plain_http_to_a_remote_host():
    with tempfile.TemporaryDirectory() as tmp:
        repo, res, _key = signed_release(tmp)
        rc, out = run_cli(publish_argv(repo, res, "http://git.example/o/r", "--dry-run"))
        assert rc == 1 and "refused" in out, out


def promote_refuses_the_same_channel():
    with tempfile.TemporaryDirectory() as tmp:
        _repo, res, _key = signed_release(tmp)
        rc, out = run_cli(["promote", "--manifest", res.manifest_path, "--to", "pilot",
                           "--out", os.path.join(tmp, "p")])
        assert rc == 1 and "already" in out, out


if __name__ == "__main__":
    fx.run([t9_dry_run_prints_the_asset_set_and_calls_without_network,
            tm2_a_fresh_publish_uploads_archive_then_signature_then_manifest,
            tm2_a_rerun_uploads_nothing_and_says_already_published,
            tm2_a_partial_publish_resumes_after_the_archive,
            tm2_an_asset_with_different_bytes_is_refused_never_replaced,
            tm2_duplicate_names_on_the_release_are_refused_before_any_upload,
            tm2_bytes_served_back_wrong_stop_before_the_manifest,
            tm2_promote_adds_the_stable_manifest_to_the_same_release,
            tm2_a_stable_release_is_not_a_prerelease,
            publish_refuses_an_untrusted_manifest_before_any_network,
            publish_refuses_an_archive_url_off_the_release,
            publish_needs_a_token_and_reads_the_repo_url_from_the_tag,
            publish_refuses_plain_http_to_a_remote_host, promote_refuses_the_same_channel,
            tm2_same_size_different_bytes_is_found_by_downloading_and_refused,
            tm2_a_server_refusal_is_a_refused_line_without_the_token,
            tm2_an_unexpected_release_document_is_refused,
            t9_a_dry_run_sends_nothing_even_to_a_live_host,
            publish_refuses_a_credential_in_the_repo_url_without_printing_it])
