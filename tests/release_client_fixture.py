"""Shared fixtures for the release CLIENT suites (feature_release_updates Phase 2; not a suite).

Nothing here is a test double of production code:

  * release archives are built by the maintainer's own `tools.release.archive.zip_bytes`, signed
    by a real Ed25519 key (`release_fixture.MinisignKey`), and served by a real loopback HTTP
    server (`http.server`), or read from a real directory (the `static` channel source);
  * version directories are real directories; `fake_complete_version` writes a real RELEASE.json
    and a placeholder `.venv` interpreter FILE (what `tree.is_complete` looks for) so layout tests
    need not build a venv each time; the update suites build real venvs;
  * `ForgejoReleases` is TM-2 (APPROVED by the user 2026-11-23: "loopback stub of the five Gitea
    API routes"): the releases list route and the download route the client reads;
  * `ScriptedServer` is TM-1 of feature_open_source_release (APPROVED by the user 2026-11-24):
    scripted status/headers/body per path, for cross-origin redirects and rate-limit answers;
  * `write_github` is test data, not a stub: a directory in GitHub Enterprise's route shapes,
    served by the real `StaticServer`.
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import socket
import sys
import threading
import urllib.parse
from dataclasses import dataclass

from release_fixture import ROOT, MinisignKey

sys.path.insert(0, ROOT)
from igorlm.release import manifest as mf  # noqa: E402
from tools.release.archive import EXEC_MODE, FILE_MODE, TreeFile, zip_bytes  # noqa: E402

COMMIT = "0123456789abcdef0123456789abcdef01234567"
PUBLISHED = "2026-11-23T12:00:00Z"


def _real_installer() -> bytes:
    """This work tree's install.sh. A fixture tree ships the real one but never runs it (it
    lacks lib/ and bin/); the suites that run an installer use release_install_fixture's full
    runtime trees."""
    with open(os.path.join(ROOT, "install.sh"), "rb") as f:
        return f.read()


def release_json(version: str, state_schema: int = 1, channel: str = "pilot",
                 requires_python: str = "3.11", url: str = "https://git.example/o/r",
                 source: str = "forgejo") -> bytes:
    """RELEASE.json as tools/release/release.py writes it."""
    doc = {"schema": 1, "product": "igorlm", "version": version, "commit": COMMIT,
           "built_at": PUBLISHED, "state_schema": state_schema,
           "requires_python": requires_python, "lock_sha256": "0" * 64, "channel": channel,
           "channel_source": source, "channel_url": url}
    return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()


def tree_files(version: str, *, state_schema: int = 1, lock: str = "",
               extra: dict[str, bytes] | None = None) -> dict[str, TreeFile]:
    """A minimal release tree: RELEASE.json, an importable igorlm.release, the real install.sh
    (not runnable from here) and the lock."""
    files = {
        "RELEASE.json": TreeFile(FILE_MODE, release_json(version, state_schema)),
        "igorlm/__init__.py": TreeFile(FILE_MODE, b""),
        "igorlm/release/__init__.py": TreeFile(FILE_MODE, f"V = {version!r}\n".encode()),
        "igorlm/VERSION": TreeFile(FILE_MODE, (version + "\n").encode()),
        "install.sh": TreeFile(EXEC_MODE, _real_installer()),
        "requirements.lock": TreeFile(FILE_MODE, lock.encode()),
    }
    for name, data in (extra or {}).items():
        files[name] = TreeFile(FILE_MODE, data)
    return files


def release_zip(version: str, **kw) -> bytes:
    """The archive of `tree_files(version)`, laid out as archive.py lays out a real release."""
    return zip_bytes(tree_files(version, **kw), f"igorlm-{version}")


def make_manifest(version: str, data: bytes, *, channel: str = "pilot",
                  published: str = PUBLISHED, min_version: str = "0.0.0",
                  requires_python: str = "3.11", state_schema: int = 1,
                  product: str = "igorlm", url: str | None = None,
                  sha256: str | None = None, size: int | None = None) -> bytes:
    """Canonical manifest bytes for the archive `data` (fields overridable to break them)."""
    name = f"igorlm-{version}.zip"
    m = mf.Manifest(schema=1, product=product, channel=channel, version=version,
                    published=published, min_version=min_version,
                    requires_python=requires_python, state_schema=state_schema, notes="",
                    archive=mf.Archive(name=name, url=url or name,
                                       sha256=sha256 or hashlib.sha256(data).hexdigest(),
                                       size=size if size is not None else len(data)))
    return mf.dumps(m)


@dataclass
class Published:
    """One release as the channel offers it."""

    version: str
    archive: bytes
    manifest: bytes
    signature: bytes


def publish(key: MinisignKey, version: str, *, archive: bytes | None = None,
            channel: str = "pilot", **manifest_kw) -> Published:
    """A signed release of `version` (the archive built by release_zip unless given)."""
    data = archive if archive is not None else release_zip(
        version, state_schema=manifest_kw.get("state_schema", 1))
    body = make_manifest(version, data, channel=channel, **manifest_kw)
    return Published(version, data, body, key.sign(body))


def write_static(directory: str, rel: Published, channel: str = "pilot") -> None:
    """Lay `rel` out as a static channel: <dir>/manifest.<channel>.json(+.minisig) + the zip."""
    os.makedirs(directory, exist_ok=True)
    for name, data in ((f"igorlm-{rel.version}.zip", rel.archive),
                       (f"manifest.{channel}.json", rel.manifest),
                       (f"manifest.{channel}.json.minisig", rel.signature)):
        with open(os.path.join(directory, name), "wb") as f:
            f.write(data)


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def end_headers(self) -> None:
        self.server.seen.append((self.path, self.headers.get("Authorization")))
        super().end_headers()


class StaticServer(http.server.ThreadingHTTPServer):
    """A real loopback HTTP server over a directory; records (path, Authorization)."""

    daemon_threads = True

    def __init__(self, directory: str) -> None:
        self.seen: list[tuple[str, str | None]] = []
        handler = lambda *a, **k: _Quiet(*a, directory=directory, **k)  # noqa: E731
        super().__init__(("127.0.0.1", 0), handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


class ForgejoReleases(http.server.ThreadingHTTPServer):
    """TM-2 (APPROVED 2026-11-23): a loopback stub of the Forgejo routes the client reads.

    GET /api/v1/repos/<o>/<r>/releases?limit=&page=   the releases list (newest first)
    GET /<o>/<r>/releases/download/<tag>/<name>        an asset's bytes

    `releases` maps a tag to {name: bytes}; `withdrawn` names (tag, asset) pairs that are listed
    but answer 404 (a manifest withdrawn between list and download, EC-5); `withdrawn_once` ones
    answer 404 once and are served after that. `list_pages` records each list call's page."""

    daemon_threads = True

    def __init__(self, owner: str = "o", repo: str = "r") -> None:
        self.owner, self.repo = owner, repo
        self.releases: dict[str, dict[str, bytes]] = {}
        self.drafts: set[str] = set()
        self.withdrawn: set[tuple[str, str]] = set()
        self.withdrawn_once: set[tuple[str, str]] = set()
        self.calls: list[tuple[str, str | None]] = []
        self.list_pages: list[int] = []
        super().__init__(("127.0.0.1", 0), _ForgejoHandler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/{self.owner}/{self.repo}"

    def add(self, rel: Published, channel: str = "pilot") -> None:
        assets = self.releases.setdefault(f"v{rel.version}", {})
        assets[f"igorlm-{rel.version}.zip"] = rel.archive
        assets[f"manifest.{channel}.json.minisig"] = rel.signature
        assets[f"manifest.{channel}.json"] = rel.manifest

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


class _ForgejoHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def _send(self, status: int, data: bytes, ctype: str = "application/octet-stream") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _list(self, query: dict) -> None:
        srv = self.server
        limit = int(query.get("limit", ["30"])[0])
        page = int(query.get("page", ["1"])[0])
        srv.list_pages.append(page)
        tags = sorted(srv.releases, reverse=True)
        doc = [{"tag_name": t, "draft": t in srv.drafts, "prerelease": True,
                "assets": [{"name": n, "size": len(d)} for n, d in srv.releases[t].items()]}
               for t in tags][(page - 1) * limit: page * limit]
        self._send(200, json.dumps(doc).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        srv = self.server
        parts = urllib.parse.urlsplit(self.path)
        srv.calls.append((parts.path, self.headers.get("Authorization")))
        api = f"/api/v1/repos/{srv.owner}/{srv.repo}/releases"
        dl = f"/{srv.owner}/{srv.repo}/releases/download/"
        if parts.path == api:
            self._list(urllib.parse.parse_qs(parts.query))
            return
        if parts.path.startswith(dl):
            tag, _, name = urllib.parse.unquote(parts.path[len(dl):]).partition("/")
            data = srv.releases.get(tag, {}).get(name)
            if data is None or (tag, name) in srv.withdrawn or (tag, name) in srv.withdrawn_once:
                srv.withdrawn_once.discard((tag, name))
                self._send(404, b"Not Found", "text/plain")
                return
            self._send(200, data)
            return
        self._send(404, b"Not Found", "text/plain")


@dataclass(frozen=True)
class Scripted:
    """One scripted answer: status, extra headers (Location among them) and body."""

    status: int
    headers: dict[str, str]
    body: bytes = b""


class ScriptedServer(http.server.ThreadingHTTPServer):
    """TM-1 of feature_open_source_release (APPROVED by the user 2026-11-24): a loopback server
    answering each path (the query string ignored) with a scripted status, headers and body, and
    recording every request's full path and headers. It stands in for GitHub's download route
    (a 302 to another origin) and its rate-limit answers, which a directory server cannot give.

    `host` is the name its URL uses: "127.0.0.1" or "localhost" (both reach the same loopback
    listener but are different origins, so two instances make a cross-origin redirect)."""

    daemon_threads = True

    def __init__(self, host: str = "127.0.0.1") -> None:
        self.host = host
        self.routes: dict[str, Scripted] = {}
        self.seen: list[tuple[str, dict[str, str]]] = []
        super().__init__(("127.0.0.1", 0), _ScriptedHandler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.server_address[1]}"

    def route(self, path: str, status: int, body: bytes = b"", **headers: str) -> None:
        """Answer GET `path` with `status`, `body` and `headers` (underscores become dashes)."""
        self.routes[path] = Scripted(status, {k.replace("_", "-"): v for k, v in headers.items()},
                                     body)

    def authorizations(self) -> list[str | None]:
        """The Authorization header of every request, in order (None when absent)."""
        return [h.get("authorization") for _p, h in self.seen]

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


class _ScriptedHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:  # noqa: N802
        srv = self.server
        srv.seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
        answer = srv.routes.get(urllib.parse.urlsplit(self.path).path,
                                Scripted(404, {}, b"Not Found"))
        self.send_response(answer.status)
        for k, v in answer.headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(answer.body)))
        self.end_headers()
        self.wfile.write(answer.body)


def write_github(directory: str, releases: list[tuple[Published, bool]], *, channel: str = "stable",
                 owner: str = "o", repo: str = "r", extra: list[dict] | None = None) -> None:
    """Lay releases out in GitHub Enterprise's route shapes under `directory`, for StaticServer
    (test data, no stub: the client's GitHub code reads these paths from a real server):

      api/v3/repos/<o>/<r>/releases                    the list (newest first; the query string
                                                       is ignored, so every page is this file)
      <o>/<r>/releases/download/v<ver>/<asset>         the zip, manifest and signature

    `releases` holds (release, is_draft); `extra` list entries are appended as given."""
    listing = []
    for rel, draft in sorted(releases, key=lambda r: tuple(map(int, r[0].version.split("."))),
                             reverse=True):
        tag = f"v{rel.version}"
        assets = {f"igorlm-{rel.version}.zip": rel.archive,
                  f"manifest.{channel}.json": rel.manifest,
                  f"manifest.{channel}.json.minisig": rel.signature}
        dl = os.path.join(directory, owner, repo, "releases", "download", tag)
        os.makedirs(dl, exist_ok=True)
        for name, data in assets.items():
            with open(os.path.join(dl, name), "wb") as f:
                f.write(data)
        listing.append({"tag_name": tag, "draft": draft, "prerelease": False,
                        "assets": [{"name": n, "size": len(d)} for n, d in assets.items()]})
    api = os.path.join(directory, "api", "v3", "repos", owner, repo)
    os.makedirs(api, exist_ok=True)
    with open(os.path.join(api, "releases"), "w") as f:
        json.dump(listing + list(extra or []), f)


def fake_complete_version(versions_dir: str, version: str, state_schema: int = 1) -> str:
    """A version directory `tree.is_complete` accepts: a real RELEASE.json and an interpreter
    FILE at the venv path (no venv is built: layout tests only look at the files)."""
    root = os.path.join(versions_dir, version)
    bindir = os.path.join(root, ".venv", "Scripts" if os.name == "nt" else "bin")
    os.makedirs(bindir, exist_ok=True)
    with open(os.path.join(root, "RELEASE.json"), "wb") as f:
        f.write(release_json(version, state_schema))
    with open(os.path.join(bindir, "python.exe" if os.name == "nt" else "python"), "w") as f:
        f.write("")
    return root


class HealthyStack:
    """Real loopback listeners standing in for the daemon port (a TCP listener) and the
    balancer port (an HTTP server answering /status 200), on ephemeral ports (never
    1234-1237)."""

    def __init__(self) -> None:
        self.daemon = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.daemon.bind(("127.0.0.1", 0))
        self.daemon.listen(8)
        self.balancer = StatusServer()

    @property
    def ports(self) -> tuple[int, int]:
        return self.daemon.getsockname()[1], self.balancer.server_address[1]

    def stop(self) -> None:
        self.daemon.close()
        self.balancer.stop()


class _StatusHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:  # noqa: N802
        ok = self.path == "/status"
        body = b'{"backends": []}' if ok else b"no"
        self.send_response(200 if ok else 404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class StatusServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _StatusHandler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


def free_port() -> int:
    """A loopback port nothing listens on (bound, then released)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
