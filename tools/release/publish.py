"""Publish a signed release to Forgejo/Gitea, and promote a manifest to another channel
(feature_release_updates FR-4, Task 1.6, as rebuilt after spike 0.1; decision D-A11).

Spike 0.1 (Forgejo 15.0.11, 2026-11-23) found that replacing a release asset leaves the download
route answering 404 for about 2.5 s, and that Forgejo accepts a second asset with an existing
name and keeps serving the OLDER one. A moving "channel" release whose assets are replaced would
therefore have a 404 window on every publish, and a delete that failed half-way would leave a
duplicate where the stale file wins. So a published release is immutable:

  * every version is its own release `v<ver>` in the releases repo, carrying
    `igorlm-<ver>.zip`, then `manifest.<channel>.json.minisig`, then `manifest.<channel>.json`
    (the manifest last: a client that sees it can fetch its signature and archive);
  * promoting to another channel ADDS that channel's manifest and signature to the same release;
  * the tool never replaces or deletes an asset: an asset already there with the same bytes is
    skipped (a re-run after a partial publish resumes), with different bytes it is refused, and
    duplicate names already on the release are refused before anything is uploaded;
  * every upload is downloaded back through the route clients use
    (/<owner>/<repo>/releases/download/<tag>/<name>, `Authorization: token`) and its sha256
    checked before the next upload.

The client finds a channel's newest version from the releases list (Phase 2, channel.py) by the
`manifest.<channel>.json` assets alone; the release's prerelease flag (set at creation, never
changed by a later promote) is cosmetic. The maintainer's token comes from
IGORLM_RELEASE_PUBLISH_TOKEN and is never printed.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from igorlm.release import manifest as mf
from igorlm.release import transport
from igorlm.release.forgejo import Repo, RepoUrlError, manifest_asset
from igorlm.release.forgejo import parse_repo_url as _parse_repo_url
from tools.release.errors import Refused

TOKEN_ENV = "IGORLM_RELEASE_PUBLISH_TOKEN"
TIMEOUT_S = 120.0
API_CAP = 4 << 20                       # bytes of API JSON accepted
STABLE = "stable"


def parse_repo_url(url: str) -> Repo:
    """`https://host/<owner>/<repo>` as a Repo; Refused for anything else."""
    try:
        return _parse_repo_url(url)
    except RepoUrlError as e:
        raise Refused(str(e)) from e


@dataclass(frozen=True)
class Asset:
    """One file to attach to the release."""

    name: str
    data: bytes

    @property
    def sha256(self) -> str:
        """The asset's sha256, lowercase hex."""
        return hashlib.sha256(self.data).hexdigest()


@dataclass(frozen=True)
class Plan:
    """What `publish` will do: the release and its assets, in upload order."""

    repo: Repo
    tag: str
    version: str
    channel: str
    notes: str
    assets: tuple[Asset, ...]

    @property
    def prerelease(self) -> bool:
        """Whether a release created by this plan is marked prerelease (cosmetic: clients go
        by the manifest.<channel>.json assets, D-A11)."""
        return self.channel != STABLE


def plan_release(repo_url: str, tag: str, manifest_bytes: bytes, sig_bytes: bytes,
                 archive_bytes: bytes) -> Plan:
    """The publish plan for a verified manifest, its signature and its archive. Refused when the
    archive does not match the manifest or the manifest points the archive off this release."""
    repo = parse_repo_url(repo_url)
    try:
        m = mf.parse(manifest_bytes)
    except mf.ManifestError as e:
        raise Refused(str(e)) from e
    if m.archive.url != m.archive.name:
        raise Refused(f"archive.url is {m.archive.url!r}: on a release it must be the "
                      f"archive's own name ({m.archive.name!r}), resolved next to the manifest")
    if hashlib.sha256(archive_bytes).hexdigest() != m.archive.sha256 or \
            len(archive_bytes) != m.archive.size:
        raise Refused(f"the archive does not match the manifest's sha256/size for {m.archive.name}")
    name = manifest_asset(m.channel)
    assets = (Asset(m.archive.name, archive_bytes), Asset(name + ".minisig", sig_bytes),
              Asset(name, manifest_bytes))
    return Plan(repo=repo, tag=tag, version=m.version, channel=m.channel, notes=m.notes,
                assets=assets)


def describe(plan: Plan) -> list[str]:
    """The dry-run listing: the asset set, then every API call in order."""
    lines = [f"publish {plan.tag} ({plan.channel}{', prerelease' if plan.prerelease else ''}) "
             f"to {plan.repo.host}/{plan.repo.owner}/{plan.repo.name}", "assets, in upload order:"]
    lines += [f"  {a.name}  {len(a.data)} bytes  sha256 {a.sha256}" for a in plan.assets]
    lines += ["calls:", f"  GET {plan.repo.api(f'/releases/tags/{quote(plan.tag)}')}",
              f"  POST {plan.repo.api('/releases')}  (only if {plan.tag} does not exist)"]
    for a in plan.assets:
        lines += [f"  POST {plan.repo.api('/releases/<id>/assets')}?name={quote(a.name)}  "
                  "(skipped if the same bytes are already there; refused if different)",
                  f"  GET {plan.repo.download(plan.tag, a.name)}  (sha256 must be {a.sha256})"]
    return lines


class Forgejo:
    """The four Forgejo/Gitea routes publish uses, over igorlm.release.transport."""

    def __init__(self, repo: Repo, token: str, timeout: float = TIMEOUT_S) -> None:
        self.repo, self._token, self._timeout = repo, token, timeout

    def _call(self, method: str, url: str, **kw: Any) -> transport.Response:
        """transport.request with this repo's token and timeout; Refused on transport failure."""
        try:
            return transport.request(method, url, token=self._token, timeout=self._timeout, **kw)
        except transport.TransportError as e:
            raise Refused(str(e)) from e

    def _fail(self, what: str, r: transport.Response) -> Refused:
        """A refusal quoting the start of the server's answer: printable characters only, and
        the token blanked out in case a server or proxy echoes it."""
        text = r.body.decode("utf-8", errors="replace").replace(self._token, "<REDACTED>")[:300]
        text = "".join(c if c.isprintable() else "?" for c in text).strip()
        return Refused(f"{what}: HTTP {r.status} {text}")

    def _release_doc(self, what: str, r: transport.Response) -> dict:
        """The release JSON, checked to be a dict with an integer id and a list of asset dicts."""
        try:
            doc = r.json()
        except transport.TransportError as e:
            raise Refused(f"{what}: {e}") from e
        assets = doc.get("assets") if isinstance(doc, dict) else None
        if not (isinstance(doc, dict) and type(doc.get("id")) is int and isinstance(assets, list)
                and all(isinstance(a, dict) for a in assets)):
            raise Refused(f"{what}: the server answered an unexpected release document")
        return doc

    def release(self, tag: str) -> dict | None:
        """The release for `tag`, or None when there is none."""
        r = self._call("GET", self.repo.api(f"/releases/tags/{quote(tag)}"), max_bytes=API_CAP)
        if r.status == 404:
            return None
        if r.status != 200:
            raise self._fail(f"reading release {tag}", r)
        return self._release_doc(f"reading release {tag}", r)

    def create_release(self, plan: Plan) -> dict:
        """Create release `plan.tag` (a prerelease unless the channel is stable)."""
        body = json.dumps({"tag_name": plan.tag, "name": f"IgorLM {plan.version}",
                           "body": plan.notes, "draft": False, "prerelease": plan.prerelease})
        r = self._call("POST", self.repo.api("/releases"), data=body.encode(),
                       headers={"Content-Type": "application/json"}, max_bytes=API_CAP)
        if r.status != 201:
            raise self._fail(f"creating release {plan.tag}", r)
        return self._release_doc(f"creating release {plan.tag}", r)

    def upload(self, release_id: int, asset: Asset) -> None:
        """Attach `asset` to the release (multipart field `attachment`)."""
        boundary = uuid.uuid4().hex
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"attachment\"; "
                f"filename=\"{asset.name}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                ).encode() + asset.data + f"\r\n--{boundary}--\r\n".encode()
        url = self.repo.api(f"/releases/{release_id}/assets") + f"?name={quote(asset.name)}"
        r = self._call("POST", url, data=body, max_bytes=API_CAP,
                       headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        if r.status != 201:
            raise self._fail(f"uploading {asset.name}", r)

    def fetch(self, tag: str, name: str, max_bytes: int) -> bytes:
        """The bytes clients get for `name` on `tag`."""
        r = self._call("GET", self.repo.download(tag, name), max_bytes=max_bytes)
        if r.status != 200:
            raise self._fail(f"downloading {name} from {tag}", r)
        return r.body


def _check_existing(client: Forgejo, plan: Plan, rel: dict, say: Callable[[str], None]) -> set[str]:
    """The plan's asset names already on the release with the same bytes; Refused when one is
    there twice or with different bytes (a published asset is never replaced)."""
    names = [a.get("name") for a in rel.get("assets") or []]
    same = set()
    for asset in plan.assets:
        count = names.count(asset.name)
        if count > 1:
            raise Refused(f"{plan.tag} has two assets named {asset.name}; Forgejo serves the older "
                          "one. Delete the extra in the web UI, then publish again")
        if count == 0:
            continue
        size = next(a.get("size") for a in rel["assets"] if a.get("name") == asset.name)
        same_size = size is None or size == len(asset.data)
        got = client.fetch(plan.tag, asset.name, max_bytes=len(asset.data)) if same_size else b""
        if not same_size or hashlib.sha256(got).hexdigest() != asset.sha256:
            raise Refused(f"{asset.name} is already on {plan.tag} with different bytes; a "
                          "published asset is never replaced. Publish a new version instead")
        say(f"already on {plan.tag}: {asset.name} (same bytes)")
        same.add(asset.name)
    return same


def publish(plan: Plan, client: Forgejo, say: Callable[[str], None]) -> None:
    """Carry out `plan`: create the release if needed, then upload each missing asset in order and
    check what the download route serves back before the next one."""
    rel = client.release(plan.tag)
    if rel is None:
        rel = client.create_release(plan)
        say(f"created release {plan.tag}" + (" (prerelease)" if plan.prerelease else ""))
    done = _check_existing(client, plan, rel, say)
    for asset in plan.assets:
        if asset.name in done:
            continue
        client.upload(int(rel["id"]), asset)
        got = client.fetch(plan.tag, asset.name, max_bytes=len(asset.data) + 1)
        if hashlib.sha256(got).hexdigest() != asset.sha256:
            raise Refused(f"{plan.tag} serves different bytes for {asset.name} than were uploaded; "
                          "stopped before the next asset (nothing later was published)")
        say(f"uploaded and verified: {asset.name} (sha256 {asset.sha256})")
    say(f"published: {plan.channel} -> {plan.version} "
        f"({plan.repo.download(plan.tag, manifest_asset(plan.channel))})")


def promote(manifest_bytes: bytes, channel: str, published: str) -> bytes:
    """The same release's manifest for another channel (same version, same archive), not yet
    signed; Refused when it is already that channel."""
    try:
        m = mf.parse(manifest_bytes)
        if m.channel == channel:
            raise Refused(f"the manifest is already for channel {channel}")
        doc = {**m.to_dict(), "channel": channel, "published": published}
        out = (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
        return mf.dumps(mf.parse(out))
    except mf.ManifestError as e:
        raise Refused(f"cannot promote: {e}") from e


def token_from_env() -> str | None:
    """The maintainer's publish token, from the environment only (never a file in a repo)."""
    return os.environ.get(TOKEN_ENV) or None
