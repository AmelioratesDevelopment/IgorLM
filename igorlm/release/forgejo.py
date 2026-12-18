"""The Forgejo/Gitea release repo's URL shapes, shared by the client (channel.py) and the
maintainer's publish tool (tools/release/publish.py) (feature_release_updates D-A11, spike 0.1).

  API        <host>/api/v1/repos/<owner>/<repo><path>
  download   <host>/<owner>/<repo>/releases/download/<tag>/<asset>   (bot token: 200, no redirect)
  assets     v<ver> carries igorlm-<ver>.zip and, per channel, manifest.<channel>.json(+.minisig)

Stdlib only.
"""
from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote, urlsplit

from igorlm.release import transport

TAG_PREFIX = "v"
SIGNATURE_SUFFIX = ".minisig"


class RepoUrlError(ValueError):
    """A releases repo URL that is not https://<host>/<owner>/<repo>."""


def manifest_asset(channel: str) -> str:
    """The asset name of a channel's manifest on a version's release."""
    return f"manifest.{channel}.json"


def signature_asset(channel: str) -> str:
    """The asset name of a channel manifest's minisign signature."""
    return manifest_asset(channel) + SIGNATURE_SUFFIX


@dataclass(frozen=True)
class Repo:
    """A releases repo on a Forgejo/Gitea host."""

    host: str                            # scheme://host[:port]
    owner: str
    name: str

    def api(self, path: str) -> str:
        """The API URL of `path` under this repo."""
        return f"{self.host}/api/v1/repos/{quote(self.owner)}/{quote(self.name)}{path}"

    def download(self, tag: str, asset: str) -> str:
        """The download route clients use for `asset` on release `tag` (spike 0.1)."""
        return (f"{self.host}/{quote(self.owner)}/{quote(self.name)}/releases/download/"
                f"{quote(tag)}/{quote(asset)}")


def parse_repo_url(url: str) -> Repo:
    """`https://host/<owner>/<repo>` as a Repo; RepoUrlError for anything else (including a URL
    transport.check_url refuses)."""
    try:
        transport.check_url(url)
    except transport.TransportError as e:
        raise RepoUrlError(str(e)) from e
    parts = urlsplit(url)
    path = [p for p in parts.path.split("/") if p]
    if len(path) != 2 or parts.query or parts.fragment:
        raise RepoUrlError(f"the releases repo URL must be https://<host>/<owner>/<repo>, "
                           f"got {url!r}")
    return Repo(host=f"{parts.scheme}://{parts.netloc}", owner=path[0], name=path[1])
