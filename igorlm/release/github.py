"""A public GitHub repo's release URL shapes, for the `github` channel source
(feature_open_source_release FR-1, FR-3; Task 1.2). The sibling of forgejo.py.

  repo URL   https://github.com/<owner>/<repo>; any other https host (or a loopback test server)
             is read as GitHub Enterprise
  API        https://api.github.com/repos/<owner>/<repo><path>
             (Enterprise: <scheme>://<host>[:port]/api/v3/repos/<owner>/<repo><path>)
  download   <repo URL>/releases/download/<tag>/<asset>
  assets     as on Forgejo (forgejo.manifest_asset, signature_asset, TAG_PREFIX)

Spike 1.0 (2026-11-24, anonymous, a well-known public repo): the list route answers 200 with
x-ratelimit-limit 60 per network address; the download route answers one 302 from github.com to
https://release-assets.githubusercontent.com/... (a signed query string), which answers 200 with
the asset's Content-Length and needs no request header; the API headers on the download route
change nothing. GitHub served assets from objects.githubusercontent.com before 2025, so both hosts
are allowed. Only github.com itself gets them: an Enterprise host allows no redirect.

Stdlib only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import quote, urlsplit

from igorlm.release import transport
from igorlm.release.forgejo import RepoUrlError

__all__ = ["API_HEADERS", "PUBLIC_HOST", "REDIRECT_HOSTS", "Repo", "RepoUrlError",
           "USER_AGENT", "parse_repo_url"]

PUBLIC_HOST = "github.com"
API_BASE = "https://api.github.com"
ENTERPRISE_API = "/api/v3"
REDIRECT_HOSTS = frozenset({"release-assets.githubusercontent.com",
                            "objects.githubusercontent.com"})
USER_AGENT = "igorlm-release-client"
API_HEADERS = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
               "User-Agent": USER_AGENT}
SHAPE = "https://github.com/<owner>/<repo> (or https://<enterprise host>/<owner>/<repo>)"
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,100}")


@dataclass(frozen=True)
class Repo:
    """A releases repo on github.com or a GitHub Enterprise host."""

    host: str                            # scheme://host[:port]
    owner: str
    name: str
    public: bool                         # github.com itself (not Enterprise)

    def api(self, path: str) -> str:
        """The API URL of `path` under this repo."""
        base = API_BASE if self.public else self.host + ENTERPRISE_API
        return f"{base}/repos/{quote(self.owner)}/{quote(self.name)}{path}"

    def download(self, tag: str, asset: str) -> str:
        """The download route of `asset` on release `tag` (redirects to the asset host)."""
        return (f"{self.host}/{quote(self.owner)}/{quote(self.name)}/releases/download/"
                f"{quote(tag)}/{quote(asset)}")

    @property
    def redirect_hosts(self) -> frozenset[str]:
        """The hosts the download route may redirect to: GitHub's asset hosts for github.com,
        none for an Enterprise host."""
        return REDIRECT_HOSTS if self.public else frozenset()


def _valid_name(part: str) -> bool:
    return bool(_NAME.fullmatch(part)) and part.strip(".") != "" and not part.endswith(".git")


def parse_repo_url(url: str) -> Repo:
    """`https://github.com/<owner>/<repo>` (or an Enterprise/loopback host) as a Repo;
    RepoUrlError for anything else, including a URL transport.check_url refuses. The message
    names the expected shape and never quotes the URL (it could hold a query or credentials)."""
    parts = urlsplit(url)
    try:
        transport.check_url(url)
    except transport.TransportError:
        why = ("it must not carry credentials; the token has its own setting"
               if "@" in parts.netloc else "only https (or http to a loopback host) is allowed")
        raise RepoUrlError(f"a github channel URL must be {SHAPE}: {why}") from None
    path = [p for p in parts.path.split("/") if p]
    if len(path) != 2 or parts.query or parts.fragment or not all(map(_valid_name, path)):
        raise RepoUrlError(f"a github channel URL must be {SHAPE}")
    host = (parts.hostname or "").lower()
    if host == "www." + PUBLIC_HOST:     # not an Enterprise host: it has no /api/v3
        raise RepoUrlError(f"a github channel URL must be {SHAPE}: use {PUBLIC_HOST}, not {host}")
    public = host == PUBLIC_HOST and parts.port in (None, 443) and parts.scheme == "https"
    origin = f"https://{PUBLIC_HOST}" if public else f"{parts.scheme}://{parts.netloc}"
    return Repo(host=origin, owner=path[0], name=path[1], public=public)
