#!/usr/bin/env python3
"""Spike 1.0 of feature_open_source_release: how does GitHub serve a PUBLIC repo's releases to an
anonymous client? Evidence for `igorlm/release/github.py` (REDIRECT_HOSTS, API_HEADERS).

    python3 -I tests/release_spike_github.py [OWNER/REPO]      default: cli/cli

Read-only and anonymous: GET requests only, no Authorization header, no token read from
anywhere, nothing written to GitHub. About six requests (one counts against the anonymous API
limit of 60 per hour per network address):

  L1  GET https://api.github.com/repos/<o>/<r>/releases?per_page=5   status, x-ratelimit-*,
      the fields the client reads (tag_name, draft, prerelease, assets[].name)
  D1  GET the smallest asset's download route WITHOUT following redirects, hop by hop: each
      hop's status, scheme, host and whether it carried a query (query strings never printed)
  D2  the same chain with the API headers on the first request (does the download route mind
      `Accept: application/vnd.github+json`?)
  F1  GET the final hop's URL with no extra headers: status and Content-Length against the
      size the list reported (the smallest asset is chosen; its body is read and discarded)

Stdlib only. Never run it with a token in its environment expecting it to be used: it sends none.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from urllib.parse import urljoin, urlsplit

API = "https://api.github.com"
UA = {"User-Agent": "igorlm-release-client"}
API_HEADERS = {**UA, "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
MAX_HOPS = 6
TIMEOUT_S = 30


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Hand every 3xx back to the caller instead of following it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        return None


OPENER = urllib.request.build_opener(_NoRedirect())


def _get(url: str, headers: dict[str, str]) -> tuple[int, dict[str, str], bytes | None]:
    """(status, lower-cased headers, body or None for a redirect) of one GET, never following."""
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with OPENER.open(req, timeout=TIMEOUT_S) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        with e:
            return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, None


def _redacted(url: str) -> str:
    """scheme://host/path with the query replaced by a marker: signed parameters never printed."""
    p = urlsplit(url)
    return f"{p.scheme}://{p.netloc}{p.path}" + ("?<query redacted>" if p.query else "")


def list_releases(repo: str) -> list[dict]:
    status, headers, body = _get(f"{API}/repos/{repo}/releases?per_page=5", API_HEADERS)
    print(f"L1 status {status}")
    for k in sorted(h for h in headers if h.startswith("x-ratelimit") or h == "retry-after"):
        print(f"L1 {k}: {headers[k]}")
    doc = json.loads(body or b"[]")
    for rel in doc:
        names = [a.get("name") for a in rel.get("assets", [])]
        print(f"L1 release tag_name={rel.get('tag_name')!r} draft={rel.get('draft')} "
              f"prerelease={rel.get('prerelease')} assets={len(names)}")
    return doc


def chain(url: str, first_headers: dict[str, str], label: str) -> str:
    """Walk the redirect chain by hand; print each hop (redacted); return the final URL."""
    headers = first_headers
    for hop in range(MAX_HOPS + 1):
        status, h, _body = _get(url, headers)
        p = urlsplit(url)
        print(f"{label} hop {hop}: {status} {p.scheme}://{p.hostname} "
              f"query={'yes' if p.query else 'no'}")
        if status not in (301, 302, 303, 307, 308):
            return url
        url = urljoin(url, h.get("location", ""))
        headers = UA                     # what the client's redirected request carries
    print(f"{label} more than {MAX_HOPS} hops")
    return url


def main(argv: list[str]) -> int:
    repo = argv[1] if len(argv) > 1 else "cli/cli"
    releases = list_releases(repo)
    assets = [(a["size"], rel["tag_name"], a["name"]) for rel in releases if not rel.get("draft")
              for a in rel.get("assets", []) if isinstance(a.get("size"), int)]
    if not assets:
        print("no release with assets: pick another repo")
        return 1
    size, tag, name = min(assets)
    route = f"https://github.com/{repo}/releases/download/{tag}/{name}"
    print(f"D  asset {name!r} of {tag} ({size} bytes): {route}")
    final = chain(route, UA, "D1")
    chain(route, API_HEADERS, "D2")
    status, h, _ = _get(final, {})
    print(f"F1 status {status} content-length {h.get('content-length')} (listed {size}) "
          f"final {_redacted(final)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
