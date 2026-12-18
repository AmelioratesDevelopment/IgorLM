#!/usr/bin/env python3
"""IT-2 (feature_open_source_release Phase 3, completed in Phase 4): this checkout's committed
HEAD -> export_public.py -> a scratch public repository -> `release.py build` from that public
clone -> sign with a throwaway key -> `release.py check-public` -> `release.py publish-github`
(which only prints the gh commands). The client half, a github channel finding the release, is
test_release_check.py's T-13 (the same client code against a GitHub-shaped loopback server).

OPT-IN: runs only with IGORLM_IT_EXPORT=1. Offline and quick (no venv build; run it with the
venv's python, which signing needs; the key is a throwaway one made here): it reads
the committed HEAD of this checkout, never its work tree, and writes only into a temporary
directory. Every subprocess gets a throwaway HOME/XDG tree, an empty XDG_RUNTIME_DIR, a dead
session bus and no git user or system config; nothing is pushed and no remote is contacted.

The scratch private repository is HEAD plus one scratch commit: a test identity in
tools/release/public.json (in place of the project's own), the throwaway key's .pub among the
trusted keys and, in a public clone that has no private denylist, a scratch denylist. It is
tagged v<igorlm/VERSION>.

Checks: the export succeeds in under NFR7_LIMIT_S (NFR-7) and prints its elapsed time; the public
repository holds one root commit whose tree has no private path; `release.py build` on the
public clone (the default config: stable / github) makes a zip whose RELEASE.json names the
public repo_url, with no channel-token, and whose every file is in the public tree; the signed
manifest passes check-public (zip checks and the tag's keyring); publish-github, with PATH
empty, prints the draft and publish commands for the public repo.

Run: IGORLM_IT_EXPORT=1 .venv/bin/python tests/it_export_public.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tests.release_fixture import MinisignKey, git  # noqa: E402
from tests.test_export_public import isolated_env  # noqa: E402
from tools.release import export_public as ep  # noqa: E402
from tools.release import scrub  # noqa: E402

OPT_IN = "IGORLM_IT_EXPORT"
NFR7_LIMIT_S = 30.0
TOKEN_PATH = "igorlm/release/channel-token"
IDENTITY = {"author_name": "IT Export", "author_email": "1+it-export@users.noreply.github.com"}


def scratch_private(tmp: str, key: MinisignKey) -> tuple[str, str]:
    """HEAD of this checkout plus the scratch commit (trusting `key`), tagged; (repo, tag)."""
    private = os.path.join(tmp, "private")
    os.makedirs(private)
    git(private, "init", "-q", "-b", "main")
    git(private, "fetch", "-q", "--no-tags", ROOT, "HEAD")
    git(private, "checkout", "-q", "-B", "main", "FETCH_HEAD")
    public_json = os.path.join(private, ep.PUBLIC_JSON_PATH)
    with open(public_json, encoding="utf-8") as f:
        config = json.load(f)
    config.update(IDENTITY)
    with open(public_json, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(private, "igorlm", "release", "keys", f"{key.key_id_hex}.pub"),
              "w", encoding="utf-8") as f:
        f.write(key.public_text())
    denylist = os.path.join(private, scrub.DENYLIST_PATH)
    if not os.path.isfile(denylist):
        with open(denylist, "w", encoding="utf-8") as f:
            f.write("# IT-2 scratch denylist\nliteral: it-export-" + "nowhere-value\n")
    git(private, "add", "-A")
    git(private, "commit", "-qm", "IT-2 scratch commit")
    with open(os.path.join(private, "igorlm", "VERSION"), encoding="utf-8") as f:
        tag = "v" + f.read().strip()
    git(private, "tag", tag)
    return private, tag


def run(tmp: str, *argv: str, cwd: str = ROOT, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *argv], env={**isolated_env(tmp), **env},
                          capture_output=True, text=True, timeout=600, cwd=cwd)


def sign_check_and_print(tmp: str, public: str, dist: str, tag: str, key: MinisignKey,
                         repo_url: str) -> None:
    """Sign the manifest, pass check-public, and have publish-github (PATH empty: it starts
    no program) print the gh commands for the public repo."""
    manifest = os.path.join(dist, "manifest.json")
    with open(manifest, "rb") as f:
        signature = key.sign(f.read(), f"igorlm {tag[1:]} stable")
    with open(manifest + ".minisig", "wb") as f:
        f.write(signature)
    archive = os.path.join(dist, f"igorlm-{tag[1:]}.zip")
    c = run(tmp, "-m", "tools.release.release", "check-public", archive, "--repo", public,
            "--manifest", manifest, cwd=public)
    assert c.returncode == 0 and "verified:" in c.stdout, c.stdout + c.stderr
    g = run(tmp, os.path.join(public, "tools", "release", "release.py"), "publish-github",
            "--repo", public, "--tag", tag, "--dist", dist, cwd=public, PATH="")
    assert g.returncode == 0, g.stdout + g.stderr
    slug = repo_url.split("github.com/", 1)[1]
    assert f"gh release create {tag} --draft --verify-tag --repo {slug} " in g.stdout, g.stdout
    assert f"gh release edit {tag} --draft=false --repo {slug}" in g.stdout, g.stdout
    print(f"  signed, check-public OK, publish-github printed the commands for {slug}")


def check_zip(public: str, dist: str, repo_url: str) -> None:
    """The public zip: RELEASE.json says github and the public URL, no token, public files only."""
    zips = [n for n in os.listdir(dist) if n.endswith(".zip")]
    assert len(zips) == 1, zips
    tree = set(git(public, "ls-tree", "-r", "--name-only", "main").splitlines())
    with zipfile.ZipFile(os.path.join(dist, zips[0])) as z:
        names = [n.split("/", 1)[1] for n in z.namelist() if "/" in n]
        release = json.loads(z.read(next(n for n in z.namelist()
                                          if n.endswith("/RELEASE.json"))))
    assert release["channel_source"] == "github", release
    assert release["channel_url"] == repo_url, release
    assert TOKEN_PATH not in names, "the public zip carries a channel token"
    foreign = sorted(n for n in names if n not in tree and n != "RELEASE.json")
    assert not foreign, f"zip files that are not in the public tree: {foreign}"


def it2_export_then_build() -> None:
    """IT-2, NFR-7."""
    with tempfile.TemporaryDirectory(prefix="it-export-public-") as tmp:
        key = MinisignKey()
        private, tag = scratch_private(tmp, key)
        public = os.path.join(tmp, "public")
        os.makedirs(public)
        git(public, "init", "-q", "-b", "main")
        start = time.monotonic()
        r = run(tmp, os.path.join(ROOT, "tools", "release", "export_public.py"),
                "--private", private, "--tag", tag, "--public", public)
        elapsed = time.monotonic() - start
        print(f"  export of {tag}: exit {r.returncode} in {elapsed:.1f} s")
        assert r.returncode == 0, r.stdout + r.stderr
        assert elapsed < NFR7_LIMIT_S, f"NFR-7: the export took {elapsed:.1f} s"
        assert git(public, "rev-list", "--count", "main") == "1"
        tree = git(public, "ls-tree", "-r", "--name-only", "main").splitlines()
        private_paths = [p for p in tree if p in ep.NEVER_EXPORTED
                         or p.startswith(ep.NEVER_EXPORTED_DIRS)]
        assert not private_paths, private_paths
        dist = os.path.join(tmp, "dist")
        b = run(tmp, "-m", "tools.release.release", "build", "--repo", public, "--tag", tag,
                "--out", dist, cwd=public)          # the public clone's own release tool
        assert b.returncode == 0, b.stdout + b.stderr
        with open(os.path.join(private, ep.PUBLIC_JSON_PATH), encoding="utf-8") as f:
            repo_url = json.load(f)["repo_url"]
        check_zip(public, dist, repo_url)
        sign_check_and_print(tmp, public, dist, tag, key, repo_url)


def main() -> int:
    if os.environ.get(OPT_IN) != "1":
        print(f"SKIP it_export_public: {OPT_IN}=1 not set (opt-in)")
        return 0
    try:
        it2_export_then_build()
    except Exception as e:                       # the IT reports, it does not crash
        print(f"FAIL it2_export_then_build: {type(e).__name__}: {e}")
        return 1
    print("PASS it2_export_then_build")
    return 0


if __name__ == "__main__":
    sys.exit(main())
