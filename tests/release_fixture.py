"""Shared fixtures for the release suites (feature_release_updates; not a suite).

Nothing here is a test double. `MinisignKey` is a real Ed25519 key (from `cryptography`) that
writes the minisign file formats, so the verifier can be exercised with keys made on the spot;
the golden vectors in tests/fixtures/release/minisign/ (Task 0.3, made by the real minisign CLI)
are what pin those formats to minisign itself. `git_repo` makes a real temporary git repository.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
from collections.abc import Mapping

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN_DIR = os.path.join(ROOT, "tests", "fixtures", "release", "minisign")
GIT_ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@e",
           "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           # no default global ignore or attributes file ($XDG_CONFIG_HOME/git/...) either
           "XDG_CONFIG_HOME": os.path.join(os.devnull, "no-xdg-config")}


class MinisignKey:
    """A fresh Ed25519 key that signs in minisign's prehashed `ED` format."""

    def __init__(self, key_id: bytes | None = None) -> None:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        self._sk = Ed25519PrivateKey.generate()
        self.public = self._sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        self.key_id = key_id if key_id is not None else os.urandom(8)

    @property
    def key_id_hex(self) -> str:
        """The id as minisign prints it: the 8 bytes as a little-endian integer, upper hex."""
        return self.key_id[::-1].hex().upper()

    def public_text(self) -> str:
        blob = base64.b64encode(b"Ed" + self.key_id + self.public).decode()
        return f"untrusted comment: minisign public key {self.key_id_hex}\n{blob}\n"

    def sign(self, message: bytes, trusted_comment: str = "timestamp:0\tfile:test",
             algorithm: bytes = b"ED") -> bytes:
        """A .minisig file's bytes. `algorithm` b"Ed" makes a legacy (not prehashed) one."""
        prehashed = hashlib.blake2b(message, digest_size=64).digest()
        signed = prehashed if algorithm == b"ED" else message
        sig = self._sk.sign(signed)
        tc = trusted_comment.encode("utf-8")
        global_sig = self._sk.sign(sig + tc)
        return (b"untrusted comment: signature from a test key\n"
                + base64.b64encode(algorithm + self.key_id + sig) + b"\n"
                + b"trusted comment: " + tc + b"\n"
                + base64.b64encode(global_sig) + b"\n")


def symlink(target: str, link: str) -> None:
    """Make the symbolic link `link` to `target`, for a case about what the code under test does
    WITH a symbolic link (refuses it, never follows it). Windows lets an account make one only
    with a privilege (developer mode, or an elevated process: error 1314 otherwise); there the
    case is skipped, saying so, and the rule is still run on Linux and by every Windows account
    that has the privilege (the hosted runners do). A link the product itself makes is never
    made with this: that is igorlm/hostos/links.py."""
    try:
        os.symlink(target, link)
    except OSError as e:
        if os.name == "nt" and getattr(e, "winerror", None) == 1314:
            from bench_fixture import Skip
            raise Skip("this Windows account may not create symbolic links (no developer mode); "
                       "the case runs on Linux and on Windows accounts that may") from e
        raise


def git(repo: str, *args: str) -> str:
    """Run git in `repo` with a throwaway identity and no user config; stdout stripped."""
    return subprocess.run(["git", *args], cwd=repo, env=GIT_ENV, check=True,
                          capture_output=True, text=True).stdout.strip()


def write_files(repo: str, files: Mapping[str, str | bytes],
                executable: tuple[str, ...] = ()) -> None:
    """Write `files` (relative path -> text or bytes) under `repo`; chmod 0755 the named ones."""
    for rel, content in files.items():
        path = os.path.join(repo, rel)
        os.makedirs(os.path.dirname(path) or repo, exist_ok=True)
        with open(path, "wb") as f:
            f.write(content.encode() if isinstance(content, str) else content)
        os.chmod(path, 0o755 if rel in executable else 0o644)


def git_symlink(repo: str, rel: str, target: str) -> None:
    """Add the symbolic link `rel` -> `target` to `repo`'s index (mode 120000) and check it out,
    leaving the work tree clean. Written into the index, not made in the file system, so a
    tree holding a symlink exists for the release tools to refuse on every system: Windows
    lets an ordinary account create no symbolic link, and git checks one out there as a small
    file that it still records as a link."""
    oid = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=repo, env=GIT_ENV,
                         input=target.encode(), capture_output=True,
                         check=True).stdout.decode().strip()
    git(repo, "update-index", "--add", "--cacheinfo", f"120000,{oid},{rel}")
    git(repo, "checkout", "--", rel)


def mark_executable(repo: str, paths: tuple[str, ...]) -> None:
    """Record mode 100755 in git's index for `paths` (already added). The index mode is what a
    release archive and a public export carry and what every user receives; git takes it from
    the file's execute bit only where files have one (Linux: write_files' chmod already did
    it; on Windows git sees no such bit, and a maintainer there sets it this way too)."""
    if paths:
        git(repo, "update-index", "--chmod=+x", "--", *paths)


def git_repo(repo: str, files: Mapping[str, str | bytes], executable: tuple[str, ...] = (),
             tag: str | None = None) -> str:
    """A real git repository at `repo` with one commit of `files`, optionally tagged; its sha.
    The `executable` ones are committed with mode 100755."""
    os.makedirs(repo, exist_ok=True)
    git(repo, "init", "-q", "-b", "main")
    write_files(repo, files, executable)
    git(repo, "add", "-A")
    mark_executable(repo, executable)
    git(repo, "commit", "-qm", "release fixture")
    if tag:
        git(repo, "tag", tag)
    return git(repo, "rev-parse", "HEAD")


# ---- a small tagged release source tree (tools/release tests) ---------------------------------
INCLUDE = """# test allowlist
igorlm/
bin/
install.sh
requirements.txt
requirements.lock
README.md
-tests/
-tools/
-.claude/
-.gitignore
"""
CONFIG = {"state_schema": 2, "requires_python": "3.11", "min_version": "0.9.0",
          "channel": "pilot", "channel_source": "forgejo",
          "channel_url": "https://git.example/o/igorlm-releases"}
REQS = "# pins\nmcp==2.0.0\nuvicorn==0.52.1\n"
LOCK = """mcp==2.0.0 \\
    --hash=sha256:aaaa
    # via -r requirements.txt
uvicorn==0.52.1 ; sys_platform != 'emscripten' \\
    --hash=sha256:bbbb \\
    --hash=sha256:cccc
pywin32==312 ; sys_platform == 'win32' \\
    --hash=sha256:dddd
"""


def files(key: MinisignKey, version: str = "0.9.4") -> dict:
    """A small release source tree whose keyring trusts `key`."""
    return {"igorlm/VERSION": version + "\n", "igorlm/__init__.py": "",
            "igorlm/app.py": "print('hi')\n",
            "igorlm/__pycache__/app.cpython-312.pyc": b"\0junk",
            "igorlm/release/keys/maint.pub": key.public_text(),
            "bin/igorlmctl": "#!/bin/sh\necho ctl\n", "install.sh": "#!/bin/sh\necho install\n",
            "requirements.txt": REQS, "requirements.lock": LOCK, "README.md": "# IgorLM\n",
            "tests/test_x.py": "", "tools/release/include.txt": INCLUDE,
            "tools/release/release.json": json.dumps(CONFIG), ".claude/CLAUDE.md": "agents\n",
            ".gitignore": "dist/\n"}


def make_repo(tmp: str, key: MinisignKey, version: str = "0.9.4", tag: str | None = "v0.9.4",
              overrides: dict | None = None) -> str:
    """A tagged repo of files(); `overrides` maps a path to new content, or None to drop it."""
    repo = os.path.join(tmp, "repo")
    content = files(key, version)
    for path, v in (overrides or {}).items():
        if v is None:
            content.pop(path)
        else:
            content[path] = v
    git_repo(repo, content, executable=("install.sh", "bin/igorlmctl"), tag=tag)
    return repo
