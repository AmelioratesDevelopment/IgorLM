#!/usr/bin/env python3
"""This tree's version facts: one version source for git checkouts and release trees
(feature_release_updates FR-1, Task 1.1).

A release tree carries `RELEASE.json` (written by tools/release/release.py at build time) and
reports it as is, without running git. A git checkout reports `igorlm/VERSION` plus
`+g<short sha>` and whether tracked files are modified. Anything else, or a RELEASE.json that
cannot be read, is "unknown": never a guess, never an exception (NFR-10).

Stdlib only: bin/igorlmctl runs it with the system python3 (`python3 -m igorlm.version`).

    python3 -m igorlm.version [ROOT]   ->  version=0.9.3+gabc1234 kind=git channel=-
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass

VERSION_FILE = os.path.join("igorlm", "VERSION")
RELEASE_FILE = "RELEASE.json"
UNKNOWN = "unknown"
SHORT_SHA = 7                       # `git rev-parse --short`'s usual length
GIT_TIMEOUT_S = 5
SEMVER = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")
COMMIT = re.compile(r"[0-9a-f]{7,64}")          # SHA-1 or SHA-256 object names
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass(frozen=True)
class Facts:
    """What this tree is. `kind` is "git", "release" or "unknown"; `commit` is the full sha
    when known; `dirty` is None when it cannot be known; `channel` is a release's only."""

    version: str
    kind: str
    commit: str | None = None
    dirty: bool | None = None
    channel: str | None = None

    def line(self) -> str:
        """One scriptable line: `version=… kind=…[ commit=…] channel=…` (commit only for a
        release; a checkout's commit is on igorlmctl's git line that follows)."""
        parts = [f"version={self.version}", f"kind={self.kind}"]
        if self.kind == "release":
            parts.append(f"commit={self.commit or UNKNOWN}")
        parts.append(f"channel={self.channel or '-'}")
        return " ".join(parts)


UNKNOWN_FACTS = Facts(version=UNKNOWN, kind=UNKNOWN)


def read_version(root: str) -> str | None:
    """`igorlm/VERSION` under `root` when it holds exactly one MAJOR.MINOR.PATCH, else None."""
    try:
        with open(os.path.join(root, VERSION_FILE), encoding="utf-8") as f:
            text = f.read().strip()
    except (OSError, UnicodeDecodeError):
        return None
    return text if SEMVER.fullmatch(text) else None


def release_facts(root: str) -> Facts | None:
    """A release tree's facts from its RELEASE.json; None when `root` has no RELEASE.json, and
    UNKNOWN_FACTS when it has one that is unreadable or malformed. Never runs git."""
    path = os.path.join(root, RELEASE_FILE)
    if not os.path.lexists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, UnicodeDecodeError, ValueError):
        return UNKNOWN_FACTS
    if not isinstance(doc, dict):
        return UNKNOWN_FACTS
    ver, commit, channel = doc.get("version"), doc.get("commit"), doc.get("channel")
    if not (isinstance(ver, str) and SEMVER.fullmatch(ver)
            and isinstance(commit, str) and COMMIT.fullmatch(commit)):
        return UNKNOWN_FACTS
    return Facts(version=ver, kind="release", commit=commit, dirty=False,
                 channel=channel if isinstance(channel, str) and channel else None)


def _git(root: str, *args: str) -> str | None:
    """`git -C root <args>`'s stdout, or None when git is missing, fails or times out."""
    try:
        r = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True,
                           timeout=GIT_TIMEOUT_S, check=False, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def git_facts(root: str) -> Facts:
    """A checkout's facts: VERSION + `+g<short sha>` and dirty (tracked files only). When git
    cannot answer, the commit and dirty are None and the version is VERSION alone."""
    base = read_version(root) or UNKNOWN
    head = (_git(root, "rev-parse", "HEAD") or "").strip()
    status = _git(root, "status", "--porcelain", "--untracked-files=no")
    if not COMMIT.fullmatch(head) or status is None:
        return Facts(version=base, kind="git")
    return Facts(version=f"{base}+g{head[:SHORT_SHA]}", kind="git", commit=head,
                 dirty=bool(status.strip()))


def facts(root: str = REPO) -> Facts:
    """The version facts of the tree at `root`: RELEASE.json first, then git, else unknown."""
    rel = release_facts(root)
    if rel is not None:
        return rel
    if os.path.exists(os.path.join(root, ".git")):      # a directory, or a worktree's file
        return git_facts(root)
    return UNKNOWN_FACTS


def main(argv: list[str]) -> int:
    """Print the facts line of ROOT (default: the tree this module lives in)."""
    print(facts(argv[0] if argv else REPO).line())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
