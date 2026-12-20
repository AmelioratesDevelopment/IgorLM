#!/usr/bin/env python3
"""Tests for igorlm/version.py: one version source for git checkouts and release trees
(feature_release_updates FR-1, Task 1.1: T-1..T-3, and the two readers that use it).

  * T-1  a tree with RELEASE.json reports kind=release with its version, commit and channel, and
         never runs git, even when the tree is also a git repository;
  * T-2  a git checkout reports VERSION + "+g<short sha>" and whether it is dirty;
  * T-3  a tree with neither, or with an unreadable RELEASE.json, reports "unknown" and never
         raises;
  * catalog_panel's About commit and the bench records' "igorlm" field read a release tree's
    commit from RELEASE.json (a release tree has no .git for git to read).

Run: python3 tests/test_version.py
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_fixture import ROOT, git, git_repo, write_files  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm import bench_probe  # noqa: E402
from igorlm import catalog_panel  # noqa: E402
from igorlm import version  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"
RELEASE = {"schema": 1, "product": "igorlm", "version": "0.9.4", "commit": SHA,
           "channel": "pilot", "built_at": "2026-11-23T10:00:00Z", "state_schema": 1}


def release_tree(tmp: str, doc: dict | None = None, raw: str | None = None) -> str:
    """A release tree: igorlm/VERSION plus RELEASE.json (`raw` writes it verbatim)."""
    root = os.path.join(tmp, "rel")
    write_files(root, {"igorlm/VERSION": "0.9.4\n",
                       "RELEASE.json": raw if raw is not None else json.dumps(doc or RELEASE)})
    return root


class GitSpy:
    """Record whether any `git` ran, for T-1's "no git call", with git's own recorder and no
    stand-in: while the block runs GIT_TRACE names a file, and the real git appends a line to
    it each time it starts. (A fake `git` first on PATH is not seen on Windows: a program
    named without a path is looked up as `git.exe`, and a script cannot be one.)"""

    def __init__(self, tmp: str) -> None:
        self.marker = os.path.join(tmp, "git-ran")
        self._old = os.environ.get("GIT_TRACE")

    def __enter__(self) -> "GitSpy":
        os.environ["GIT_TRACE"] = self.marker
        return self

    def __exit__(self, *exc: object) -> None:
        if self._old is None:
            del os.environ["GIT_TRACE"]
        else:
            os.environ["GIT_TRACE"] = self._old

    @property
    def ran(self) -> bool:
        return os.path.exists(self.marker) and os.path.getsize(self.marker) > 0


@contextlib.contextmanager
def no_git_on_path(tmp: str):
    """While the block runs, PATH holds one empty directory: there is no `git` to start."""
    empty = os.path.join(tmp, "empty-path")
    os.makedirs(empty, exist_ok=True)
    old = os.environ["PATH"]
    os.environ["PATH"] = empty
    try:
        yield
    finally:
        os.environ["PATH"] = old


def t1_a_release_tree_reports_its_release_facts_without_git():
    with tempfile.TemporaryDirectory() as tmp:
        root = release_tree(tmp)
        git(tmp, "init", "-q", root)               # also a git repo: RELEASE.json still wins
        with GitSpy(tmp) as spy:
            f = version.facts(root)
            assert not spy.ran, "version.facts ran git on a release tree"
            version.git_facts(root)                # the same spy does see a git call
            assert spy.ran, "the spy records nothing: the case above proved nothing"
        assert (f.kind, f.version, f.commit, f.channel, f.dirty) == \
            ("release", "0.9.4", SHA, "pilot", False), f
        assert f.line() == f"version=0.9.4 kind=release commit={SHA} channel=pilot", f.line()


def t2_a_git_checkout_reports_version_plus_short_sha_and_dirty():
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "work")
        head = git_repo(repo, {"igorlm/VERSION": "0.9.3\n", "a.txt": "a\n"})
        f = version.facts(repo)
        assert (f.kind, f.version, f.commit, f.dirty, f.channel) == \
            ("git", f"0.9.3+g{head[:7]}", head, False, None), f
        assert f.line() == f"version=0.9.3+g{head[:7]} kind=git channel=-", f.line()
        with open(os.path.join(repo, "a.txt"), "a") as fh:
            fh.write("edit\n")
        assert version.facts(repo).dirty is True
        with open(os.path.join(repo, "untracked.txt"), "w") as fh:
            fh.write("x\n")
        git(repo, "checkout", "-q", "--", "a.txt")
        assert version.facts(repo).dirty is False, "an untracked file is not a dirty tree"


def t2_a_git_checkout_whose_git_fails_reports_commit_unknown():
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "work")
        git_repo(repo, {"igorlm/VERSION": "0.9.3\n"})
        with no_git_on_path(tmp):                  # no git to start
            f = version.facts(repo)
        assert (f.kind, f.version, f.commit, f.dirty) == ("git", "0.9.3", None, None), f
        assert version.facts(repo).commit, "the precondition: git answers for this checkout"
        with open(os.path.join(repo, ".git", "HEAD"), "w") as fh:
            fh.write("not a ref\n")                # the real git now fails in this checkout
        f = version.facts(repo)
        assert (f.kind, f.version, f.commit, f.dirty) == ("git", "0.9.3", None, None), f


def t3_neither_git_nor_release_is_unknown():
    with tempfile.TemporaryDirectory() as tmp:
        write_files(tmp, {"igorlm/VERSION": "0.9.3\n"})
        f = version.facts(tmp)
        assert (f.kind, f.version, f.commit, f.dirty, f.channel) == \
            ("unknown", "unknown", None, None, None), f
        assert f.line() == "version=unknown kind=unknown channel=-", f.line()


def t3_an_unreadable_release_json_is_unknown_and_never_raises():
    bad = ["{not json", "[]", json.dumps({**RELEASE, "version": "0.9"}),
           json.dumps({**RELEASE, "commit": "not-a-sha"}), json.dumps({**RELEASE, "version": 9}),
           "\x00\x01"]
    for raw in bad:
        with tempfile.TemporaryDirectory() as tmp:
            f = version.facts(release_tree(tmp, raw=raw))
            assert (f.kind, f.version, f.commit) == ("unknown", "unknown", None), (raw, f)
    with tempfile.TemporaryDirectory() as tmp:          # RELEASE.json is a directory
        os.makedirs(os.path.join(tmp, "RELEASE.json"))
        f = version.facts(tmp)
        assert (f.kind, f.version) == ("unknown", "unknown"), f


def t1_the_version_file_is_a_plain_semver():
    with open(os.path.join(ROOT, "igorlm", "VERSION"), encoding="utf-8") as fh:
        text = fh.read()
    assert text.endswith("\n") and text.count("\n") == 1, repr(text)
    assert version.read_version(ROOT) == text.strip(), (version.read_version(ROOT), text)
    assert re.fullmatch(r"\d+\.\d+\.\d+", text.strip()), f"Q-12: VERSION is plain semver, got {text!r}"


def t1_the_about_commit_and_bench_field_read_a_release_tree():
    with tempfile.TemporaryDirectory() as tmp:
        root = release_tree(tmp)
        assert catalog_panel.repo_commit(root) == SHA[:7], catalog_panel.repo_commit(root)
        assert bench_probe.git_state(root) == {"commit": SHA, "dirty": False}, \
            bench_probe.git_state(root)
        broken = release_tree(os.path.join(tmp, "b"), raw="{")
        assert catalog_panel.repo_commit(broken) == catalog_panel.UNKNOWN_COMMIT
        assert bench_probe.git_state(broken) == {"commit": None, "dirty": None}


def t1_the_module_prints_the_facts_line():
    with tempfile.TemporaryDirectory() as tmp:
        root = release_tree(tmp)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = version.main([root])
        assert rc == 0 and out.getvalue() == f"version=0.9.4 kind=release commit={SHA} channel=pilot\n", \
            (rc, out.getvalue())


if __name__ == "__main__":
    fx.run([t1_a_release_tree_reports_its_release_facts_without_git,
            t2_a_git_checkout_reports_version_plus_short_sha_and_dirty,
            t2_a_git_checkout_whose_git_fails_reports_commit_unknown,
            t3_neither_git_nor_release_is_unknown,
            t3_an_unreadable_release_json_is_unknown_and_never_raises,
            t1_the_version_file_is_a_plain_semver,
            t1_the_about_commit_and_bench_field_read_a_release_tree,
            t1_the_module_prints_the_facts_line])
