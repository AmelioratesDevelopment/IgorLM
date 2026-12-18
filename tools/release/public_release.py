"""The checks and the publish commands of a public release (feature_open_source_release FR-12,
FR-13, Task 4.2). `release.py check-public` and `release.py publish-github` are thin commands
over this module.

A public release zip must carry no channel token, must say in its RELEASE.json that its channel
is the anonymous `github` source, and must pass the forbidden-identifier scan (tools/release/
scrub.py) in every file and path name. `gh_commands` only BUILDS the two `gh` command lines the
maintainer runs by hand (a draft release with all three assets, then its publication): nothing
here starts a program or talks to GitHub (OD-14).

Stdlib only, plus the project's own packages.
"""
from __future__ import annotations

import io
import json
import os
import shlex
import zipfile
import zlib
from dataclasses import dataclass, field
from typing import Any

from igorlm.release import channel as ch
from igorlm.release import github
from igorlm.release import stage
from igorlm.release import tree as rtree
from igorlm.release import verify as mv
from tools.release import scrub
from tools.release.errors import Refused

PUBLIC_CONFIG_PATH = "tools/release/public.json"
RELEASE_DOC = "RELEASE.json"
MAX_SHOWN = 20                       # findings listed in a refusal; the rest are counted
TOP_PREFIX = "igorlm-"
# What reading a damaged or unsupported zip raises besides BadZipFile: a refusal, not a crash.
ZIP_READ_ERRORS = (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, zlib.error, EOFError,
                   NotImplementedError, RuntimeError, ValueError)


@dataclass(frozen=True)
class ZipFacts:
    """What `check_zip` read from a zip that passed: its version, its channel and how many
    files the scan read."""

    version: str
    channel: str
    files: int


@dataclass
class _Members:
    """A zip's top folder, its files by path below it, and its directory paths."""

    top: str
    files: dict[str, bytes] = field(default_factory=dict)
    dirs: list[str] = field(default_factory=list)


def _read_members(z: zipfile.ZipFile) -> _Members:
    tops = {i.filename.split("/", 1)[0] for i in z.infolist()}
    if len(tops) != 1:
        raise Refused(f"the zip must hold one top folder, {TOP_PREFIX}<version>/")
    out, seen = _Members(tops.pop()), set()
    for info in z.infolist():
        try:
            rel = stage.member_path(info, out.top)
        except stage.StageError as e:
            raise Refused(f"an install would refuse this zip: {e}") from None
        if rel is None:
            if not info.is_dir():                # an install skips it; it would still ship
                raise Refused(f"the zip holds a file named like its top folder: "
                              f"{info.filename!r}")
            continue
        if stage.name_key(rel) in seen:
            raise Refused(f"the zip holds {info.filename!r} twice (names compared as an "
                          "install does: NFC, any case)")
        seen.add(stage.name_key(rel))
        if info.is_dir():
            out.dirs.append(rel)
        else:
            out.files[rel] = z.read(info)
    return out


def _members(data: bytes) -> _Members:
    """Every member, each name checked by the rule an install unpacks with (stage.py): one top
    folder, no unsafe or non-canonical name, no symlink, no name twice in any case."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return _read_members(z)
    except ZIP_READ_ERRORS as e:
        raise Refused(f"not a readable zip: {type(e).__name__}: {e}") from e


def _release_doc(files: dict[str, bytes], problems: list[str]) -> dict[str, Any]:
    raw = files.get(RELEASE_DOC)
    try:
        doc = json.loads(raw) if raw is not None else None
    except ValueError:
        doc = None
    if not isinstance(doc, dict):
        problems.append(f"{RELEASE_DOC} is missing or not a JSON object")
        return {}
    if doc.get("channel_source") != ch.GITHUB:
        problems.append(f"{RELEASE_DOC} says channel_source {doc.get('channel_source')!r}, "
                        f"not {ch.GITHUB!r}: build public zips with the public config")
    return doc


def _scan(members: _Members, rules: scrub.Rules, problems: list[str]) -> None:
    findings = rules.scan_path(members.top)
    findings += [f for d in members.dirs for f in rules.scan_path(d)]
    findings += rules.scan_tree(members.files)
    problems.extend(str(f) for f in findings[:MAX_SHOWN])
    if len(findings) > MAX_SHOWN:
        problems.append(f"... and {len(findings) - MAX_SHOWN} more findings")


def check_zip(data: bytes, rules: scrub.Rules) -> ZipFacts:
    """FR-12 over a zip's bytes: member names an install accepts, no channel token,
    RELEASE.json naming the github source and a top folder igorlm-<its version>, no scrub
    finding in any file, directory or path name. Refused names every problem: a finding gives
    its location and rule id, not the matched text of a file (a path finding's location is the
    path itself); the token is never read out."""
    members = _members(data)
    problems: list[str] = []
    token = stage.name_key(rtree.EMBEDDED_TOKEN)
    for rel in [r for r in members.files if stage.name_key(r) == token]:
        problems.append(f"it carries {members.top}/{rel}: a public zip has no token")
        del members.files[rel]
    doc = _release_doc(members.files, problems)
    if doc and members.top != f"{TOP_PREFIX}{doc.get('version')}":
        problems.append(f"its top folder is {members.top}/, not {TOP_PREFIX}<RELEASE.json "
                        "version>/")
    _scan(members, rules, problems)
    if problems:
        raise Refused("not a public release zip:\n  " + "\n  ".join(problems))
    return ZipFacts(version=str(doc.get("version")), channel=str(doc.get("channel")),
                    files=len(members.files))


def check_text(label: str, data: bytes, rules: scrub.Rules) -> None:
    """Refused when a release file that is not in the zip (the manifest) has a scrub finding."""
    findings = rules.scan_bytes(label, data)
    if findings:
        raise Refused("forbidden identifiers:\n  " + "\n  ".join(str(f) for f in findings))


def checkout_rules(checkout: str, denylist: str | None) -> scrub.Rules:
    """scrub's rules for `checkout`: the generic ones, plus the denylist named or found there."""
    try:
        return scrub.checkout_rules(checkout, denylist)[0]
    except (scrub.DenylistError, OSError) as e:
        raise Refused(f"cannot read the denylist: {e}") from e


def trusted_keys(checkout: str, keys_path: str) -> dict[bytes, mv.PublicKey]:
    """The keys this checkout trusts (`keys_path`, read as files, the rule a running install
    applies): no git and no other program."""
    folder = os.path.join(checkout, *keys_path.split("/"))
    try:
        texts = []
        for name in sorted(os.listdir(folder)):
            if name.endswith(".pub"):
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    texts.append(f.read())
        ring = mv.keyring(texts)
    except (OSError, UnicodeDecodeError, mv.VerifyError) as e:
        raise Refused(f"cannot read the trusted keys in {folder}: {e}") from e
    if not ring:
        raise Refused(f"{folder} holds no trusted key")
    return ring


def public_repo_url(checkout: str) -> str:
    """repo_url of tools/release/public.json in `checkout` (the one place naming the repo)."""
    path = os.path.join(checkout, *PUBLIC_CONFIG_PATH.split("/"))
    try:
        with open(path, encoding="utf-8") as f:
            url = json.load(f).get("repo_url")
    except (OSError, ValueError, AttributeError) as e:
        raise Refused(f"cannot read repo_url from {path}: pass --repo-url ({e})") from e
    if not isinstance(url, str):
        raise Refused(f"{path} has no repo_url: pass --repo-url")
    return url


def github_repo(url: str) -> github.Repo:
    """The public repo on github.com itself; Refused for any other URL (gh publishes there)."""
    try:
        repo = github.parse_repo_url(url)
    except github.RepoUrlError as e:
        raise Refused(str(e)) from e
    if not repo.public:
        raise Refused("publish-github publishes on github.com only: pass "
                      "--repo-url https://github.com/<owner>/<repo>")
    return repo


def stage_commands(copies: list[tuple[str, str]]) -> list[str]:
    """`cp` lines that give files the asset names clients read (gh names an asset after its
    file), e.g. manifest.json -> manifest.stable.json."""
    return [shlex.join(["cp", "--", src, dst]) for src, dst in copies]


def gh_commands(repo: github.Repo, tag: str, title: str, notes: str, assets: list[str],
                prerelease: bool = False) -> list[str]:
    """The two command lines: create the release as a draft with every asset (the tag must
    already be pushed, --verify-tag), then, once the maintainer has looked at the draft,
    publish it. Draft first: anonymous clients never see a release with an asset missing. A
    release off the stable channel is a prerelease, so the releases page never marks it
    Latest (clients go by the manifest assets either way)."""
    slug = f"{repo.owner}/{repo.name}"
    create = ["gh", "release", "create", tag, "--draft", "--verify-tag", "--repo", slug,
              "--title", title, "--notes", notes, *(["--prerelease"] if prerelease else []),
              *assets]
    return [shlex.join(create), shlex.join(["gh", "release", "edit", tag, "--draft=false",
                                            "--repo", slug])]
