#!/usr/bin/env python3
"""The curated public export (feature_open_source_release FR-8..FR-11, NFR-3, Phase 3).

    python3 tools/release/export_public.py --private . --tag v0.9.4 --public <public clone>
                                           [--message-file NOTES] [--dry-run]

One private release tag becomes ONE commit and one annotated tag in a local clone of the public
repository. The public tree is the private tree at the tag restricted to
tools/release/public.txt, byte for byte (OD-9): nothing is rewritten, so every fix lands in the
private repository. Everything that decides the export is read AT THE TAG (public.txt, the
private denylist, public.json), so the same tag gives the same tree (NFR-3), and the same
commit: its dates are the tagged commit's, not the clock's.

Refused (exit 1, nothing written to the public repository), every reason listed at once:

* the denylist (scrub.DENYLIST_PATH) missing at the tag, unreadable, or without entries;
* a scrub finding in an exported file (contents, text or binary, and the path name), in the
  message, or in the public identity; an identity that still holds PLACEHOLDER_MARK;
* a tracked path public.txt does not decide; a symlink or submodule the export would take;
* a never-exported path in the selection (NEVER_EXPORTED: the denylist, the pilot release
  config, `.claude/`): the self-check that public.txt was not edited to let one through;
* a relative Markdown link to a path outside the export (FR-11);
* the public repository: missing, not a repository, holding private history, HEAD not on
  public.json's default_branch, uncommitted or untracked files, a `main` that is not the commit
  of the newest exported tag (diverged, e.g. a merge on GitHub: OD-15), a version not newer than
  that tag, or the tag already exported with another tree. The same tag with the same tree is
  "already exported" (exit 0).

The author, committer and tagger are public.json's identity (OD-11), never the git config; the
message is --message-file or "<repo name> <version>" (OD-12): private commit messages are never
copied. No private object enters the public repository: blobs are hashed again from their bytes,
and the tree, commit and tag are new. The export never pushes and never contacts a remote (every
git call runs with GIT_ALLOW_PROTOCOL=file and no lazy fetch); it prints the push (D-O4).

--dry-run prints the file list, the count per top-level directory, the binary files, the
excluded paths, the would-be tree id and what would be refused; it writes nothing (the tree id is
computed in a throwaway repository). Exit codes: 0 exported, already exported, or a dry run with
nothing to refuse; 1 refused; 2 usage or environment (git failed).
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from urllib.parse import unquote

if __package__ in (None, ""):                  # run as a script: make the repo importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from igorlm.release import github  # noqa: E402
from igorlm.version import SEMVER  # noqa: E402
from tools.release import archive, scrub  # noqa: E402
from tools.release.errors import Refused  # noqa: E402

PUBLIC_JSON_PATH = "tools/release/public.json"
PILOT_CONFIG_PATH = "tools/release/release.pilot.json"
NEVER_EXPORTED = (scrub.DENYLIST_PATH, PILOT_CONFIG_PATH)
NEVER_EXPORTED_DIRS = (".claude/",)
PLACEHOLDER_MARK = "FILL-ME-IN"
IDENTITY_FIELDS = ("author_name", "author_email", "repo_url", "default_branch")
TAG = re.compile(r"v(" + SEMVER.pattern + ")")
REGULAR_MODES = ("100644", "100755")
LINK_MODE, GITLINK_MODE = "120000", "160000"
EXIT_OK, EXIT_REFUSED, EXIT_USAGE = 0, 1, 2
GIT_TIMEOUT_S = 120
# Every git call: no prompt, no network transport, no lazy fetch of a partial clone, and no
# opportunistic index refresh (a dry run must not even touch the public index).
# Replace refs are ignored, so ls-tree reads the tag's real tree.
GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "GIT_ALLOW_PROTOCOL": "file", "GIT_NO_LAZY_FETCH": "1",
           "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_REPLACE_OBJECTS": "1"}
# Inherited variables that would point git at another repository, index or object store.
GIT_REPO_VARS = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                 "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_NAMESPACE",
                 "GIT_DEFAULT_HASH")
NO_SIGNING = ("-c", "commit.gpgSign=false", "-c", "tag.gpgSign=false")   # OD-16: unsigned
_BRANCH = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}")
_EMAIL = re.compile(r"[^@\s<>]+@[^@\s<>]+\.[^@\s<>]+")


class GitFailed(Exception):
    """A git command failed where it should not (an environment problem, exit 2)."""


# ---- git ---------------------------------------------------------------------------------------
def _run_git(repo: str, args: tuple[str, ...], data: bytes | None,
             env: Mapping[str, str] | None) -> subprocess.CompletedProcess[bytes]:
    stdin = {"input": data} if data is not None else {"stdin": subprocess.DEVNULL}
    base = {k: v for k, v in os.environ.items() if k not in GIT_REPO_VARS}
    try:
        return subprocess.run(["git", "-C", repo, *NO_SIGNING, *args], capture_output=True,
                              timeout=GIT_TIMEOUT_S, env={**base, **GIT_ENV, **(env or {})},
                              check=False, **stdin)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise GitFailed(f"git {args[0]} in {repo}: {e}") from e


def _git(repo: str, *args: str, data: bytes | None = None,
         env: Mapping[str, str] | None = None) -> bytes:
    """git's stdout; GitFailed (with git's own message) when it exits non-zero."""
    r = _run_git(repo, args, data, env)
    if r.returncode != 0:
        reason = r.stderr.decode(errors="replace").strip()
        raise GitFailed(f"git {args[0]} in {repo} failed: {reason}")
    return r.stdout


def _git_try(repo: str, *args: str) -> str | None:
    """git's stdout (stripped text), or None when it exits non-zero."""
    r = _run_git(repo, args, None, None)
    return r.stdout.decode(errors="replace").strip() if r.returncode == 0 else None


# ---- the private tag ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Entry:
    """One path of a tree: its git mode and object id."""

    path: str
    mode: str
    oid: str


@dataclass(frozen=True)
class PublicConfig:
    """tools/release/public.json at the tag: who the public commits are by, and where they go."""

    author_name: str
    author_email: str
    repo: github.Repo
    default_branch: str

    @property
    def identity(self) -> str:
        return f"{self.author_name} <{self.author_email}>"

    @property
    def clone_url(self) -> str:
        return f"{self.repo.host}/{self.repo.owner}/{self.repo.name}.git"


@dataclass
class Plan:
    """What an export of `tag` would write, and every reason it would be refused."""

    tag: str
    version: str
    commit: str
    date: str                        # "<unix seconds> +0000": the tagged commit's committer date
    object_format: str
    config: PublicConfig
    message: str
    denylist_entries: int
    entries: list[Entry]             # exported, in path order
    files: dict[str, bytes]          # the exported regular files' bytes
    excluded: list[str]
    tree: str = ""
    problems: list[str] = field(default_factory=list)


def resolve_tag(repo: str, tag: str) -> tuple[str, str]:
    """(version, commit) of a `v<MAJOR>.<MINOR>.<PATCH>` tag that exists in `repo`."""
    m = TAG.fullmatch(tag)
    if m is None:
        raise Refused(f"tag {tag!r} must look like v<MAJOR>.<MINOR>.<PATCH> (e.g. v0.9.0)")
    commit = _git_try(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}")
    if not commit:
        raise Refused(f"tag {tag} does not exist in {repo}")
    return m.group(1), commit


def read_entries(repo: str, commit: str) -> dict[str, Entry]:
    """Every path of the tree at `commit` (path -> Entry), symlinks and submodules included."""
    entries: dict[str, Entry] = {}
    for record in _git(repo, "ls-tree", "-r", "-z", "--full-tree", commit).split(b"\0"):
        if not record:
            continue
        meta, _, raw_path = record.partition(b"\t")
        mode, _kind, oid = meta.decode().split()
        path = raw_path.decode("utf-8", "surrogateescape")
        entries[path] = Entry(path, mode, oid)
    return entries


def read_blobs(repo: str, oids: list[str]) -> dict[str, bytes]:
    """The bytes of each blob in `oids`, read with one `git cat-file --batch`."""
    unique = sorted(set(oids))
    if not unique:
        return {}
    out = _git(repo, "cat-file", "--batch", data=("\n".join(unique) + "\n").encode())
    blobs: dict[str, bytes] = {}
    pos = 0
    for oid in unique:
        end = out.index(b"\n", pos)
        header = out[pos:end].decode(errors="replace").split()
        if len(header) != 3 or header[0] != oid or header[1] != "blob":
            raise GitFailed(f"git cat-file in {repo}: {oid} is not a readable blob")
        size = int(header[2])
        blobs[oid] = out[end + 1:end + 1 + size]
        pos = end + 2 + size
    return blobs


def load_rules(blob: bytes | None) -> tuple[scrub.Rules, int]:
    """The generic rules plus the denylist at the tag; Refused when it is absent or empty."""
    if blob is None:
        raise Refused(f"{scrub.DENYLIST_PATH} is not at the tag: the private denylist must be "
                      "tracked in the private repository")
    try:
        deny = scrub.parse_denylist(blob)
    except scrub.DenylistError as e:
        raise Refused(str(e)) from e
    if not deny:
        raise Refused(f"{scrub.DENYLIST_PATH} at the tag has no entries")
    return scrub.Rules(deny), len(deny)


def _branch_ok(name: str) -> bool:
    return (bool(_BRANCH.fullmatch(name)) and ".." not in name and "//" not in name
            and not name.endswith((".", "/", ".lock")))


def _identity(raw: object, where: str) -> tuple[str, str]:
    """(author_name, author_email) of public.json's parsed `raw`, every field present."""
    if not isinstance(raw, dict) or not all(isinstance(raw.get(k), str) and raw[k].strip()
                                            for k in IDENTITY_FIELDS):
        raise Refused(f"{where} must hold the non-empty strings {', '.join(IDENTITY_FIELDS)}")
    name, email = raw["author_name"].strip(), raw["author_email"].strip()
    if re.search(r"[<>\x00-\x1f]", name) or not _EMAIL.fullmatch(email):
        raise Refused(f"{where}: author_name and author_email must form a git identity "
                      "(Name <address>)")
    return name, email


def load_public_config(blob: bytes | None) -> PublicConfig:
    """public.json at the tag, every field checked; Refused naming the file otherwise."""
    where = f"{PUBLIC_JSON_PATH} at the tag"
    if blob is None:
        raise Refused(f"{PUBLIC_JSON_PATH} is not at the tag")
    try:
        raw = json.loads(blob.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise Refused(f"{where} is not UTF-8 JSON ({e})") from e
    name, email = _identity(raw, where)
    if not _branch_ok(raw["default_branch"]):
        raise Refused(f"{where}: default_branch is not a usable branch name")
    try:
        repo = github.parse_repo_url(raw["repo_url"])
    except github.RepoUrlError as e:
        raise Refused(f"{where}: repo_url: {e}") from e
    return PublicConfig(name, email, repo, raw["default_branch"])


def read_message(path: str | None, config: PublicConfig, version: str) -> str:
    """The commit and tag message: the --message-file's text, or "<repo name> <version>"."""
    if path is None:
        return f"{config.repo.name} {version}"
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
    except (OSError, UnicodeDecodeError) as e:
        raise Refused(f"cannot read --message-file {path}: {e}") from e
    if not text:
        raise Refused(f"--message-file {path} is empty")
    return text


# ---- the checks --------------------------------------------------------------------------------
def _kind(mode: str) -> str:
    return {LINK_MODE: "a symlink", GITLINK_MODE: "a submodule"}.get(mode, f"mode {mode}")


def selection_problems(sel: archive.PublicSelection, exported: list[Entry]) -> list[str]:
    """Unclassified paths, never-exported paths that public.txt let through, and anything that
    is not a regular file."""
    problems = []
    if sel.unclassified:
        problems.append(f"unclassified in {archive.PUBLIC_LIST_PATH} (add an include or an "
                        "exclude line): " + ", ".join(sel.unclassified))
    for e in exported:
        if e.path in NEVER_EXPORTED or e.path.startswith(NEVER_EXPORTED_DIRS):
            problems.append(f"{e.path} is private and never exported, but "
                            f"{archive.PUBLIC_LIST_PATH} selects it")
        if e.mode not in REGULAR_MODES:
            problems.append(f"{e.path} is {_kind(e.mode)}; the export takes regular files only")
    return problems


def content_problems(rules: scrub.Rules, plan: Plan) -> list[str]:
    """Scrub findings (files, path names, message, identity), dangling Markdown links and a
    placeholder identity. Findings name a location and a rule id, never the matched text."""
    found = rules.scan_tree(plan.files) + rules.scan_text("message", plan.message) \
        + rules.scan_text("public.json identity", plan.config.identity)
    problems = [f"scrub: {f}" for f in found]
    problems += [f"dangling link: {d}" for d in dangling_links(plan.files, set(plan.files))]
    if PLACEHOLDER_MARK in plan.config.identity:
        problems.append(f"{PUBLIC_JSON_PATH}: the identity is still the placeholder "
                        f"({PLACEHOLDER_MARK}); set author_email to your GitHub noreply "
                        "address, commit, and tag again")
    return problems


# ---- Markdown links (FR-11) --------------------------------------------------------------------
# Links are read per block (a run of non-blank lines outside fenced code), so link text or a
# target wrapped onto the next line is still seen. Code spans are blanked first; fences follow
# CommonMark (the same character, at least as long, nothing after it closes one).
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`).*?(?<!`)\1(?!`)", re.S)
_TEXT = r"\[(?:[^\[\]]|\[(?:[^\[\]]|\[[^\[\]]*\])*\])*\]"       # two levels of [] nesting
_DEST = r"<[^<>\n]*>|(?:[^()\s]|\([^()\s]*\))+"                  # one level of () nesting
_TITLE = r"""(?:\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?"""
# A lookahead, so a link inside another link's text (a badge image in a link) is seen too.
_INLINE = re.compile(r"(?=!?" + _TEXT + r"\(\s*(" + _DEST + r")" + _TITLE + r"\s*\))")
_REFDEF = re.compile(r"^ {0,3}\[(?!\^)[^\]]+\]:[ \t]*\n?[ \t]*(<[^<>\n]*>|\S+)", re.M)
_HTML = re.compile(r"<(?:a|img|source|video|audio|track|iframe|embed)\b[^>]*?\b(?:href|src)"
                   r"""\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))""", re.I)
_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")


def _fence_closes(line: str, opener: str) -> bool:
    m = _FENCE.fullmatch(line)
    return (m is not None and m.group(1)[0] == opener[0] and len(m.group(1)) >= len(opener)
            and not m.group(2).strip())


def _fence_opens(line: str) -> str | None:
    """The fence a line opens (a backtick fence's info string holds no backtick), or None."""
    m = _FENCE.fullmatch(line)
    if m is None or (m.group(1)[0] == "`" and "`" in m.group(2)):
        return None
    return m.group(1)


def _blocks(text: str) -> Iterator[tuple[int, str]]:
    """(first line number, text) of each run of non-blank lines outside fenced code."""
    block: list[str] = []
    start, fence = 0, None
    for n, line in enumerate(text.splitlines(), 1):
        if fence is not None:
            fence = None if _fence_closes(line, fence) else fence
            continue
        fence = _fence_opens(line)
        if fence is None and line.strip():
            start = start if block else n
            block.append(line)
            continue
        if block:
            yield start, "\n".join(block)
            block = []
    if block:
        yield start, "\n".join(block)


def _block_targets(start: int, block: str) -> Iterator[tuple[int, str]]:
    """(line number, raw target) of every link in a block, in order."""
    masked = _CODE_SPAN.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), block)
    hits = {(m.start(1), m.group(1)) for rx in (_INLINE, _REFDEF) for m in rx.finditer(masked)}
    hits |= {(m.start(g), m.group(g)) for m in _HTML.finditer(masked) for g in (1, 2, 3)
             if m.group(g) is not None}
    for offset, raw in sorted(hits):
        yield start + masked.count("\n", 0, offset), raw


def _relative_target(raw: str) -> str | None:
    """The target to check, or None for an #anchor, a scheme link or a protocol-relative one."""
    target = raw[1:-1] if raw.startswith("<") and raw.endswith(">") else raw
    if target.startswith(("#", "//")) or _SCHEME.match(target):
        return None
    return target


def _resolves(src_dir: str, target: str, exported: set[str], dirs: set[str]) -> bool:
    path = unquote(target.split("#", 1)[0].split("?", 1)[0])
    if not path:
        return True
    norm = posixpath.normpath(path.lstrip("/") if path.startswith("/")
                              else posixpath.join(src_dir, path))
    if norm == ".":
        return True
    return not norm.startswith("../") and norm != ".." and (norm in exported or norm in dirs)


def _ancestors(path: str) -> Iterator[str]:
    while path:
        path = posixpath.dirname(path)
        if path:
            yield path


def dangling_links(files: Mapping[str, bytes], exported: set[str]) -> list[str]:
    """`path:line: target` for every relative link (inline, image, reference definition, HTML
    href/src) in the exported Markdown files that does not resolve to an exported file or to a
    directory holding one. A leading "/" is the repository root; #anchors, scheme links
    (https:, mailto:), footnotes and code are skipped."""
    dirs = {d for p in exported for d in _ancestors(p)}
    found = []
    for path in sorted(p for p in files if p.lower().endswith(".md")):
        src_dir = posixpath.dirname(path)
        for start, block in _blocks(files[path].decode("utf-8", "replace")):
            for n, raw in _block_targets(start, block):
                target = _relative_target(raw)
                if target is not None and not _resolves(src_dir, target, exported, dirs):
                    found.append(f"{path}:{n}: {target}")
    return found


# ---- building the plan -------------------------------------------------------------------------
def _at_tag(repo: str, entries: Mapping[str, Entry], paths: tuple[str, ...]
            ) -> dict[str, bytes | None]:
    """The bytes of each of `paths` at the tag (None when absent or not a regular file)."""
    present = {p: entries[p] for p in paths if p in entries and entries[p].mode in REGULAR_MODES}
    blobs = read_blobs(repo, [e.oid for e in present.values()])
    return {p: blobs[present[p].oid] if p in present else None for p in paths}


def _public_list(blob: bytes | None) -> tuple[archive.PublicEntry, ...]:
    if blob is None:
        raise Refused(f"{archive.PUBLIC_LIST_PATH} is not at the tag")
    try:
        return archive.parse_public_list(blob.decode("utf-8"))
    except (UnicodeDecodeError, archive.ArchiveError) as e:
        raise Refused(str(e)) from e


def make_plan(private: str, tag: str, message_file: str | None) -> Plan:
    """Read the tag, select, scrub and check; Refused for what makes a plan impossible (no tag,
    no usable denylist, public.txt or public.json), the other refusals in `Plan.problems`."""
    version, commit = resolve_tag(private, tag)
    entries = read_entries(private, commit)
    config_files = _at_tag(private, entries, (scrub.DENYLIST_PATH, archive.PUBLIC_LIST_PATH,
                                              PUBLIC_JSON_PATH))
    rules, n_deny = load_rules(config_files[scrub.DENYLIST_PATH])
    config = load_public_config(config_files[PUBLIC_JSON_PATH])
    sel = archive.select_public(entries, _public_list(config_files[archive.PUBLIC_LIST_PATH]))
    exported = [entries[p] for p in sel.files]
    regular = [e for e in exported if e.mode in REGULAR_MODES]
    blobs = read_blobs(private, [e.oid for e in regular])
    stamp = _git(private, "show", "-s", "--format=%ct", commit).decode().strip()
    plan = Plan(tag=tag, version=version, commit=commit, date=f"{stamp} +0000",
                object_format=_object_format(private), config=config,
                message=read_message(message_file, config, version), denylist_entries=n_deny,
                entries=regular, files={e.path: blobs[e.oid] for e in regular},
                excluded=sel.excluded)
    plan.problems = selection_problems(sel, exported) + content_problems(rules, plan)
    plan.tree = scratch_tree(plan.entries, plan.object_format)
    return plan


def _object_format(repo: str) -> str:
    return _git_try(repo, "rev-parse", "--show-object-format") or "sha1"


def _build_tree(repo: str, entries: list[Entry], missing_ok: bool) -> str:
    """The tree id of `entries`, built in `repo` through a temporary index."""
    with tempfile.TemporaryDirectory(prefix="export-public-index-") as tmp:
        env = {"GIT_INDEX_FILE": os.path.join(tmp, "index")}
        data = b"".join(f"{e.mode} {e.oid}\t".encode() + e.path.encode("utf-8", "surrogateescape")
                        + b"\0" for e in entries)
        _git(repo, "update-index", "-z", "--index-info", data=data, env=env)
        args = ("write-tree", "--missing-ok") if missing_ok else ("write-tree",)
        return _git(repo, *args, env=env).decode().strip()


def scratch_tree(entries: list[Entry], object_format: str) -> str:
    """The tree id the export would write, computed in a throwaway repository (nothing is
    written anywhere else; the blobs need not exist there)."""
    with tempfile.TemporaryDirectory(prefix="export-public-tree-") as tmp:
        _git(tmp, "init", "-q", "--bare", f"--object-format={object_format}")
        return _build_tree(tmp, entries, missing_ok=True)


# ---- the public repository ---------------------------------------------------------------------
@dataclass
class PublicState:
    """What the export needs to know about the public repository (read-only)."""

    path: str
    exists: bool
    bare: bool = False
    head: str | None = None                       # the ref HEAD points at
    main: str | None = None                       # the default branch's commit
    exports: dict[str, tuple[str, str]] = field(default_factory=dict)   # tag -> (commit, tree)
    dirty: bool = False
    holds_private: bool = False
    shallow: bool = False
    foreign: list[str] = field(default_factory=list)   # branch commits that are not exports
    object_format: str = "sha1"
    has_origin: bool = False


def _repo_root(public: str) -> bool:
    """Whether `public` is itself a repository (a work tree's top level, or a bare one)."""
    if _git_try(public, "rev-parse", "--is-bare-repository") == "true":
        git_dir = _git_try(public, "rev-parse", "--absolute-git-dir")
        return git_dir is not None and os.path.realpath(git_dir) == os.path.realpath(public)
    top = _git_try(public, "rev-parse", "--show-toplevel")
    return top is not None and os.path.realpath(top) == os.path.realpath(public)


def _export_tags(public: str) -> dict[str, tuple[str, str]]:
    """Each annotated `v<semver>` tag of the public repository -> (commit, tree). A lightweight
    tag is never an export."""
    listed = _git_try(public, "for-each-ref", "--format=%(objecttype) %(refname:strip=2)",
                      "refs/tags/v*") or ""
    names = [t for kind, _, t in (line.partition(" ") for line in listed.splitlines())
             if kind == "tag" and TAG.fullmatch(t)]
    if not names:
        return {}
    revs = [r for t in names for r in (f"refs/tags/{t}^{{commit}}", f"refs/tags/{t}^{{tree}}")]
    ids = _git(public, "rev-parse", *revs).decode().split()
    return {t: (ids[2 * i], ids[2 * i + 1]) for i, t in enumerate(names)}


def _holds_private(public: str, private: str, commit: str) -> bool:
    """Whether the public repository has the private tag's commit or a private root commit."""
    roots = (_git_try(private, "rev-list", "--max-parents=0", commit) or "").split()
    return any(_git_try(public, "cat-file", "-e", f"{c}^{{commit}}") is not None
               for c in [commit, *roots])


def inspect_public(public: str, private: str, plan: Plan) -> PublicState:
    """Read the public repository's state; Refused when `public` exists but is no repository."""
    if not os.path.exists(public):
        return PublicState(public, exists=False)
    if not os.path.isdir(public) or not _repo_root(public):
        raise Refused(f"{public} is not a git repository (or not its top level); make one with "
                      f"`git init -b {plan.config.default_branch} {public}`")
    branch = plan.config.default_branch
    st = PublicState(public, exists=True,
                     bare=_git_try(public, "rev-parse", "--is-bare-repository") == "true",
                     head=_git_try(public, "symbolic-ref", "-q", "HEAD"),
                     main=_git_try(public, "rev-parse", "--verify", "-q",
                                   f"refs/heads/{branch}^{{commit}}"),
                     exports=_export_tags(public), object_format=_object_format(public),
                     holds_private=_holds_private(public, private, plan.commit),
                     has_origin=_git_try(public, "config", "--get", "remote.origin.url")
                     is not None)
    st.shallow = _git_try(public, "rev-parse", "--is-shallow-repository") == "true"
    if st.main:
        st.foreign = _foreign_commits(public, st.main, st.exports)
    if not st.bare:
        st.dirty = bool(_git(public, "status", "--porcelain", "-z", "--untracked-files=normal"))
    return st


def _foreign_commits(public: str, head: str, exports: Mapping[str, tuple[str, str]]
                     ) -> list[str]:
    """The commits reachable from `head` that are not exports: not the commit of an annotated
    export tag, or holding a never-exported path (every private release commit tracks the
    denylist, so a private commit that got in, e.g. by a fetch, is caught here)."""
    tagged = {commit for commit, _tree in exports.values()}
    probe = (*NEVER_EXPORTED, *(d.rstrip("/") for d in NEVER_EXPORTED_DIRS))
    listed = _git_try(public, "rev-list", head)
    if listed is None:                    # a missing parent: fail closed, never "nothing foreign"
        return [f"{head[:12]}'s history (incomplete: git rev-list failed)"]
    foreign = []
    for commit in listed.split():
        private = _git(public, "ls-tree", "-r", "--name-only", commit, "--", *probe).strip()
        if commit not in tagged or private:
            foreign.append(commit[:12])
    return foreign


def _semver(tag: str) -> tuple[int, ...]:
    m = TAG.fullmatch(tag)
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def _history_problems(st: PublicState, plan: Plan) -> list[str]:
    """The public default branch must be the newest export, and the new tag newer than it."""
    branch = plan.config.default_branch
    newest = max(st.exports, key=_semver, default=None)
    if newest is None:
        return [] if st.main is None else [
            f"the public {branch} has commits but no export tag; it must only ever receive "
            "exports (OD-15): start from a fresh `git init`"]
    problems = []
    if st.foreign:
        problems.append(f"the public {branch} holds commits that are not exports: "
                        f"{', '.join(st.foreign)} (OD-15: it only ever receives exports)")
    if st.main != st.exports[newest][0]:
        problems.append(f"the public {branch} is not at the last export {newest}: it has "
                        "diverged (e.g. a merge on GitHub). Apply that change in the private "
                        f"repository (OD-15), then `git -C {st.path} reset --hard {newest}`")
    if _semver(plan.tag) <= _semver(newest):
        problems.append(f"{plan.tag} is not newer than the last export {newest}")
    return problems


def public_problems(st: PublicState, plan: Plan, dry_run: bool) -> tuple[list[str], bool]:
    """(the reasons the public repository refuses this export, whether it is already there)."""
    branch = plan.config.default_branch
    if not st.exists:
        return ([] if dry_run else [f"{st.path} does not exist: make it with `git init -b "
                                    f"{branch} {st.path}` (no remote is needed yet)"]), False
    fresh = f"the public repository must be a fresh `git init -b {branch}`, never a clone or " \
        "fetch of the private one"
    if st.holds_private:
        return [f"{st.path} holds private history (a commit of the private repository): "
                + fresh], False
    if st.shallow:
        return [f"{st.path} is a shallow repository: " + fresh], False
    if plan.tag in st.exports:
        if st.exports[plan.tag][1] == plan.tree:
            return _worktree_problems(st, branch), True
        return [f"{plan.tag} is already exported with another tree: the private {plan.tag} "
                "now differs; an exported tag is never re-exported, release a new version"], False
    problems = _history_problems(st, plan)
    if st.object_format != plan.object_format:
        problems.append(f"{st.path} uses {st.object_format} object ids, the private repository "
                        f"{plan.object_format}")
    return problems + _worktree_problems(st, branch), False


def _worktree_problems(st: PublicState, branch: str) -> list[str]:
    """A non-bare public repository must have HEAD on `branch` and a clean work tree."""
    problems = []
    if not st.bare and st.head != f"refs/heads/{branch}":
        where = (st.head or "a detached HEAD").removeprefix("refs/heads/")
        problems.append(f"HEAD in {st.path} is on {where}, not {branch} (public.json "
                        "default_branch)")
    if st.dirty:
        problems.append(f"{st.path} has uncommitted changes or untracked files; commit, stash or "
                        f"remove them (after an interrupted export: `git -C {st.path} reset "
                        "--hard`)")
    return problems


# ---- writing -----------------------------------------------------------------------------------
def _write_blobs(public: str, plan: Plan) -> None:
    """Hash the exported files' bytes into the public repository; their ids must be the private
    ones (the byte-for-byte rule, checked rather than assumed)."""
    with tempfile.TemporaryDirectory(prefix="export-public-blobs-") as tmp:
        names = []
        for i, e in enumerate(plan.entries):
            name = os.path.join(tmp, str(i))
            with open(name, "wb") as f:
                f.write(plan.files[e.path])
            names.append(name)
        out = _git(public, "hash-object", "-w", "--no-filters", "--stdin-paths",
                   data=("\n".join(names) + "\n").encode() if names else b"")
    if out.decode().split() != [e.oid for e in plan.entries]:
        raise GitFailed(f"the blobs written to {public} are not the private tag's bytes")


def _tag_object(plan: Plan, commit: str) -> bytes:
    return (f"object {commit}\ntype commit\ntag {plan.tag}\n"
            f"tagger {plan.config.identity} {plan.date}\n\n{plan.message}\n").encode()


def write_export(st: PublicState, plan: Plan) -> str:
    """Write the blobs, tree, commit and annotated tag; move the default branch and add the tag
    in one ref transaction; check the work tree out. The new commit id."""
    public, branch = st.path, plan.config.default_branch
    _write_blobs(public, plan)
    tree = _build_tree(public, plan.entries, missing_ok=False)
    if tree != plan.tree:
        raise GitFailed(f"the tree written to {public} ({tree}) is not the planned {plan.tree}")
    cfg = plan.config
    who = {"GIT_AUTHOR_NAME": cfg.author_name, "GIT_AUTHOR_EMAIL": cfg.author_email,
           "GIT_AUTHOR_DATE": plan.date, "GIT_COMMITTER_NAME": cfg.author_name,
           "GIT_COMMITTER_EMAIL": cfg.author_email, "GIT_COMMITTER_DATE": plan.date}
    parent = ("-p", st.main) if st.main else ()
    commit = _git(public, "commit-tree", tree, *parent, data=(plan.message + "\n").encode(),
                  env=who).decode().strip()
    tag = _git(public, "mktag", data=_tag_object(plan, commit)).decode().strip()
    move = (f"update refs/heads/{branch} {commit} {st.main}" if st.main
            else f"create refs/heads/{branch} {commit}")
    _git(public, "update-ref", "--stdin",
         data=f"create refs/tags/{plan.tag} {tag}\n{move}\n".encode())
    if not st.bare:
        try:
            _git(public, "reset", "-q", "--hard")
        except GitFailed as e:
            raise GitFailed(f"{e}; the commit and tag {plan.tag} are in place: check them out "
                            f"with `git -C {public} reset --hard`") from e
    return commit


# ---- reporting ---------------------------------------------------------------------------------
def _top(path: str) -> str:
    head, sep, _rest = path.partition("/")
    return head + "/" if sep else "(top level)"


def _public_line(st: PublicState) -> str:
    if not st.exists:
        return f"public repo: {st.path} does not exist yet (a first export)"
    newest = max(st.exports, key=_semver, default=None)
    return f"public repo: {st.path}, last export {newest or 'none (a first export)'}"


def print_report(plan: Plan, st: PublicState) -> None:
    """The dry run's listing (Task 3.3's review input)."""
    print(f"dry run: export of {plan.tag} (private commit {plan.commit[:12]})")
    print(f"rules: generic rules + {plan.denylist_entries} private denylist entries")
    print(f"identity: {plan.config.identity}; message: {plan.message.splitlines()[0]}")
    print(_public_line(st))
    counts = Counter(_top(e.path) for e in plan.entries)
    print(f"files ({len(plan.entries)}) by top-level directory:")
    for key in sorted(counts):
        print(f"  {key}  {counts[key]}")
    binaries = [p for p in sorted(plan.files) if scrub.is_binary(plan.files[p])]
    print(f"binary files ({len(binaries)}):")
    for path in binaries:
        print(f"  {path}")
    print(f"exported files ({len(plan.entries)}):")
    for e in plan.entries:
        print(f"  {e.path}  {e.mode}")
    print(f"excluded ({len(plan.excluded)}):")
    for path in plan.excluded:
        print(f"  {path}")
    print(f"tree {plan.tree}")


def _refuse(problems: list[str], label: str) -> int:
    print(f"{label} ({len(problems)}):", file=sys.stderr)
    for p in problems:
        print(f"  - {p}", file=sys.stderr)
    return EXIT_REFUSED


def _print_done(st: PublicState, plan: Plan, commit: str) -> None:
    branch = plan.config.default_branch
    print(f"exported {plan.tag}: commit {commit[:12]} (tree {plan.tree[:12]}, "
          f"{len(plan.entries)} files) on {branch} in {st.path}, annotated tag {plan.tag}")
    print("Review it, then push it yourself (this tool never pushes):")
    if not st.has_origin:
        print(f"  git -C {st.path} remote add origin {plan.config.clone_url}")
    print(f"  git -C {st.path} push origin {branch} {plan.tag}")


def run(a: argparse.Namespace) -> int:
    """The export (or the dry run) as the command line asked; the exit code."""
    plan = make_plan(a.private, a.tag, a.message_file)
    st = inspect_public(a.public, a.private, plan)
    repo_problems, already = public_problems(st, plan, a.dry_run)
    problems = plan.problems + repo_problems
    if a.dry_run:
        print_report(plan, st)
        if already:
            print(f"{plan.tag} is already exported to {st.path} with this tree")
        return _refuse(problems, "would refuse") if problems else EXIT_OK
    if problems:
        return _refuse(problems, "refused")
    if already:
        print(f"{plan.tag} is already exported to {st.path} with the same tree; nothing to do")
        return EXIT_OK
    _print_done(st, plan, write_export(st, plan))
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    """The command line; exit 0 done, 1 refused, 2 usage or environment."""
    ap = argparse.ArgumentParser(prog="export_public.py", description=(
        "Export one private release tag as one commit and tag in a local public clone. "
        "Never pushes."))
    ap.add_argument("--private", default=".", help="the private repository (default: cwd)")
    ap.add_argument("--tag", required=True, help="the release tag, v<MAJOR>.<MINOR>.<PATCH>")
    ap.add_argument("--public", required=True, help="the local clone of the public repository")
    ap.add_argument("--message-file", help="the commit and tag message (default: "
                                           "'<repo name> <version>')")
    ap.add_argument("--dry-run", action="store_true",
                    help="list what would be exported and refused; write nothing")
    a = ap.parse_args(argv)
    a.private = os.path.abspath(os.path.expanduser(a.private))
    a.public = os.path.abspath(os.path.expanduser(a.public))
    try:
        return run(a)
    except Refused as e:
        return _refuse([str(e)], "refused")
    except (GitFailed, OSError, ValueError) as e:     # environment, never a refusal
        print(f"export_public: {e}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
