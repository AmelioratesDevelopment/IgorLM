"""The release archive: the allowlist, the tracked tree at a tag, and a deterministic zip
(feature_release_updates FR-2, FR-17, Task 1.2).

The input is always `git archive <rev>`: tracked files at that revision, never the work tree.
`select` keeps what tools/release/include.txt allows and reports what it cannot classify;
`zip_bytes` writes the kept files under one `<prefix>/` folder, sorted, with a fixed timestamp
and modes normalised to 0755 (executable in git) or 0644, so the same revision yields the same
bytes with the same Python and zlib (another zlib build may compress differently; the signed
sha256 is what counts).
A symlink, hard link or special file in the tree is refused: the client's extractor refuses them
too (NFR-2), so shipping one would only break installs.
"""
from __future__ import annotations

import io
import re
import stat
import subprocess
import tarfile
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

EXEC_MODE, FILE_MODE = 0o755, 0o644
ZIP_DATE = (1980, 1, 1, 0, 0, 0)          # the earliest date a zip entry can hold
ZIP_UNIX = 3                              # create_system: external_attr holds Unix modes
GIT_TIMEOUT_S = 120


class ArchiveError(Exception):
    """The tree at the revision cannot be archived as it is."""


@dataclass(frozen=True)
class TreeFile:
    """One tracked file: its normalised mode and its bytes."""

    mode: int
    data: bytes


@dataclass(frozen=True)
class Allowlist:
    """Top-level paths to ship (`include`) and to leave out on purpose (`exclude`). A directory
    entry ends with "/"."""

    include: tuple[str, ...]
    exclude: tuple[str, ...]


@dataclass
class Selection:
    """What `select` kept (`files`), which allowlisted entries the tree lacks (`missing`) and which
    top-level paths are on neither list (`unclassified`)."""

    files: dict[str, TreeFile] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    unclassified: list[str] = field(default_factory=list)


def parse_allowlist(text: str) -> Allowlist:
    """include.txt's entries; ArchiveError for an entry that is not a single top-level path."""
    include, exclude = [], []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        target = exclude if line.startswith("-") else include
        entry = line[1:] if line.startswith("-") else line
        if not entry or "/" in entry.rstrip("/") or entry.startswith("/") or ".." in entry:
            raise ArchiveError(f"include.txt: {raw!r} is not a top-level path")
        target.append(entry)
    return Allowlist(include=tuple(include), exclude=tuple(exclude))


def _never_shipped(path: str) -> bool:
    """Compiled Python is never shipped, whatever directory holds it."""
    return "__pycache__" in path.split("/") or path.endswith(".pyc")


def read_tree(repo: str, rev: str) -> dict[str, TreeFile]:
    """Every tracked file at `rev` (path -> TreeFile), read through `git archive`: each file's
    bytes as committed. `git archive` rewrites line ends as a checkout would, so the
    maintainer's own core.autocrlf (true is Git for Windows' usual setting) is switched off
    for this call: without that, the same tag built on such a machine ships "\r\n" in every
    text file no .gitattributes line pins, and a `#!` script with "\r\n" does not start."""
    try:
        out = subprocess.run(["git", "-C", repo, "-c", "core.autocrlf=false", "archive",
                              "--format=tar", rev],
                             capture_output=True, check=True, timeout=GIT_TIMEOUT_S).stdout
    except subprocess.CalledProcessError as e:
        reason = e.stderr.decode(errors="replace").strip()
        raise ArchiveError(f"git archive {rev} failed: {reason}") from e
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ArchiveError(f"git archive {rev} failed: {e}") from e
    tree: dict[str, TreeFile] = {}
    with tarfile.open(fileobj=io.BytesIO(out), mode="r:") as tar:
        for member in tar:
            if member.isdir():
                continue
            if not member.isfile():
                kind = "a symlink" if member.issym() else "a link or special file"
                raise ArchiveError(f"{member.name} is {kind}; a release ships regular files only")
            handle = tar.extractfile(member)
            data = handle.read() if handle is not None else b""
            mode = EXEC_MODE if member.mode & stat.S_IXUSR else FILE_MODE
            tree[member.name] = TreeFile(mode, data)
    return tree


def _key(path: str) -> str:
    """The allowlist key of `path`: its top-level name, with "/" when it is a directory."""
    top, sep, _rest = path.partition("/")
    return top + "/" if sep else top


def select(tree: Mapping[str, TreeFile], allow: Allowlist) -> Selection:
    """The allowlisted part of `tree`, plus the allowlist entries it lacks and the top-level
    paths on neither list."""
    sel = Selection()
    present, unclassified = set(), set()
    for path in sorted(tree):
        key = _key(path)
        present.add(key)
        if key in allow.include:
            if not _never_shipped(path):
                sel.files[path] = tree[path]
        elif key not in allow.exclude:
            unclassified.add(key)
    sel.missing = [e for e in allow.include if e not in present]
    sel.unclassified = sorted(unclassified)
    return sel


# ---- the public export's allowlist (feature_open_source_release FR-8, Task 2.2) ---------------
# tools/release/public.txt decides what the public repository receives. Unlike include.txt its
# entries may be nested and may use `*` (never crossing "/"); a trailing "/" means a directory
# and everything under it. When several entries match a path, the most specific one decides:
# more path segments first, then a file entry over a directory entry, then more literal
# characters. Every path must be decided, or it is reported as unclassified.
PUBLIC_LIST_PATH = "tools/release/public.txt"
_BAD_GLOB = re.compile(r"[?\[\]]|\*\*")


@dataclass(frozen=True)
class PublicEntry:
    """One public.txt line: its pattern, its side, and how specific it is."""

    pattern: str
    include: bool
    regex: re.Pattern[str]
    rank: tuple[int, int, int]


@dataclass
class PublicSelection:
    """`select_public`'s answer: the paths to export, the paths left out on purpose, the paths
    no entry decides, and the exclude entries that match no path at all (a mistyped exclude, or
    a file the tree no longer has); sorted lists."""

    files: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    unclassified: list[str] = field(default_factory=list)
    unused_excludes: list[str] = field(default_factory=list)


def _public_entry(raw: str, n: int) -> PublicEntry:
    """One public.txt line as an entry; ArchiveError naming the line when it is not usable."""
    include = not raw.startswith("-")
    pattern = raw if include else raw[1:]
    is_dir = pattern.endswith("/")
    parts = pattern.rstrip("/").split("/")
    if (not pattern or pattern.startswith("/") or _BAD_GLOB.search(pattern)
            or any(p in ("", ".", "..") or p != p.strip() for p in parts)):
        raise ArchiveError(f"{PUBLIC_LIST_PATH} line {n}: {raw!r} is not a relative path "
                           "(globs: `*` only; no spaces around a segment)")
    body = "[^/]*".join(map(re.escape, pattern.rstrip("/").split("*")))
    regex = re.compile(body + ("/.*" if is_dir else ""), re.S)
    rank = (len(parts), 0 if is_dir else 1, len(pattern.replace("*", "")))
    return PublicEntry(pattern, include, regex, rank)


def parse_public_list(text: str) -> tuple[PublicEntry, ...]:
    """public.txt's entries; ArchiveError for a bad entry or a pattern listed twice."""
    entries: dict[str, PublicEntry] = {}
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        entry = _public_entry(line, n)
        if entry.pattern in entries:
            raise ArchiveError(f"{PUBLIC_LIST_PATH} line {n}: {entry.pattern!r} is listed twice")
        entries[entry.pattern] = entry
    return tuple(entries.values())


def _matching(path: str, entries: tuple[PublicEntry, ...]) -> list[PublicEntry]:
    """The entries that match `path`, least specific first."""
    return sorted((e for e in entries if e.regex.fullmatch(path)), key=lambda e: e.rank)


def _decide(hits: list[PublicEntry]) -> bool | None:
    """From a path's matching entries (least specific first): True (export), False (leave out)
    or None (no entry, or a tie between the two sides)."""
    if not hits:
        return None
    best = hits[-1]
    if any(e.rank == best.rank and e.include != best.include for e in hits[:-1]):
        return None
    return best.include


def select_public(paths: Iterable[str], entries: tuple[PublicEntry, ...]) -> PublicSelection:
    """Each path classified by public.txt's `entries`; compiled Python is never exported (it
    is listed as excluded)."""
    sel = PublicSelection()
    used: set[str] = set()
    for path in sorted(set(paths)):
        hits = _matching(path, entries)
        used.update(e.pattern for e in hits)
        decision = _decide(hits)
        if decision is None:
            sel.unclassified.append(path)
        elif decision and not _never_shipped(path):
            sel.files.append(path)
        else:
            sel.excluded.append(path)
    sel.unused_excludes = sorted(e.pattern for e in entries
                                 if not e.include and e.pattern not in used)
    return sel


def worktree_paths(repo: str) -> list[str]:
    """Every tracked and every new, not ignored, path of the checkout at `repo` (what an export
    of a commit made from this work tree would see)."""
    try:
        out = subprocess.run(["git", "-C", repo, "ls-files", "-z", "--cached", "--others",
                              "--exclude-standard"],
                             capture_output=True, check=True, timeout=GIT_TIMEOUT_S).stdout
    except subprocess.CalledProcessError as e:
        reason = e.stderr.decode(errors="replace").strip()
        raise ArchiveError(f"git ls-files in {repo} failed: {reason}") from e
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ArchiveError(f"git ls-files in {repo} failed: {e}") from e
    return sorted({p for p in out.decode("utf-8", errors="surrogateescape").split("\0") if p})


def zip_bytes(files: Mapping[str, TreeFile], prefix: str) -> bytes:
    """A deterministic zip of `files`, each under `<prefix>/`."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(f"{prefix}/{name}", date_time=ZIP_DATE)
            info.create_system = ZIP_UNIX
            info.external_attr = (stat.S_IFREG | files[name].mode) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, files[name].data, compresslevel=9)
    return buf.getvalue()
