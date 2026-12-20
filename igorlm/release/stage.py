"""Download, hash and safely extract a release into `<app>/versions/<v>` (feature_release_updates
FR-7, NFR-2; Task 2.3). `safe_extract` is the client's only extractor.

    download (cap: the manifest's size) -> exact size and sha256 -> extract into
    staging/<v>.<random> -> RELEASE.json names the manifest's version -> rename to versions/<v>

No byte of the archive is extracted before its size and sha256 match the signed manifest, and
nothing is executed or imported here at all. Extraction refuses absolute paths, `..`, drive
letters, backslashes and NULs (in the name as the archive spells it), symlinks, device and other non-regular entries, duplicate names (also
ones differing only in case, which collide on Windows and macOS), entries outside the single
`igorlm-<ver>/` top folder (archive.py's layout, stripped here), and more than `max_total`
uncompressed bytes (declared or actually read). Files are written 0755 (executable entries) or
0644, and the built-in channel token (tree.EMBEDDED_TOKEN, FR-5) 0600. A failure removes what
it staged; `current` and every installed version are untouched. Stdlib only.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import unicodedata
import zipfile

from igorlm.hostos import files as hostfiles
from igorlm.release import channel as ch
from igorlm.release import layout as lo
from igorlm.release import manifest as mf
from igorlm.release import tree

MAX_TOTAL = 512 << 20            # uncompressed bytes a release may extract to
CHUNK = 1 << 16
ZIP_UNIX = 3
EXEC_MODE, FILE_MODE = 0o755, 0o644


class StageError(Exception):
    """Staging failed. `reason`: download, sha256, unsafe, too-large, corrupt, mismatch,
    current or disk."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


# ---- extraction -------------------------------------------------------------------------------
def _unsafe(name: str, why: str) -> StageError:
    return StageError("unsafe", f"refused archive entry {name!r}: {why}")


def _entry_type(info: zipfile.ZipInfo) -> int:
    """The Unix file type bits of an entry (0 when the archive did not record any)."""
    return stat.S_IFMT(info.external_attr >> 16) if info.create_system == ZIP_UNIX else 0


def _check_name(info: zipfile.ZipInfo, prefix: str) -> str | None:
    """The entry's path below `prefix/` (None for the top folder itself); StageError when the
    name or the entry type is unsafe."""
    name = info.filename
    # The name as the archive spells it. zipfile hands out `filename` already cut at a NUL,
    # and on Windows with every backslash turned into "/": judged by that, a name Linux
    # refuses would unpack on Windows, and a NUL would never be seen anywhere.
    written = info.orig_filename
    if "\\" in written or "\0" in written:
        raise _unsafe(written, "a backslash or NUL in the name")
    if name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        raise _unsafe(name, "an absolute path or a drive letter (C:)")
    parts = name.rstrip("/").split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise _unsafe(name, "an empty, '.' or '..' path component")
    if any(":" in p for p in parts):
        raise _unsafe(name, "a ':' in a path component (a drive letter or stream, C:)")
    if parts[0] != prefix:
        raise _unsafe(name, f"outside the archive's top folder {prefix}/")
    kind = _entry_type(info)
    if kind == stat.S_IFLNK:
        raise _unsafe(name, "a symlink")
    if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
        raise _unsafe(name, "not a regular file or directory")
    rest = "/".join(parts[1:])
    return rest or None


def member_path(info: zipfile.ZipInfo, prefix: str) -> str | None:
    """The entry's path below `prefix/` by the rule an install unpacks with (None for the top
    folder itself); StageError when the name or the entry type is unsafe. The public release
    check (tools/release/public_release.py) applies the same rule."""
    return _check_name(info, prefix)


def name_key(rel: str) -> str:
    """The form two entry names collide in (NFC, case-folded): one file on macOS and Windows."""
    return unicodedata.normalize("NFC", rel).casefold()


def _plan(z: zipfile.ZipFile, prefix: str, max_total: int) -> list[tuple[zipfile.ZipInfo, str]]:
    """The (entry, relative path) pairs to write, every entry checked before anything is."""
    seen: set[str] = set()
    plan, declared = [], 0
    for info in z.infolist():
        rel = _check_name(info, prefix)
        if rel is None:
            continue
        folded = name_key(rel)                                   # NFC/NFD collide on macOS
        if folded in seen:
            raise _unsafe(info.filename, "a duplicate name")
        seen.add(folded)
        declared += info.file_size
        if declared > max_total:
            raise StageError("too-large", f"the archive unpacks to more than the cap of "
                                          f"{max_total} bytes")
        plan.append((info, rel))
    return plan


def _entry_mode(info: zipfile.ZipInfo, rel: str) -> int:
    """The mode a file entry is written with: the built-in channel token owner-only (FR-5),
    whatever its entry says; otherwise 0755 when the entry is executable, else 0644."""
    if rel == tree.EMBEDDED_TOKEN:
        return tree.TOKEN_MODE
    return EXEC_MODE if (info.external_attr >> 16) & stat.S_IXUSR else FILE_MODE


def _write_entry(z: zipfile.ZipFile, info: zipfile.ZipInfo, target: str, budget: int,
                 mode: int) -> int:
    """Write one file entry to `target` (new file created with `mode`, no link followed); its
    byte count."""
    os.makedirs(os.path.dirname(target), exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(
        os, "O_BINARY", 0)
    written = 0
    with z.open(info) as src, os.fdopen(os.open(target, flags, mode), "wb") as out:
        while True:
            chunk = src.read(CHUNK)
            if not chunk:
                break
            written += len(chunk)
            if written > budget:     # defence in depth: zipfile already stops at file_size
                raise StageError("too-large", f"{info.filename} unpacks past the cap")
            out.write(chunk)
    if hasattr(os, "chmod"):
        os.chmod(target, mode)
    return written


def _extract_all(zip_path: str, dest: str, prefix: str, max_total: int) -> list[str]:
    with zipfile.ZipFile(zip_path) as z:
        plan = _plan(z, prefix, max_total)
        os.makedirs(dest)
        total, names = 0, []
        for info, rel in plan:
            target = os.path.join(dest, *rel.split("/"))
            if info.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            total += _write_entry(z, info, target, max_total - total, _entry_mode(info, rel))
            names.append(rel)
    return names


def safe_extract(zip_path: str, dest: str, *, prefix: str, max_total: int = MAX_TOTAL) -> list[str]:
    """Extract the zip at `zip_path` into the new directory `dest`, stripping the top folder
    `prefix/` (module docstring). Returns the files written, relative to `dest`. `dest` must not
    exist (StageError "exists", nothing touched); on any other failure the `dest` this call
    created is removed and StageError is raised."""
    if os.path.lexists(dest):
        raise StageError("exists", f"{dest} already exists; extraction never writes over it")
    try:
        return _extract_all(zip_path, dest, prefix, max_total)
    except StageError:
        _discard(dest)
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError) as e:
        _discard(dest)
        raise StageError("corrupt", f"the archive is damaged: {e}") from e
    except FileExistsError as e:                     # dest was new: a clash inside it
        _discard(dest)
        raise StageError("unsafe", f"the archive writes one path twice: {e.filename}") from e
    except OSError as e:
        _discard(dest)
        raise StageError("disk", f"extracting failed: {e.strerror or e}") from e


def _discard(path: str) -> None:
    """Remove a staging directory or file of ours, if present (never through a link)."""
    if lo.is_link(path):
        lo.remove_link(path)
    elif os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
    elif os.path.lexists(path):
        os.unlink(path)


# ---- download and placement -------------------------------------------------------------------
def download(cfg: ch.ChannelConfig, url: str, archive: mf.Archive, dest_dir: str,
             timeout: float) -> str:
    """Fetch the archive (at most its signed size), check its size and sha256, and write it
    under `dest_dir`; its path. StageError before anything is written when it does not match."""
    try:
        data = ch.fetch(cfg, url, max_bytes=archive.size, timeout=timeout)
    except ch.ChannelError as e:
        raise StageError("download", f"downloading {archive.name} failed: {e}") from e
    if len(data) != archive.size:
        raise StageError("download", f"{archive.name} is {len(data)} bytes; the manifest says "
                                     f"{archive.size}")
    digest = hashlib.sha256(data).hexdigest()
    if digest != archive.sha256:
        raise StageError("sha256", f"{archive.name} has sha256 {digest}; the signed manifest "
                                   f"says {archive.sha256}")
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, archive.name)
    with open(path, "wb") as f:
        f.write(data)
    return path


def _place(lay: lo.Layout, extracted: str, version: str) -> str:
    """Move a verified extraction to versions/<version> (an older copy that is not current is
    replaced: a re-run after a failed build starts clean). The move is hostfiles.replace, as
    adopt's is: on Windows a scanner that still holds one of the files just written is
    waited out instead of failing the update."""
    target = lay.version_dir(version)
    if os.path.lexists(target):
        _discard(target)
    os.makedirs(lay.versions, exist_ok=True)
    hostfiles.replace(extracted, target)
    return target


def stage_version(lay: lo.Layout, cfg: ch.ChannelConfig, m: mf.Manifest, manifest_url: str, *,
                  timeout: float, max_total: int = MAX_TOTAL) -> str:
    """Download, verify and extract the release `m` binds into versions/<version>; its path.
    Nothing outside the staging directory changes until the final rename."""
    if lo.current_version(lay) == m.version:
        raise StageError("current", f"{m.version} is the running version; it is not staged again")
    os.makedirs(lay.staging, exist_ok=True)
    work = hostfiles.create_temp_dir(lay.staging, prefix=f"{m.version}.")
    try:
        url = ch.resolve_url(manifest_url, m.archive.url)
        zip_path = download(cfg, url, m.archive, work, timeout)
        tree_dir = os.path.join(work, "tree")
        safe_extract(zip_path, tree_dir, prefix=f"igorlm-{m.version}", max_total=max_total)
        info = tree.read_info(tree_dir)
        if info is None or info.version != m.version:
            found = info.version if info else "no readable RELEASE.json"
            raise StageError("mismatch", f"the archive for {m.version} contains {found}")
        return _place(lay, tree_dir, m.version)
    except OSError as e:
        raise StageError("disk", f"staging {m.version} failed: {e.strerror or e}") from e
    finally:
        _discard(work)
