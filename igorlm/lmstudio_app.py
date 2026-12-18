"""LM Studio itself: how it is installed, which version is on disk, and whether the running app
is the installed one (feature_lmstudio_management Phase 1, Task 1.3, FR-9; restart_needed is
Task 4.2's pure half).

  install_kind(facts)   llmster | desktop-deb | desktop-appimage | desktop-other | unknown,
                        with the reason, from the install-location files (lmstudio.installs)
                        and who owns the app's folder
  facts_for(installs)   the I/O half: the folder's owner and writability, and the dpkg package
                        that lists the app's executable (dpkg's own *.list files, which is what
                        `dpkg -S` reads: nothing is run)
  app_version(kind)     the desktop app's version from a file beside it, with the file named,
                        or llmster's from its install folder's name, or None
  restart_needed(...)   the running app's executable was replaced on disk (" (deleted)"), or
                        the version on disk moved past the running one

UNVERIFIED PREMISES (Phase 0, V-2, has not run on the laptop). Each one degrades to "not known"
instead of a guess:
  * Who owns /opt/LM-Studio, and whether a .deb package installed it. A root-owned folder whose
    executable no dpkg package lists is `unknown` (not desktop-deb, and not desktop-other,
    whose "use the app's own updater" guidance would be wrong for a root-owned install).
  * Which file states the desktop app's version. The candidate is resources/app/package.json
    beside the executable; its answer is labelled with the file and `confirmed=False` until
    Phase 0 compares it with the About dialog (the laptop's crashpad said 0.4.23+1 while About
    said 0.4.28).
  * Where llmster states its version: the name of its install folder,
    <lms home>/llmster/<version>/llmster, which LM Studio's llmster-install-location.json names
    (bug_bench_lmstudio_version_null, read on the maintainer server 2026-11-30: 0.0.20-1, matching
    historical-version-info.json's daemon 0.0.20 build 1). Any other layout is None; the
    llmster binary is never run for it. Also `confirmed=False`.
The macOS and Windows rows are drafts (`verified=False`, feature_cross_platform).

Stdlib only. Nothing here starts, stops or updates anything, and no argv is built here (the
update plan is Phase 4).
"""
from __future__ import annotations

import os
import re
import threading
from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple, TypeVar

from igorlm import lmstudio
from igorlm import lmstudio_power

LLMSTER, DESKTOP_DEB, DESKTOP_APPIMAGE, DESKTOP_OTHER, UNKNOWN = (
    "llmster", "desktop-deb", "desktop-appimage", "desktop-other", "unknown")
DESKTOP_KINDS = frozenset({DESKTOP_DEB, DESKTOP_APPIMAGE, DESKTOP_OTHER})
# The package names dpkg_owner() looks in (lower case, as dpkg names its *.list files): only
# LM Studio's, so the page never reads every package's file list (NFR-2).
_PACKAGE_HINTS = ("lm-studio", "lmstudio", "lm_studio")
T = TypeVar("T")
DPKG_INFO = "/var/lib/dpkg/info"
DPKG_STATUS = "/var/lib/dpkg/status"
_VERSION = re.compile(r"\d+\.\d+\.\d+(?:[+-][0-9A-Za-z.+-]+)?")
# llmster's install layout: <lms home>/llmster/<version>/llmster (the folder and the binary).
_LLMSTER_NAME = "llmster"


class OsRow(NamedTuple):
    """One OS's facts: whether its row was checked on a real machine, and where the desktop
    app's version file is, relative to the executable's folder (the Phase 0 candidate)."""
    verified: bool
    version_file: tuple[str, ...]


_OS_ROWS = {
    "linux": OsRow(True, ("resources", "app", "package.json")),
    "darwin": OsRow(False, ("..", "Resources", "app", "package.json")),
    "windows": OsRow(False, ("resources", "app", "package.json")),
}


class AppFacts(NamedTuple):
    """What install_kind() decides from.

    Attributes:
        installs: lmstudio.installs(home), llmster first.
        system: linux | darwin | windows.
        uid: This user's uid.
        owner_uid: The desktop app folder's owner, or None when it was not read.
        writable: Whether this user may write that folder, or None when not read.
        package: The dpkg package listing the app's executable, or None (none, or not asked).
    """
    installs: list[dict]
    system: str
    uid: int
    owner_uid: int | None
    writable: bool | None
    package: str | None


class Kind(NamedTuple):
    """install_kind()'s answer: the kind, the install's executable (None when none), why, and
    whether this OS's row was checked on a real machine."""
    kind: str
    path: str | None
    reason: str
    verified: bool


class AppVersion(NamedTuple):
    """A version read from a file: the version, the file, and whether Phase 0 confirmed that
    this file states the version the app reports (False for every reading today)."""
    version: str
    source: str
    confirmed: bool = False


def _os_row(system: str) -> OsRow:
    return _OS_ROWS.get(system, OsRow(False, _OS_ROWS["linux"].version_file))


def _desktop_kind(f: AppFacts, path: str) -> tuple[str, str]:
    """(kind, reason) for a desktop app at `path`."""
    if path.lower().endswith(".appimage"):
        return DESKTOP_APPIMAGE, f"an AppImage: {path}"
    if f.writable is None or f.owner_uid is None:
        return UNKNOWN, f"the owner of {os.path.dirname(path)} could not be read"
    if f.writable:
        return DESKTOP_OTHER, f"installed in a folder you own: {os.path.dirname(path)}"
    if f.owner_uid != 0:
        return UNKNOWN, (f"{os.path.dirname(path)} belongs to another user (uid "
                         f"{f.owner_uid}), not to you or root")
    if f.package:
        return DESKTOP_DEB, f"installed by the package {f.package} in {os.path.dirname(path)}"
    return UNKNOWN, (f"{os.path.dirname(path)} belongs to root, and no LM Studio-named dpkg "
                     f"package lists {path}: how it was installed is not known")


def install_kind(f: AppFacts) -> Kind:
    """LM Studio's install kind (FR-9). The first install wins, as lms prefers llmster. Pure."""
    verified = _os_row(f.system).verified
    if not f.installs:
        return Kind(UNKNOWN, None, "LM Studio is not installed (no install-location file)",
                    verified)
    first = f.installs[0]
    path = first.get("path") or ""
    if first.get("kind") == "llmster":
        return Kind(LLMSTER, path, f"the headless daemon (llmster): {path}", verified)
    kind, reason = _desktop_kind(f, path)
    return Kind(kind, path, reason, verified)


# ---- the I/O half -------------------------------------------------------------------------------
def dpkg_owner(path: str, info_dir: str = DPKG_INFO) -> str | None:
    """The dpkg package whose file list names `path` (dpkg's own <package>.list files, read
    the way `dpkg -S` reads them), or None: none does, or there is no dpkg. Only the lists of
    packages named like LM Studio are read (_PACKAGE_HINTS: the laptop's is `lm-studio`), never
    every package's, so a page poll stays cheap (NFR-2); a package of another name reads as
    none, and the install kind is then "unknown", never a guess. Read-only."""
    try:
        names = sorted(n for n in os.listdir(info_dir) if n.endswith(".list")
                       and any(h in n.lower() for h in _PACKAGE_HINTS))
    except OSError:
        return None
    for name in names:
        try:
            with open(os.path.join(info_dir, name), encoding="utf-8", errors="replace") as f:
                if any(line.rstrip("\n") == path for line in f):
                    return name[:-len(".list")].split(":", 1)[0]
        except OSError:
            continue
    return None


def _mtime(path: str) -> int | None:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


# dpkg's files change only when a package is installed or removed: the readers below are
# remembered per (arguments, the file's or folder's mtime), so a page poll never re-reads them
# (NFR-2). Small and bounded: one key per install path and package.
_MEMO: dict[tuple, Any] = {}
_MEMO_MAX = 32
_MEMO_LOCK = threading.Lock()          # the page's worker threads share it
_MISS = object()


def _memo(key: tuple, source: str, read: Callable[[], T]) -> T:
    full = (*key, _mtime(source))
    with _MEMO_LOCK:
        hit = _MEMO.get(full, _MISS)
    if hit is not _MISS:
        return hit
    value = read()                     # outside the lock: file I/O
    with _MEMO_LOCK:
        if len(_MEMO) >= _MEMO_MAX:
            _MEMO.clear()
        _MEMO[full] = value
    return value


def dpkg_version(package: str | None, status: str = DPKG_STATUS) -> str | None:
    """dpkg's own record of `package`'s version (its status file, read-only), or None: no such
    package, no dpkg, or no package given. feature_lmstudio_management D-P0-1 shows it as the
    "package record" beside the app files' version (on the laptop: 0.4.20+1 against 0.4.23+1)."""
    if not package:
        return None
    return _memo(("version", package, status), status,
                 lambda: _status_version(package, status))


def _status_version(package: str, status: str) -> str | None:
    try:
        with open(status, encoding="utf-8", errors="replace") as f:
            stanzas = f.read().split("\n\n")
    except OSError:
        return None
    for stanza in stanzas:
        fields = dict(line.split(": ", 1) for line in stanza.splitlines() if ": " in line)
        if fields.get("Package") == package and fields.get("Version"):
            return fields["Version"].strip()
    return None


def facts_for(installs: Iterable[Mapping], system: str, *, uid: int | None = None,
              dpkg_info: str = DPKG_INFO) -> AppFacts:
    """AppFacts for `installs` on this machine: the desktop app folder's owner and
    writability (one stat, one access check) and, only for a root-owned folder on Linux, its
    dpkg package. Never raises."""
    installs = [dict(i) for i in installs]
    me = os.getuid() if uid is None else uid
    first = installs[0] if installs else {}
    path = first.get("path") or ""
    if first.get("kind") != "desktop-app" or not path:
        return AppFacts(installs, system, me, None, None, None)
    folder = os.path.dirname(path)
    try:
        owner = os.stat(folder).st_uid
    except OSError:
        return AppFacts(installs, system, me, None, None, None)
    writable = os.access(folder, os.W_OK)
    package = _memo(("owner", path, dpkg_info), dpkg_info,
                    lambda: dpkg_owner(path, dpkg_info)) \
        if system == "linux" and owner == 0 and not writable else None
    return AppFacts(installs, system, me, owner, writable, package)


def _llmster_version(path: str | None) -> AppVersion | None:
    """llmster's version: the name of its install folder, <lms home>/llmster/<version>/llmster,
    the folder LM Studio's own llmster-install-location.json names (maintainer server, 2026-11-30:
    ~/.lmstudio/llmster/0.0.20-1/llmster; the folder holds no version file, and LM Studio's
    historical-version-info.json records the daemon as 0.0.20 build 1). None for any other
    layout or a folder name that is not a version. Pure: the path alone, nothing read or run."""
    if not path:
        return None
    folder = os.path.dirname(path)
    name = os.path.basename(folder)
    if (os.path.basename(path) != _LLMSTER_NAME
            or os.path.basename(os.path.dirname(folder)) != _LLMSTER_NAME
            or not _VERSION.fullmatch(name)):
        return None
    return AppVersion(name, folder)


def app_version(kind: Kind, read_json: Callable[[str], object] = lmstudio.read_json,
                system: str = "linux") -> AppVersion | None:
    """The install's version with its source named, or None. A desktop app's comes from the
    candidate file beside its executable (None when the file is missing or corrupt, or its
    "version" is not a version); llmster's is its install folder's name (_llmster_version).
    Any other kind is None. Never a guess (module docstring)."""
    if kind.kind == LLMSTER:
        return _llmster_version(kind.path)
    if kind.kind not in DESKTOP_KINDS or not kind.path:
        return None
    source = os.path.normpath(os.path.join(os.path.dirname(kind.path),
                                           *_os_row(system).version_file))
    doc = read_json(source)
    version = doc.get("version") if isinstance(doc, dict) else None
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        return None
    return AppVersion(version, source)


def restart_needed(exes: Iterable[str], app_exe: str | None, *,
                   running_version: str | None = None,
                   disk_version: str | None = None) -> bool:
    """Whether the running desktop app is not the installed one: one of `exes` (the app's
    /proc/<pid>/exe targets) is `app_exe` replaced on disk, or both versions are known and
    differ. Pure but for realpath."""
    if running_version and disk_version and running_version != disk_version:
        return True
    if not app_exe:
        return False
    targets = {app_exe + lmstudio_power.DELETED,
               os.path.realpath(app_exe) + lmstudio_power.DELETED}
    return any(x in targets for x in exes)
