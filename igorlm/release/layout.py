#!/usr/bin/env python3
"""The release install layout and the `current` link (feature_release_updates FR-9, FR-11,
FR-12, NFR-3; Tasks 2.1 and 2.5). **The only code that creates, moves or removes `current`.**

    <app>/versions/<v>/        a complete release tree (RELEASE.json + .venv)
    <app>/current           -> versions/<v>   (POSIX symlink | Windows directory junction)
    <app>/current.new          a link being put in place (a crash may leave it)
    <app>/current.old          the link being replaced, by the two-rename swap (a crash may
                               leave it)
    <app>/release-state.json   igorlm.release.state
    <app>/staging/             downloads and extraction in progress

Switching is igorlm.hostos.links.point(): one step for every reader on both systems, so
`current` always resolves and a crash leaves it on the old version or the new one. On POSIX a
relative symlink `current.new` is created and renamed over `current`; a Windows junction cannot
be renamed over another, so its target is rewritten where it stands (hostos/links.py has the
measurements; nothing under versions/ is renamed, so a running interpreter of either version is
never in the way). `atomic_replace=False` is the swap for a link that cannot be switched in one
step: two renames (`current` -> `current.old`, `current.new` -> `current`), which `repair()`
finishes or undoes when interrupted. No system needs it today; it stays, with its repair rules
tested on both, because repair() must still mend what it or another tool may have left.

Links are removed only by `remove_link`, which refuses a real directory and never recurses;
`prune` removes real version directories only and never follows a link (register row 2.5).

`app_root()` is the single source of the app path (Windows: %LOCALAPPDATA%\\igorlm\\app; the
other per-OS rows are in the Install layout table). Once feature_cross_platform Task 1.1 lands
hostos.paths, its dirs().app and this function must agree on every OS, and whichever lands second
delegates to the other.

`stable_root(path)` is what every registration names: `<app>/current` when `path` is the version
`current` points at, else the path's own root (a checkout). bin/igorlmctl and install.sh ask it
(`python3 -m igorlm.release.layout stable-root <dir>`) instead of `readlink -f` (Phase 3 wires
them). Stdlib only: the system python3 imports it.

`same_root(a, b)` and `inside_root(path, root)` are the one path-identity rule for install
identity (which tree a unit, a daemon or a launcher belongs to): both sides go through
`canonical()` (realpath, then normcase), so `<app>/current` and the `versions/<v>` it points at
are one tree, and on Windows a junction and a case difference are too. `is_beneath` is the pure
half for callers that resolve first and compare later (igorlm/launch.py's decide()).

    python3 -m igorlm.release.layout stable-root <dir>   print the stable root
    python3 -m igorlm.release.layout kind <dir>          print git|release (exit 2 if neither)
    python3 -m igorlm.release.layout app-root            print the app root
"""
from __future__ import annotations

import ntpath
import os
import posixpath
import shutil
import stat
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from igorlm.hostos import links as hostlinks
from igorlm.release import state as release_state
from igorlm.release import tree
from igorlm.version import RELEASE_FILE, SEMVER

APP_DIR_ENV = "IGORLM_APP_DIR"
VERSIONS, CURRENT, STAGING = "versions", "current", "staging"
STATE_FILE = "release-state.json"
LOCK_FILE = "update.lock"
GIT, RELEASE = "git", "release"


class LayoutError(Exception):
    """The layout cannot do what was asked (an incomplete version, a non-link where a link
    belongs, a bad app root)."""


class InstallKindError(LayoutError):
    """The tree is neither clearly a checkout nor clearly a release (FR-11)."""


@dataclass(frozen=True)
class Layout:
    """The paths of one app root."""

    root: str

    @property
    def versions(self) -> str:
        return os.path.join(self.root, VERSIONS)

    @property
    def current(self) -> str:
        return os.path.join(self.root, CURRENT)

    @property
    def current_new(self) -> str:
        return self.current + ".new"

    @property
    def current_old(self) -> str:
        return self.current + ".old"

    @property
    def staging(self) -> str:
        return os.path.join(self.root, STAGING)

    @property
    def state_file(self) -> str:
        return os.path.join(self.root, STATE_FILE)

    @property
    def lock_file(self) -> str:
        return os.path.join(self.root, LOCK_FILE)

    def version_dir(self, version: str) -> str:
        """`versions/<version>`; LayoutError for anything that is not a plain version."""
        if not isinstance(version, str) or not SEMVER.fullmatch(version):
            raise LayoutError(f"not a version: {version!r}")
        return os.path.join(self.versions, version)


@dataclass
class Pruned:
    """What `prune` removed and what it could not remove yet (in use: retried next time)."""

    removed: list[str] = field(default_factory=list)
    busy: list[str] = field(default_factory=list)


# ---- the app root, the install kind, the stable root ------------------------------------------
def _windows(system: str | None) -> bool:
    return (system or sys.platform).lower().startswith("win")


def _absolute(path: str, system: str | None) -> bool:
    """Whether `path` is absolute by the rules of `system` (default: this one), whichever
    system this code runs on: `/x/app` on POSIX; a drive or a share AND a root on Windows
    (`C:\\x`, `C:/x`, `\\\\server\\share\\x`; not `\\x`, which hangs on the current drive)."""
    if _windows(system):
        drive, rest = ntpath.splitdrive(path)
        return bool(drive) and rest[:1] in ("\\", "/")
    return posixpath.isabs(path)


def app_root(env: Mapping[str, str] | None = None, system: str | None = None) -> str:
    """The app root: IGORLM_APP_DIR (absolute) or the per-OS default (Install layout)."""
    env = os.environ if env is None else env
    override = env.get(APP_DIR_ENV, "")
    if override:
        if not _absolute(override, system):
            raise LayoutError(f"{APP_DIR_ENV} must be an absolute path, got {override!r}")
        return override
    name = (system or sys.platform).lower()
    home = os.path.expanduser("~")
    if _windows(name):
        base = env.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
        return os.path.join(base, "igorlm", "app")
    if name.startswith("darwin"):
        return os.path.join(home, "Library", "Application Support", "igorlm", "app")
    return os.path.join(home, ".local", "share", "igorlm", "app")


def install_kind(root: str) -> str:
    """"git" for a checkout (.git, a directory or a worktree's file), "release" for a release
    tree (RELEASE.json); InstallKindError for both or neither (D-A3)."""
    has_git = os.path.lexists(os.path.join(root, ".git"))
    has_release = os.path.lexists(os.path.join(root, RELEASE_FILE))
    if has_git and has_release:
        raise InstallKindError(f"{root} has both .git and {RELEASE_FILE}: it is not clear whether "
                               "it is a checkout or a release, so nothing is done")
    if has_git:
        return GIT
    if has_release:
        return RELEASE
    raise InstallKindError(f"{root} has neither .git nor {RELEASE_FILE}: it is neither a checkout "
                           "nor a release")


def stable_root(path: str) -> str:
    """The root registrations name for the tree at `path`: `<app>/current` when `path` resolves
    to `<app>/versions/<v>` and `<app>/current` resolves to the same directory; otherwise the
    path's own resolved root (a checkout, or a version that is not current)."""
    real = os.path.realpath(path)
    parent = os.path.dirname(real)
    if os.path.basename(parent) == VERSIONS:
        current = os.path.join(os.path.dirname(parent), CURRENT)
        if os.path.lexists(current) and os.path.realpath(current) == real:
            return current
    return real


# ---- path identity (bug_release_install_fresh_findings FR-1, NFR-3) ---------------------------
def canonical(path: str) -> str:
    """The one spelling install-identity comparisons use: links resolved (on Windows also
    junctions, and case folded by os.path.normcase). For comparing only; `stable_root` is the
    spelling to display and register. A path that cannot be resolved (an embedded NUL) is only
    normalised, so it equals nothing real."""
    try:
        return os.path.normcase(os.path.realpath(path))
    except (OSError, ValueError):
        return os.path.normcase(os.path.normpath(path))


def is_beneath(path: str, root: str) -> bool:
    """Whether `path` lies strictly inside `root`, both already `canonical()`. Pure: a string
    test with a separator boundary, so a sibling sharing the prefix (`current2`,
    `IgorLM-other`) is never inside and `root` itself is not inside itself."""
    base = root if root.endswith(os.sep) else root + os.sep
    return path != root and path.startswith(base)


def same_root(a: str, b: str) -> bool:
    """Whether `a` and `b` name the same tree, whichever spelling each uses."""
    return canonical(a) == canonical(b)


def inside_root(path: str, root: str) -> bool:
    """Whether `path` lies strictly inside the tree `root`, whichever spelling each uses."""
    return is_beneath(canonical(path), canonical(root))


def release_app_dir(root: str) -> str | None:
    """The app dir holding the release tree at `root` (`<app>/current` or any
    `<app>/versions/<v>`, in any spelling), resolved; None when `root` is not a version under
    a versions/ dir (a checkout)."""
    real = os.path.realpath(root)
    parent = os.path.dirname(real)
    if os.path.basename(parent) != VERSIONS or not SEMVER.fullmatch(os.path.basename(real)):
        return None
    return os.path.dirname(parent)


# ---- links ----------------------------------------------------------------------------------
def _is_junction(path: str) -> bool:
    check = getattr(os.path, "isjunction", None)          # Python 3.12+
    if check is not None:
        return bool(check(path))
    try:
        st = os.lstat(path)
    except OSError:
        return False
    tag = getattr(st, "st_reparse_tag", 0)
    return bool(tag) and tag == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)


def is_link(path: str) -> bool:
    """Whether `path` is a symlink or a Windows directory junction (not what it points at)."""
    return os.path.islink(path) or _is_junction(path)


def remove_link(path: str) -> None:
    """Remove the link at `path` itself, never its target and never recursively. Absent: no-op.
    A real directory or file there is a LayoutError (it is not ours to delete)."""
    if not os.path.lexists(path):
        return
    if os.path.islink(path):
        os.unlink(path)
        return
    if _is_junction(path):
        os.rmdir(path)                                    # removes the junction, not the target
        return
    raise LayoutError(f"{path} is not a link; refusing to remove it")


def _make_link(lay: Layout, version: str, link: str, system: str | None = None) -> None:
    """Make `link` name versions/<version> (hostos.links.point): a relative symlink on POSIX,
    a junction (absolute target, no admin needed) on Windows. `system` is no longer read: the
    host layer makes the kind of link this system has."""
    hostlinks.point(lay.version_dir(version), link, relative=True)


def _version_of(lay: Layout, link: str) -> str | None:
    """The version `link` points at when it is a link to a directory directly under versions/."""
    if not is_link(link):
        return None
    real = os.path.realpath(link)
    if os.path.dirname(real) != os.path.realpath(lay.versions) or not os.path.isdir(real):
        return None
    name = os.path.basename(real)
    return name if SEMVER.fullmatch(name) else None


def current_version(lay: Layout) -> str | None:
    """The version `current` points at, or None (missing, dangling, not a link)."""
    return _version_of(lay, lay.current)


def installed_versions(lay: Layout) -> list[str]:
    """The version directories under versions/ (real directories only), oldest first."""
    try:
        names = os.listdir(lay.versions)
    except FileNotFoundError:
        return []
    found = [n for n in names if SEMVER.fullmatch(n)
             and os.path.isdir(os.path.join(lay.versions, n))
             and not is_link(os.path.join(lay.versions, n))]
    return sorted(found, key=lambda v: tuple(int(p) for p in v.split(".")))


def switch(lay: Layout, version: str, *, atomic_replace: bool | None = None,
           system: str | None = None) -> None:
    """Point `current` at versions/<version>, which must be complete.

    `atomic_replace` (default: True) switches the link in one step (module docstring); False
    uses the two-rename swap (repair() finishes it if interrupted). `system` is no longer
    read."""
    target = lay.version_dir(version)
    if not tree.is_complete(target):
        raise LayoutError(f"version {version} is not complete: {tree.why_incomplete(target)}")
    remove_link(lay.current_new)
    if atomic_replace is None or atomic_replace:
        _make_link(lay, version, lay.current)
        return
    _make_link(lay, version, lay.current_new)
    remove_link(lay.current_old)
    if os.path.lexists(lay.current):
        os.rename(lay.current, lay.current_old)
    os.rename(lay.current_new, lay.current)
    remove_link(lay.current_old)


# ---- repair -----------------------------------------------------------------------------------
def _complete_target(lay: Layout, link: str) -> str | None:
    """The version `link` points at when that version is complete, else None."""
    version = _version_of(lay, link)
    if version is None or not tree.is_complete(lay.version_dir(version)):
        return None
    return version


def _restore_current(lay: Layout) -> list[str]:
    """`current` is missing: finish the interrupted switch (current.new) or undo it
    (current.old), whichever points at a complete version, in that order."""
    for leftover, verb in ((lay.current_new, "finished an interrupted switch to"),
                           (lay.current_old, "undid an interrupted switch; back on")):
        version = _complete_target(lay, leftover)
        if version is not None:
            os.rename(leftover, lay.current)
            return [f"{verb} {version}"]
    return []


def repair(lay: Layout) -> list[str]:
    """Turn any state a crash can leave into one consistent state (NFR-3), then make
    release-state.json agree with the link (the link wins). Returns what was done; [] when
    nothing needed doing. Run at the start of every release command."""
    actions: list[str] = []
    if not os.path.isdir(lay.root):
        return actions
    if not os.path.lexists(lay.current):
        actions += _restore_current(lay)
    for leftover in (lay.current_new, lay.current_old):
        if os.path.lexists(leftover) and os.path.lexists(lay.current):
            remove_link(leftover)
            actions.append(f"removed the leftover link {os.path.basename(leftover)}")
    if not os.path.lexists(lay.current):
        return actions
    actions += release_state.reconcile(lay.state_file, current_version(lay))
    return actions


# ---- prune ------------------------------------------------------------------------------------
def _remove_tree(path: str) -> bool:
    """Remove the real directory `path`; False when something in it cannot be removed now."""
    if is_link(path):
        remove_link(path)
        return True
    try:
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.unlink(path)                     # a stray file where a version goes
    except OSError:
        return False
    return True


def prune(lay: Layout, keep: Iterable[str]) -> Pruned:
    """Remove every entry of versions/ except `keep` and the version `current` points at, and
    the staging directory. A link found there is removed as a link (never followed); a version
    that cannot be removed now (a file in use on Windows) is reported busy and retried at the
    next prune (FR-9, EC-10)."""
    keep_set = set(keep)
    cur = current_version(lay)
    if cur:
        keep_set.add(cur)
    result = Pruned()
    try:
        names = sorted(os.listdir(lay.versions))
    except FileNotFoundError:
        names = []
    for name in names:
        if name in keep_set:
            continue
        (result.removed if _remove_tree(os.path.join(lay.versions, name))
         else result.busy).append(name)
    if os.path.lexists(lay.staging):
        _remove_tree(lay.staging)
    return result


# ---- the bash entry point ---------------------------------------------------------------------
USAGE = ("usage: python3 -m igorlm.release.layout stable-root <dir> | kind <dir> | app-root")


def main(argv: list[str]) -> int:
    """stable-root / kind / app-root (module docstring). Exit 2 with a reason on refusal."""
    if argv[:1] == ["app-root"] and len(argv) == 1:
        print(app_root())
        return 0
    if len(argv) != 2 or argv[0] not in ("stable-root", "kind"):
        print(USAGE, file=sys.stderr)
        return 2
    try:
        print(stable_root(argv[1]) if argv[0] == "stable-root" else install_kind(argv[1]))
    except LayoutError as e:
        print(f"igorlm.release.layout: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
