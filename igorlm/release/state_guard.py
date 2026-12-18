"""The `state_schema` rule for user state shared by every installed version
(feature_release_updates FR-8, FR-16; Task 2.7, register row 2.8).

Config and state dirs live outside `<app>` and are shared by every version. An older version
tolerates files a newer one wrote unless the newer release declares a higher `state_schema`.
So, before activating a higher `state_schema`, the updater snapshots the config dir and the
state dir's small top-level files to `<state>/backups/pre-<newver>/`; and a rollback across a
`state_schema` rise is refused unless the user asks for that snapshot to be restored (changes
made since the update are then lost).

Not snapshotted: the release token (a secret, and an old one may be revoked), ledger.jsonl,
run-*.out, search-*.out, *.html reports, files over SMALL_FILE_MAX, subdirectories of the
state dir (indexes, bench runs, backups/ itself: they are large, rebuild themselves, or are the
backups). Stdlib only.
"""
from __future__ import annotations

import fnmatch
import os
import shutil
from dataclasses import dataclass

BACKUPS = "backups"
EXCLUDE = ("ledger.jsonl", "run-*.out", "search-*.out", "*.html")
CONFIG_EXCLUDE = ("release-token",)      # a secret: never copied, never put back (revocation)
SMALL_FILE_MAX = 4 << 20
CONFIG, STATE = "config", "state"


@dataclass(frozen=True)
class Refusal:
    """Why a rollback must not run: a typed `reason` and the message for the user."""

    reason: str
    message: str


def snapshot_dir(state_dir: str, version: str) -> str:
    """Where the snapshot taken before activating `version` lives."""
    return os.path.join(state_dir, BACKUPS, f"pre-{version}")


def before_restore_dir(state_dir: str, version: str) -> str:
    """Where the live files are kept while a rollback from `version` restores a snapshot (put
    back if that rollback fails)."""
    return os.path.join(state_dir, BACKUPS, f"before-restore-{version}")


def needs_snapshot(current_schema: int, new_schema: int) -> bool:
    """Whether activating `new_schema` over `current_schema` needs a snapshot first."""
    return new_schema > current_schema


def _small_regular(path: str) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return os.path.isfile(path) and not os.path.islink(path) and st.st_size <= SMALL_FILE_MAX


def _config_files(config_dir: str) -> list[str]:
    out = []
    for d, dirs, names in os.walk(config_dir):
        dirs.sort()
        for name in names:
            path = os.path.join(d, name)
            if name not in CONFIG_EXCLUDE and _small_regular(path):
                out.append(os.path.relpath(path, config_dir).replace(os.sep, "/"))
    return out


def _state_files(state_dir: str) -> list[str]:
    try:
        names = os.listdir(state_dir)
    except FileNotFoundError:
        return []
    return [n for n in names
            if not any(fnmatch.fnmatch(n, pat) for pat in EXCLUDE)
            and _small_regular(os.path.join(state_dir, n))]


def snapshot_files(config_dir: str, state_dir: str) -> list[str]:
    """The files a snapshot holds, as sorted "config/<rel>" and "state/<name>" paths."""
    found = [f"{CONFIG}/{r}" for r in _config_files(config_dir)]
    found += [f"{STATE}/{n}" for n in _state_files(state_dir)]
    return sorted(found)


def _live(rel: str, config_dir: str, state_dir: str) -> str:
    side, _, path = rel.partition("/")
    return os.path.join(config_dir if side == CONFIG else state_dir, *path.split("/"))


def take(config_dir: str, state_dir: str, version: str, *, current_schema: int,
         new_schema: int) -> str | None:
    """Snapshot before activating `version` when its schema is higher (FR-16); the snapshot
    directory, or None when none was needed. An older snapshot for the same version is
    replaced."""
    if not needs_snapshot(current_schema, new_schema):
        return None
    return copy_live(config_dir, state_dir, snapshot_dir(state_dir, version))


def copy_live(config_dir: str, state_dir: str, dest: str) -> str:
    """Copy the snapshot set (snapshot_files) of the live dirs to `dest`, replacing an older
    copy there; `dest`."""
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    for rel in snapshot_files(config_dir, state_dir):
        target = os.path.join(dest, *rel.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copy2(_live(rel, config_dir, state_dir), target)
    os.makedirs(dest, exist_ok=True)
    return dest


def rollback_refusal(current_schema: int, previous_schema: int, *, restore: bool,
                     snapshot: str | None) -> Refusal | None:
    """None when a rollback from `current_schema` to `previous_schema` may run; otherwise why
    not ("state-schema": a restore is needed and was not asked for; "no-snapshot": it was asked
    for and there is no snapshot)."""
    if current_schema <= previous_schema:
        return None
    if not restore:
        return Refusal("state-schema",
                       f"the current version uses state format {current_schema} and the previous "
                       f"one {previous_schema}; roll back with --restore-state to put back the "
                       "settings saved before the update (changes made since are lost)")
    if not snapshot or not os.path.isdir(snapshot):
        return Refusal("no-snapshot", "there is no saved state from before the update to restore "
                                      f"({snapshot or 'none recorded'})")
    return None


def restore(snapshot: str, config_dir: str, state_dir: str) -> list[str]:
    """Copy every file of `snapshot` back over the live config and state dirs; returns the
    restored "config/..." / "state/..." paths. Files not in the snapshot are left alone."""
    restored = []
    for side in (CONFIG, STATE):
        top = os.path.join(snapshot, side)
        for d, _dirs, names in os.walk(top):
            for name in names:
                rel = side + "/" + os.path.relpath(os.path.join(d, name), top).replace(os.sep, "/")
                target = _live(rel, config_dir, state_dir)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copy2(os.path.join(d, name), target)
                restored.append(rel)
    return sorted(restored)


def undo_restore(kept: str, restored: list[str], config_dir: str, state_dir: str) -> list[str]:
    """Undo restore(): remove each `restored` file the live dirs did not have before (it is not
    in `kept`, the copy_live() taken just before the restore), then put `kept` back. Returns
    the removed paths."""
    removed = []
    for rel in restored:
        if not os.path.exists(os.path.join(kept, *rel.split("/"))):
            try:
                os.remove(_live(rel, config_dir, state_dir))
            except FileNotFoundError:
                continue
            removed.append(rel)
    restore(kept, config_dir, state_dir)
    return removed
