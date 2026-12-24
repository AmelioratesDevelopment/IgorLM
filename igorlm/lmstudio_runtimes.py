"""LM Studio's installed runtimes (its llama.cpp engines), read from the directory LM Studio
keeps them in (feature_lmstudio_management Phase 1, Task 1.1, FR-1, NFR-2).

  inventory(home, selected, ...)  every <home>/extensions/backends/<name>-<version> directory
                                  as a Runtime, newest first within each runtime name, with
                                  its marks: selected (backend-preferences-v1.json, through
                                  lmstudio.runtime_selected, the one reader), in use (an engine
                                  process's exe lies under it), the own vision engine's pick
                                  (the daemon's picker's answer, passed in) and the rollback
                                  target (the management job's record, passed in)
  SizeCache                       each runtime directory's size on disk, walked in the
                                  background once per change of the backends directory's mtime,
                                  so a request never walks a tree (NFR-2)

Why the directory and not `lms runtime ls` (the plan's design decision): the directory needs no
LM Studio running, works on a view-only host, and is already what the healer's vision picker
and Quit read; `runtime ls` has no JSON form (`--json` is an unknown option, 2026-11-18) and
its plain text was never captured (Phase 0 V-1).

Premise (MED, the plan's register row 1.1): each runtime is one directory whose last
dash-separated tail is a numeric version, and the selected runtime's directory is
`<name>-<version>`. On the laptop on 2026-11-19 that held for all 24 directories (plus
`vendor`, which is skipped). A name that does not parse is skipped, never guessed at.

Pure but for the directory listing and lstat (inventory) and the walk (SizeCache, in its own
thread). No `lms`, no network. Stdlib only.
"""
from __future__ import annotations

import os
import re
import threading
from collections.abc import Callable, Iterable
from typing import NamedTuple

from igorlm import lmstudio_power

# <name>-<version>: the version is the last dash-separated tail of digits and dots.
_DIR_NAME = re.compile(r"^(?P<name>.+?)-(?P<version>\d+(?:\.\d+)+)$")
# The OS token LM Studio puts after the engine name (llama.cpp-linux-x86_64-<variant>); the
# engine is what comes before it, the architecture is the token after it, the variant the rest.
_OS_TOKENS = frozenset({"linux", "win", "windows", "mac", "macos", "darwin"})
NO_BACKENDS = "LM Studio's runtimes folder could not be read"


class Runtime(NamedTuple):
    """One installed runtime directory.

    Attributes:
        name: LM Studio's runtime name, as backend-preferences-v1.json names it
            (llama.cpp-linux-x86_64-nvidia-cuda12-avx2).
        engine: The engine part of the name (llama.cpp).
        variant: What follows the OS and architecture (nvidia-cuda12-avx2); "" when the name
            carries no OS token.
        version: The version tail (2.73.0).
        path: The directory.
    """
    name: str
    engine: str
    variant: str
    version: str
    path: str

    @property
    def dirname(self) -> str:
        """The directory's own name, <name>-<version>."""
        return f"{self.name}-{self.version}"


class Row(NamedTuple):
    """One runtime with its marks (FR-1) and its size in bytes (None until the cache has it)."""
    runtime: Runtime
    selected: bool = False
    in_use: bool = False
    own_pick: bool = False
    rollback: bool = False
    size: int | None = None


class Inventory(NamedTuple):
    """inventory()'s answer.

    Attributes:
        rows: Every runtime, grouped by name (sorted), newest version first within a name.
        selected: (name, version) LM Studio selected, or None when not known (EC-1).
        selected_installed: Whether the selected runtime's directory exists: None when the
            selection or the folder is not known, False when it was removed (EC-2).
        backends: The runtimes folder ("" when LM Studio's home is not known).
        problem: Why the folder could not be read, else None.
    """
    rows: tuple[Row, ...]
    selected: tuple[str, str] | None
    selected_installed: bool | None
    backends: str
    problem: str | None

    def variants(self) -> list[str]:
        """The distinct runtime names (one per engine variant), in row order."""
        return list(dict.fromkeys(r.runtime.name for r in self.rows))

    def summary(self) -> dict:
        """The plain-data facts the setup checklist reads (setup_check stays pure over it)."""
        sel = self.selected
        return {"selected": {"name": sel[0], "version": sel[1]} if sel else None,
                "selected_installed": self.selected_installed, "count": len(self.rows),
                "installed": [f"{r.runtime.name} {r.runtime.version}" for r in self.rows],
                "variants": len(self.variants()), "problem": self.problem}


# ---- pure ---------------------------------------------------------------------------------------
def parse_name(dirname: object) -> tuple[str, str, str, str] | None:
    """(name, engine, variant, version) of a runtime directory name, or None when it is not
    one (`vendor`, no numeric tail). Pure."""
    if not isinstance(dirname, str):
        return None
    m = _DIR_NAME.fullmatch(dirname)
    if not m:
        return None
    name, version = m.group("name"), m.group("version")
    parts = name.split("-")
    at = next((i for i, p in enumerate(parts) if p in _OS_TOKENS), None)
    if at is None or at == 0:
        return name, name, "", version
    return name, "-".join(parts[:at]), "-".join(parts[at + 2:]), version


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split("."))


def dir_of(path: str | None, backends: str) -> str | None:
    """The runtime directory name `path` lies in (a /proc exe target, " (deleted)" allowed),
    or None when it is not under `backends`. Pure but for realpath."""
    if not path or not lmstudio_power.is_backend_exe(path, backends):
        return None
    if path.endswith(lmstudio_power.DELETED):
        path = path[:-len(lmstudio_power.DELETED)]
    rel = os.path.realpath(path)[len(os.path.join(os.path.realpath(backends), "")):]
    return rel.split(os.sep, 1)[0] or None


def _row(rt: Runtime, selected: tuple[str, str] | None, in_use: set[str], own: str | None,
         rollback: tuple[str, str] | None, sizes: dict[str, int] | None) -> Row:
    key = (rt.name, rt.version)
    return Row(rt, selected=key == selected, in_use=rt.dirname in in_use,
               own_pick=rt.dirname == own, rollback=key == rollback,
               size=(sizes or {}).get(rt.dirname))


# ---- the directory ------------------------------------------------------------------------------
def _inside(path: str, backends: str) -> bool:
    """A symlink's target stays inside the runtimes folder (one out of the tree is skipped)."""
    real, root = os.path.realpath(path), os.path.join(os.path.realpath(backends), "")
    return real.startswith(root) and os.path.isdir(real)


def scan(backends: str) -> list[Runtime]:
    """Every runtime directory in `backends`, unsorted: entries that are not directories,
    symlinks out of the tree and names that do not parse are skipped (T-3).

    Raises:
        OSError: the folder cannot be listed.
    """
    found = []
    with os.scandir(backends) as entries:
        for e in entries:
            parsed = parse_name(e.name)
            if parsed is None:
                continue
            if e.is_symlink():
                if not _inside(e.path, backends):
                    continue
            elif not e.is_dir(follow_symlinks=False):
                continue
            name, engine, variant, version = parsed
            found.append(Runtime(name, engine, variant, version, e.path))
    return found


def _ordered(runtimes: list[Runtime]) -> list[Runtime]:
    """Grouped by name, newest version first within each name."""
    runtimes = sorted(runtimes, key=lambda r: _version_key(r.version), reverse=True)
    return sorted(runtimes, key=lambda r: r.name)


def inventory(home: str | None, selected: tuple[str, str] | None, *,
              engine_exes: Iterable[str] = (), own_pick: str | None = None,
              rollback: tuple[str, str] | None = None,
              sizes: dict[str, int] | None = None) -> Inventory:
    """The installed runtimes with their marks (FR-1). A listdir and lstats only: sizes come
    from a SizeCache answer passed in (NFR-2). Never raises.

    Args:
        home: LM Studio's home; None or "" when not known.
        selected: lmstudio.runtime_selected(home)'s answer.
        engine_exes: /proc/<pid>/exe targets of LM Studio's engine processes.
        own_pick: The llama-server the own vision engine would run (the daemon's picker).
        rollback: (name, version) the management job recorded as the previous selection.
        sizes: SizeCache.sizes()'s answer, or None.
    """
    backends = lmstudio_power.backends_dir(home or "")
    if not backends:
        return Inventory((), selected, None, "", "LM Studio's home is not known")
    try:
        runtimes = _ordered(scan(backends))
    except OSError as e:
        return Inventory((), selected, None, backends, f"{NO_BACKENDS}: {backends} "
                                                       f"({e.strerror or e})")
    in_use = {d for d in (dir_of(x, backends) for x in engine_exes) if d}
    own = dir_of(own_pick, backends)
    rows = tuple(_row(rt, selected, in_use, own, rollback, sizes) for rt in runtimes)
    installed = None if selected is None else any(r.selected for r in rows)
    return Inventory(rows, selected, installed, backends, None)


# ---- sizes (NFR-2) ------------------------------------------------------------------------------
def tree_size(path: str) -> int:
    """Bytes on disk under `path` (regular files, symlinks not followed); unreadable entries
    count as 0."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            total += st.st_size
    return total


class SizeCache:
    """Each runtime directory's size, keyed by the backends folder's mtime (which moves when a
    runtime is added or removed). The first ask after a change starts one background walk and
    answers what it had (None the first time); later asks answer the walk's result.

    Args:
        walk: path -> bytes (default tree_size).
        on_done: called after each walk ends (tests wait on it).
    """

    def __init__(self, walk: Callable[[str], int] = tree_size,
                 on_done: Callable[[], None] | None = None) -> None:
        self._walk = walk
        self._on_done = on_done
        self._lock = threading.Lock()
        self._key: tuple[str, int] | None = None     # what the cached sizes were walked for
        self._sizes: dict[str, int] | None = None
        self._walking: tuple[str, int] | None = None

    def sizes(self, backends: str) -> dict[str, int] | None:
        """{dirname: bytes} for `backends`, possibly from before its latest change, or None
        when no walk has finished yet. Never walks in the caller's thread."""
        try:
            key = (backends, os.stat(backends).st_mtime_ns)
        except OSError:
            return None
        with self._lock:
            if key != self._key and key != self._walking:
                self._walking = key
                threading.Thread(target=self._run, args=(key,), name="runtime-sizes",
                                 daemon=True).start()
            return dict(self._sizes) if self._sizes is not None else None

    def _run(self, key: tuple[str, int]) -> None:
        backends = key[0]
        try:
            sizes = {rt.dirname: self._walk(rt.path) for rt in scan(backends)}
        except Exception:  # noqa: BLE001 - a failed walk must never pin the key as walking
            sizes = {}
        with self._lock:
            if self._walking == key:
                self._key, self._sizes, self._walking = key, sizes, None
        if self._on_done:
            self._on_done()
