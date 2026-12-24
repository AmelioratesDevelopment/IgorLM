"""The first install of a downloaded release, and moving IgorLM's registrations from one root
to another (feature_release_updates FR-14, FR-15; Tasks 3.1 and 3.5).

    adopt(dir)          copy an extracted release into <app>/versions/<v>, build its venv from
                        its requirements.lock, smoke-test it and point `current` at it (the first
                        install: install.sh runs `python3 -m igorlm.release adopt <dir>` and
                        then <app>/current/install.sh)
    rehome(old, new)    take `old`'s Claude Code hooks out of settings.json, then run
                        `new`/install.sh --refresh --force, which takes the units, the
                        igorlmctl link, the desktop entry, the report timer and the install
                        pointer over and registers `new`'s hooks (the one rehome, used both ways:
                        a git checkout to <app>/current, and back)

The migration commands themselves (stop, rehome, start, health, and going back on failure) are
igorlm.release.updater's do_migrate and do_migrate_to_git. Stdlib only: adopt runs on the
system python, before any venv exists and without the release client's cryptography.
"""
from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from igorlm import integration
from igorlm import update_result as ur
from igorlm.hostos import files as hostfiles
from igorlm.release import layout as lo
from igorlm.release import service_ops as so
from igorlm.release import state, tree, venv

Out = Callable[[str], None]
COPY_IGNORE = (tree.VENV_DIR, "__pycache__", "*.pyc", ".git")
ADOPT, MIGRATE = "adopt", "migrate"
SHARED_INSTALLER = ("igorlm", "installer.py")     # the installer both systems share


class MigrateError(Exception):
    """A first install or a rehome that could not be done; `reason` is a short code."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


@dataclass(frozen=True)
class Adopted:
    """What adopt did: `adopted` is False when that version was already installed and current."""

    version: str
    adopted: bool


# ---- adopt ------------------------------------------------------------------------------------
def _refuse_links(source: str) -> None:
    """A release never holds a link (the extractor refuses them); a tree that does is refused
    rather than copied, so nothing outside it is ever pulled into the install."""
    for d, dirs, files in os.walk(source):
        dirs[:] = [n for n in dirs if n not in (tree.VENV_DIR, ".git", "__pycache__")]
        for name in dirs + files:
            if os.path.islink(os.path.join(d, name)):
                raise MigrateError("link", f"{os.path.join(d, name)} is a link; an IgorLM "
                                           "release holds none: extract the zip again")


def _copy_version(source: str, lay: lo.Layout, version: str) -> str:
    """Copy `source` into versions/<version> through staging (a half copy never sits there; the
    staging directory is owner-only while the built-in channel token is made 0600); an earlier
    attempt's directory, never current, is replaced. Returns versions/<version>."""
    vdir = lay.version_dir(version)
    os.makedirs(lay.staging, exist_ok=True)
    os.makedirs(lay.versions, exist_ok=True)
    work = hostfiles.create_temp_dir(lay.staging, prefix=f"adopt-{version}-")
    try:
        copy = os.path.join(work, "tree")
        shutil.copytree(source, copy, symlinks=True, ignore=shutil.ignore_patterns(*COPY_IGNORE))
        tree.secure_embedded_token(copy)         # an unzip tool may have left it 0644 (FR-5)
        if os.path.lexists(vdir):
            if lo.is_link(vdir):
                raise MigrateError("layout", f"{vdir} is a link, not a version directory")
            shutil.rmtree(vdir)
        hostfiles.replace(copy, vdir)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return vdir


def _inside(path: str, root: str) -> bool:
    real, base = os.path.realpath(path), os.path.realpath(root)
    return real == base or real.startswith(base + os.sep)


def _adoptable(source: str, lay: lo.Layout) -> tree.ReleaseInfo:
    """The extracted release's RELEASE.json facts; MigrateError when `source` is not one or
    lies inside the app root."""
    info = tree.read_info(source)
    if info is None:
        raise MigrateError("not-a-release", f"{source} has no readable RELEASE.json: it is not "
                                            "an extracted IgorLM release")
    if _inside(source, lay.root):
        raise MigrateError("inside", f"{source} is inside the app directory {lay.root}; adopt "
                                     "installs from an extracted download outside it")
    return info


def adopt(source: str, lay: lo.Layout, *, base: Sequence[str] | None = None,
          smoke_modules: Sequence[str] = venv.DEFAULT_SMOKE, find_links: str | None = None,
          out: Out = print) -> Adopted:
    """Install the extracted release at `source` as the first version in `lay` (module
    docstring). `source` is only read. A second adopt of the current version is a no-op;
    another version over an installed one is refused ("installed": that is `update`'s job).

    Args:
        source: The extracted release (the folder holding RELEASE.json).
        lay: The app layout.
        base: The interpreter to build the venv from (default: venv.base_interpreter()).
        smoke_modules: What the new venv must import.
        find_links: A local wheel directory instead of PyPI (tests, offline installs).
        out: Receives the progress lines.
    """
    info = _adoptable(source, lay)
    version = info.version
    os.makedirs(lay.root, exist_ok=True)
    for action in lo.repair(lay):
        out(ur.step(f"repair: {action}"))
    current = lo.current_version(lay)
    if current == version and tree.is_complete(lay.version_dir(version)):
        out(ur.step(f"IgorLM {version} is already installed in {lay.root}"))
        return Adopted(version, False)
    if current == version:
        raise MigrateError("incomplete", f"{version} is current in {lay.root} but incomplete "
                                         f"({tree.why_incomplete(lay.version_dir(version))}): run "
                                         "`python3 -m igorlm.release repair`, then this again")
    if current is not None:
        raise MigrateError("installed", f"IgorLM {current} is already installed in {lay.root}; "
                                        f"to get {version}, run `igorlmctl update`")
    _refuse_links(source)
    out(ur.step(f"copying {source} to {lay.version_dir(version)}"))
    vdir = _copy_version(source, lay, version)
    out(ur.step(f"building the venv of {version} from requirements.lock (it downloads the "
                "dependencies from PyPI: a few minutes the first time)"))
    try:
        argv = list(base) if base else venv.base_interpreter(None, info.requires_python)
        venv.build(vdir, argv, find_links=find_links)
        venv.smoke(vdir, smoke_modules)
    except venv.VenvError as e:
        raise MigrateError("venv", f"{version} was copied to {vdir}, but its venv could not be "
                                   f"built: {e}") from e
    lo.switch(lay, version)
    known = state.load(lay.state_file) or state.ReleaseState()
    state.save(lay.state_file, state.record_activation(known, new=version, old=None,
                                                       when=state.now_utc(), how=ADOPT))
    out(ur.step(f"installed IgorLM {version}: {lay.current} -> {vdir}"))
    return Adopted(version, True)


# ---- rehome -----------------------------------------------------------------------------------
def supports_refresh(root: str) -> bool:
    """Whether the installer of the tree at `root` knows --refresh (a checkout from before
    release installs does not, and a rehome onto it would fail only after the services
    stopped). It does when the tree has the installer both systems share
    (igorlm/installer.py, which install.sh and install.cmd only start), or when its
    install.sh is still the whole installer and handles the flag itself."""
    if not os.path.isfile(so.installer_path(root)):
        return False
    if os.path.isfile(os.path.join(root, *SHARED_INSTALLER)):
        return True
    try:
        with open(os.path.join(root, so.INSTALLER), encoding="utf-8", errors="replace") as f:
            return f"{so.REFRESH_FLAG})" in f.read()
    except OSError:
        return False

def user_files(home: str | None = None) -> tuple[str, str]:
    """(settings.json, the backup directory) under `home` (the current HOME by default)."""
    home = home or os.path.expanduser("~")
    return (os.path.join(home, ".claude", "settings.json"),
            os.path.join(home, ".local", "state", "igorlm", "backups"))


def rehome(old_root: str, new_root: str, *, home: str | None = None, out: Out = print,
           env: Mapping[str, str] | None = None) -> None:
    """Move the registrations from `old_root` to `new_root` (module docstring). The services are
    the caller's: stop them before, start them after. MigrateError ("hooks" or "refresh") when a
    step fails; the old root's hooks may then be gone, which the caller's undo (a rehome the
    other way) puts back."""
    settings, backups = user_files(home)
    try:
        lines = integration.retire_root_hooks(old_root, settings, backups)
    except integration.WiringError as e:
        raise MigrateError("hooks", f"the hooks of {old_root} could not be retired: {e}") from e
    for line in lines:
        out(ur.step(line))
    out(ur.step(f"registering {new_root} ({os.path.basename(so.installer_path(new_root))} "
                f"{so.REFRESH_FLAG} {so.FORCE_FLAG})"))
    try:
        so.refresh_tree(new_root, force=True, env=env)
    except so.OpsError as e:
        raise MigrateError("refresh", str(e)) from e
