"""Each version's own venv, built before anything is stopped, and its import smoke
(feature_release_updates FR-7, D-A7; Task 2.6, register row 2.6).

    base interpreter   the running venv's pyvenv.cfg (`executable`, else `home`), else a
                       python3 / python on PATH (py -3 on Windows), that meets requires_python
    build              <base> -m venv <version>/.venv, then, when requirements.lock lists
                       anything, <venv> -m pip install --require-hashes --no-deps -r the lock
    smoke              <venv python> -I, cwd outside the tree, imports the named modules from
                       the NEW tree (its root first on sys.path)

A second venv under versions/<new>/ does not disturb the running one, and on Windows the
side-by-side layout never overwrites an in-use python.exe or .pyd. `find_links` installs from a
local wheel directory with no index (tests; a later offline wheelhouse, Q-4). uv is not used yet:
the pip path is the one spike 0.2 checks on Windows. Stdlib only.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Sequence

from igorlm.release import manifest as mf
from igorlm.release import tree
from igorlm.release.channel import without_secrets

BUILD_TIMEOUT_S = 1800.0
PROBE_TIMEOUT_S = 30.0
DEFAULT_SMOKE = ("mcp", "uvicorn", "cryptography", "igorlm.release.verify")
LOCK_FILE = "requirements.lock"
OUTPUT_TAIL = 2000                      # characters of a failing command's output kept
_CLEAN_ENV = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV")


class VenvError(Exception):
    """The venv could not be built or failed its smoke. `reason`: python, venv, pip, smoke."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


def venv_python(version_dir: str) -> str:
    """The interpreter of `version_dir`'s venv."""
    return tree.venv_python(version_dir)


def _env() -> dict[str, str]:
    return {k: v for k, v in without_secrets(os.environ).items() if k not in _CLEAN_ENV}


def _run(argv: Sequence[str], timeout: float,
         cwd: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout,
                          env=_env(), cwd=cwd, stdin=subprocess.DEVNULL, check=False)


def _tail(p: subprocess.CompletedProcess) -> str:
    return ((p.stdout or "") + (p.stderr or "")).strip()[-OUTPUT_TAIL:]


def _python_version(argv: Sequence[str]) -> tuple[int, int] | None:
    """(major, minor) of the interpreter `argv`, or None when it cannot run."""
    try:
        p = _run([*argv, "-c", "import sys; print('%d %d' % sys.version_info[:2])"],
                 PROBE_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        major, minor = (int(x) for x in p.stdout.split())
    except ValueError:
        return None
    return (major, minor) if p.returncode == 0 else None


def _from_pyvenv_cfg(current_root: str | None) -> list[str] | None:
    if not current_root:
        return None
    cfg: dict[str, str] = {}
    try:
        with open(os.path.join(current_root, tree.VENV_DIR, "pyvenv.cfg"), encoding="utf-8") as f:
            for line in f:
                key, sep, value = line.partition("=")
                if sep:
                    cfg[key.strip().lower()] = value.strip()
    except OSError:
        return None
    if cfg.get("executable") and os.path.isfile(cfg["executable"]):
        return [cfg["executable"]]
    home = cfg.get("home")
    for name in ("python3", "python", "python.exe"):
        if home and os.path.isfile(os.path.join(home, name)):
            return [os.path.join(home, name)]
    return None


def _path_candidates() -> list[list[str]]:
    found = []
    if sys.platform.startswith("win") and shutil.which("py"):
        found.append([shutil.which("py") or "py", "-3"])
    for name in ("python3", "python"):
        path = shutil.which(name)
        if path:
            found.append([path])
    return found


def base_interpreter(current_root: str | None, requires: str, *,
                     path_candidates: Iterable[Sequence[str]] | None = None) -> list[str]:
    """The interpreter to build the new venv from: the running venv's base when it meets
    `requires` ("3.11" = 3.11 or newer), else the first PATH candidate that does. VenvError
    ("python") when none does."""
    candidates: list[list[str]] = []
    first = _from_pyvenv_cfg(current_root)
    if first:
        candidates.append(first)
    pool = _path_candidates() if path_candidates is None else path_candidates
    candidates += [list(c) for c in pool]
    seen: list[str] = []
    for argv in candidates:
        got = _python_version(argv)
        if got is not None and mf.python_ok(requires, got):
            return argv
        seen.append(" ".join(argv) + (f" ({got[0]}.{got[1]})" if got else " (does not run)"))
    tried = "; tried " + ", ".join(seen) if seen else ""
    raise VenvError("python", f"install Python {requires} or newer{tried}")


def lock_has_requirements(text: str) -> bool:
    """Whether a requirements lock names anything (not only comments and blank lines)."""
    for line in text.splitlines():
        s = line.strip()
        if s and not s.startswith("#") and not s.startswith("--hash"):
            return True
    return False


def _read_lock(version_dir: str) -> str:
    path = os.path.join(version_dir, LOCK_FILE)
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeDecodeError) as e:
        raise VenvError("pip", f"cannot read {path}: {e}") from e


def _pip_argv(python: str, lock: str, find_links: str | None) -> list[str]:
    argv = [python, "-m", "pip", "install", "--require-hashes", "--no-deps",
            "--disable-pip-version-check", "--no-input", "-r", lock]
    if find_links:
        argv += ["--no-index", "--find-links", find_links]
    return argv


def build(version_dir: str, base: Sequence[str], *, find_links: str | None = None,
          timeout: float = BUILD_TIMEOUT_S) -> str:
    """Build `version_dir`/.venv from `base` and the tree's requirements.lock (a partial venv
    from an earlier attempt is replaced). Returns the venv's interpreter; VenvError on failure."""
    target = os.path.join(version_dir, tree.VENV_DIR)
    if os.path.lexists(target):
        shutil.rmtree(target)
    lock_text = _read_lock(version_dir)
    needs_pip = lock_has_requirements(lock_text)
    argv = [*base, "-m", "venv", *([] if needs_pip else ["--without-pip"]), target]
    try:
        p = _run(argv, timeout)
        if p.returncode != 0:
            raise VenvError("venv", f"python -m venv failed (exit {p.returncode}): {_tail(p)}")
        python = venv_python(version_dir)
        if needs_pip:
            p = _run(_pip_argv(python, os.path.join(version_dir, LOCK_FILE), find_links), timeout)
            if p.returncode != 0:
                raise VenvError("pip", f"pip install --require-hashes failed (exit "
                                       f"{p.returncode}): {_tail(p)}")
    except subprocess.TimeoutExpired as e:
        raise VenvError("venv", f"building the venv took longer than {timeout:g} s") from e
    except OSError as e:
        raise VenvError("venv", f"cannot run {argv[0]}: {e.strerror or e}") from e
    return python


def smoke(version_dir: str, modules: Iterable[str], *, timeout: float = 120.0) -> None:
    """Import `modules` with the new venv's interpreter, from the new tree, isolated (-I) and
    from a directory outside the tree; VenvError ("smoke") naming the failure."""
    names = list(modules)
    code = ("import importlib, sys\n"
            f"sys.path.insert(0, {os.path.abspath(version_dir)!r})\n"
            f"for name in {names!r}:\n"
            "    importlib.import_module(name)\n")
    with tempfile.TemporaryDirectory() as outside:
        try:
            p = _run([venv_python(version_dir), "-I", "-c", code], timeout, cwd=outside)
        except subprocess.TimeoutExpired as e:
            raise VenvError("smoke", f"the import smoke took longer than {timeout:g} s") from e
        except OSError as e:
            raise VenvError("smoke", f"cannot run the new venv's python: {e.strerror or e}") from e
    if p.returncode != 0:
        raise VenvError("smoke", f"the new version failed its import smoke ({', '.join(names)}): "
                                 f"{_tail(p)}")
