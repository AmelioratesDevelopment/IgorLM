"""
Where LM Studio is on this machine, and what GPU it has: the Linux-only locator.

feature_lmstudio_model_catalog defines a contract with feature_cross_platform's `hostos` layer
(its table H1-H5). Decision D-C18 moved multi-OS support last, so there is no hostos layer yet.
This module implements those five functions with the contract's exact names, arguments and
return shapes, for Linux only. On any other OS each function that takes `system` (and
process_running, which needs /proc) raises UnsupportedOS with a clear "not supported on this OS
yet". When feature_cross_platform resumes, hostos absorbs this module behind the same
signatures.

  H1 locate_lmstudio(env, system, home) -> {lms, home, api}
  H2 lmstudio_installs(home, system)    -> [{kind, path, argv, cwd}], llmster first
  H3 process_running(exes)              -> bool
  H4 models_dir(home)                   -> LM Studio's downloadsFolder, else <home>/models
  H5 accelerator(env, system, run)      -> {kind, vram_mib, unified_mib, gpu}

feature_lmstudio_setup_assistant adds two more, proposed to the same contract (its amendment
A2), for the setup checklist's new facts:

  H7 cli_on_path(env, system)           -> the `lms` a new terminal would find on PATH, or None
  H8 disk_free_mib(path)                -> free space on `path`'s filesystem in MiB, or None

feature_lmstudio_model_catalog Phase 3 adds H6 (G10, resolved 2026-11-16, "Short hostname"):

  H6 hostname()                         -> socket.gethostname() up to the first "." (the one
                                           source of the catalog identifier's host slug; only
                                           server._catalog_identity() calls it)

Everything here reads files or /proc only, and never runs `lms`. The one command it can run
is H5's read-only `nvidia-smi --query-gpu` (IGORLM_NVIDIA_SMI, else PATH), through the
injected bounded `run`. Stdlib only.
"""
from __future__ import annotations

import os
import platform
import shutil
import socket
from collections.abc import Callable, Iterable, Mapping

from igorlm import lmstudio

SUPPORTED_SYSTEM = "Linux"
DEFAULT_API = "http://127.0.0.1:1234/v1"       # server.LMSTUDIO's default (IGORLM_LMSTUDIO)
# lms's own search order after IGORLM_LMS: the current home, then the older cache home.
_CLI_HOMES = (".lmstudio", os.path.join(".cache", "lm-studio"))
NVIDIA_QUERY = ("--query-gpu=name,memory.total", "--format=csv,noheader,nounits")
NVIDIA_TIMEOUT_S = 5
NVIDIA_ENV = "IGORLM_NVIDIA_SMI"             # server.NVIDIA_SMI's override, honoured here too
MIB = 1024 * 1024
UNKNOWN_ACCELERATOR = {"kind": "unknown", "vram_mib": None, "unified_mib": None, "gpu": None}

Runner = Callable[[list[str], float], tuple[int, str]]


class UnsupportedOS(NotImplementedError):
    """Raised on any OS but Linux: discovery there arrives with feature_cross_platform."""


def _require_linux(system: str | None, what: str) -> None:
    system = system or platform.system()
    if system != SUPPORTED_SYSTEM:
        raise UnsupportedOS(f"{what} is not supported on this OS yet ({system}): IgorLM "
                            f"finds LM Studio on Linux only until cross-platform support lands")


def _is_cli(path: str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def _find_lms(env: Mapping[str, str], user_home: str) -> str | None:
    """IGORLM_LMS when set (authoritative: a missing file means no CLI, never another
    binary in its place), then each CLI home's bin/lms, then PATH."""
    override = env.get("IGORLM_LMS")
    if override:
        return override if _is_cli(override) else None
    for sub in _CLI_HOMES:
        candidate = os.path.join(user_home, sub, "bin", "lms")
        if _is_cli(candidate):
            return candidate
    return shutil.which("lms", path=env.get("PATH") or "")


def locate_lmstudio(env: Mapping[str, str] | None = None, system: str | None = None,
                    home: str | None = None) -> dict[str, str | None]:
    """H1: {"lms": path or None, "home": LM Studio's home, "api": base URL}.

    `home` (the argument) is the user's home directory, default the env's HOME. LM Studio's
    home is IGORLM_LMSTUDIO_HOME, else two levels above `lms`, else ~/.lmstudio. It is
    returned even when there is no CLI: a GUI-only install has a home before `lms bootstrap`.

    Raises:
        UnsupportedOS: on any OS but Linux.
    """
    _require_linux(system, "Locating LM Studio")
    env = os.environ if env is None else env
    user_home = home or env.get("HOME") or os.path.expanduser("~")
    lms = _find_lms(env, user_home)
    lm_home = env.get("IGORLM_LMSTUDIO_HOME") or (
        os.path.dirname(os.path.dirname(lms)) if lms else os.path.join(user_home, ".lmstudio"))
    return {"lms": lms, "home": lm_home, "api": env.get("IGORLM_LMSTUDIO") or DEFAULT_API}


def lmstudio_installs(home: str, system: str | None = None) -> list[dict]:
    """H2: every install LM Studio's `.internal/{llmster,app}-install-location.json` names, as
    {"kind", "path", "argv", "cwd"}, llmster first; a file naming a missing program is
    skipped. Linux has no default location (an AppImage has no fixed path).

    Raises:
        UnsupportedOS: on any OS but Linux.
    """
    _require_linux(system, "Finding LM Studio's installs")
    return lmstudio.installs(home)


def process_running(exes: Iterable[str]) -> bool:
    """H3: True iff one of this user's main processes runs one of `exes` (a /proc scan).

    Raises:
        UnsupportedOS: on any OS but Linux (there is no /proc to scan).
    """
    _require_linux(None, "Checking whether LM Studio runs")
    wanted = [e for e in exes if e]
    return bool(wanted) and bool(lmstudio.scan_pids(wanted))


def hostname() -> str:
    """H6: this machine's short hostname, socket.gethostname() up to the first "." (G10). Its
    one caller is server._catalog_identity(), so every catalog identifier agrees on it."""
    return socket.gethostname().split(".", 1)[0]


def models_dir(home: str) -> str:
    """H4: LM Studio's `settings.json` downloadsFolder when it names an existing directory,
    else <home>/models. LM Studio's own file, the same on every OS."""
    settings = lmstudio.read_json(os.path.join(home, "settings.json"))
    folder = settings.get("downloadsFolder") if isinstance(settings, dict) else None
    if isinstance(folder, str) and os.path.isdir(folder):
        return folder
    return os.path.join(home, "models")


def cli_on_path(env: Mapping[str, str] | None = None, system: str | None = None) -> str | None:
    """H7: the `lms` on the env's PATH, or None. This is PATH alone, what a terminal resolves:
    H1 finds the CLI by its absolute path whether or not it is here. An env without PATH has
    no CLI on it (never the process's own PATH or the current directory).

    Raises:
        UnsupportedOS: on any OS but Linux.
    """
    _require_linux(system, "Looking for lms on PATH")
    env = os.environ if env is None else env
    return shutil.which("lms", path=env.get("PATH") or "")


def disk_free_mib(path: str | None) -> int | None:
    """H8: the free space of the filesystem holding `path`, in whole MiB; None when `path` is
    empty, missing or unreadable (unknown, never "no space"). Portable stdlib, the same on
    every OS."""
    if not path:
        return None
    try:
        return shutil.disk_usage(path).free // MIB
    except OSError:
        return None


def parse_nvidia_smi(text: str) -> dict | None:
    """H5's parser: `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits`
    output -> the accelerator dict of the card with the most memory, or None when no line
    parses (no driver, no device, [N/A])."""
    best: tuple[str, int] | None = None
    for line in text.splitlines():
        name, sep, mem = line.rpartition(",")
        name, mem = name.strip(), mem.strip()
        if not sep or not name or not mem.isdigit():
            continue
        if best is None or int(mem) > best[1]:
            best = (name, int(mem))
    if best is None:
        return None
    return {"kind": "cuda", "vram_mib": best[1], "unified_mib": None, "gpu": best[0]}


def _find_nvidia_smi(env: Mapping[str, str]) -> str | None:
    """IGORLM_NVIDIA_SMI when set (the daemon's own override, server.NVIDIA_SMI: a path, or a
    bare name looked up on PATH as its subprocess call does; a missing tool means none, never
    another one in its place), else nvidia-smi on PATH."""
    override = env.get(NVIDIA_ENV)
    if override and os.sep in override:
        return override if _is_cli(override) else None
    return shutil.which(override or "nvidia-smi", path=env.get("PATH") or "")


def accelerator(env: Mapping[str, str] | None = None, system: str | None = None,
                run: Runner | None = None) -> dict:
    """H5: {"kind": "cuda" | "unknown", "vram_mib", "unified_mib", "gpu"} from nvidia-smi
    (IGORLM_NVIDIA_SMI, else PATH), run through `run(argv, timeout) -> (rc, output)` (default
    lmstudio.run_cmd, which is bounded and never raises). No nvidia-smi, a failed run or
    unparsable output is "unknown": nothing proves this machine has no GPU.

    Raises:
        UnsupportedOS: on any OS but Linux.
    """
    _require_linux(system, "Reading this machine's GPU")
    exe, rc, out = nvidia_smi_query(os.environ if env is None else env, run)
    parsed = parse_nvidia_smi(out) if exe is not None and rc == 0 else None
    return parsed or dict(UNKNOWN_ACCELERATOR)


def nvidia_smi_query(env: Mapping[str, str],
                     run: Runner | None = None) -> tuple[str | None, int, str]:
    """H5's read-only query, raw: (the nvidia-smi found, its exit code, its output). (None, 127,
    "") when no nvidia-smi is found (IGORLM_NVIDIA_SMI, else PATH). `run` is as accelerator()'s
    (default lmstudio.run_cmd: bounded, never raises). The installer words its card line from
    the raw facts (feature_vram_tiers FR-15, EC-12)."""
    exe = _find_nvidia_smi(env)
    if exe is None:
        return None, 127, ""
    rc, out = (run or lmstudio.run_cmd)([exe, *NVIDIA_QUERY], NVIDIA_TIMEOUT_S)
    return exe, rc, out
