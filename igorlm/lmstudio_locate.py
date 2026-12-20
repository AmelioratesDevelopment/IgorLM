"""
Where LM Studio is on this machine, and what GPU it has: the locator, on Linux and Windows.

feature_lmstudio_model_catalog defines the locator contract (its table H1-H5), and this module
implements it with the contract's exact names, arguments and return shapes. LM Studio keeps the
same files in the same layout on both systems (its home, `.internal/*-install-location.json`,
`settings.json`), so one implementation serves both. What differs is a small table of names
per system (RULES: what the CLI's file is called and what a terminal appends to a command
name), chosen by `system`, which every function takes so that either system's rules are tested
on the other. Process facts come from igorlm.hostos.procs. On any other OS (macOS) each
function that takes `system`, and process_running, raises UnsupportedOS with a clear "not
supported on this OS yet".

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

Everything here reads files and process facts only, and never runs `lms`. The one command it
can run is H5's read-only `nvidia-smi --query-gpu` (IGORLM_NVIDIA_SMI, else PATH), through the
injected bounded `run`. Stdlib only.
"""
from __future__ import annotations

import os
import platform
import shutil
import socket
from collections.abc import Callable, Iterable, Mapping
from typing import NamedTuple

from igorlm import lmstudio

DEFAULT_API = "http://127.0.0.1:1234/v1"       # server.LMSTUDIO's default (IGORLM_LMSTUDIO)
# lms's own search order after IGORLM_LMS: the current home, then the older cache home.
_CLI_HOMES = (".lmstudio", os.path.join(".cache", "lm-studio"))
NVIDIA_QUERY = ("--query-gpu=name,memory.total", "--format=csv,noheader,nounits")
NVIDIA_TIMEOUT_S = 5
NVIDIA_ENV = "IGORLM_NVIDIA_SMI"             # server.NVIDIA_SMI's override, honoured here too
MIB = 1024 * 1024
UNKNOWN_ACCELERATOR = {"kind": "unknown", "vram_mib": None, "unified_mib": None, "gpu": None}

CLI_COMMAND = "lms"                          # what a user types in a terminal

Runner = Callable[[list[str], float], tuple[int, str]]


class Rules(NamedTuple):
    """What differs between the systems IgorLM finds LM Studio on: names only.

    Attributes:
        cli: the CLI's file name in <LM Studio's home>/bin.
        extensions: what a terminal appends to a command name when it looks on PATH, in its
            order ("" is the bare name). On Windows the env's PATHEXT replaces it when set.
    """
    cli: str
    extensions: tuple[str, ...]


# Windows, measured 2026-12-19 on a Windows 11 machine with LM Studio 0.3.39: the CLI is
# %USERPROFILE%\.lmstudio\bin\lms.exe, and .internal\app-install-location.json names the app
# (C:\Program Files\LM Studio\LM Studio.exe) with the same keys as on Linux.
RULES: Mapping[str, Rules] = {
    "Linux": Rules("lms", ("",)),
    "Windows": Rules("lms.exe", (".com", ".exe", ".bat", ".cmd")),
}
SUPPORTED_SYSTEMS = tuple(RULES)


class UnsupportedOS(NotImplementedError):
    """Raised on an OS that has no row in RULES (macOS today)."""


def _rules(system: str | None, what: str) -> Rules:
    """`system`'s rules (default: this machine's).

    Raises:
        UnsupportedOS: on any OS but Linux and Windows.
    """
    system = system or platform.system()
    rules = RULES.get(system)
    if rules is None:
        raise UnsupportedOS(f"{what} is not supported on this OS yet ({system}): IgorLM "
                            f"finds LM Studio on {' and '.join(SUPPORTED_SYSTEMS)} only")
    return rules


def _is_cli(path: str) -> bool:
    """An existing file this user may run (the exec bit; on Windows every file passes it)."""
    return os.path.isfile(path) and os.access(path, os.X_OK)


def _on_path(env: Mapping[str, str], rules: Rules) -> str | None:
    """The `lms` a terminal finds on the env's PATH, or None: each folder in order, the
    command's name with each extension the system appends. PATH alone: an empty entry is
    skipped, so the current directory never counts."""
    extensions = rules.extensions
    if extensions != ("",) and env.get("PATHEXT"):
        extensions = tuple(e.lower() for e in env["PATHEXT"].split(os.pathsep) if e)
    for folder in (env.get("PATH") or "").split(os.pathsep):
        for ext in extensions if folder else ():
            candidate = os.path.join(folder, CLI_COMMAND + ext)
            if _is_cli(candidate):
                return candidate
    return None


def _find_lms(env: Mapping[str, str], user_home: str, rules: Rules) -> str | None:
    """IGORLM_LMS when set (authoritative: a missing file means no CLI, never another
    binary in its place), then each CLI home's bin/<cli>, then PATH."""
    override = env.get("IGORLM_LMS")
    if override:
        return override if _is_cli(override) else None
    for sub in _CLI_HOMES:
        candidate = os.path.join(user_home, sub, "bin", rules.cli)
        if _is_cli(candidate):
            return candidate
    return _on_path(env, rules)


def locate_lmstudio(env: Mapping[str, str] | None = None, system: str | None = None,
                    home: str | None = None) -> dict[str, str | None]:
    """H1: {"lms": path or None, "home": LM Studio's home, "api": base URL}.

    `home` (the argument) is the user's home directory, default the env's HOME, else its
    USERPROFILE (what Windows sets). LM Studio's home is IGORLM_LMSTUDIO_HOME, else two
    levels above `lms`, else ~/.lmstudio. It is returned even when there is no CLI: a
    GUI-only install has a home before `lms bootstrap`.

    Raises:
        UnsupportedOS: on any OS but Linux and Windows.
    """
    rules = _rules(system, "Locating LM Studio")
    env = os.environ if env is None else env
    user_home = home or env.get("HOME") or env.get("USERPROFILE") or os.path.expanduser("~")
    lms = _find_lms(env, user_home, rules)
    lm_home = env.get("IGORLM_LMSTUDIO_HOME") or (
        os.path.dirname(os.path.dirname(lms)) if lms else os.path.join(user_home, ".lmstudio"))
    return {"lms": lms, "home": lm_home, "api": env.get("IGORLM_LMSTUDIO") or DEFAULT_API}


def lmstudio_installs(home: str, system: str | None = None) -> list[dict]:
    """H2: every install LM Studio's `.internal/{llmster,app}-install-location.json` names, as
    {"kind", "path", "argv", "cwd"}, llmster first; a file naming a missing program is
    skipped. Those files are the one source on both systems: no default location is
    searched (an AppImage has no fixed path, and a Windows install is per user or for
    every user), so an LM Studio that was installed and never opened is not found yet.

    Raises:
        UnsupportedOS: on any OS but Linux and Windows.
    """
    _rules(system, "Finding LM Studio's installs")
    return lmstudio.installs(home)


def process_running(exes: Iterable[str]) -> bool:
    """H3: True iff one of this user's main processes runs one of `exes` (a scan of the
    machine's processes, igorlm.hostos.procs).

    Raises:
        UnsupportedOS: on any OS but Linux and Windows.
    """
    _rules(None, "Checking whether LM Studio runs")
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
        UnsupportedOS: on any OS but Linux and Windows.
    """
    rules = _rules(system, "Looking for lms on PATH")
    return _on_path(os.environ if env is None else env, rules)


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
    if override and os.path.dirname(override):
        return override if _is_cli(override) else None
    return shutil.which(override or "nvidia-smi", path=env.get("PATH") or "")


def accelerator(env: Mapping[str, str] | None = None, system: str | None = None,
                run: Runner | None = None) -> dict:
    """H5: {"kind": "cuda" | "unknown", "vram_mib", "unified_mib", "gpu"} from nvidia-smi
    (IGORLM_NVIDIA_SMI, else PATH), run through `run(argv, timeout) -> (rc, output)` (default
    lmstudio.run_cmd, which is bounded and never raises). No nvidia-smi, a failed run or
    unparsable output is "unknown": nothing proves this machine has no GPU.

    Raises:
        UnsupportedOS: on any OS but Linux and Windows.
    """
    _rules(system, "Reading this machine's GPU")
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
