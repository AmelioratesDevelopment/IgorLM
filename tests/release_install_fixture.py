"""Shared fixtures for the suites that run the REAL installer (feature_release_updates Tasks
3.1, 3.5; not a suite), on Linux and on Windows.

The installer is igorlm/installer.py, one program for both systems; a tree's install.sh (on
Windows the install.cmd beside it) only starts it. Every helper here takes the path of an
install.sh, as the suites always named the installer, and starts what starts it on this
system (installer_argv).

Nothing here is a test double of production code:

  * a release tree is a real copy of this work tree's runtime files (the paths
    tools/release/include.txt ships), with a real RELEASE.json; its `.venv` is a link to the
    real venv the suite runs in (building a fresh one from PyPI per test would take minutes and
    need the network; Task 1.7's proof builds one from the lock);
  * `real_release_zip` is a release archive of those same files (offline: an empty lock);
  * `run_installer` runs the real installer with a scratch home, IGORLM_SKIP_SERVICES=1 (no
    call that changes a service: nothing is enabled, started or restarted, and on Windows no
    scheduled task is registered) and a PATH of the system directories only, so the operator's
    own `claude`, `uv` and LM Studio are never reached. It is NOT sealed: that PATH holds the
    service manager's tool, so step 1 still asks this machine whether a user session exists.
    That only reads, but the output then depends on the machine;
  * `run_sealed_installer` is the sealed run (bug_install_check_reads_live_host): the same
    switches, a PATH that holds only what starts the installer (on Linux a directory of
    symlinks to named real tools; on Windows the folder of the Python interpreter), so no
    systemctl or schtasks, claude, lms, uv or nvidia-smi; scratch XDG directories and temp
    directory, a fixed locale and no other variable of the caller. It reaches no service and
    reads nothing of the real home.

Every environment made here also points the balancer's and LM Studio's addresses at closed
ports and the `lms` and `nvidia-smi` programs at paths that do not exist, and on Windows names
the three units `IgorLM-test-...` (a scheduled task's name is the user's whatever the home, so
the real ones must never be the ones asked about).

Never run the installer here without --check or --refresh: a full run starts and restarts the
user's real units, whatever HOME says. The one exception is run_sealed_installer with
--claude-only, which skips the steps that do (2-8b) and has no service manager to call.
"""
from __future__ import annotations

import functools
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
from collections.abc import Mapping

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from igorlm.gates import launch as gate_launch  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402
from igorlm.hostos import links as hostlinks  # noqa: E402
from tools.release.archive import EXEC_MODE, FILE_MODE, TreeFile, zip_bytes  # noqa: E402
LINUX_PATH = "/usr/local/bin:/usr/bin:/bin:/usr/local/sbin:/usr/sbin:/sbin"
# Every hook an install registers. register_hooks() below writes an OLDER install's file (no
# PowerShell gate, which came with Windows support), so the suites that start from it also
# show that a refresh or a migration adds the row an older install lacks.
HOOK_GATES = ("read_gate.sh", "bash_gate.py", "powershell_gate.py", "clew_gate.py",
              "subagent_brief.py")
# What a Windows child needs of the caller's environment to start at all (the system's own
# folders, the command interpreter, where programs are installed); nothing of the user's.
WINDOWS_KEEP = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "SYSTEMDRIVE", "PROGRAMFILES",
                "PROGRAMFILES(X86)", "PROGRAMW6432", "PROGRAMDATA", "COMMONPROGRAMFILES",
                "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS", "USERNAME",
                "USERDOMAIN", "COMPUTERNAME")


def base_python_dir() -> str:
    """The folder of the interpreter this one was made from (itself, outside a venv): where
    `python` is found by a child that must not see the suite's own venv."""
    return os.path.dirname(getattr(sys, "_base_executable", None) or sys.executable)


def system_path() -> str:
    """A PATH of the system's own directories only: no `claude`, no `uv`, no LM Studio. On
    Windows it also holds the folder of the Python the installer's launcher starts."""
    if not WINDOWS:
        return LINUX_PATH
    root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
    return os.pathsep.join((base_python_dir(), os.path.join(root, "System32"), root))


SYSTEM_PATH = system_path()


def closed_url() -> str:
    """http://127.0.0.1:<a port nothing listens on>."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


def installer_argv(script: str) -> list[str]:
    """The argument vector that starts the installer whose install.sh is `script` on this
    system (the script itself; on Windows the install.cmd beside it)."""
    argv = launchers.script_argv(script)
    assert argv, f"nothing starts {script} on this system"
    return argv


def shipped_paths() -> list[str]:
    """The top-level paths a release ships (include.txt lines without a leading "-")."""
    with open(os.path.join(ROOT, "tools", "release", "include.txt"), encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    return [ln.rstrip("/") for ln in lines if not ln.startswith("-")]


def copy_runtime(dest: str) -> None:
    """This work tree's shipped files into `dest` (no __pycache__, no .venv)."""
    os.makedirs(dest, exist_ok=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".venv")
    for name in shipped_paths():
        src = os.path.join(ROOT, name)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(dest, name), ignore=ignore, symlinks=True)
        elif os.path.isfile(src):
            shutil.copy2(src, os.path.join(dest, name))


def release_json(version: str, *, state_schema: int = 1, url: str = "https://git.example/o/r",
                 source: str = "forgejo") -> str:
    """RELEASE.json as tools/release/release.py writes it."""
    doc = {"schema": 1, "product": "igorlm", "version": version, "commit": "0" * 40,
           "built_at": "2026-11-23T12:00:00Z", "state_schema": state_schema,
           "requires_python": "3.11", "lock_sha256": "0" * 64, "channel": "pilot",
           "channel_source": source, "channel_url": url}
    return json.dumps(doc, indent=2, sort_keys=True) + "\n"


def _shipped_files() -> list[str]:
    """Absolute paths of every shipped file in this work tree (no caches, no venv)."""
    found = []
    for name in shipped_paths():
        src = os.path.join(ROOT, name)
        if os.path.isfile(src):
            found.append(src)
            continue
        for d, dirs, files in os.walk(src):
            dirs[:] = [n for n in dirs if n not in ("__pycache__", ".venv")]
            found += [os.path.join(d, f) for f in files if not f.endswith(".pyc")]
    return found


@functools.lru_cache(maxsize=1)
def _runtime_files() -> tuple[tuple[str, TreeFile], ...]:
    """This work tree's shipped files (path, TreeFile), read once per suite."""
    out = []
    for path in _shipped_files():
        with open(path, "rb") as f:
            data = f.read()
        mode = EXEC_MODE if os.access(path, os.X_OK) else FILE_MODE
        out.append((os.path.relpath(path, ROOT).replace(os.sep, "/"), TreeFile(mode, data)))
    return tuple(out)


def real_release_zip(version: str, *, state_schema: int = 1, url: str = "https://git.example/o/r",
                     source: str = "forgejo", extra: Mapping[str, bytes] | None = None) -> bytes:
    """A release archive of THIS work tree's runtime files (the real install.sh) with a
    RELEASE.json and an empty requirements.lock: its venv builds offline but holds no mcp or
    uvicorn (the real `install.sh --refresh` needs them importable: see the update suite).
    `extra` adds files (path -> bytes), e.g. the built-in channel token."""
    files = dict(_runtime_files())
    files["RELEASE.json"] = TreeFile(FILE_MODE, release_json(
        version, state_schema=state_schema, url=url, source=source).encode())
    files["requirements.lock"] = TreeFile(
        FILE_MODE, b"# empty: the test venv needs nothing from PyPI\n")
    for name, data in (extra or {}).items():
        files[name] = TreeFile(FILE_MODE, data)
    return zip_bytes(files, f"igorlm-{version}")


def release_tree(dest: str, version: str) -> str:
    """A real release tree at `dest`: the runtime copy, RELEASE.json, a venv link. Returns dest."""
    copy_runtime(dest)
    with open(os.path.join(dest, "RELEASE.json"), "w", encoding="utf-8") as f:
        f.write(release_json(version))
    hostlinks.directory(sys.prefix, os.path.join(dest, ".venv"))
    return dest


def release_app(app: str, version: str) -> str:
    """<app>/versions/<version> (release_tree) and <app>/current -> it; returns <app>/current."""
    vdir = release_tree(os.path.join(app, "versions", version), version)
    if WINDOWS:            # a junction, as igorlm/release/layout.py makes `current` there
        hostlinks.directory(vdir, os.path.join(app, "current"))
    else:
        os.symlink(os.path.join("versions", version), os.path.join(app, "current"))
    return os.path.join(app, "current")


def home_vars(home: str) -> dict[str, str]:
    """The variables that name `home` as the home directory, on either system (on Windows
    also the application-data folders, inside it)."""
    env = {"HOME": home}
    if WINDOWS:
        env.update(USERPROFILE=home, APPDATA=os.path.join(home, "AppData", "Roaming"),
                   LOCALAPPDATA=os.path.join(home, "AppData", "Local"))
    return env


def safe_vars(home: str) -> dict[str, str]:
    """What keeps an installer run away from this machine's own IgorLM and LM Studio: no
    service changes, no closing summary, the report timer decided by the test and not by the
    desktop it runs on, `lms` and `nvidia-smi` at paths that do not exist, LM Studio's own installer
    never offered or run, the user's PATH never added to, the balancer's and LM Studio's addresses on closed ports, nothing opened, and on Windows units (scheduled
    tasks) that are nobody's. A test that needs one of them real passes it itself."""
    env = {"IGORLM_SKIP_SERVICES": "1", "IGORLM_SKIP_SETUP_SUMMARY": "1",
           "IGORLM_REPORT_TIMER": "on", "IGORLM_NO_OPEN": "1",
           "IGORLM_NVIDIA_SMI": os.path.join(home, "no-nvidia-smi", "nvidia-smi"),
           "IGORLM_LMS": os.path.join(home, "no-lmstudio", "lms"),
           "IGORLM_LMSTUDIO_HEADLESS": "no", "IGORLM_ADD_TO_PATH": "no",
           "IGORLM_INSTALL_LMSTUDIO": closed_url(), "IGORLM_INSTALL_BALANCER": closed_url()}
    if WINDOWS:
        tag = f"IgorLM-test-p{os.getpid()}-{secrets.token_hex(3)}"
        env.update(IGORLM_DAEMON_UNIT=f"{tag}-daemon.service",
                   IGORLM_BALANCER_UNIT=f"{tag}-balancer.service",
                   IGORLM_REPORT_UNIT=f"{tag}-report.timer",
                   IGORLM_SERVICE_DIR=os.path.join(home, "services"),
                   IGORLM_PATH_KEY=rf"Software\{tag}\Environment")
    return env


def installer_env(home: str, **extra: str) -> dict[str, str]:
    """The installer's environment: a scratch home, safe_vars(), the system PATH, and no
    nvidia-smi, so step 4's card line never depends on this host's GPU (feature_vram_tiers
    FR-15)."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("IGORLM_", "VIRTUAL_ENV", "PYTHON"))}
    env.update(home_vars(home), PATH=SYSTEM_PATH,
               XDG_CONFIG_HOME=os.path.join(home, ".config"))
    env.update(safe_vars(home))
    env.update(extra)
    return env


def run_installer(script: str, home: str, *flags: str, **extra: str) -> subprocess.CompletedProcess:
    """`script` (an install.sh path) with `flags`; only --check and --refresh are allowed."""
    assert flags and flags[0] in ("--check", "--refresh"), "only dry runs and refreshes here"
    return subprocess.run([*installer_argv(script), *flags], capture_output=True, text=True,
                          encoding="utf-8", timeout=300, env=installer_env(home, **extra),
                          stdin=subprocess.DEVNULL)


# ---- the sealed run (bug_install_check_reads_live_host) --------------------------------------
# Real tools only, by symlink (tests/test_ctl_link.py's pattern, built here once). A sealed run
# can reach nothing a tool-less machine does not have: its PATH holds no way to ask the
# service manager, Claude Code or LM Studio, and its home, XDG directories and temp directory
# are all in the test's scratch directory.
CLAUDE_ONLY_TOOLS = ("python3", "dirname", "readlink")     # what install.sh itself calls
FULL_CHECK_TOOLS = CLAUDE_ONLY_TOOLS       # the installer's steps are Python: no other tool
NEVER_SEALED = ("systemctl", "schtasks", "curl", "claude", "lms", "uv", "nvidia-smi", "jq")
SEALED_XDG = {"XDG_RUNTIME_DIR": "xdg-runtime", "XDG_STATE_HOME": "xdg-state",
              "XDG_DATA_HOME": "xdg-data", "XDG_CACHE_HOME": "xdg-cache", "TMPDIR": "tmp"}


def tools_path(dest: str, tools: tuple[str, ...]) -> str:
    """A sealed PATH. On Linux: `dest` as a directory holding one symlink per name in
    `tools`, each to the real tool of this machine, and nothing else; python3 is the system
    interpreter (the one the installer's prerequisites are about), whatever interpreter runs
    the suite. On Windows, where install.cmd calls nothing but `python`: the folder of the
    Python interpreter, which holds no other tool."""
    if WINDOWS:
        return base_python_dir()
    os.makedirs(dest, exist_ok=True)
    for tool in tools:
        assert tool not in NEVER_SEALED, f"{tool} is never linked into a sealed PATH"
        found = shutil.which(tool, path="/usr/bin:/bin") or shutil.which(tool)
        assert found, f"{tool} is not installed (the sealed installer runs need it)"
        if not os.path.lexists(os.path.join(dest, tool)):
            os.symlink(found, os.path.join(dest, tool))
    return dest


def sealed_env(scratch: str, home: str, tools: tuple[str, ...]) -> dict[str, str]:
    """installer_env's own settings for `home`, sealed: PATH is tools_path(<scratch>/bin, tools)
    alone; every XDG directory and the temp directory is a fresh directory under `scratch`
    (never under `home`, so a test can compare the home before and after; on Windows the
    application-data folders too); the locale is fixed; and no other variable of the caller
    is passed on (no session bus, no display, no product variable; on Windows only
    WINDOWS_KEEP, without which no program starts), so the run does not depend on the shell
    the suite was started from."""
    path = tools_path(os.path.join(scratch, "bin"), tools)
    for never in NEVER_SEALED:
        assert shutil.which(never, path=path) is None, f"{never} is on the sealed PATH"
    env = {k: v for k, v in installer_env(home, PATH=path).items()
           if k in ("HOME", "USERPROFILE", "PATH", "XDG_CONFIG_HOME") or k.startswith("IGORLM_")
           or (WINDOWS and k.upper() in WINDOWS_KEEP)}
    env["LC_ALL"] = "C.UTF-8"
    for name, sub in SEALED_XDG.items():
        env[name] = os.path.join(scratch, sub)
        os.makedirs(env[name], mode=0o700, exist_ok=True)
    if WINDOWS:
        env["TEMP"] = env["TMP"] = env["TMPDIR"]
        for name, sub in (("APPDATA", "appdata"), ("LOCALAPPDATA", "localappdata")):
            env[name] = os.path.join(scratch, sub)
            os.makedirs(env[name], exist_ok=True)
    return env


def run_sealed_installer(script: str, scratch: str, home: str, *flags: str,
                         tools: tuple[str, ...] = FULL_CHECK_TOOLS
                         ) -> subprocess.CompletedProcess:
    """`script` (an install.sh path) with `flags` in sealed_env. A dry run (--check) may be the
    full path. A real run is allowed only with --claude-only: that flag skips steps 2-8b, and
    steps 6-7 are the ones that enable and restart the user's units whatever HOME says. The
    sealed PATH (no service manager's tool) is the second, independent guard."""
    assert flags and (flags[0] == "--check" or "--claude-only" in flags), \
        "a sealed run is --check, or a real run with --claude-only"
    assert "--refresh" not in flags, "refreshes go through run_installer"
    return subprocess.run([*installer_argv(script), *flags], capture_output=True, text=True,
                          encoding="utf-8", timeout=300,
                          env=sealed_env(scratch, home, tools), stdin=subprocess.DEVNULL)


def settings_hooks(home: str) -> list[str]:
    """What every hook in <home>/.claude/settings.json starts, one text each: its command and,
    where a hook is registered as a program and its arguments (Windows), those after it."""
    try:
        with open(os.path.join(home, ".claude", "settings.json"), encoding="utf-8") as f:
            doc = json.load(f)
    except FileNotFoundError:
        return []
    return [" ".join([h.get("command", ""), *h.get("args", [])])
            for groups in doc.get("hooks", {}).values()
            for g in groups for h in g.get("hooks", [])]


def register_hooks(home: str, root: str, other: dict | None = None) -> dict:
    """A settings.json holding the four IgorLM hooks an install made before the PowerShell
    gate registered for `root`, plus `other` keys and a foreign hook; returns the document
    written. Each hook is spelled as an install registers it on this system
    (igorlm/gates/launch.py: on Linux the script's own path, as lib/hooks.sh wrote it; on
    Windows `python` and the script as its argument), so `root`'s hooks are ones the product
    recognises as `root`'s here."""
    def entry(gate: str, timeout: int) -> dict:
        return {"type": "command", **gate_launch.settings_fields(gate, root),
                "timeout": timeout, "statusMessage": "igorlm"}

    pre = [{"matcher": m, "hooks": [entry(g, 10)]}
           for m, g in (("Read", "read"), ("Bash", "bash"),
                        ("mcp__(plugin_clew_)?clew__dossier", "clew"))]
    pre.append({"matcher": "Bash", "hooks": [{"type": "command", "command": "/opt/other/hook.sh",
                                              "timeout": 5}]})
    sub = [{"hooks": [entry("subagent", 5)]}]
    doc = {"model": "opus", **(other or {}), "hooks": {"PreToolUse": pre, "SubagentStart": sub}}
    os.makedirs(os.path.join(home, ".claude"), exist_ok=True)
    with open(os.path.join(home, ".claude", "settings.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return doc
