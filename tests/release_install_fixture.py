"""Shared fixtures for the Phase 3 suites that run the REAL installer (feature_release_updates
Tasks 3.1, 3.5; not a suite).

Nothing here is a test double of production code:

  * a release tree is a real copy of this work tree's runtime files (the paths
    tools/release/include.txt ships), with a real RELEASE.json; its `.venv` is a symlink to the
    real venv the suite runs in (building a fresh one from PyPI per test would take minutes and
    need the network; Task 1.7's proof builds one from the lock);
  * `real_release_zip` is a release archive of those same files (offline: an empty lock);
  * `run_installer` runs the real install.sh with a scratch HOME, IGORLM_SKIP_SERVICES=1 (no
    systemctl call that changes anything: --refresh's daemon-reload and the report timer's
    enable are skipped) and a PATH of the system directories only, so the operator's own
    `claude`, `uv` and LM Studio are never reached. It is NOT sealed: that PATH holds
    systemctl and curl, so step 1 still asks this machine's systemd user manager whether a
    session exists, and a full --check still asks whether something answers on port 1235
    (step 6). Both only read, but the output then depends on the machine;
  * `run_sealed_installer` is the sealed run (bug_install_check_reads_live_host): the same
    switches, a PATH directory holding only symlinks to named real tools (no systemctl, curl,
    claude, lms, uv or nvidia-smi), scratch XDG directories and TMPDIR, a fixed locale and no
    other variable of the caller. It reaches no service and reads nothing of the real home.

Never run the installer here without --check or --refresh: a full run starts and restarts the
user's real systemd units, whatever HOME says. The one exception is run_sealed_installer with
--claude-only, which skips the steps that do (2-8b) and has no systemctl to call.
"""
from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tools.release.archive import EXEC_MODE, FILE_MODE, TreeFile, zip_bytes  # noqa: E402
SYSTEM_PATH = "/usr/local/bin:/usr/bin:/bin:/usr/local/sbin:/usr/sbin:/sbin"
# Every hook an install registers. register_hooks() below writes an OLDER install's file (no
# PowerShell gate, which came with Windows support), so the suites that start from it also
# show that a refresh or a migration adds the row an older install lacks.
HOOK_GATES = ("read_gate.sh", "bash_gate.py", "powershell_gate.py", "clew_gate.py",
              "subagent_brief.py")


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
    os.symlink(sys.prefix, os.path.join(dest, ".venv"))
    return dest


def release_app(app: str, version: str) -> str:
    """<app>/versions/<version> (release_tree) and <app>/current -> it; returns <app>/current."""
    release_tree(os.path.join(app, "versions", version), version)
    os.symlink(os.path.join("versions", version), os.path.join(app, "current"))
    return os.path.join(app, "current")


def installer_env(home: str, **extra: str) -> dict[str, str]:
    """The installer's environment: a scratch HOME, no service changes, system PATH, and no
    nvidia-smi (IGORLM_NVIDIA_SMI names a path under HOME that does not exist), so step 4's card
    line never depends on this host's GPU (feature_vram_tiers FR-15)."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("IGORLM_", "VIRTUAL_ENV", "PYTHON"))}
    env.update(HOME=home, PATH=SYSTEM_PATH, IGORLM_SKIP_SERVICES="1",
               IGORLM_SKIP_SETUP_SUMMARY="1", IGORLM_REPORT_TIMER="on",
               IGORLM_NVIDIA_SMI=os.path.join(home, "no-nvidia-smi", "nvidia-smi"),
               XDG_CONFIG_HOME=os.path.join(home, ".config"))
    env.update(extra)
    return env


def run_installer(script: str, home: str, *flags: str, **extra: str) -> subprocess.CompletedProcess:
    """`script` (an install.sh path) with `flags`; only --check and --refresh are allowed."""
    assert flags and flags[0] in ("--check", "--refresh"), "only dry runs and refreshes here"
    return subprocess.run([script, *flags], capture_output=True, text=True, timeout=300,
                          env=installer_env(home, **extra), stdin=subprocess.DEVNULL)


# ---- the sealed run (bug_install_check_reads_live_host) --------------------------------------
# Real tools only, by symlink (tests/test_ctl_link.py's pattern, built here once). A sealed run
# can reach nothing a tool-less machine does not have: its PATH holds no way to ask the systemd
# user manager, a loopback port, Claude Code or LM Studio, and its HOME, XDG directories and
# TMPDIR are all in the test's scratch directory.
CLAUDE_ONLY_TOOLS = ("bash", "python3", "jq", "dirname", "readlink")   # install.sh --claude-only
FULL_CHECK_TOOLS = CLAUDE_ONLY_TOOLS + (       # and the file tools a full --check's steps call
    "basename", "cat", "grep", "head", "mktemp", "rm", "sed", "tail", "uname")
NEVER_SEALED = ("systemctl", "curl", "claude", "lms", "uv", "nvidia-smi")
SEALED_XDG = {"XDG_RUNTIME_DIR": "xdg-runtime", "XDG_STATE_HOME": "xdg-state",
              "XDG_DATA_HOME": "xdg-data", "XDG_CACHE_HOME": "xdg-cache", "TMPDIR": "tmp"}


def tools_path(dest: str, tools: tuple[str, ...]) -> str:
    """`dest` as a PATH directory holding one symlink per name in `tools`, each to the real
    tool of this machine, and nothing else. python3 is the system interpreter (the one the
    installer's prerequisites are about), whatever interpreter runs the suite."""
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
    alone; every XDG directory and TMPDIR is a fresh directory under `scratch` (never under
    `home`, so a test can compare the home before and after); the locale is fixed; and no
    other variable of the caller is passed on (no session bus, no display, no product
    variable), so the run does not depend on the shell the suite was started from."""
    path = tools_path(os.path.join(scratch, "bin"), tools)
    for never in NEVER_SEALED:
        assert shutil.which(never, path=path) is None, f"{never} is on the sealed PATH"
    env = {k: v for k, v in installer_env(home, PATH=path).items()
           if k in ("HOME", "PATH", "XDG_CONFIG_HOME") or k.startswith("IGORLM_")}
    env["LC_ALL"] = "C.UTF-8"
    for name, sub in SEALED_XDG.items():
        env[name] = os.path.join(scratch, sub)
        os.makedirs(env[name], mode=0o700, exist_ok=True)
    return env


def run_sealed_installer(script: str, scratch: str, home: str, *flags: str,
                         tools: tuple[str, ...] = FULL_CHECK_TOOLS
                         ) -> subprocess.CompletedProcess:
    """`script` (an install.sh path) with `flags` in sealed_env. A dry run (--check) may be the
    full path. A real run is allowed only with --claude-only: that flag skips steps 2-8b, and
    steps 6-7 are the ones that enable and restart the user's units whatever HOME says. The
    sealed PATH (no systemctl) is the second, independent guard."""
    assert flags and (flags[0] == "--check" or "--claude-only" in flags), \
        "a sealed run is --check, or a real run with --claude-only"
    assert "--refresh" not in flags, "refreshes go through run_installer"
    return subprocess.run([script, *flags], capture_output=True, text=True, timeout=300,
                          env=sealed_env(scratch, home, tools), stdin=subprocess.DEVNULL)


def settings_hooks(home: str) -> list[str]:
    """Every hook command in <home>/.claude/settings.json."""
    try:
        with open(os.path.join(home, ".claude", "settings.json"), encoding="utf-8") as f:
            doc = json.load(f)
    except FileNotFoundError:
        return []
    return [h.get("command", "") for groups in doc.get("hooks", {}).values()
            for g in groups for h in g.get("hooks", [])]


def register_hooks(home: str, root: str, other: dict | None = None) -> dict:
    """A settings.json holding the four IgorLM hooks an install made before the PowerShell
    gate registered for `root` (as lib/hooks.sh writes them) plus `other` keys and a foreign
    hook; returns the document written."""
    gates = os.path.join(root, "igorlm", "gates")
    pre = [{"matcher": m, "hooks": [{"type": "command", "command": os.path.join(gates, g),
                                     "timeout": 10, "statusMessage": "igorlm"}]}
           for m, g in (("Read", "read_gate.sh"), ("Bash", "bash_gate.py"),
                        ("mcp__(plugin_clew_)?clew__dossier", "clew_gate.py"))]
    pre.append({"matcher": "Bash", "hooks": [{"type": "command", "command": "/opt/other/hook.sh",
                                              "timeout": 5}]})
    sub = [{"hooks": [{"type": "command", "command": os.path.join(gates, "subagent_brief.py"),
                       "timeout": 5, "statusMessage": "igorlm"}]}]
    doc = {"model": "opus", **(other or {}), "hooks": {"PreToolUse": pre, "SubagentStart": sub}}
    os.makedirs(os.path.join(home, ".claude"), exist_ok=True)
    with open(os.path.join(home, ".claude", "settings.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return doc
