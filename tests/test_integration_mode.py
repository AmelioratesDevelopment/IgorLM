#!/usr/bin/env python3
"""feature_claude_code_plugin Phase 1: the install pointer, the `claude-integration` mode,
retiring and restoring the settings.json + CLAUDE.md wiring, and doctor's wiring lines.

Who wires Claude Code to IgorLM is one setting, read only through igorlm/integration.py:
`settings` (today: install.sh step 10 writes four hooks into ~/.claude/settings.json and step
11 the doctrine block into ~/.claude/CLAUDE.md) or `plugin` (the IgorLM Claude Code plugin
runs the same gates and injects the doctrine). Switching to `plugin` takes out exactly THIS
checkout's four hooks and the managed doctrine block, with backups, and refuses when CLAUDE.md
holds a doctrine copy it cannot safely edit. The properties pinned here:

  * T-1   install.sh --check reports the pointer step and writes nothing (also with --plugin),
  * T-2   pointer write/read round trip, tmp-then-replace, a corrupt pointer reads as absent,
  * T-3   the mode's precedence (state file > environment > default) and its CLI,
  * T-4   retire removes exactly our four hooks (written by ensure_hook), keeps a foreign
          one, backs settings.json up, and a second run is a no-op,
  * T-5   retire removes the managed doctrine block and nothing else; an unmanaged or a
          duplicate doctrine refuses the switch with nothing changed,
  * T-7   retire starts no shell and needs no jq: it works with nothing on PATH,
  * T-6   settings -> plugin -> settings round trip through install.sh's real steps 10-11,
          and a retire that cannot write leaves the mode at settings,
  * T-17  the pointer path is under briefing_log.state_dir() and matches igorlmctl's
          literal (the launcher's half is pinned in tests/test_plugin_package.py),
  * T-20  install.sh refuses to run from a checkout under ~/.claude/plugins/,
  * T-21  doctor's wiring lines: mode, a missing or stale heartbeat, duplicate wiring,
  * TM-2  install.sh --plugin --claude-only with a stub `claude` on PATH: step 9 issues the
          same `claude mcp` calls as in settings mode, steps 10-11 retire, and
          `igorlmctl integration settings` restores the wiring.

MOCKING (RULE 5): TM-2 only, a stub `claude` executable on PATH that records its argv and
fails `mcp get` (APPROVED by the user 2026-11-14 for feature_claude_code_plugin). Everything
else runs the real module, the real installer steps and the real CLI under a temp HOME; the
real ~/.claude, ~/.config/igorlm and ~/.local/state/igorlm are never opened.

Linux and Windows. The mode, the pointer, retire, restore and doctor are Python
(igorlm/integration.py over igorlm/claude_config.py) and run the same on both: T-2..T-5,
T-17, T-21 and T-7 (retire starts no bash and needs no jq) assert the same things on each.
T-6 runs install.sh's real steps 10-11 in the system's bash (Git for Windows' on Windows),
so the bash libraries are exercised there too. T-1, T-20 and TM-2 start install.sh itself,
the Linux installer (systemd units, `python3`, a `claude` shell stub): on Windows they say
SKIP with that reason, and are not counted as passed.

Deviation from the plan's TM-2 text ("a full install.sh --plugin run"): the run uses
--claude-only (steps 1, 8c and 9-11). A full run's steps 6-7 call `systemctl --user restart`
whatever IGORLM_SKIP_SERVICES says, which would restart the live daemon of the user running
the suite, and step 2 would build a venv in the checkout.

Run: python3 tests/test_integration_mode.py
"""
import ast
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.join(ROOT, "tests")
sys.path.insert(0, ROOT)
sys.path.insert(1, TESTS_DIR)
import bench_fixture as fx            # noqa: E402  run() and Skip
import test_claude_config as tcc      # noqa: E402  unreplaceable()
import test_hooks_lib as thl          # noqa: E402  install.sh's helpers and step extraction
from igorlm import claude_config, integration      # noqa: E402
from igorlm.gates import launch       # noqa: E402
from igorlm.hostos import WINDOWS     # noqa: E402

PY = sys.executable or "python3"
INSTALL = os.path.join(ROOT, "install.sh")
import ctl_fixture                     # noqa: E402
HOOKS_LIB = os.path.join(ROOT, "lib", "hooks.sh")
DOCTRINE_LIB = os.path.join(ROOT, "lib", "doctrine.sh")
DOCTRINE_SRC = os.path.join(ROOT, "docs", "claude-instructions.md")
MODE_ENV = "IGORLM_CLAUDE_INTEGRATION"
BEGIN = "<!-- IGORLM:BEGIN (managed by install.sh — do not hand-edit between these markers) -->"
END = "<!-- IGORLM:END -->"
UNMARKED = "# Mine\n\n## Prefer Igorlm for token-heavy work\n\nA hand-pasted doctrine body.\n"
FOREIGN_PRE = {"matcher": "Edit", "hooks": [{"type": "command", "command": "/x/lint.sh",
                                             "timeout": 30}]}
# What this system registers for this checkout's four hooks, as argument vectors: the gate
# scripts' paths on Linux, `python` and the script on Windows (igorlm/gates/launch.py;
# tests/test_claude_config.py H-2 spells both out).
# Asked of integration itself: its REPO is the checkout's RESOLVED path, which is not ROOT's
# spelling where the checkout is reached through a link, a junction or a short (8.3) name.
OUR_HOOKS = integration.hook_table()
OUR_COMMANDS = sorted(h.argv for h in OUR_HOOKS)
LINUX_INSTALLER = ("install.sh is the Linux installer (systemd units, python3, a claude shell "
                   "stub) and does not run on Windows")


# ---- helpers ---------------------------------------------------------------------------
def clean_env(home, **extra):
    """The test's environment for a child: HOME is the temp home, no mode override leaks in
    from the host, the setup summary (which reads the host's LM Studio) is off."""
    env = {k: v for k, v in os.environ.items() if k != MODE_ENV}
    env.update(HOME=home, USERPROFILE=home, IGORLM_SKIP_SETUP_SUMMARY="1",
               IGORLM_SKIP_SERVICES="1")
    env.update(extra)
    return env


def integ(home, *args, **extra):
    """`python3 -m igorlm.integration ARGS` in `home`: (rc, stdout, stderr)."""
    r = subprocess.run([PY, "-m", "igorlm.integration", *args], cwd=ROOT,
                       env=clean_env(home, **extra), capture_output=True, text=True,
                       encoding="utf-8", timeout=60)
    return r.returncode, r.stdout, r.stderr


@contextlib.contextmanager
def home_env(home):
    """The home directory (HOME, and USERPROFILE, which is what names it on Windows) and no
    mode override, for in-process calls into igorlm.integration."""
    saved = {k: os.environ.get(k) for k in ("HOME", "USERPROFILE", MODE_ENV)}
    os.environ["HOME"] = os.environ["USERPROFILE"] = home
    os.environ.pop(MODE_ENV, None)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def paths(home):
    claude = os.path.join(home, ".claude")
    state = os.path.join(home, ".local", "state", "igorlm")
    return {"settings": os.path.join(claude, "settings.json"),
            "doc": os.path.join(claude, "CLAUDE.md"),
            "state": state,
            "mode": os.path.join(state, "claude-integration"),
            "pointer": os.path.join(state, "install.json"),
            "heartbeat": os.path.join(state, "plugin-heartbeat.json"),
            "backups": os.path.join(state, "backups")}


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def write_json(path, obj):
    write(path, json.dumps(obj, indent=2) + "\n")


def our_commands_in(settings):
    """What this checkout's hooks in a settings.json (any event) start, sorted."""
    with open(settings, encoding="utf-8") as f:
        data = json.load(f)
    found = [tuple(launch.entry_argv(h) or ()) for groups in data.get("hooks", {}).values()
             for g in groups for h in g.get("hooks", [])]
    # Compared as the product compares them (launch.same: letter case aside on Windows), so a
    # checkout reached under another spelling of its path (c:\ for C:\) is still this one.
    return sorted(ours for argv in found for ours in OUR_COMMANDS if launch.same(argv, ours))


def ensure_our_hooks(settings, bdir):
    """Register this checkout's hooks the way install.sh step 10 does: ensure_hook over the
    hook table (lib/hooks.sh's hooks_ensure and hooks_table run this same code:
    tests/test_claude_config.py S-1)."""
    for hook in OUR_HOOKS:
        claude_config.ensure_hook(settings, bdir, hook.event, hook.matcher, hook.argv,
                                  hook.timeout, hook.label)
    assert our_commands_in(settings) == OUR_COMMANDS, our_commands_in(settings)


def doctrine_block():
    """The managed block exactly as the installer writes it (doctrine_block)."""
    return claude_config.doctrine_block(DOCTRINE_SRC).decode("utf-8")


def mode_of(home):
    p = paths(home)["mode"]
    return read(p).strip() if os.path.exists(p) else None


def linux_installer():
    """Skip on a system install.sh does not run on."""
    if WINDOWS:
        raise fx.Skip(LINUX_INSTALLER)


def run_install(home, *flags, path=None, timeout=240):
    linux_installer()
    env = clean_env(home)
    if path:
        env["PATH"] = path
    r = subprocess.run([INSTALL, *flags], capture_output=True, text=True, encoding="utf-8",
                       timeout=timeout, env=env)
    return r.returncode, r.stdout + r.stderr


def run_steps_10_11(home, repo=ROOT):
    """install.sh's real steps 10-11 (text from the file), with its helpers and both libs, as
    a host with Claude Code runs them (HAVE_CLAUDE=1, settings wiring): (rc, output)."""
    text = thl._install_text()
    start = text.index('echo "[10/11]')
    block = text[start:text.index('echo "──', start)]
    script = ('set -uo pipefail\nREPO="$1"; CHECK=0; NO_HOOK=0; NO_DOCTRINE=0; HAVE_CLAUDE=1\n'
              'MISSING=0; WARNINGS=0\n. "$2"; . "$3"\n'
              f'{thl._helpers(text)}{block}\necho "MISSING=$MISSING"\n')
    r = subprocess.run([thl.bash(), "-c", script, "_", repo, HOOKS_LIB, DOCTRINE_LIB],
                       capture_output=True, text=True, encoding="utf-8", timeout=120,
                       env=clean_env(home))
    return r.returncode, r.stdout + r.stderr


# ---- T-1 / T-20: installer, --check --------------------------------------------------------
def t1_check_reports_the_pointer_step_and_writes_nothing():
    """T-1 (FR-4): --check names the pointer step and writes no pointer; with --plugin it
    says what retire would do and changes neither settings.json, CLAUDE.md nor the mode."""
    with tempfile.TemporaryDirectory() as home:
        p = paths(home)
        rc, out = run_install(home, "--check")
        assert rc == 0, out[-1500:]
        assert "[8c/11]" in out and "install pointer" in out, out[-2500:]
        assert not os.path.exists(p["pointer"]), "--check wrote the pointer"
        write_json(p["settings"], {"hooks": {"PreToolUse": [FOREIGN_PRE]}})
        ensure_our_hooks(p["settings"], os.path.join(home, "bak"))
        write(p["doc"], "# Mine\n\n" + doctrine_block())
        before = {k: open(p[k], "rb").read() for k in ("settings", "doc")}
        rc, out = run_install(home, "--check", "--plugin")
        assert rc == 0, out[-1500:]
        step10 = out[out.index("[10/11]"):out.index("[11/11]")]
        assert "would" in step10 and "retire" in step10, step10
        assert {k: open(p[k], "rb").read() for k in ("settings", "doc")} == before
        for k in ("pointer", "mode"):
            assert not os.path.exists(p[k]), f"--check --plugin wrote {p[k]}"


def t20_install_refuses_to_run_from_the_plugin_cache():
    """T-20 (FR-11): an install.sh under ~/.claude/plugins/ (a marketplace clone, replaced on
    every plugin update) refuses with advice and a non-zero exit, before doing anything."""
    linux_installer()
    with tempfile.TemporaryDirectory() as home:
        clone = os.path.join(home, ".claude", "plugins", "marketplaces", "x")
        os.makedirs(clone)
        shutil.copy2(INSTALL, os.path.join(clone, "install.sh"))
        shutil.copytree(os.path.join(ROOT, "lib"), os.path.join(clone, "lib"))
        r = subprocess.run([os.path.join(clone, "install.sh"), "--check"], capture_output=True,
                           text=True, timeout=60, env=clean_env(home))
        out = r.stdout + r.stderr
        assert r.returncode != 0, out
        assert ".claude/plugins" in out and "clone" in out, out
        assert "[1/11]" not in out, f"it ran steps before refusing:\n{out}"
    with tempfile.TemporaryDirectory() as tmp:         # evaluator M3: ~/.claude is a link
        home, dots = os.path.join(tmp, "home"), os.path.join(tmp, "dotfiles", ".claude")
        os.makedirs(home)
        os.makedirs(os.path.join(dots, "plugins", "marketplaces", "x"))
        os.symlink(dots, os.path.join(home, ".claude"))
        clone = os.path.join(home, ".claude", "plugins", "marketplaces", "x")
        shutil.copy2(INSTALL, os.path.join(clone, "install.sh"))
        r = subprocess.run([os.path.join(clone, "install.sh"), "--check"], capture_output=True,
                           text=True, timeout=60, env=clean_env(home))
        assert r.returncode != 0 and "[1/11]" not in r.stdout, r.stdout + r.stderr


# ---- T-2 / T-3 / T-17: pointer and mode ----------------------------------------------------
def t2_pointer_round_trips_atomically_and_corrupt_reads_absent():
    """T-2 (FR-4)."""
    from igorlm import integration
    with tempfile.TemporaryDirectory() as home, home_env(home):
        p = paths(home)
        data, note = integration.read_pointer()
        assert data is None and note == "", (data, note)       # absent: no note
        elsewhere = os.path.join(home, "opt", "IgorLM")       # absolute on either system
        assert integration.write_pointer(elsewhere) == p["pointer"]
        data, note = integration.read_pointer()
        assert data == {"schema": 1, "root": elsewhere,
                        "contract": integration.CONTRACT}, data
        assert note == ""
        first = os.stat(p["pointer"]).st_ino
        integration.write_pointer(ROOT)
        assert os.stat(p["pointer"]).st_ino != first, "written in place, not tmp-then-replace"
        assert sorted(os.listdir(p["state"])) == ["install.json"], os.listdir(p["state"])
        assert integration.read_pointer()[0]["root"] == ROOT
        for junk in ("{ not json", "[1, 2]", '{"schema": 2, "root": "/x", "contract": 1}',
                     '{"schema": 1, "root": "relative/path", "contract": 1}',
                     '{"schema": 1, "root": "/x", "contract": "1"}'):
            write(p["pointer"], junk)
            data, note = integration.read_pointer()
            assert data is None and "install.json" in note, (junk, data, note)
        assert integration.remove_pointer() is True and not os.path.exists(p["pointer"])
        assert integration.remove_pointer() is False


def t3_mode_resolution_and_cli():
    """T-3 (FR-5): default settings; the state file wins over the environment; the
    environment is used without a file; garbage falls back with a note naming it."""
    from igorlm import integration
    with tempfile.TemporaryDirectory() as home, home_env(home):
        p = paths(home)
        assert integration.mode_setting().resolve({}) == ("settings", "", "default")
        assert integration.mode_setting().resolve({MODE_ENV: "plugin"})[::2] == \
            ("plugin", "environment")
        write(p["mode"], "settings\n")
        assert integration.mode_setting().resolve({MODE_ENV: "plugin"})[::2] == \
            ("settings", "state file")
        write(p["mode"], "pluggin\n")
        value, note, source = integration.mode_setting().resolve({})
        assert (value, source) == ("settings", "default") and "pluggin" in note, note
        value, note, _ = integration.mode_setting().resolve({MODE_ENV: "nope"})
        assert value == "settings" and "pluggin" in note and "nope" in note, note
        assert integration.mode() == "settings"
    with tempfile.TemporaryDirectory() as home:
        rc, out, err = integ(home, "mode")
        assert (rc, out) == (0, "settings\n"), (rc, out, err)
        rc, out, err = integ(home, "mode", **{MODE_ENV: "plugin"})
        assert (rc, out) == (0, "plugin\n"), (rc, out, err)
        write(paths(home)["mode"], "bogus\n")
        rc, out, err = integ(home, "mode")
        assert (rc, out) == (0, "settings\n") and "bogus" in err, (rc, out, err)
        rc, out, err = integ(home, "show")
        assert rc == 0 and "settings" in out and "default" in out, (rc, out, err)
        assert integ(home, "mode", "--check")[0] == 2, "a stray --check must be a usage error"


def t17_the_pointer_path_has_one_meaning():
    """T-17 (row 1.1, install side): integration's pointer is install.json under
    briefing_log.state_dir() for the current HOME, and the file `igorlmctl uninstall` removes
    (igorlm/ctl.py pointer_path, which names it without importing the wiring's modules: an
    uninstall must work in a tree that is only partly there) is the same one, as is the file
    the link rule reads (igorlm/ctl_link.py pointer_root)."""
    from igorlm import briefing_log, ctl, ctl_link, integration
    with tempfile.TemporaryDirectory() as home, home_env(home):
        want = os.path.join(briefing_log.state_dir(), "install.json")
        assert integration.pointer_path() == want == paths(home)["pointer"]
        assert ctl.pointer_path(ctl.Tree(here=ROOT, home=home)) == want
        integration.write_pointer(ROOT)
        assert ctl_link.pointer_root(home) == ROOT, "the link rule reads that file"
    assert "remove_file(pointer)" in ctl_fixture.function_source("do_uninstall")


# ---- T-4 / T-5 / T-6: retire and restore ---------------------------------------------------
def t4_retire_removes_exactly_our_four_hooks():
    """T-4 (FR-6)."""
    with tempfile.TemporaryDirectory() as home:
        p = paths(home)
        write_json(p["settings"], {"model": "opus", "hooks": {"PreToolUse": [FOREIGN_PRE]}})
        ensure_our_hooks(p["settings"], os.path.join(home, "setup-bak"))
        rc, out, err = integ(home, "switch", "plugin")
        assert rc == 0, out + err
        after = json.loads(read(p["settings"]))
        assert after == {"model": "opus", "hooks": {"PreToolUse": [FOREIGN_PRE]}}, after
        backups = os.listdir(p["backups"])
        assert len(backups) == 1 and backups[0].startswith("settings.json."), backups
        assert mode_of(home) == "plugin"
        before = open(p["settings"], "rb").read()
        rc, out, err = integ(home, "switch", "plugin")
        assert rc == 0, out + err
        assert open(p["settings"], "rb").read() == before
        assert len(os.listdir(p["backups"])) == 1, "a no-op run took another backup"


def t5_retire_strips_only_the_managed_doctrine_block_or_refuses():
    """T-5 (FR-6, EC-6)."""
    user = "# Mine\n\nnotes I keep\n"
    after_text = "## Later\nadded after the install\n"
    for tail in ("", after_text):
        with tempfile.TemporaryDirectory() as home:
            p = paths(home)
            write(p["doc"], user + "\n" + doctrine_block() + tail)
            rc, out, err = integ(home, "switch", "plugin")
            assert rc == 0, out + err
            assert read(p["doc"]) == user + tail, repr(read(p["doc"]))
            backups = os.listdir(p["backups"])
            assert len(backups) == 1 and backups[0].startswith("CLAUDE.md."), backups
            assert mode_of(home) == "plugin"
    for name, text in (("unmanaged", UNMARKED),
                       ("duplicate", UNMARKED + "\n" + doctrine_block())):
        with tempfile.TemporaryDirectory() as home:
            p = paths(home)
            write(p["doc"], text)
            write_json(p["settings"], {"hooks": {"PreToolUse": [FOREIGN_PRE]}})
            ensure_our_hooks(p["settings"], os.path.join(home, "setup-bak"))
            before = {k: open(p[k], "rb").read() for k in ("doc", "settings")}
            rc, out, err = integ(home, "switch", "plugin")
            assert rc == 3, f"{name}: rc {rc}\n{out}{err}"
            assert f"doctrine {name}" in out + err, out + err
            assert {k: open(p[k], "rb").read() for k in ("doc", "settings")} == before
            assert mode_of(home) is None and not os.path.exists(p["backups"]), name


def t6_round_trip_through_the_real_installer_steps():
    """T-6 (FR-5, FR-6): install's steps 10-11 -> switch plugin -> steps 10-11 + switch
    settings leaves settings.json and CLAUDE.md as the first install wrote them; switch
    settings before the wiring is back refuses and keeps plugin (evaluator M1); a retire that
    cannot write leaves the mode at settings."""
    with tempfile.TemporaryDirectory() as home:
        p = paths(home)
        write_json(p["settings"], {"model": "opus", "hooks": {"PreToolUse": [FOREIGN_PRE]}})
        write(p["doc"], "# Mine\n\nnotes I keep\n")
        rc, out = run_steps_10_11(home)
        assert rc == 0 and "MISSING=0" in out, out
        installed = {k: read(p[k]) for k in ("settings", "doc")}
        assert our_commands_in(p["settings"]) == OUR_COMMANDS and BEGIN in installed["doc"]
        rc, out, err = integ(home, "switch", "plugin")
        assert rc == 0 and mode_of(home) == "plugin", out + err
        assert our_commands_in(p["settings"]) == [] and read(p["doc"]) == "# Mine\n\nnotes I keep\n"
        rc, out, err = integ(home, "switch", "settings")
        assert rc == 1 and mode_of(home) == "plugin", f"restored before steps 10-11:\n{out}{err}"
        assert "Read gate" in out and "stays plugin" in out, out
        rc, out = run_steps_10_11(home)
        assert rc == 0 and "MISSING=0" in out, out
        rc, out, err = integ(home, "switch", "settings")
        assert rc == 0 and mode_of(home) == "settings", out + err
        assert json.loads(read(p["settings"])) == json.loads(installed["settings"])
        assert read(p["doc"]) == installed["doc"], repr(read(p["doc"]))
        with tcc.unreplaceable(p["settings"]):
            rc, out, err = integ(home, "switch", "plugin")
        assert rc == 1, f"rc {rc}\n{out}{err}"
        assert mode_of(home) == "settings", "a failed retire must leave the mode at settings"
        assert our_commands_in(p["settings"]) == OUR_COMMANDS


def t5b_retire_refuses_unsafe_inputs():
    """T-5 sub-cases (evaluator M4): a BEGIN without END, two blocks and a settings.json that
    is not JSON all refuse (rc 3) with the files byte-identical and no mode written."""
    block = doctrine_block()
    cases = [("BEGIN without END", "# Mine\n\n" + BEGIN + "\nbody\n## After\nuser text\n", None),
             ("two blocks", "# Mine\n\n" + block + "\n" + block, None),
             ("settings not JSON", "# Mine\n", "{ not json\n")]
    for name, doc_text, settings_text in cases:
        with tempfile.TemporaryDirectory() as home:
            p = paths(home)
            write(p["doc"], doc_text)
            if settings_text is None:
                write_json(p["settings"], {"hooks": {"PreToolUse": [FOREIGN_PRE]}})
                ensure_our_hooks(p["settings"], os.path.join(home, "setup-bak"))
            else:
                write(p["settings"], settings_text)
            before = {k: open(p[k], "rb").read() for k in ("doc", "settings")}
            rc, out, err = integ(home, "switch", "plugin")
            assert rc == 3, f"{name}: rc {rc}\n{out}{err}"
            assert {k: open(p[k], "rb").read() for k in ("doc", "settings")} == before, name
            assert mode_of(home) is None and not os.path.exists(p["backups"]), name


def t7_retire_starts_no_shell_and_needs_no_jq():
    """T-7 (the Windows port; was T-5's "no jq refuses"): the hooks and the doctrine are
    edited by igorlm/claude_config.py, in this process. With a PATH that holds nothing at all
    (no bash, no jq, no awk) the switch to plugin retires all four hooks and the block, and
    integration.py imports nothing it could start a program with."""
    with tempfile.TemporaryDirectory() as tmp:
        home, empty = os.path.join(tmp, "home"), os.path.join(tmp, "nothing-on-path")
        os.makedirs(empty)
        p = paths(home)
        write_json(p["settings"], {"hooks": {"PreToolUse": [FOREIGN_PRE]}})
        ensure_our_hooks(p["settings"], os.path.join(home, "setup-bak"))
        write(p["doc"], "# Mine\n\n" + doctrine_block())
        rc, out, err = integ(home, "switch", "plugin", PATH=empty)
        assert rc == 0 and mode_of(home) == "plugin", (rc, out, err)
        assert our_commands_in(p["settings"]) == [] and read(p["doc"]) == "# Mine\n"
        assert json.loads(read(p["settings"])) == {"hooks": {"PreToolUse": [FOREIGN_PRE]}}
    with open(os.path.join(ROOT, "igorlm", "integration.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
                for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree)
                 if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"subprocess", "shutil", "pty", "multiprocessing"}, sorted(imported)
    starters = sorted({n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                       and (n.attr in ("system", "popen", "startfile")
                            or n.attr.startswith(("exec", "spawn", "posix_spawn")))})
    assert not starters, f"integration.py starts a program: {starters}"


def symlink(target, link):
    """os.symlink, or Skip where this user may not create one (Windows without the right)."""
    try:
        os.symlink(target, link)
    except OSError as e:
        raise fx.Skip(f"this user may not create symbolic links here ({e})") from None


def t5d_a_claude_md_that_cannot_be_rewritten_is_a_partial_failure():
    """T-5 sub-case (evaluator M4): a CLAUDE.md that cannot be rewritten after the hooks went
    fails (rc 1), keeps the mode, and says how to put the wiring back."""
    block = doctrine_block()
    with tempfile.TemporaryDirectory() as tmp:
        home, locked = os.path.join(tmp, "home"), os.path.join(tmp, "locked")
        p = paths(home)
        write(os.path.join(locked, "CLAUDE.md"), "# Mine\n\n" + block)
        os.makedirs(os.path.dirname(p["doc"]), exist_ok=True)
        symlink(os.path.join(locked, "CLAUDE.md"), p["doc"])
        write_json(p["settings"], {"hooks": {"PreToolUse": [FOREIGN_PRE]}})
        ensure_our_hooks(p["settings"], os.path.join(home, "setup-bak"))
        with tcc.unreplaceable(os.path.join(locked, "CLAUDE.md")):
            rc, out, err = integ(home, "switch", "plugin")
        assert rc == 1, (rc, out, err)
        assert "igorlmctl integration settings" in out and "stays settings" in out, out
        assert mode_of(home) is None and our_commands_in(p["settings"]) == []
        assert read(p["doc"]) == "# Mine\n\n" + block


def t5c_retire_edits_a_symlinked_claude_md_at_its_target():
    """Evaluator M2: a CLAUDE.md that links into a dotfiles checkout stays a link; the block
    goes from the target."""
    with tempfile.TemporaryDirectory() as tmp:
        home, dots = os.path.join(tmp, "home"), os.path.join(tmp, "dotfiles")
        p = paths(home)
        write(os.path.join(dots, "CLAUDE.md"), "# Mine\n\n" + doctrine_block())
        os.makedirs(os.path.dirname(p["doc"]))
        symlink(os.path.join(dots, "CLAUDE.md"), p["doc"])
        rc, out, err = integ(home, "switch", "plugin")
        assert rc == 0, out + err
        assert os.path.islink(p["doc"]), "retire replaced the link with a file"
        assert read(os.path.join(dots, "CLAUDE.md")) == "# Mine\n"


# ---- T-21: doctor lines --------------------------------------------------------------------
def t21_doctor_lines_report_mode_heartbeat_and_duplicate_wiring():
    """T-21 (FR-10)."""
    from igorlm import integration
    with tempfile.TemporaryDirectory() as home, home_env(home):
        p = paths(home)
        lines = integration.doctor_lines()
        assert len(lines) == 1 and "settings" in lines[0] and "⚠" not in lines[0], lines
        write(p["mode"], "plugin\n")
        integration.write_pointer(ROOT)
        lines = integration.doctor_lines()
        assert any("⚠" in ln and "heartbeat" in ln for ln in lines), lines
        integration.write_heartbeat("/plugins/igorlm", now=time.time() - 8 * 86400)
        lines = integration.doctor_lines()
        assert any("⚠" in ln and "8 days" in ln for ln in lines), lines
        integration.write_heartbeat("/plugins/igorlm")
        assert integration.read_heartbeat()["plugin_root"] == "/plugins/igorlm"
        lines = integration.doctor_lines()
        assert not any("⚠" in ln for ln in lines), lines
        assert "plugin" in lines[0], lines
        write_json(p["settings"], {"hooks": {"PreToolUse": [FOREIGN_PRE]}})
        ensure_our_hooks(p["settings"], os.path.join(home, "setup-bak"))
        lines = integration.doctor_lines()
        assert any("⚠" in ln and "twice" in ln for ln in lines), lines
        os.unlink(p["pointer"])
        lines = integration.doctor_lines()
        assert any("⚠" in ln and "install.json" in ln for ln in lines), lines


# ---- TM-2: the installer with a stub claude --------------------------------------------------
STUB_CLAUDE = """#!/bin/bash
# TM-2 (APPROVED 2026-11-14): records argv, fails `mcp get`, succeeds otherwise.
printf '%s\\n' "$*" >> "$CLAUDE_STUB_LOG"
[ "$1 $2" = "mcp get" ] && exit 1
exit 0
"""


def tm2_install_plugin_retires_and_integration_settings_restores():
    """TM-2 (FR-6): step 9 is the same in both modes; --plugin retires; a later run in plugin
    mode retires re-added hooks and never re-registers them (evaluator H1); `igorlmctl
    integration settings` brings back exactly what the settings-mode run wrote."""
    linux_installer()
    with tempfile.TemporaryDirectory() as tmp:
        home, stub = os.path.join(tmp, "home"), os.path.join(tmp, "stub-bin")
        os.makedirs(home)
        os.makedirs(stub)
        write(os.path.join(stub, "claude"), STUB_CLAUDE)
        os.chmod(os.path.join(stub, "claude"), 0o755)
        logfile = os.path.join(tmp, "claude.log")
        p = paths(home)
        path = stub + os.pathsep + os.environ.get("PATH", "")
        write_json(p["settings"], {"model": "opus", "hooks": {"PreToolUse": [FOREIGN_PRE]}})
        write(p["doc"], "# Mine\n\nnotes I keep\n")

        def install(*flags):
            if os.path.exists(logfile):
                os.unlink(logfile)
            env = clean_env(home, PATH=path, CLAUDE_STUB_LOG=logfile)
            r = subprocess.run([INSTALL, "--skip-models", "--claude-only", *flags],
                               capture_output=True, text=True, timeout=240, env=env)
            calls = read(logfile).splitlines() if os.path.exists(logfile) else []
            return r.returncode, r.stdout + r.stderr, calls

        rc, out, settings_calls = install()
        assert rc == 0, out[-2500:]
        assert "[2/11]" not in out and "[8c/11]" in out, out[-2500:]
        assert any(c.startswith("mcp add") for c in settings_calls), settings_calls
        installed = {k: read(p[k]) for k in ("settings", "doc")}
        assert our_commands_in(p["settings"]) == OUR_COMMANDS and BEGIN in installed["doc"]
        assert json.loads(read(p["pointer"]))["root"] == ROOT
        rc, out, plugin_calls = install("--plugin")
        assert rc == 0, out[-2500:]
        assert plugin_calls == settings_calls, (plugin_calls, settings_calls)
        assert mode_of(home) == "plugin"
        assert our_commands_in(p["settings"]) == [] and BEGIN not in read(p["doc"])
        step11 = out[out.index("[11/11]"):]
        assert "plugin" in step11, step11
        # Evaluator H1: already in plugin mode, an unmarked doctrine copy and re-added hooks.
        # A plain run (no --plugin) retires the hooks again, leaves CLAUDE.md alone, warns, and
        # must not put the hooks back.
        write(p["doc"], "# Mine\n\nnotes I keep\n" + UNMARKED)
        ensure_our_hooks(p["settings"], os.path.join(tmp, "setup-bak"))
        rc, out, _ = install()
        assert rc == 0, out[-2500:]
        assert mode_of(home) == "plugin" and our_commands_in(p["settings"]) == [], out[-2500:]
        assert read(p["doc"]) == "# Mine\n\nnotes I keep\n" + UNMARKED
        assert "doctrine unmanaged" in out, out[-2500:]
        # Evaluator L10: a duplicate in plugin mode loses its managed block, keeps the hand copy.
        write(p["doc"], "# Mine\n\nnotes I keep\n" + UNMARKED + "\n" + doctrine_block())
        rc, out, _ = install()
        assert rc == 0 and read(p["doc"]) == "# Mine\n\nnotes I keep\n" + UNMARKED, out[-2500:]
        assert "doctrine duplicate" in out, out[-2500:]
        write(p["doc"], "# Mine\n\nnotes I keep\n")
        env = clean_env(home, PATH=path, CLAUDE_STUB_LOG=logfile)
        r = subprocess.run(ctl_fixture.argv(ROOT, "integration", "settings"),
                           capture_output=True, text=True, timeout=240, env=env)
        assert r.returncode == 0, (r.stdout + r.stderr)[-2500:]
        assert mode_of(home) == "settings"
        assert json.loads(read(p["settings"])) == json.loads(installed["settings"])
        assert read(p["doc"]) == installed["doc"]
        r = subprocess.run(ctl_fixture.argv(ROOT, "integration"), capture_output=True,
                           text=True, timeout=60, env=env)
        assert r.returncode == 0 and "settings" in r.stdout, r.stdout + r.stderr


TESTS = [t1_check_reports_the_pointer_step_and_writes_nothing,
         t20_install_refuses_to_run_from_the_plugin_cache,
         t2_pointer_round_trips_atomically_and_corrupt_reads_absent,
         t3_mode_resolution_and_cli,
         t17_the_pointer_path_has_one_meaning,
         t4_retire_removes_exactly_our_four_hooks,
         t5_retire_strips_only_the_managed_doctrine_block_or_refuses,
         t6_round_trip_through_the_real_installer_steps,
         t5b_retire_refuses_unsafe_inputs,
         t5d_a_claude_md_that_cannot_be_rewritten_is_a_partial_failure,
         t5c_retire_edits_a_symlinked_claude_md_at_its_target,
         t7_retire_starts_no_shell_and_needs_no_jq,
         t21_doctor_lines_report_mode_heartbeat_and_duplicate_wiring,
         tm2_install_plugin_retires_and_integration_settings_restores]

if __name__ == "__main__":
    fx.run(TESTS)
