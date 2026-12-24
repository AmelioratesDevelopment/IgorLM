#!/usr/bin/env python3
"""Tests for lib/hooks.sh and the installer's step 10 (feature_subagent_briefing, Phase 2).

lib/hooks.sh holds no logic of its own any more: its functions run igorlm/claude_config.py,
the one implementation Linux and Windows share (tests/test_claude_config.py pins that module
directly). This suite pins what `igorlmctl` sees through the lib, in a real bash (Linux's
own, and Git for Windows' on Windows), and what the installer's step 10 does: the step is
igorlm/installer.py's, one program for both systems, and is run here on its own
(tests/installer_steps.py) as a host with Claude Code runs it.

~/.claude/settings.json belongs to Claude Code and to everything else the operator runs;
a real one measured 132 KB. IgorLM adds four hooks to it (the Read, Bash and clew gates and
the SubagentStart briefing), so every edit must be additive, idempotent, backed up, and
removable without touching anyone else's entries. The properties pinned here:

  * hooks_ensure registers a hook once on an absent, empty or foreign-populated file, takes
    a backup on the first run only, and changes nothing on the second (T-7..T-9),
  * hooks_remove drops only our command, prunes only the groups it emptied, and leaves a
    file without our hook byte-identical (T-10, EC-7),
  * a malformed settings.json is reported, never rewritten, and leaves no tmp file (EC-6),
  * moving step 10 onto lib/hooks.sh changes nothing for the gates: the refactored step and
    the shipped one (tests/fixtures/install_step10_pre_hooks_lib.sh) leave identical gate
    entries, and an already-registered host gains only the SubagentStart entry and, since
    feature_offset_gaps_round2 Phase 3, the clew gate (RT-1),
  * the clew gate (T-3.9): step 10 registers it once as a PreToolUse hook with its regex
    matcher, and hooks_remove takes it out again leaving the file as it was (the same
    lib, so install and removal stay symmetric).

Every lib case sources the real lib in a real bash over real temp files under a temp HOME,
and every step-10 case runs the real step in a process of its own under one;
nothing is mocked and the real ~/.claude/settings.json is never opened. The hook is the one
each system registers (igorlm/gates/launch.py: the script's path on Linux; `python` with the
script as its argument on Windows, which the lib carries as one tab-joined command field).
RT-1's reference is the step 10 that shipped when the installer was bash, which is jq
(tests/fixtures/install_step10_pre_hooks_lib.sh, with the bash installer's own helpers frozen
beside it in install_helpers_pre_python.sh): where jq is not installed, or where this system
registers a gate another way (Windows), that half is not run and says so; what the current
step must write is spelled out in the test either way.

Run: python3 tests/test_hooks_lib.py
"""
import copy
import glob
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.join(ROOT, "tests")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if TESTS_DIR not in sys.path:
    sys.path.insert(1, TESTS_DIR)
import bench_fixture as fx                            # noqa: E402  run() and Skip
import installer_steps                                # noqa: E402
from igorlm import claude_config, installer           # noqa: E402
from igorlm.hostos import files as hostfiles          # noqa: E402
from igorlm.gates import launch                       # noqa: E402
from igorlm.hostos import shell                       # noqa: E402
from igorlm.hostos import tools as hosttools          # noqa: E402

LIB = os.path.join(ROOT, "lib", "hooks.sh")
FROZEN_STEP10 = os.path.join(ROOT, "tests", "fixtures", "install_step10_pre_hooks_lib.sh")
FROZEN_HELPERS = os.path.join(ROOT, "tests", "fixtures", "install_helpers_pre_python.sh")
# What this system starts a script at this path with, and the command field lib/hooks.sh
# carries for it: on Linux the path itself, "/opt/igorlm/igorlm/gates/subagent_brief.py".
ARGV = shell.script_argv(os.path.join(os.sep, "opt", "igorlm", "igorlm", "gates",
                                      "subagent_brief.py"))
CMD = claude_config.command_text(ARGV)
LABEL = "igorlm subagent briefing"
OURS = {"hooks": [{"type": "command", **launch.fields(ARGV), "timeout": 5,
                   "statusMessage": LABEL}]}
FOREIGN_START = {"matcher": "Explore", "hooks": [{"type": "command", "command": "/x/other.sh"}]}
FOREIGN_PRE = {"matcher": "Edit", "hooks": [{"type": "command", "command": "/x/lint.sh",
                                             "timeout": 30}]}


def bash():
    """The bash IgorLM's shell scripts run in on this system (Git for Windows' on Windows);
    Skip when there is none."""
    found = hosttools.bash()
    if not found:
        raise fx.Skip(f"no bash for IgorLM's shell libraries on this host: {hosttools.BASH_FIX}")
    return found


def home_env(home):
    """The environment of a child whose home directory is `home`, on either system."""
    return dict(os.environ, HOME=home, USERPROFILE=home)


def _bash(script, *args, home=None):
    """Run `script` in bash with lib/hooks.sh sourced; returns (rc, stdout + stderr)."""
    r = subprocess.run([bash(), "-c", 'set -uo pipefail; . "$0" || exit 99; ' + script, LIB,
                        *args], capture_output=True, text=True, encoding="utf-8", timeout=60,
                       env=home_env(home or tempfile.gettempdir()))
    return r.returncode, r.stdout + r.stderr


def _ensure(settings, bdir):
    return _bash('hooks_ensure "$1" "$2" SubagentStart "" "$3" 5 "$4"', settings, bdir, CMD,
                 LABEL)


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def _read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _raw(path):
    with open(path, "rb") as f:
        return f.read()


def _snap(path):
    return _raw(path), os.stat(path).st_mtime_ns


def _backups(bdir):
    return sorted(glob.glob(os.path.join(bdir, "settings.json.*.bak")))


def _check_registers_once(start):
    """T-7..T-9 core: one entry after run 1 (with a backup when there was a file to keep),
    nothing changed and no new backup after run 2, foreign entries preserved."""
    with tempfile.TemporaryDirectory() as home:
        settings = os.path.join(home, ".claude", "settings.json")
        bdir = os.path.join(home, ".local", "state", "igorlm", "backups")
        if start is not None:
            _write(settings, start)
        rc, out = _ensure(settings, bdir)
        assert rc == 0 and out.startswith("added"), out
        after = _read(settings)
        assert after["hooks"]["SubagentStart"][-1] == OURS, after
        assert "matcher" not in after["hooks"]["SubagentStart"][-1], "every agent: no matcher"
        want = copy.deepcopy(start or {})
        want.setdefault("hooks", {}).setdefault("SubagentStart", []).append(OURS)
        assert after == want, f"only our entry may be added:\n{after}"
        assert len(_backups(bdir)) == 1, _backups(bdir)
        snap = _snap(settings)
        rc, out = _ensure(settings, bdir)
        assert rc == 0 and out.strip() == "present", out
        assert _snap(settings) == snap, "a second run must not touch the file"
        assert len(_backups(bdir)) == 1, "a second run must not take another backup"
        assert not os.path.exists(settings + ".tmp")


def t7_an_absent_settings_file_gets_the_hook_once():
    """T-7: no settings.json yet."""
    _check_registers_once(None)


def t8_an_empty_settings_object_gets_the_hook_once():
    """T-8: settings.json is {}."""
    _check_registers_once({})


def t9_foreign_hooks_are_kept_and_ours_is_added_once():
    """T-9: someone else's PreToolUse and SubagentStart hooks, plus unrelated settings."""
    _check_registers_once({"model": "opus", "permissions": {"allow": ["Bash(ls:*)"]},
                           "hooks": {"PreToolUse": [FOREIGN_PRE],
                                     "SubagentStart": [FOREIGN_START]}})


def m2_backups_taken_in_the_same_second_never_overwrite_each_other():
    """M2 (quality gate): step 10 backs up up to three times within one second; each copy
    keeps its own file, so the first one is still the pre-install settings.json."""
    with tempfile.TemporaryDirectory() as home:
        settings, bdir = os.path.join(home, "settings.json"), os.path.join(home, "bak")
        _write(settings, {"v": 1})
        rc, out = _bash('for v in 1 2 3; do hooks_backup "$1" "$2" || exit 1; done',
                        settings, bdir)
        assert rc == 0, out
        made = out.split()
        assert len(set(made)) == 3 and _backups(bdir) == sorted(made), (made, _backups(bdir))
        assert all(oct(os.stat(b).st_mode & 0o777) == oct(os.stat(settings).st_mode & 0o777)
                   for b in made)


def t10_remove_drops_only_our_command_and_prunes_only_emptied_groups():
    """T-10: our entry goes; a group we shared with a foreign hook keeps that hook; the
    foreign SubagentStart and PreToolUse entries are unchanged; an emptied event is pruned."""
    shared = {"hooks": [{"type": "command", **launch.fields(ARGV), "timeout": 5},
                        {"type": "command", "command": "/x/keep.sh"}]}
    start = {"hooks": {"PreToolUse": [FOREIGN_PRE],
                       "SubagentStart": [FOREIGN_START, OURS, shared]}}
    with tempfile.TemporaryDirectory() as home:
        settings = os.path.join(home, ".claude", "settings.json")
        _write(settings, start)
        rc, out = _bash('hooks_remove "$1" SubagentStart "$2"', settings, CMD)
        assert rc == 0, out
        after = _read(settings)
        assert after["hooks"]["SubagentStart"] == [
            FOREIGN_START, {"hooks": [{"type": "command", "command": "/x/keep.sh"}]}], after
        assert json.dumps(after["hooks"]["PreToolUse"]) == json.dumps([FOREIGN_PRE])
        assert json.dumps(after["hooks"]["SubagentStart"][0]) == json.dumps(FOREIGN_START)
        _write(settings, {"hooks": {"PreToolUse": [FOREIGN_PRE], "SubagentStart": [OURS]}})
        rc, out = _bash('hooks_remove "$1" SubagentStart "$2"', settings, CMD)
        assert rc == 0, out
        assert _read(settings) == {"hooks": {"PreToolUse": [FOREIGN_PRE]}}, _read(settings)
        assert not os.path.exists(settings + ".tmp")


def ec7_remove_without_our_hook_changes_nothing():
    """EC-7 (lib side): hook absent -> rc 0, says so, the file is byte- and mtime-identical."""
    with tempfile.TemporaryDirectory() as home:
        settings = os.path.join(home, ".claude", "settings.json")
        _write(settings, {"hooks": {"SubagentStart": [FOREIGN_START]}})
        snap = _snap(settings)
        rc, out = _bash('hooks_remove "$1" SubagentStart "$2"', settings, CMD)
        assert rc == 0 and out.strip() == "absent", out
        assert _snap(settings) == snap
        rc, out = _bash('hooks_remove "$1" SubagentStart "$2"',
                        os.path.join(home, "missing.json"), CMD)
        assert rc == 0 and out.strip() == "absent", out


def ec6_a_malformed_settings_file_is_never_rewritten():
    """EC-6 (lib side): hooks_ensure fails, the file is byte-identical, no tmp is left."""
    with tempfile.TemporaryDirectory() as home:
        settings = os.path.join(home, ".claude", "settings.json")
        os.makedirs(os.path.dirname(settings))
        with open(settings, "w", newline="\n") as f:
            f.write('{"hooks": {"PreToolUse": [ broken\n')
        before = _raw(settings)
        rc, out = _ensure(settings, os.path.join(home, "bak"))
        assert rc != 0, out
        assert _raw(settings) == before
        assert not os.path.exists(settings + ".tmp")


# --- the installer's step 10, run in isolation ---------------------------------------------
def _step10_source():
    """The source of the installer's step 10 and of the one-hook registration it calls."""
    return (inspect.getsource(installer.Installer.step_10)
            + inspect.getsource(installer.Installer.register_hook))


def _fake_repo(tmp):
    """A checkout holding only the five hook commands (step 10 chmods them)."""
    repo = os.path.join(tmp, "repo")
    for name in ("read_gate.sh", "bash_gate.py", "powershell_gate.py", "subagent_brief.py",
                 "clew_gate.py"):
        path = os.path.join(repo, "igorlm", "gates", name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
    return repo


def _run_step10(home, repo, check=0, no_hook=0):
    """The installer's step 10 for the checkout `repo` in `home`, as a host with Claude Code
    runs it (installer_steps: the real step, on its own); returns (rc, output), the output
    ending in MISSING=0|1."""
    return installer_steps.run(["step_10"], home, repo=repo, check=bool(check),
                               no_hook=bool(no_hook))


def _run_frozen_step10(home, repo):
    """The step 10 that shipped while the installer was bash (FROZEN_STEP10, jq), with that
    installer's own helpers (FROZEN_HELPERS) and lib/hooks.sh; returns (rc, output)."""
    with open(FROZEN_HELPERS, encoding="utf-8") as f:
        helpers = f.read()
    with open(FROZEN_STEP10, encoding="utf-8") as f:
        block = f.read()
    script = ('set -uo pipefail\nREPO="$1"; CHECK=0; NO_HOOK=0; HAVE_CLAUDE=1\n'
              f'MISSING=0; WARNINGS=0\n. "$2"\n{helpers}\n{block}\necho "MISSING=$MISSING"\n')
    r = subprocess.run([bash(), "-c", script, "_", repo, LIB], capture_output=True, text=True,
                       encoding="utf-8", timeout=120, env=home_env(home))
    return r.returncode, r.stdout + r.stderr


def _argv(repo, name):
    """What this system registers for the hook `name` ("Read gate", ...) of the checkout at
    `repo`: the script's path on Linux (tests/test_claude_config.py H-2 spells both out)."""
    return next(h.argv for h in claude_config.hook_table(repo) if h.name == name)


def _command(repo, name):
    """_argv() as the command field of a hooks_table line."""
    return claude_config.command_text(_argv(repo, name))


def _group(repo, matcher, name, label):
    """One hook group exactly as step 10 writes it."""
    return {"matcher": matcher, "hooks": [{
        "type": "command", **launch.fields(_argv(repo, name)), "timeout": 10,
        "statusMessage": label}]}


def _gates(repo):
    """The two gate groups exactly as the shipped installer writes them."""
    return [_group(repo, "Read", "Read gate", "igorlm read gate"),
            _group(repo, "Bash", "Bash gate", "igorlm bash gate")]


CLEW_MATCHER = "mcp__(plugin_clew_)?clew__dossier"


def _clew_gate(repo):
    """The clew gate's group exactly as step 10 writes it (FR-3.3)."""
    return _group(repo, CLEW_MATCHER, "Clew gate", "igorlm clew gate")


def _powershell_gate(repo):
    """The shell gate's group for the PowerShell tool exactly as step 10 writes it."""
    return _group(repo, "PowerShell", "PowerShell gate", "igorlm powershell gate")


def _without_our_briefing(settings, repo):
    """settings with our SubagentStart entry, our PowerShell gate and our clew gate (if any)
    taken out, an emptied event pruned: what the shipped (frozen) step 10 wrote."""
    out = copy.deepcopy(settings)
    for event, name in (("SubagentStart", "SubagentStart briefing"), ("PreToolUse", "Clew gate"),
                        ("PreToolUse", "PowerShell gate")):
        groups = out.get("hooks", {}).get(event)
        if groups is not None:
            mine = [list(_argv(repo, name))]
            groups[:] = [g for g in groups
                         if [launch.entry_argv(h) for h in g["hooks"]] != mine]
            if not groups:
                del out["hooks"][event]
    return out


def _short(value, width=52):
    """`value` in at most `width` characters: its start and its end, where paths differ."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= width else text[:width // 2 - 1] + "…" + text[-(width // 2):]


def _first_difference(got, want, at="$"):
    """(where, got there, want there) for the first place the two JSON values differ, or
    None when they are equal."""
    if type(got) is type(want) and isinstance(got, dict):
        for key in list(got) + [k for k in want if k not in got]:
            if key not in got or key not in want:
                return f"{at}.{key}", got.get(key, "<absent>"), want.get(key, "<absent>")
            found = _first_difference(got[key], want[key], f"{at}.{key}")
            if found:
                return found
        return None if list(got) == list(want) else (at + " key order", list(got), list(want))
    if type(got) is type(want) and isinstance(got, list):
        for i, (a, b) in enumerate(zip(got, want)):
            found = _first_difference(a, b, f"{at}[{i}]")
            if found:
                return found
        return None if len(got) == len(want) else (f"{at} length", len(got), len(want))
    return None if got == want else (at, got, want)


def _same(got, want, what):
    """Assert that the JSON values `got` and `want` are equal, keys in the same order. The
    failure says `what`, shows both in full, and ENDS with one short line naming the first
    place they differ and the two values there: a hosted test run shows only about 160
    characters of the last line of a failure, and that line has to explain it."""
    found = _first_difference(got, want)
    if found:
        where, a, b = found
        raise AssertionError(f"{what}\ngot  {got}\nwant {want}\n"
                             f"{_short(where, 44)}: got {_short(a)} want {_short(b)}")


def rt1_the_step10_refactor_leaves_the_gates_exactly_as_shipped():
    """RT-1: (a) on a settings.json with foreign hooks only, the current step 10 and the
    frozen shipped one write identical gate entries, and the current one adds at most our
    SubagentStart group; (b) on a host with both gates already registered, the gates are
    not duplicated and nothing but our SubagentStart group is added.

    The frozen step is the bash installer as shipped for Linux: it needs jq, and it registers each
    gate as the bare path of its script. It is the reference only where both hold: where jq
    is not installed, or where this system registers a gate another way (Windows: `python`
    and the script, since no file starts by its path there; the shipped step under Git Bash
    would write Linux's entries, which is how this case failed on a hosted Windows machine
    that has jq), it is not run and a line says so. The current step is held to the same
    spelled-out entries either way."""
    start = {"model": "opus", "hooks": {"PreToolUse": [FOREIGN_PRE],
                                        "SubagentStart": [FOREIGN_START]}}
    with tempfile.TemporaryDirectory() as tmp:
        repo = _fake_repo(tmp)
        gates = os.path.join(repo, "igorlm", "gates")
        shipped = [(os.path.join(gates, "read_gate.sh"),), (os.path.join(gates, "bash_gate.py"),)]
        runs = {"current": _run_step10}
        if [_argv(repo, "Read gate"), _argv(repo, "Bash gate")] != shipped:
            print("  (this system does not register a gate as the bare path of its script: RT-1 "
                  "does not run the shipped Linux step 10; the current step is checked against "
                  "the same expected entries)")
        elif not shutil.which("jq"):
            print("  (jq not installed: RT-1 does not run the shipped jq step 10; the current "
                  "step is checked against the same expected entries)")
        else:
            runs["frozen"] = _run_frozen_step10
        homes = {}
        for name, run in runs.items():
            homes[name] = os.path.join(tmp, name)
            _write(os.path.join(homes[name], ".claude", "settings.json"), start)
            rc, out = run(homes[name], repo)
            assert rc == 0 and "MISSING=0" in out, f"{name}:\n{out}"
        new = _read(os.path.join(homes["current"], ".claude", "settings.json"))
        _same(new["hooks"]["PreToolUse"],
              [FOREIGN_PRE] + _gates(repo) + [_powershell_gate(repo), _clew_gate(repo)],
              "(a) the PreToolUse hooks the current step 10 wrote")
        want_old = dict(start, hooks=dict(start["hooks"], PreToolUse=[FOREIGN_PRE] + _gates(repo)))
        _same(_without_our_briefing(new, repo), want_old,
              "(a) the current step 10's file, our briefing and clew gate taken out")
        if "frozen" in homes:
            old = _read(os.path.join(homes["frozen"], ".claude", "settings.json"))
            _same(old["hooks"]["PreToolUse"], [FOREIGN_PRE] + _gates(repo),
                  "(a) the PreToolUse hooks the shipped step 10 wrote")
            _same(_without_our_briefing(new, repo), old, "(a) the refactor changed the gates")
            again = os.path.join(tmp, "again.json")     # the same two gates, by the module:
            _write(again, start)                         # jq's very bytes
            for row in claude_config.hook_table(repo)[:2]:
                claude_config.ensure_hook(again, os.path.join(tmp, "bak"), row.event,
                                          row.matcher, row.argv, row.timeout, row.label)
            assert _raw(again) == _raw(os.path.join(homes["frozen"], ".claude", "settings.json")), \
                "the module and jq write different bytes for the same edit"
        registered = dict(start, hooks=dict(start["hooks"],
                                            PreToolUse=[FOREIGN_PRE] + _gates(repo)))
        settings = os.path.join(tmp, "host", ".claude", "settings.json")
        _write(settings, registered)
        rc, out = _run_step10(os.path.join(tmp, "host"), repo)
        assert rc == 0 and "MISSING=0" in out, out
        after = _read(settings)
        cmds = [tuple(launch.entry_argv(h)) for g in after["hooks"]["PreToolUse"]
                for h in g["hooks"]]
        assert len(cmds) == len(set(cmds)) == 5, \
            f"(b) a gate was duplicated:\n{after}\n{len(cmds)} hooks: {_short(cmds, 130)}"
        # (b) is how an install made before the PowerShell row existed gets it: the Read and
        # Bash entries it registered stay as they are, and the new row is appended once.
        _same(after["hooks"]["PreToolUse"],
              [FOREIGN_PRE] + _gates(repo) + [_powershell_gate(repo), _clew_gate(repo)],
              "(b) the PreToolUse hooks of a host that had registered the Read and Bash gates")
        _same(_without_our_briefing(after, repo), registered,
              "(b) the registered host's file, our briefing and clew gate taken out")


def ec6_step10_reports_a_malformed_settings_file_and_leaves_it():
    """EC-6 (installer side): step 10 prints a failure, sets MISSING, leaves the file
    byte-identical and leaves no tmp file."""
    with tempfile.TemporaryDirectory() as tmp:
        repo, home = _fake_repo(tmp), os.path.join(tmp, "home")
        settings = os.path.join(home, ".claude", "settings.json")
        os.makedirs(os.path.dirname(settings))
        with open(settings, "w", newline="\n") as f:
            f.write("{ not json\n")
        rc, out = _run_step10(home, repo)
        assert "✗" in out and "failed to update" in out and "MISSING=1" in out, out
        assert _raw(settings) == b"{ not json\n"
        assert not os.path.exists(settings + ".tmp")


def t39_the_clew_gate_registers_once_and_removes_cleanly():
    """T-3.9 (FR-3.3): the hook table step 10 registers (claude_config.hook_table, which
    lib/hooks.sh's hooks_table prints since feature_claude_code_plugin Task 1.3) carries the
    clew gate's spec; step 10 adds it once (a second run says registered and edits nothing);
    hooks_remove takes exactly it out, leaving the file as it was before step 10 added it."""
    root = os.path.join(tempfile.gettempdir(), "r")
    spec = (f"PreToolUse|mcp__(plugin_clew_)?clew__dossier|{_command(root, 'Clew gate')}|"
            "Clew gate|igorlm clew gate|10")
    rc, table = _bash('hooks_table "$1"', root)
    assert rc == 0 and spec in table.splitlines(), f"hooks_table lost the clew gate:\n{table}"
    assert "claude_config.hook_table(self.repo)" in _step10_source() \
        and "claude_config.ensure_hook(" in _step10_source(), \
        "step 10 must read the hook table and register through claude_config"
    with tempfile.TemporaryDirectory() as tmp:
        repo, home = _fake_repo(tmp), os.path.join(tmp, "home")
        settings = os.path.join(home, ".claude", "settings.json")
        _write(settings, {"model": "opus", "hooks": {"PreToolUse": [FOREIGN_PRE]}})
        rc, out = _run_step10(home, repo)
        assert rc == 0 and "MISSING=0" in out and "Clew gate registered" in out, out
        added = _read(settings)
        assert added["hooks"]["PreToolUse"][-1] == _clew_gate(repo), added
        if hostfiles.MODES_ENFORCED:       # where a script starts by its execute bit
            assert os.access(_argv(repo, "Clew gate")[-1], os.X_OK), "step 10 chmods it"
        snap = _snap(settings)
        rc, out = _run_step10(home, repo)
        assert rc == 0 and "Clew gate hook registered" in out and _snap(settings) == snap, out
        rc, out = _run_step10(home, repo, no_hook=1)
        assert rc == 0 and "Clew gate hook skipped (--no-hook)" in out \
            and _snap(settings) == snap, out
        rc, out = _run_step10(os.path.join(tmp, "dry"), repo, check=1)
        assert rc == 0 and "would: register PreToolUse" in out \
            and not os.path.exists(os.path.join(tmp, "dry", ".claude")), out
        before = copy.deepcopy(added)
        before["hooks"]["PreToolUse"].pop()
        rc, out = _bash('hooks_remove "$1" PreToolUse "$2"', settings,
                        _command(repo, "Clew gate"))
        assert rc == 0 and out.strip() == "removed", out
        assert _read(settings) == before, _read(settings)


TESTS = [t7_an_absent_settings_file_gets_the_hook_once,
         t8_an_empty_settings_object_gets_the_hook_once,
         t9_foreign_hooks_are_kept_and_ours_is_added_once,
         m2_backups_taken_in_the_same_second_never_overwrite_each_other,
         t10_remove_drops_only_our_command_and_prunes_only_emptied_groups,
         ec7_remove_without_our_hook_changes_nothing,
         ec6_a_malformed_settings_file_is_never_rewritten,
         rt1_the_step10_refactor_leaves_the_gates_exactly_as_shipped,
         ec6_step10_reports_a_malformed_settings_file_and_leaves_it,
         t39_the_clew_gate_registers_once_and_removes_cleanly]

if __name__ == "__main__":
    fx.run(TESTS)
