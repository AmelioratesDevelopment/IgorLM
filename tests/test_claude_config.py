#!/usr/bin/env python3
"""igorlm/claude_config.py: the one implementation of IgorLM's edits to Claude Code's files.

~/.claude/settings.json and ~/.claude/CLAUDE.md belong to Claude Code and to everything else
the operator runs. IgorLM adds four hooks to the first and one marked doctrine block to the
second. Those edits used to be bash and jq (lib/hooks.sh, lib/doctrine.sh), which Windows has
neither of; they are Python now, the two libraries only run it, and this suite pins the
module itself, on Linux and on Windows alike:

  hooks      the table and the command each system registers (H-1, H-2); a registered command
             really starts its script through the shell Claude Code uses, from a path with
             backslashes and spaces on Windows (H-3); registered once, backed up once, a
             second run changes nothing (H-4); the file is written as jq wrote it and someone
             else's values go back exactly as they came, numbers and Windows paths included
             (H-5, H-6); removal takes only ours and prunes only what it emptied (H-7); a file
             that is not a JSON object is never rewritten (H-8); an empty file is an empty
             object (H-9); a write that fails leaves the file and no tmp (H-10); a symlink is
             edited at its target and the mode is kept (H-11); backups never overwrite each
             other (H-12); "ours" ignores letter case exactly where file names do (H-13)
  doctrine   the six states, with Unix and Windows line endings (D-1); the block, the marked
             and the unmarked text byte for byte (D-2); stripping the block for retire, and
             its refusals (D-3); the advice lines (D-4); the marker text (D-5)
  CLI        every command's output and exit code, "\\n" line ends on both systems (C-1)
  shims      lib/hooks.sh and lib/doctrine.sh give, through a real bash, what the module
             gives (S-1, S-2), hand a hook command over exactly as written (S-3), and
             carry the same launcher lines (S-4)

MOCKING (RULE 5): none. Real files under a temp directory, the real module, a real bash
(Git for Windows' on Windows, found by igorlm.hostos.tools.bash) and the real shells for
H-3. The stand-ins H-3 starts are the "gate scripts" of a made-up checkout: the point is that
the registered command reaches whatever script lies at that path. The real ~/.claude is never
opened.

Run: python3 tests/test_claude_config.py
"""
import contextlib
import glob
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.join(ROOT, "tests")
sys.path.insert(0, ROOT)
sys.path.insert(1, TESTS_DIR)
import bench_fixture as fx                            # noqa: E402  run() and Skip
from test_hostos_scripts import hook_shells           # noqa: E402  Claude Code's shells here
from igorlm import claude_config as cc                # noqa: E402
from igorlm.hostos import WINDOWS                     # noqa: E402
from igorlm.hostos import files as hostfiles          # noqa: E402
from igorlm.hostos import scripts                     # noqa: E402
from igorlm.hostos import tools as hosttools          # noqa: E402

PY = sys.executable
MODULE = os.path.join(ROOT, "igorlm", "claude_config.py")
HOOKS_LIB = os.path.join(ROOT, "lib", "hooks.sh")
DOCTRINE_LIB = os.path.join(ROOT, "lib", "doctrine.sh")
DOCTRINE_SRC = os.path.join(ROOT, "docs", "claude-instructions.md")
# The marker text is HARD-CODED here on purpose: every installed host already carries it.
BEGIN = "<!-- IGORLM:BEGIN (managed by install.sh — do not hand-edit between these markers) -->"
END = "<!-- IGORLM:END -->"
CMD = "/opt/igorlm/igorlm/gates/subagent_brief.py"
LABEL = "igorlm subagent briefing"
OURS = {"hooks": [{"type": "command", "command": CMD, "timeout": 5, "statusMessage": LABEL}]}
FOREIGN_START = {"matcher": "Explore", "hooks": [{"type": "command", "command": "/x/other.sh"}]}
FOREIGN_PRE = {"matcher": "Edit", "hooks": [{"type": "command", "command": "/x/lint.sh",
                                             "timeout": 30}]}
# A hook command as Windows users write them: a quoted program path with backslashes and a
# space, and quoted arguments. It must come back from every edit exactly as it went in.
WINDOWS_COMMAND = '"C:\\Program Files\\Tool Kit\\lint.exe" --config "D:\\my settings\\lint.json" \'x y\''


# ---- helpers ---------------------------------------------------------------------------------
def write_bytes(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def write_json(path, obj):
    write_bytes(path, (json.dumps(obj, indent=2) + "\n").encode("utf-8"))


def raw(path):
    with open(path, "rb") as f:
        return f.read()


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def snap(path):
    return raw(path), os.stat(path).st_mtime_ns


def backups_in(bdir, name="settings.json"):
    return sorted(glob.glob(os.path.join(bdir, name + ".*.bak")))


def ensure(settings, bdir, command=CMD):
    return cc.ensure_hook(settings, bdir, "SubagentStart", "", command, 5, LABEL)


@contextlib.contextmanager
def unreplaceable(path):
    """While inside, the file `path` cannot be replaced by a new one, by the means each
    system has: Linux admits no new name into a directory without write permission, Windows
    does not replace a read-only file. (Not for a suite run as root, which no permission
    stops.)"""
    target = path if WINDOWS else os.path.dirname(path)
    before = stat.S_IMODE(os.stat(target).st_mode)
    os.chmod(target, stat.S_IREAD if WINDOWS else stat.S_IRUSR | stat.S_IXUSR)
    try:
        yield
    finally:
        os.chmod(target, before)


def bash():
    """The bash IgorLM's shell scripts run in on this system; Skip when there is none."""
    found = hosttools.bash()
    if not found:
        raise fx.Skip(f"no bash for IgorLM's shell libraries on this host: {hosttools.BASH_FIX}")
    return found


def run_lib(lib, script, *args, cwd=None):
    """`script` in bash with `lib` sourced, `args` as $1...: (rc, stdout bytes, stderr)."""
    r = subprocess.run([bash(), "-c", 'set -uo pipefail; . "$0" || exit 99; ' + script, lib,
                        *args], capture_output=True, timeout=60, cwd=cwd)
    return r.returncode, r.stdout, r.stderr.decode("utf-8", "replace")


def cli(*args):
    """`python igorlm/claude_config.py ARGS`, started by its path as the libs start it:
    (rc, stdout bytes, stderr)."""
    r = subprocess.run([PY, MODULE, *args], capture_output=True, timeout=60)
    return r.returncode, r.stdout, r.stderr.decode("utf-8", "replace")


def block(body):
    """A managed block exactly as the installer writes it: BEGIN, body, END."""
    return (BEGIN + "\n" + body + END + "\n").encode("utf-8")


def src_text():
    with open(DOCTRINE_SRC, encoding="utf-8", newline="") as f:
        return f.read()


# ---- hooks: the table and the command --------------------------------------------------------
def h1_the_table_lists_the_four_hooks():
    """H-1: the events, matchers, names, labels and timeouts; one row per hook; the lines
    the bash callers read carry the same six fields."""
    root = os.path.join(tempfile.gettempdir(), "checkout")
    rows = cc.hook_table(root)
    assert [(r.event, r.matcher, r.name, r.label, r.timeout) for r in rows] == [
        ("PreToolUse", "Read", "Read gate", "igorlm read gate", 10),
        ("PreToolUse", "Bash", "Bash gate", "igorlm bash gate", 10),
        ("PreToolUse", "mcp__(plugin_clew_)?clew__dossier", "Clew gate", "igorlm clew gate", 10),
        ("SubagentStart", "", "SubagentStart briefing", "igorlm subagent briefing", 5)], rows
    assert len({r.command for r in rows}) == 4, "two hooks share a command"
    assert cc.table_lines(root) == ["|".join((*r[:5], str(r.timeout))) for r in rows]
    for spec in cc.HOOKS:
        for name in filter(None, (spec.program, spec.launcher)):
            assert os.path.isfile(os.path.join(ROOT, "igorlm", "gates", name)), \
                f"the table names {name}, which is not in igorlm/gates"


def h2_the_registered_command_is_the_host_layers():
    """H-2: the command of every row is igorlm.hostos.scripts.command's, and it is what each
    system starts a script by: the script's path on Linux (read_gate.sh for the Read gate,
    the path registered since 2026-08-20), `python '<script>'` on Windows (read_gate.py
    there: no file starts by a #! line). Both spelled out, so a change to either shows."""
    root = os.path.join(tempfile.gettempdir(), "My Checkout")
    gates = os.path.join(root, "igorlm", "gates")
    got = [r.command for r in cc.hook_table(root)]
    assert got == [scripts.command(os.path.join(gates, s.program),
                                   os.path.join(gates, s.launcher) if s.launcher else None)
                   for s in cc.HOOKS], got
    if WINDOWS:
        want = [f"python '{os.path.join(gates, n)}'" for n in
                ("read_gate.py", "bash_gate.py", "clew_gate.py", "subagent_brief.py")]
    else:
        want = [os.path.join(gates, n) for n in
                ("read_gate.sh", "bash_gate.py", "clew_gate.py", "subagent_brief.py")]
    assert got == want, f"registered {got}\nwant {want}"


def h3_a_registered_command_starts_its_script():
    """H-3: every row of the table, registered in a settings.json, read back out of the file
    and handed to each shell Claude Code uses here, starts the script at that path and gives
    it the hook's stdin. On Windows the checkout and the settings file lie under directories
    with a space, so the path has backslashes and a space in it. (Linux registers the path
    bare, as install.sh always has: a checkout path with a space never worked there, and
    that is left as it is.)"""
    shells = hook_shells()
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "gate root" if WINDOWS else "gate-root")
        gates = os.path.join(root, "igorlm", "gates")
        os.makedirs(gates)
        for spec in cc.HOOKS:
            path = os.path.join(gates, spec.program)
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(f"#!{PY}\nimport sys\n"
                        f"sys.stdout.write('RAN {spec.program} ' + sys.stdin.read())\n")
            os.chmod(path, 0o755)
            if spec.launcher:                  # the real launcher, beside the stand-in
                shutil.copy2(os.path.join(ROOT, "igorlm", "gates", spec.launcher),
                             os.path.join(gates, spec.launcher))
                os.chmod(os.path.join(gates, spec.launcher), 0o755)
        settings = os.path.join(tmp, "user home", ".claude", "settings.json")
        rows = cc.hook_table(root)
        for row in rows:
            out = cc.ensure_hook(settings, os.path.join(tmp, "bak"), row.event, row.matcher,
                                 row.command, row.timeout, row.label)
            assert out.startswith("added "), out
        stored = [h["command"] for groups in load(settings)["hooks"].values()
                  for g in groups for h in g["hooks"]]
        assert stored == [r.command for r in rows], stored
        if WINDOWS:
            assert all("\\" in c and " root" in c for c in stored), stored
        for command, spec in zip(stored, cc.HOOKS):
            assert cc.has_hook(settings, spec.event, command)
            for name, argv in shells:
                r = subprocess.run([*argv, command], input='{"tool": "x"}', text=True,
                                   capture_output=True, timeout=60)
                assert (r.returncode, r.stdout.strip()) == \
                    (0, f'RAN {spec.program} {{"tool": "x"}}'), \
                    f"{name} ran {command!r}: rc {r.returncode}\n{r.stdout}\n{r.stderr}"


# ---- hooks: registering ----------------------------------------------------------------------
def _check_registers_once(start):
    with tempfile.TemporaryDirectory() as home:
        settings = os.path.join(home, ".claude", "settings.json")
        bdir = os.path.join(home, ".local", "state", "igorlm", "backups")
        if start is not None:
            write_json(settings, start)
        out = ensure(settings, bdir)
        after = load(settings)
        want = json.loads(json.dumps(start or {}))
        want.setdefault("hooks", {}).setdefault("SubagentStart", []).append(OURS)
        assert after == want, f"only our entry may be added:\n{after}"
        assert "matcher" not in after["hooks"]["SubagentStart"][-1], "every agent: no matcher"
        made = backups_in(bdir)
        assert len(made) == 1 and out == f"added {made[0]}", (out, made)
        assert raw(made[0]) == (b"{}\n" if start is None else
                                (json.dumps(start, indent=2) + "\n").encode()), "not the old file"
        before = snap(settings)
        assert ensure(settings, bdir) == "present"
        assert snap(settings) == before, "a second run must not touch the file"
        assert backups_in(bdir) == made, "a second run must not take another backup"
        assert os.listdir(os.path.dirname(settings)) == ["settings.json"], "a tmp file is left"


def h4_a_hook_is_registered_once_and_backed_up_once():
    """H-4 (T-7..T-9 of feature_subagent_briefing, on the module): on an absent file, on {}
    and beside someone else's hooks and settings."""
    _check_registers_once(None)
    _check_registers_once({})
    _check_registers_once({"model": "opus", "permissions": {"allow": ["Bash(ls:*)"]},
                           "hooks": {"PreToolUse": [FOREIGN_PRE],
                                     "SubagentStart": [FOREIGN_START]}})


JQ_TEXT = """{
  "model": "opus",
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Edit",
        "hooks": [
          {
            "type": "command",
            "command": "/x/lint.sh",
            "timeout": 30
          }
        ]
      },
      {
        "matcher": "Bash",
        "hooks": [
          {
            "type": "command",
            "command": "/r/igorlm/gates/bash_gate.py",
            "timeout": 10,
            "statusMessage": "igorlm bash gate"
          }
        ]
      }
    ]
  },
  "empty": {},
  "none": []
}
"""


def h5_the_file_is_written_as_jq_wrote_it():
    """H-5: two-space indentation, keys in the order they were, our group last in its event
    with its keys in jq's order (matcher, hooks; type, command, timeout, statusMessage), {}
    and [] closed on one line, one final line break: the text below is what lib/hooks.sh's
    jq program printed for the same input (tests/test_hooks_lib.py RT-1 compares against the
    real jq where it is installed)."""
    with tempfile.TemporaryDirectory() as home:
        settings = os.path.join(home, "settings.json")
        write_bytes(settings, json.dumps({"model": "opus", "hooks": {"PreToolUse": [FOREIGN_PRE]},
                                          "empty": {}, "none": []}).encode())
        cc.ensure_hook(settings, os.path.join(home, "bak"), "PreToolUse", "Bash",
                       "/r/igorlm/gates/bash_gate.py", 10, "igorlm bash gate")
        assert raw(settings).decode("utf-8") == JQ_TEXT, raw(settings).decode("utf-8")


FOREIGN_TEXT = """{
  "ratio": 1.10,
  "huge": 1e400,
  "exact": 12345678901234567890123456789,
  "negative": -0,
  "name": "Zoë — 東京 \\u0001 \\"quoted\\" back\\\\slash",
  "lone": "\\ud83d",
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Write",
        "hooks": [
          {
            "type": "command",
            "command": "\\"C:\\\\Program Files\\\\Tool Kit\\\\lint.exe\\" --config \\"D:\\\\my settings\\\\lint.json\\" 'x y'",
            "timeout": 2.50
          }
        ]
      }
    ]
  }
}
"""


def h6_someone_elses_values_go_back_exactly_as_they_came():
    """H-6: numbers keep their very digits (1.10, a number no float can hold, a long
    integer, -0), text keeps its characters and its escapes, and a Windows command line with
    quotes, backslashes and spaces keeps every one of them: after our hook is added and
    removed again the file is byte for byte the file it was. Our own Windows-style command
    survives the same round trip and is found by its exact text."""
    ours = "python 'C:\\Users\\Jo Doe\\My IgorLM\\igorlm\\gates\\bash_gate.py'"
    with tempfile.TemporaryDirectory() as home:
        settings = os.path.join(home, "settings.json")
        write_bytes(settings, FOREIGN_TEXT.encode("utf-8"))
        assert load(settings)["hooks"]["PreToolUse"][0]["hooks"][0]["command"] == WINDOWS_COMMAND
        out = cc.ensure_hook(settings, os.path.join(home, "bak"), "PreToolUse", "Bash", ours, 10,
                             "igorlm bash gate")
        assert out.startswith("added "), out
        text = raw(settings).decode("utf-8")
        for literal in ('"ratio": 1.10,', '"huge": 1e400,', '"negative": -0,', '"timeout": 2.50',
                        '"exact": 12345678901234567890123456789,', '"lone": "\\ud83d"'):
            assert literal in text, f"{literal} was rewritten:\n{text}"
        entry = json.loads(text.replace("1e400", "1"))["hooks"]["PreToolUse"]
        assert entry[0]["hooks"][0]["command"] == WINDOWS_COMMAND, entry[0]
        assert entry[1]["hooks"][0]["command"] == ours, entry[1]
        assert cc.has_hook(settings, "PreToolUse", ours)
        assert cc.has_hook(settings, "PreToolUse", WINDOWS_COMMAND)
        assert not cc.has_hook(settings, "PreToolUse", ours.replace("Jo Doe", "JoDoe"))
        assert not cc.has_hook(settings, "SubagentStart", ours), "another event is another hook"
        assert cc.ensure_hook(settings, os.path.join(home, "bak"), "PreToolUse", "Bash", ours,
                              10, "igorlm bash gate") == "present"
        assert cc.remove_hook(settings, "PreToolUse", ours) == "removed"
        assert raw(settings) == FOREIGN_TEXT.encode("utf-8"), raw(settings).decode("utf-8")


def h7_remove_takes_only_ours_and_prunes_only_what_it_emptied():
    """H-7 (T-10, EC-7): our entry goes; a group we shared with someone else's hook keeps
    that hook; other groups and events are untouched; an emptied event is pruned. With our
    hook absent, or no file, nothing is written at all."""
    shared = {"hooks": [{"type": "command", "command": CMD, "timeout": 5},
                        {"type": "command", "command": "/x/keep.sh"}]}
    with tempfile.TemporaryDirectory() as home:
        settings = os.path.join(home, ".claude", "settings.json")
        write_json(settings, {"hooks": {"PreToolUse": [FOREIGN_PRE],
                                        "SubagentStart": [FOREIGN_START, OURS, shared]}})
        assert cc.remove_hook(settings, "SubagentStart", CMD) == "removed"
        after = load(settings)
        assert after == {"hooks": {"PreToolUse": [FOREIGN_PRE], "SubagentStart": [
            FOREIGN_START, {"hooks": [{"type": "command", "command": "/x/keep.sh"}]}]}}, after
        write_json(settings, {"hooks": {"PreToolUse": [FOREIGN_PRE], "SubagentStart": [OURS]}})
        assert cc.remove_hook(settings, "SubagentStart", CMD) == "removed"
        assert load(settings) == {"hooks": {"PreToolUse": [FOREIGN_PRE]}}, load(settings)
        before = snap(settings)
        assert cc.remove_hook(settings, "SubagentStart", CMD) == "absent"
        assert cc.remove_hook(settings, "PreToolUse", CMD) == "absent"
        assert snap(settings) == before, "absent must not write"
        assert cc.remove_hook(os.path.join(home, "missing.json"), "SubagentStart", CMD) == "absent"
        assert os.listdir(os.path.dirname(settings)) == ["settings.json"]


def h8_a_file_that_is_not_a_json_object_is_never_rewritten():
    """H-8 (EC-6): broken JSON, NaN (which jq and Claude Code do not read as JSON), another
    top-level type, a "hooks" that is no object, an event that is no array, bytes that are
    not UTF-8: ensure_hook raises, the file is byte-identical, no tmp file and no backup are
    left, and has_hook says no."""
    cases = {"broken": b'{"hooks": {"PreToolUse": [ broken\n',
             "NaN": b'{"x": NaN}\n',
             "an array": b'[1, 2]\n',
             "a string": b'"settings"\n',
             "hooks is an array": b'{"hooks": []}\n',
             "the event is an object": b'{"hooks": {"SubagentStart": {"a": 1}}}\n',
             "not UTF-8": b'{"name": "\xff\xfe"}\n'}
    for name, data in cases.items():
        with tempfile.TemporaryDirectory() as home:
            settings = os.path.join(home, ".claude", "settings.json")
            write_bytes(settings, data)
            try:
                ensure(settings, os.path.join(home, "bak"))
            except cc.ConfigError as e:
                assert "settings.json" in str(e), f"{name}: the message does not name the file"
            else:
                raise AssertionError(f"{name}: the hook was added")
            assert raw(settings) == data, f"{name}: the file was rewritten"
            assert os.listdir(os.path.dirname(settings)) == ["settings.json"], name
            assert not os.path.exists(os.path.join(home, "bak")), f"{name}: a backup was taken"
            assert not cc.has_hook(settings, "SubagentStart", CMD), name
            assert cc.remove_hook(settings, "SubagentStart", CMD) == "absent", name


def h9_an_empty_file_is_an_empty_object():
    """H-9: a settings.json holding nothing (or white space) configures nothing: the hook is
    added to {}. (jq printed nothing for such a file, so lib/hooks.sh said "added" and left
    the file empty.) A byte-order mark at the start of a file is read past and kept."""
    for data in (b"", b"  \n"):
        with tempfile.TemporaryDirectory() as home:
            settings = os.path.join(home, "settings.json")
            write_bytes(settings, data)
            assert ensure(settings, os.path.join(home, "bak")).startswith("added ")
            assert load(settings) == {"hooks": {"SubagentStart": [OURS]}}, load(settings)
    with tempfile.TemporaryDirectory() as home:
        settings = os.path.join(home, "settings.json")
        write_bytes(settings, cc.BOM + b'{"model": "opus"}\n')
        assert ensure(settings, os.path.join(home, "bak")).startswith("added ")
        assert raw(settings).startswith(cc.BOM + b"{\n"), raw(settings)[:8]
        assert cc.has_hook(settings, "SubagentStart", CMD)
        assert json.loads(raw(settings)[len(cc.BOM):])["model"] == "opus"


def h10_a_write_that_fails_leaves_the_file_and_no_tmp():
    """H-10: when the new file cannot take the old one's place, ensure_hook and remove_hook
    raise OSError, settings.json is byte-identical and no tmp file is left beside it."""
    with tempfile.TemporaryDirectory() as home:
        settings = os.path.join(home, ".claude", "settings.json")
        write_json(settings, {"hooks": {"SubagentStart": [FOREIGN_START, OURS]}})
        before = raw(settings)
        for attempt in (lambda: ensure(settings, os.path.join(home, "bak"), "/other/command"),
                        lambda: cc.remove_hook(settings, "SubagentStart", CMD)):
            with unreplaceable(settings):
                try:
                    attempt()
                except OSError:
                    pass
                else:
                    raise AssertionError("the edit went through a file that cannot be replaced")
            assert raw(settings) == before
            assert os.listdir(os.path.dirname(settings)) == ["settings.json"]
        assert cc.remove_hook(settings, "SubagentStart", CMD) == "removed", "it works afterwards"


def h11_a_symlink_is_edited_at_its_target_and_the_mode_is_kept():
    """H-11: a settings.json that links into a dotfiles checkout stays a link, and the
    target gets the hook; a private file (0600) stays private where permission bits are what
    keeps a file private."""
    with tempfile.TemporaryDirectory() as tmp:
        target = os.path.join(tmp, "dotfiles", "settings.json")
        link = os.path.join(tmp, "home", ".claude", "settings.json")
        write_json(target, {"model": "opus"})
        os.chmod(target, 0o600)
        os.makedirs(os.path.dirname(link))
        try:
            os.symlink(target, link)
        except OSError as e:
            raise fx.Skip(f"this user may not create symbolic links here ({e})") from None
        assert ensure(link, os.path.join(tmp, "bak")).startswith("added ")
        assert os.path.islink(link), "the link was replaced by a file"
        assert load(target) == {"model": "opus", "hooks": {"SubagentStart": [OURS]}}
        assert os.listdir(os.path.dirname(link)) == ["settings.json"]
        assert os.listdir(os.path.dirname(target)) == ["settings.json"]
        if hostfiles.MODES_ENFORCED:
            assert stat.S_IMODE(os.stat(target).st_mode) == 0o600, oct(os.stat(target).st_mode)
        assert cc.remove_hook(link, "SubagentStart", CMD) == "removed"
        assert os.path.islink(link) and load(target) == {"model": "opus", "hooks": {}}


def h12_backups_never_overwrite_each_other():
    """H-12 (M2): three backups within one second are three files, each the file as it was,
    with its mode; no file means no backup and no error; a backup directory that cannot be
    made is an OSError and leaves nothing."""
    with tempfile.TemporaryDirectory() as home:
        settings, bdir = os.path.join(home, "settings.json"), os.path.join(home, "bak")
        write_json(settings, {"v": 1})
        made = [cc.backup(settings, bdir) for _ in range(3)]
        assert len(set(made)) == 3 and backups_in(bdir) == sorted(made), (made, backups_in(bdir))
        assert all(raw(b) == raw(settings) for b in made)
        assert all(stat.S_IMODE(os.stat(b).st_mode) == stat.S_IMODE(os.stat(settings).st_mode)
                   for b in made)
        assert cc.backup(os.path.join(home, "missing.json"), bdir) == ""
        blocked = os.path.join(home, "a file")
        write_bytes(blocked, b"x")
        try:
            cc.backup(settings, blocked)
        except OSError:
            pass
        else:
            raise AssertionError("a backup was reported inside a file")


def h13_ours_ignores_letter_case_exactly_where_file_names_do():
    """H-13: a command that differs from ours only in letter case starts the same file on a
    system whose file names ignore case, and another file on one whose names do not. What
    this system does is asked of its own file system, and has_hook / remove_hook agree."""
    with tempfile.TemporaryDirectory() as home:
        write_bytes(os.path.join(home, "CaseProbe"), b"")
        ignores_case = os.path.exists(os.path.join(home, "caseprobe"))
        assert scripts.same("python 'C:\\IgorLM\\gate.py'", "python 'c:\\igorlm\\GATE.PY'") \
            == ignores_case
        settings = os.path.join(home, "settings.json")
        write_json(settings, {"hooks": {"SubagentStart": [OURS]}})
        assert cc.has_hook(settings, "SubagentStart", CMD.upper()) == ignores_case
        assert cc.remove_hook(settings, "SubagentStart", CMD.upper()) == \
            ("removed" if ignores_case else "absent")


# ---- the doctrine ----------------------------------------------------------------------------
PROSE = "# Machine-wide instructions\n\nSome operator prose that is not ours.\n\n"
UNMARKED = "## Prefer Igorlm for token-heavy work\n\nA hand-pasted doctrine body.\n"


def _doc_cases():
    current = block(src_text()).decode("utf-8")
    stale = block("## Prefer IgorLM for token-heavy work\n\nolder text\n").decode("utf-8")
    return {
        "nothing of ours": (PROSE, "none"),
        "the phrase in running prose": (PROSE + "We prefer igorlm for token-heavy work.\n", "none"),
        "seven hashes are no heading": (PROSE + "####### Prefer IgorLM for token-heavy work\n",
                                        "none"),
        "an unmarked copy": (PROSE + UNMARKED, "unmanaged"),
        "an unmarked copy, shouted, level 6": (
            PROSE + "######\tPREFER IGORLM FOR TOKEN-HEAVY WORK (old)\n", "unmanaged"),
        "the current block": (PROSE + current, "managed-current"),
        "the current block, blank lines after": (PROSE + current + "\n\n", "managed-current"),
        "the current block, text after": (PROSE + current + "\n## Later\nmine\n",
                                          "managed-current"),
        "a stale block": (PROSE + stale, "managed-stale"),
        "an unmarked copy above a current block": (PROSE + UNMARKED + "\n" + current,
                                                   "duplicate"),
        "an unmarked copy below a stale block": (PROSE + stale + "\n" + UNMARKED, "duplicate"),
        "a BEGIN with no END": (PROSE + BEGIN + "\n## Prefer IgorLM for token-heavy work\n",
                                "managed-stale"),
    }


def d1_the_six_states_with_either_line_ending():
    """D-1: doctrine_state names each shape of CLAUDE.md, and names it the same when the
    file was saved with Windows line endings (an editor there rewrites every line, the
    marker lines too: the block is still the block, and still current)."""
    with tempfile.TemporaryDirectory() as home:
        doc = os.path.join(home, "CLAUDE.md")
        assert cc.doctrine_state(doc, DOCTRINE_SRC) == "absent"
        os.makedirs(os.path.join(home, "a-directory.md"))
        assert cc.doctrine_state(os.path.join(home, "a-directory.md"), DOCTRINE_SRC) == "absent"
        for name, (text, want) in _doc_cases().items():
            for ending in ("\n", "\r\n"):
                write_bytes(doc, text.replace("\n", ending).encode("utf-8"))
                got = cc.doctrine_state(doc, DOCTRINE_SRC)
                assert got == want, f"{name} ({ending!r} line ends): {got}, want {want}"
                assert got in cc.DOCTRINE_STATES
                assert cc.doctrine_block_current(doc, DOCTRINE_SRC) == \
                    (want == "managed-current" or name.endswith("above a current block")), name
        write_bytes(doc, block(src_text())[:-1])                  # no final line break
        assert cc.doctrine_state(doc, DOCTRINE_SRC) == "managed-current"


def d2_the_block_the_marked_and_the_unmarked_text():
    """D-2: doctrine_block is BEGIN, the source's bytes, END; doctrine_marked is the block
    with its markers; doctrine_unmarked is everything else, every kept line with the ending
    it had (a last line without one gets one). A BEGIN with no END takes all that follows:
    the reason such a file is never refreshed."""
    with tempfile.TemporaryDirectory() as home:
        doc, src = os.path.join(home, "CLAUDE.md"), os.path.join(home, "src.md")
        write_bytes(src, "## Doctrine — body\nline two\n".encode("utf-8"))
        want_block = (BEGIN + "\n## Doctrine — body\nline two\n" + END + "\n").encode("utf-8")
        assert cc.doctrine_block(src) == want_block
        write_bytes(doc, b"# Mine\r\n\r\n" + want_block + b"after\r\nlast, no ending")
        assert cc.doctrine_marked(doc) == want_block
        assert cc.doctrine_unmarked(doc) == b"# Mine\r\n\r\nafter\r\nlast, no ending\n"
        assert cc.doctrine_block_current(doc, src)
        write_bytes(doc, b"# Mine\n" + BEGIN.encode("utf-8") + b"\nbody\n## After\nuser text\n")
        assert cc.doctrine_unmarked(doc) == b"# Mine\n"
        write_bytes(doc, b"")
        assert cc.doctrine_marked(doc) == b"" and cc.doctrine_unmarked(doc) == b""
        for missing in (cc.doctrine_block, cc.doctrine_marked, cc.doctrine_unmarked):
            try:
                missing(os.path.join(home, "missing.md"))
            except OSError:
                continue
            raise AssertionError(f"{missing.__name__} read a file that is not there")


def d3_stripping_the_block_for_retire():
    """D-3: doctrine_stripped gives the file without its block and without the one blank
    line the installer put before it, whatever follows the block and whichever line endings
    the file has; a BEGIN without END, two blocks, an END before its BEGIN or no block at all
    are refused, since nothing says where such a block ends."""
    body = block(src_text())
    user = b"# Mine\n\nnotes I keep\n"
    with tempfile.TemporaryDirectory() as home:
        doc = os.path.join(home, "CLAUDE.md")
        for tail in (b"", b"## Later\nadded after the install\n", b"no final line break"):
            write_bytes(doc, user + b"\n" + body + tail)
            assert cc.doctrine_stripped(doc) == user + tail, cc.doctrine_stripped(doc)
            crlf = (user + b"\n" + body + tail).replace(b"\n", b"\r\n")
            write_bytes(doc, crlf)
            assert cc.doctrine_stripped(doc) == (user + tail).replace(b"\n", b"\r\n")
        write_bytes(doc, body)                          # the block is the whole file
        assert cc.doctrine_stripped(doc) == b""
        write_bytes(doc, b"# Mine\n" + body)            # no blank line to take
        assert cc.doctrine_stripped(doc) == b"# Mine\n"
        begin, end = BEGIN.encode("utf-8") + b"\n", END.encode("utf-8") + b"\n"
        for name, data in (("BEGIN without END", user + begin + b"body\n## After\n"),
                           ("two blocks", user + body + b"\n" + body),
                           ("END before BEGIN", user + end + b"x\n" + begin),
                           ("no block", user)):
            write_bytes(doc, data)
            try:
                cc.doctrine_stripped(doc)
            except cc.ConfigError as e:
                assert "by hand" in str(e) and doc in str(e), str(e)
            else:
                raise AssertionError(f"{name}: stripped")


def d4_the_advice_lines():
    """D-4: one line for each state that needs the operator, naming the file and the
    command; nothing for a state that does not."""
    doc = "/home/me/.claude/CLAUDE.md"
    assert cc.doctrine_advice("unmanaged", doc) == (
        f'doctrine unmanaged: {doc} has an unmarked "Prefer IgorLM for token-heavy work" '
        f"section, and install will not add a second copy beside it — back up {doc}, delete "
        "that old section by hand, then re-run: igorlmctl install")
    assert cc.doctrine_advice("duplicate", doc) == (
        f'doctrine duplicate: {doc} has the managed block AND an unmarked "Prefer IgorLM for '
        f'token-heavy work" copy outside the IGORLM markers — back up {doc}, delete the '
        "unmarked copy by hand (keep the marked block), then run: igorlmctl install")
    assert cc.doctrine_advice("managed-stale", doc) == (
        f"doctrine stale: the managed block in {doc} is older than this checkout's "
        "docs/claude-instructions.md — refresh it with: igorlmctl install")
    for state in ("absent", "none", "managed-current", "no such state"):
        assert cc.doctrine_advice(state, doc) == "", state


def _lib_constant(text, name):
    lines = [ln for ln in text.splitlines() if ln.startswith(name + "=")]
    assert len(lines) == 1, f"lib/doctrine.sh defines {name} {len(lines)} times"
    value = lines[0][len(name) + 1:]
    assert value[0] == value[-1] == '"', lines[0]
    return value[1:-1]


def d5_the_marker_text_has_one_spelling():
    """D-5: the markers every installed host carries: this file's literals, the module's
    constants and the two lib/doctrine.sh spells out for the bash callers that grep for
    them are the same text."""
    assert (cc.BEGIN_MARK, cc.END_MARK) == (BEGIN, END)
    with open(DOCTRINE_LIB, encoding="utf-8") as f:
        text = f.read()
    assert _lib_constant(text, "BEGIN_MARK") == BEGIN
    assert _lib_constant(text, "END_MARK") == END


# ---- the CLI ---------------------------------------------------------------------------------
def c1_the_cli_prints_bytes_and_exit_codes():
    """C-1: each command, started by the file's path as the libs start it: what it prints
    (with "\\n" line ends on both systems, never "\\r\\n": a shell compares the text), and its
    exit code: 0 done or yes, 1 failed or no (with one line on stderr naming the file), 2
    for a wrong command or argument count."""
    with tempfile.TemporaryDirectory() as home:
        settings, bdir = os.path.join(home, "settings.json"), os.path.join(home, "bak")
        root = os.path.join(home, "checkout")
        rc, out, err = cli("hooks-table", root)
        assert (rc, out, err) == (0, ("\n".join(cc.table_lines(root)) + "\n").encode(), ""), err
        assert cli("hooks-has", settings, "SubagentStart", CMD)[:2] == (1, b"")
        rc, out, err = cli("hooks-ensure", settings, bdir, "SubagentStart", "", CMD, "5", LABEL)
        made = backups_in(bdir)
        assert (rc, err) == (0, "") and len(made) == 1, (rc, out, err, made)
        assert out == os.fsencode(f"added {made[0]}") + b"\n", out
        assert load(settings) == {"hooks": {"SubagentStart": [OURS]}}, load(settings)
        assert cli("hooks-ensure", settings, bdir, "SubagentStart", "", CMD, "5", LABEL)[:2] \
            == (0, b"present\n")
        assert cli("hooks-has", settings, "SubagentStart", CMD)[:2] == (0, b"")
        rc, out, _ = cli("hooks-backup", settings, bdir)
        assert rc == 0 and out.endswith(b".bak\n") and b"\r" not in out, out
        assert os.path.isfile(os.fsdecode(out[:-1])), out
        assert cli("hooks-backup", os.path.join(home, "missing"), bdir)[:2] == (0, b"")
        assert cli("hooks-remove", settings, "SubagentStart", CMD)[:2] == (0, b"removed\n")
        assert cli("hooks-remove", settings, "SubagentStart", CMD)[:2] == (0, b"absent\n")
        write_bytes(settings, b"{ not json\n")
        rc, out, err = cli("hooks-ensure", settings, bdir, "SubagentStart", "", CMD, "5", LABEL)
        assert (rc, out) == (1, b"") and "settings.json" in err, (rc, out, err)
        assert raw(settings) == b"{ not json\n"
        write_bytes(settings, b"{}\n")
        rc, out, err = cli("hooks-ensure", settings, bdir, "SubagentStart", "", CMD, "soon", LABEL)
        assert (rc, out) == (1, b"") and "soon" in err and raw(settings) == b"{}\n", (rc, err)
        doc = os.path.join(home, "CLAUDE.md")
        assert cli("doctrine-state", doc, DOCTRINE_SRC)[:2] == (0, b"absent\n")
        write_bytes(doc, PROSE.encode() + block(src_text()) + b"mine\n")
        assert cli("doctrine-state", doc, DOCTRINE_SRC)[:2] == (0, b"managed-current\n")
        assert cli("doctrine-block-current", doc, DOCTRINE_SRC)[:2] == (0, b"")
        assert cli("doctrine-block-current", doc, settings)[:2] == (1, b"")
        assert cli("doctrine-block", DOCTRINE_SRC)[:2] == (0, block(src_text()))
        assert cli("doctrine-marked", doc)[:2] == (0, block(src_text()))
        assert cli("doctrine-unmarked", doc)[:2] == (0, PROSE.encode() + b"mine\n")
        rc, out, err = cli("doctrine-unmarked", os.path.join(home, "missing.md"))
        assert (rc, out) == (1, b"") and "missing.md" in err, (rc, out, err)
        rc, out, _ = cli("doctrine-advice", "managed-stale", doc)
        assert (rc, out) == (0, os.fsencode(cc.doctrine_advice("managed-stale", doc)) + b"\n")
        assert cli("doctrine-advice", "none", doc)[:2] == (1, b"")
        for bad in ((), ("hooks-has", settings), ("no-such-command", "x"),
                    ("doctrine-state", doc)):
            rc, out, err = cli(*bad)
            assert (rc, out) == (2, b"") and err.startswith("usage:"), (bad, rc, out, err)
    r = subprocess.run([PY, "-m", "igorlm.claude_config", "doctrine-advice", "none", "x"],
                       cwd=ROOT, capture_output=True, timeout=60)
    assert (r.returncode, r.stdout) == (1, b""), "python -m igorlm.claude_config differs"


# ---- the shims -------------------------------------------------------------------------------
def s1_lib_hooks_sh_gives_what_the_module_gives():
    """S-1: hooks_table, hooks_has, hooks_ensure, hooks_backup and hooks_remove, sourced in
    a real bash, print and return what the module does for the same files, and leave the
    same file behind."""
    with tempfile.TemporaryDirectory() as home:
        root = os.path.join(home, "checkout")
        rc, out, err = run_lib(HOOKS_LIB, 'hooks_table "$1"', root)
        assert (rc, out) == (0, ("\n".join(cc.table_lines(root)) + "\n").encode()), (rc, out, err)
        by_lib, by_module = os.path.join(home, "lib.json"), os.path.join(home, "module.json")
        start = {"model": "opus", "hooks": {"PreToolUse": [FOREIGN_PRE]}}
        for path in (by_lib, by_module):
            write_json(path, start)
        for row in cc.hook_table(root):
            rc, out, err = run_lib(HOOKS_LIB, 'hooks_ensure "$@"', by_lib,
                                   os.path.join(home, "bak-lib"), row.event, row.matcher,
                                   row.command, str(row.timeout), row.label)
            assert rc == 0 and out.startswith(b"added ") and out.endswith(b".bak\n"), (out, err)
            cc.ensure_hook(by_module, os.path.join(home, "bak-module"), row.event, row.matcher,
                           row.command, row.timeout, row.label)
            rc, out, _ = run_lib(HOOKS_LIB, 'hooks_ensure "$@"', by_lib,
                                 os.path.join(home, "bak-lib"), row.event, row.matcher,
                                 row.command, str(row.timeout), row.label)
            assert (rc, out) == (0, b"present\n"), out
            assert run_lib(HOOKS_LIB, 'hooks_has "$@"', by_lib, row.event, row.command)[:2] \
                == (0, b"")
        assert raw(by_lib) == raw(by_module), "the lib and the module wrote different files"
        assert len(backups_in(os.path.join(home, "bak-lib"), "lib.json")) == 4
        rc, out, _ = run_lib(HOOKS_LIB, 'hooks_backup "$1" "$2"', by_lib, os.path.join(home, "b2"))
        assert rc == 0 and raw(os.fsdecode(out[:-1])) == raw(by_lib), out
        rc, out, _ = run_lib(HOOKS_LIB, 'hooks_backup "$1" "$2"', os.path.join(home, "none"),
                             os.path.join(home, "b2"))
        assert (rc, out) == (0, b""), "no file: no backup, no failure"
        for row in cc.hook_table(root):
            assert run_lib(HOOKS_LIB, 'hooks_remove "$@"', by_lib, row.event, row.command)[:2] \
                == (0, b"removed\n")
            assert run_lib(HOOKS_LIB, 'hooks_remove "$@"', by_lib, row.event, row.command)[:2] \
                == (0, b"absent\n")
            assert run_lib(HOOKS_LIB, 'hooks_has "$@"', by_lib, row.event, row.command)[0] == 1
        assert load(by_lib) == start, load(by_lib)
        write_bytes(by_lib, b"{ not json\n")
        rc, out, err = run_lib(HOOKS_LIB, 'hooks_ensure "$@"', by_lib, os.path.join(home, "b3"),
                               "SubagentStart", "", CMD, "5", LABEL)
        assert rc != 0 and out == b"" and raw(by_lib) == b"{ not json\n", (rc, out, err)


def s2_lib_doctrine_sh_gives_what_the_module_gives():
    """S-2: doctrine_state, doctrine_block, doctrine_marked, doctrine_unmarked,
    doctrine_block_current and doctrine_advice, sourced in a real bash, for every shape of
    CLAUDE.md of D-1; and BEGIN_MARK / END_MARK as the shell sees them."""
    rc, out, err = run_lib(DOCTRINE_LIB, 'printf "%s\\n%s\\n" "$BEGIN_MARK" "$END_MARK"')
    assert (rc, out) == (0, (BEGIN + "\n" + END + "\n").encode("utf-8")), (rc, out, err)
    assert run_lib(DOCTRINE_LIB, 'doctrine_block "$1"', DOCTRINE_SRC)[:2] == \
        (0, cc.doctrine_block(DOCTRINE_SRC))
    with tempfile.TemporaryDirectory() as home:
        doc = os.path.join(home, "CLAUDE.md")
        assert run_lib(DOCTRINE_LIB, 'doctrine_state "$1" "$2"', doc, DOCTRINE_SRC)[:2] == \
            (0, b"absent\n")
        for name, (text, want) in _doc_cases().items():
            write_bytes(doc, text.encode("utf-8"))
            script = ('doctrine_state "$1" "$2"; doctrine_block_current "$1" "$2"; echo "$?"; '
                      'doctrine_advice "$3" "$1"; echo "$?"')
            rc, out, err = run_lib(DOCTRINE_LIB, script, doc, DOCTRINE_SRC, want)
            advice = cc.doctrine_advice(want, doc)
            expect = [want, "0" if cc.doctrine_block_current(doc, DOCTRINE_SRC) else "1",
                      *([advice, "0"] if advice else ["1"])]
            assert (rc, out) == (0, os.fsencode("\n".join(expect) + "\n")), (name, out, err)
            assert run_lib(DOCTRINE_LIB, 'doctrine_marked "$1"', doc)[:2] == \
                (0, cc.doctrine_marked(doc)), name
            assert run_lib(DOCTRINE_LIB, 'doctrine_unmarked "$1"', doc)[:2] == \
                (0, cc.doctrine_unmarked(doc)), name


def s3_the_libs_pass_their_arguments_through_as_written():
    """S-3: a hook command reaches settings.json as the very text the shell held: this
    system's command for a script (a bare path on Linux, `python '<path>'` on Windows), and
    command lines with quotes, backslashes and spaces. A lib sourced by a relative path
    still finds its module after the shell has changed directory. (Git for Windows' bash
    rewrites an argument that LOOKS like a Unix path into a Windows one when it starts a
    Windows program: right for the file arguments, and no hook command there is a bare Unix
    path.)"""
    with tempfile.TemporaryDirectory() as home:
        settings = os.path.join(home, "settings.json")
        for command in (scripts.command(CMD), WINDOWS_COMMAND,
                        "python 'C:\\Users\\Jo Doe\\gates\\bash_gate.py'",
                        "python \"C:/Users/O'Brien/gates/bash_gate.py\""):
            rc, out, err = run_lib(HOOKS_LIB, 'hooks_ensure "$@"', settings,
                                   os.path.join(home, "bak"), "SubagentStart", "", command, "5",
                                   LABEL)
            assert rc == 0 and out.startswith(b"added "), (rc, out, err)
            stored = [h["command"] for g in load(settings)["hooks"]["SubagentStart"]
                      for h in g["hooks"]]
            assert stored[-1] == command, f"stored {stored[-1]!r}, given {command!r}"
            assert run_lib(HOOKS_LIB, 'hooks_has "$@"', settings, "SubagentStart", command)[0] == 0
        r = subprocess.run([bash(), "-c", '. lib/doctrine.sh && cd "$1" && doctrine_state "$1/x" y',
                            "_", home], cwd=ROOT, capture_output=True, timeout=60)
        assert (r.returncode, r.stdout) == (0, b"absent\n"), (r.returncode, r.stdout, r.stderr)


def _launcher(path):
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    start = lines.index("_CLAUDE_CONFIG_LIB=${BASH_SOURCE[0]}")
    return lines[start:lines.index("}", start) + 1]


def s4_the_two_libs_carry_the_same_launcher():
    """S-4: each lib is sourced without the other, so each carries the few lines that find
    and start igorlm/claude_config.py; they are the same lines. Neither lib holds logic of
    its own any more: no jq, awk or grep outside its comments."""
    assert _launcher(HOOKS_LIB) == _launcher(DOCTRINE_LIB)
    assert any("claude_config.py" in line for line in _launcher(HOOKS_LIB))
    for lib in (HOOKS_LIB, DOCTRINE_LIB):
        with open(lib, encoding="utf-8") as f:
            code = [ln.split("#", 1)[0] for ln in f.read().splitlines()]
        for tool in ("jq", "awk", "grep", "sed", "mktemp"):
            used = [ln for ln in code if tool in ln.split()]
            assert not used, f"{os.path.basename(lib)} still runs {tool}: {used}"


TESTS = [h1_the_table_lists_the_four_hooks,
         h2_the_registered_command_is_the_host_layers,
         h3_a_registered_command_starts_its_script,
         h4_a_hook_is_registered_once_and_backed_up_once,
         h5_the_file_is_written_as_jq_wrote_it,
         h6_someone_elses_values_go_back_exactly_as_they_came,
         h7_remove_takes_only_ours_and_prunes_only_what_it_emptied,
         h8_a_file_that_is_not_a_json_object_is_never_rewritten,
         h9_an_empty_file_is_an_empty_object,
         h10_a_write_that_fails_leaves_the_file_and_no_tmp,
         h11_a_symlink_is_edited_at_its_target_and_the_mode_is_kept,
         h12_backups_never_overwrite_each_other,
         h13_ours_ignores_letter_case_exactly_where_file_names_do,
         d1_the_six_states_with_either_line_ending,
         d2_the_block_the_marked_and_the_unmarked_text,
         d3_stripping_the_block_for_retire,
         d4_the_advice_lines,
         d5_the_marker_text_has_one_spelling,
         c1_the_cli_prints_bytes_and_exit_codes,
         s1_lib_hooks_sh_gives_what_the_module_gives,
         s2_lib_doctrine_sh_gives_what_the_module_gives,
         s3_the_libs_pass_their_arguments_through_as_written,
         s4_the_two_libs_carry_the_same_launcher]

if __name__ == "__main__":
    fx.run(TESTS)
