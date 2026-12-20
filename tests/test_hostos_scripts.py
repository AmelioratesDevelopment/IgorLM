#!/usr/bin/env python3
"""igorlm/hostos/scripts.py: the command line by which Claude Code starts an IgorLM script.

A hook in ~/.claude/settings.json is a `command` string that Claude Code hands to a shell.
IgorLM registers its gates by that string and recognises them by it, so the string comes
from one function, command(), with one contract on Linux and on Windows: handed to the shell
Claude Code uses on this system, it starts the script and gives it the hook's stdin.

  SC-1  command(program) starts the program through every hook shell of this system, from
        every kind of path this system's command line carries,
  SC-2  a launcher is what gets started exactly where a file starts by its own path,
  SC-3  the command line itself, spelled out for this system,
  SC-4  same() ignores letter case exactly where this system's file names do.

MOCKING (RULE 5): none. The scripts started are written by the test: what is under test is
that the command line reaches whatever lies at the path. Real shells: `sh` on Linux; Git for
Windows' bash and PowerShell on Windows.

Run: python3 tests/test_hostos_scripts.py
"""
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
from igorlm.hostos import WINDOWS                     # noqa: E402
from igorlm.hostos import scripts                     # noqa: E402
from igorlm.hostos import tools as hosttools          # noqa: E402

STDIN = '{"tool_name": "Read"}'
# Directory names a checkout path may hold. Linux registers the path bare, as install.sh
# always has, so only a plain path has ever worked there (the module docstring says so);
# the Windows command quotes the path, and each of these has its own quoting rule.
PLAIN = ("plain-dir",)
AWKWARD = ("with space", "dollar $HOME & (paren)", "it's quoted", "both $x and ' here")


def hook_shells():
    """The shells Claude Code hands a hook's command to on this system, as (name, argv
    before the command): `sh -c` on Linux; Git for Windows' bash, and PowerShell (which it
    uses where that bash is absent), on Windows."""
    if not WINDOWS:
        return [("sh", ["sh", "-c"])]
    found = hosttools.bash()
    if not found:
        raise fx.Skip(f"no Git for Windows bash on this host: {hosttools.BASH_FIX}")
    shells = [("Git Bash", [found, "-c"])]
    for name in ("powershell.exe", "pwsh.exe"):
        if shutil.which(name):
            shells.append((name, [shutil.which(name), "-NoProfile", "-Command"]))
    return shells


def script(directory, name, says):
    """A Python script at `directory`/`name` that prints `says` and its stdin, startable by
    its path where files are (a #! line and the execute bit)."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"#!{sys.executable}\nimport sys\nsys.stdout.write({says!r} + sys.stdin.read())\n")
    os.chmod(path, 0o755)
    return path


def run(shell, command):
    """`command` handed to `shell` with the hook's stdin: (rc, stdout, stderr)."""
    r = subprocess.run([*shell, command], input=STDIN, capture_output=True, text=True,
                       encoding="utf-8", timeout=60)
    return r.returncode, r.stdout.strip(), r.stderr


def sc1_the_command_starts_the_script_through_every_hook_shell():
    """SC-1. A path with both a `'` and a `$` cannot be quoted one way for Git Bash and for
    PowerShell: it is quoted for Git Bash, the shell Claude Code prefers, and only that
    shell is asked."""
    shells = hook_shells()
    with tempfile.TemporaryDirectory() as tmp:
        for folder in PLAIN + (AWKWARD if WINDOWS else ()):
            program = script(os.path.join(tmp, folder), "gate.py", "RAN ")
            command = scripts.command(program)
            for name, shell in shells:
                if "'" in folder and "$" in folder and name != "Git Bash":
                    continue
                rc, out, err = run(shell, command)
                assert (rc, out) == (0, "RAN " + STDIN), \
                    f"{name} ran {command!r}: rc {rc}\n{out}\n{err}"


def sc2_a_launcher_is_started_exactly_where_files_start_by_path():
    """SC-2: whether this system starts a file by its path is asked of the system (the
    script is started directly); command(program, launcher) starts the launcher where it
    does, and the program where it does not."""
    with tempfile.TemporaryDirectory() as tmp:
        program = script(tmp, "gate.py", "PROGRAM ")
        launcher = script(tmp, "gate-launcher", "LAUNCHER ")
        try:
            starts_by_path = subprocess.run([program], input=STDIN, capture_output=True,
                                            text=True, timeout=60).stdout == "PROGRAM " + STDIN
        except OSError:
            starts_by_path = False
        want = ("LAUNCHER " if starts_by_path else "PROGRAM ") + STDIN
        for name, shell in hook_shells():
            rc, out, err = run(shell, scripts.command(program, launcher))
            assert (rc, out) == (0, want), f"{name}: rc {rc}\n{out}\n{err}"


def sc3_the_command_line_spelled_out():
    """SC-3: what is written into settings.json, literally. Linux: the path, bare. Windows:
    `python` and the path in single quotes with its backslashes; a path holding a `'` in
    double quotes with forward slashes; one holding a `'` and a `$` quoted for bash."""
    if not WINDOWS:
        assert scripts.command("/opt/IgorLM/igorlm/gates/bash_gate.py") == \
            "/opt/IgorLM/igorlm/gates/bash_gate.py"
        assert scripts.command("/opt/IgorLM/igorlm/gates/read_gate.py",
                               "/opt/IgorLM/igorlm/gates/read_gate.sh") == \
            "/opt/IgorLM/igorlm/gates/read_gate.sh"
        return
    assert scripts.command(r"C:\Users\Jo Doe\IgorLM\igorlm\gates\bash_gate.py") == \
        r"python 'C:\Users\Jo Doe\IgorLM\igorlm\gates\bash_gate.py'"
    assert scripts.command("C:/Users/Jo/IgorLM/igorlm/gates/read_gate.py",
                           "C:/Users/Jo/IgorLM/igorlm/gates/read_gate.sh") == \
        r"python 'C:\Users\Jo\IgorLM\igorlm\gates\read_gate.py'", "one spelling of separators"
    assert scripts.command(r"C:\Users\O'Brien\gates\bash_gate.py") == \
        "python \"C:/Users/O'Brien/gates/bash_gate.py\""
    assert scripts.command(r"C:\a $b\O'Brien\gate.py") == \
        r"python 'C:\a $b\O'\''Brien\gate.py'"


def sc4_same_ignores_letter_case_where_file_names_do():
    """SC-4: asked of this system's own file system."""
    with tempfile.TemporaryDirectory() as tmp:
        open(os.path.join(tmp, "CaseProbe"), "w").close()
        ignores_case = os.path.exists(os.path.join(tmp, "caseprobe"))
    a = scripts.command(os.path.join(tempfile.gettempdir(), "IgorLM", "Gate.py"))
    assert scripts.same(a, a)
    assert scripts.same(a, a.swapcase()) == ignores_case, (a, ignores_case)
    assert not scripts.same(a, a + "x")


TESTS = [sc1_the_command_starts_the_script_through_every_hook_shell,
         sc2_a_launcher_is_started_exactly_where_files_start_by_path,
         sc3_the_command_line_spelled_out,
         sc4_same_ignores_letter_case_where_file_names_do]

if __name__ == "__main__":
    fx.run(TESTS)
