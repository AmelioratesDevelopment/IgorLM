#!/usr/bin/env python3
"""The two files that start the installer: install.sh (Linux) and install.cmd (Windows).

The installer is igorlm/installer.py, ONE program for both systems. A tree's launcher only
finds Python 3.11 or newer and starts that module from the tree it lies in, so everything a
user can type (flags, --help, a refusal) is answered by the same code on both. Pinned here:

  * L-1  --help prints the installer's own description and runs no step; the launcher's exit
         code is the installer's (0 for help, 1 for an unknown flag and for flags that
         contradict each other), whatever directory it is started from;
  * L-2  without Python on PATH the launcher says what to install and exits 1, and `--check`
         still exits 0 (the README's promise: a dry run always does), having changed nothing;
  * L-3  the launcher is a few lines: every step lives in the Python installer, none in the
         launcher (no second installer to drift), and the Windows launcher is not a copy of
         the installer in another language;
  * L-4  both launchers are shipped by a release and exported to the public repository, the
         shell one is executable in git, and the Windows one is checked out with CRLF;
  * L-5  the installer refuses an interpreter older than 3.11 itself too, in words an old
         Python can still print (its first lines must parse there).

No test double: the real launcher of this checkout is started, with a scratch home and the
fixture's safe environment (release_install_fixture). L-2 runs it with a PATH that holds no
Python, which is a real machine without one as far as the launcher can tell.

Run: python3 tests/test_install_launcher.py
"""
import ast
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(1, os.path.join(ROOT, "tests"))
import bench_fixture as fx  # noqa: E402  run() and Skip
import release_install_fixture as rif  # noqa: E402
from igorlm import installer  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402

INSTALL = os.path.join(ROOT, "install.sh")
LAUNCHER = launchers.script(INSTALL)                 # what starts the installer here
BOTH = (INSTALL, os.path.join(ROOT, "install.cmd"))
MAX_LAUNCHER_LINES = 70


def _run(*flags, env=None, cwd=None, home=None):
    """The launcher with `flags`; (exit code, stdout, stderr)."""
    with tempfile.TemporaryDirectory() as scratch:
        env = env or rif.installer_env(home or scratch)
        r = subprocess.run([*rif.installer_argv(INSTALL), *flags], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=120, env=env,
                           cwd=cwd, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout, r.stderr


def l1_help_and_refusals_are_the_installers_own():
    with tempfile.TemporaryDirectory() as elsewhere:
        rc, out, err = _run("--help", cwd=elsewhere)
    assert rc == 0, (rc, out[-400:], err[-400:])
    assert out.strip() == installer.help_text().strip(), "--help is the installer's description"
    for word in ("--check", "--refresh", "--claude-only", "--plugin", "--force",
                 "IGORLM_SKIP_SERVICES", "install.cmd", "Touches, outside this repo"):
        assert word in out, word
    assert "[1/11]" not in out, "--help ran a step"
    rc, out, err = _run("-h", "--bogus")
    assert rc == 0 and "[1/11]" not in out, "the first flag decides: -h"
    rc, out, err = _run("--bogus", "--help")
    assert rc == 1 and out.strip() == "unknown flag: --bogus", (rc, out, err)
    rc, out, err = _run("--plugin", "--settings")
    assert rc == 1 and "opposite wirings" in out and "[1/11]" not in out, (rc, out)
    for extra in ("--plugin", "--settings", "--claude-only"):
        rc, out, err = _run("--refresh", extra)
        assert rc == 1 and "--refresh re-registers the current wiring" in out, (extra, rc, out)


def _path_without_python(scratch):
    """A PATH on which the launcher finds what it calls, except Python."""
    if WINDOWS:
        root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
        return os.path.join(root, "System32")
    return rif.tools_path(os.path.join(scratch, "bin"), ("dirname", "readlink"))


def l2_without_python_the_launcher_says_so_and_a_dry_run_still_exits_zero():
    with tempfile.TemporaryDirectory() as scratch:
        home = os.path.join(scratch, "home")
        os.makedirs(home)
        env = rif.installer_env(home, PATH=_path_without_python(scratch))
        rc, out, err = _run(env=env)
        said = out + err
        assert rc == 1, (rc, said)
        assert "3.11" in said and "python" in said.lower(), said
        assert "missing hard prerequisites" in said and "[1/11]" not in said, said
        rc, out, err = _run("--check", env=env)
        assert rc == 0 and "[check] complete" in out + err and "nothing changed" in out + err, \
            (rc, out, err)
        rc, out, err = _run("--skip-models", "--check", env=env)
        assert rc == 0, "--check anywhere among the flags"
        assert os.listdir(home) == [], f"the launcher wrote into the home: {os.listdir(home)}"


def l3_the_launchers_hold_no_step_of_the_installer():
    for path in BOTH:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        lines = [ln for ln in text.splitlines() if ln.strip()]
        name = os.path.basename(path)
        assert len(lines) <= MAX_LAUNCHER_LINES, f"{name} has {len(lines)} lines: it is a launcher"
        assert "-m igorlm.installer" in text, f"{name} starts the one installer"
        for step in ("[1/11]", "systemctl", "schtasks", "lms ", "claude mcp", "settings.json",
                     "CLAUDE.md", ".venv", "igorlmctl"):
            assert step not in text, f"{name} does part of the install itself ({step!r})"
    with open(INSTALL, encoding="utf-8") as f:
        first = f.readline()
    assert first.strip() == "#!/bin/sh", "the Python check must work in a plain sh"
    with open(INSTALL, encoding="utf-8") as f:
        shell = f.read()
    for bashism in ("[[", "local ", "function ", "<<<", "${BASH", "mapfile", "set -o pipefail"):
        assert bashism not in shell, f"install.sh is plain sh, but has {bashism!r}"


def _lines_of(name):
    with open(os.path.join(ROOT, "tools", "release", name), encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def l4_both_launchers_ship_and_start_as_their_system_starts_them():
    for listing in ("include.txt", "public.txt"):
        listed = _lines_of(listing)
        for name in ("install.sh", "install.cmd"):
            assert name in listed, f"tools/release/{listing} does not list {name}"
    r = subprocess.run(["git", "-C", ROOT, "ls-files", "-s", "--eol", "install.sh", "install.cmd"],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or not r.stdout.strip():
        raise fx.Skip("not a git work tree: the files' modes and line endings in git are not read")
    facts = {ln.split()[-1]: ln for ln in r.stdout.splitlines()}
    assert facts["install.sh"].startswith("100755"), facts["install.sh"]
    assert "i/lf" in facts["install.sh"] and "i/lf" in facts["install.cmd"], facts
    assert "eol=crlf" in facts["install.cmd"], \
        f"cmd.exe reads its scripts reliably only with CRLF: {facts['install.cmd']}"
    with open(os.path.join(ROOT, "install.cmd"), "rb") as f:
        raw = f.read()
    assert all(ord(ch) < 128 for ch in raw.decode("latin-1")), "install.cmd is plain ASCII"
    if WINDOWS:
        assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b""), "CRLF in the work tree"


def l5_the_installer_refuses_an_old_python_in_words_it_can_print():
    """The module's first statements (up to the floor check) are what an interpreter older
    than 3.11 runs before it is turned away: they use nothing newer than Python 3.6."""
    with open(os.path.join(ROOT, "igorlm", "installer.py"), encoding="utf-8") as f:
        source = f.read()
    head = source[:source.index("\nimport glob")]
    ast.parse(head, feature_version=(3, 6))
    assert "if sys.version_info < FLOOR" in head and "sys.exit(1)" in head, head[-400:]
    assert installer.FLOOR == (3, 11)
    ast.parse(source, feature_version=(3, 11))
    for rel in (("igorlm", "hostos", "install.py"), ("igorlm", "legacy_tray.py")):
        with open(os.path.join(ROOT, *rel), encoding="utf-8") as f:
            ast.parse(f.read(), feature_version=(3, 11))


TESTS = [l1_help_and_refusals_are_the_installers_own,
         l2_without_python_the_launcher_says_so_and_a_dry_run_still_exits_zero,
         l3_the_launchers_hold_no_step_of_the_installer,
         l4_both_launchers_ship_and_start_as_their_system_starts_them,
         l5_the_installer_refuses_an_old_python_in_words_it_can_print]

if __name__ == "__main__":
    fx.run(TESTS)
