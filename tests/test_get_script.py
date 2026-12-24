#!/usr/bin/env python3
"""The one command that downloads IgorLM and starts its installer: get-igorlm.ps1 (Windows)
and get-igorlm.sh (Linux), the two files the README's one-line install fetches and runs.

Each system runs its own file, the way the one-liner does: Windows gives the text to
`Invoke-Expression` in Windows PowerShell 5.1 (and in PowerShell 7 when it is installed);
Linux pipes the file into `sh`. Real processes, a real `git clone`. What is cloned is a
throwaway repository made here, whose install.cmd / install.sh only print a marker and their
arguments: this suite is about the two files' own job (get the code, start the installer,
pass its flags and its exit code on), not about the installer, which has its own suites.

Nothing of the user's is touched: the "remote", the target folder and every file are in a
temp directory, the real installer is never started, and no package is installed (the case
for a missing Git and Python runs with a PATH that has neither, and no winget, so the script
can only name what to do).

Run: python tests/test_get_script.py (from the repo root)
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(1, os.path.join(ROOT, "tests"))
import bench_fixture as fx  # noqa: E402
from igorlm import installer  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402

PS1 = os.path.join(ROOT, "get-igorlm.ps1")
SH = os.path.join(ROOT, "get-igorlm.sh")
INSTALLER = "install.cmd" if WINDOWS else "install.sh"
CLONE_URL = "https://github.com/AmelioratesDevelopment/IgorLM.git"
RAW = "https://raw.githubusercontent.com/AmelioratesDevelopment/IgorLM/main/"
FAKE_CMD = ("@echo off\r\necho FAKE-INSTALLER tag=TAG args=%*\r\n"
            "if \"%1\"==\"--fail\" exit /b 7\r\nexit /b 0\r\n")
FAKE_SH = ("#!/bin/sh\necho \"FAKE-INSTALLER tag=TAG args=$*\"\n"
           "[ \"$1\" = --fail ] && exit 7\nexit 0\n")
IDENTITY = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]


def _shells():
    """The programs that run the script on this system, each as the one-liner would."""
    if not WINDOWS:
        return [("sh", [shutil.which("sh") or "/bin/sh"])]
    found = []
    for name in ("powershell", "pwsh"):
        path = shutil.which(name)
        if path:
            found.append((name, [path, "-NoProfile", "-NonInteractive", "-Command",
                                 f"Invoke-Expression (Get-Content -Raw -LiteralPath '{PS1}');"
                                 " exit $LASTEXITCODE"]))
    return found


def _git(cwd, *args):
    subprocess.run(["git", *IDENTITY, *args], cwd=cwd, check=True, capture_output=True,
                   timeout=60)


def _remote(tmp):
    """A repository with a main and an `other` branch whose installers print their branch."""
    if not shutil.which("git"):
        raise fx.Skip("git is not on PATH")
    remote = os.path.join(tmp, "remote")
    os.makedirs(remote)
    _git(remote, "init", "-q", "-b", "main")
    _git(remote, "config", "core.autocrlf", "false")
    for tag in ("main", "other"):
        if tag != "main":
            _git(remote, "checkout", "-q", "-b", tag)
        for name, text in (("install.cmd", FAKE_CMD), ("install.sh", FAKE_SH)):
            with open(os.path.join(remote, name), "w", encoding="ascii", newline="") as f:
                f.write(text.replace("TAG", tag))
        _git(remote, "add", "-A")
        _git(remote, "commit", "-q", "-m", tag)
    _git(remote, "checkout", "-q", "main")
    return remote


def _run(shell, repo, target, path=None, **settings):
    env = {k: v for k, v in os.environ.items() if not k.startswith("IGORLM_")}
    env.update(IGORLM_GET_REPO=repo, IGORLM_GET_DIR=target,
               **{f"IGORLM_GET_{k.upper()}": v for k, v in settings.items()})
    if path is not None:
        env["PATH"] = path
    with open(SH, "rb") as script:
        r = subprocess.run(shell, env=env, cwd=tempfile.gettempdir(), capture_output=True,
                           stdin=subprocess.DEVNULL if WINDOWS else script, timeout=180)
    return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")


def _each_shell(case):
    """case(name, shell, remote, tmp) once a shell, each in a fresh temp directory."""
    shells = _shells()
    assert shells, "no shell to run the script with"
    for name, shell in shells:
        with tempfile.TemporaryDirectory() as tmp:
            case(name, shell, _remote(tmp), tmp)


def t1_one_command_clones_the_code_and_starts_the_installer_with_its_flags():
    def case(name, shell, remote, tmp):
        target = os.path.join(tmp, "Igor LM")           # a space: every path is quoted
        rc, out = _run(shell, remote, target, args="--check --no-hook")
        assert rc == 0, (name, rc, out)
        assert "FAKE-INSTALLER tag=main args=--check --no-hook" in out, (name, out)
        assert os.path.isfile(os.path.join(target, INSTALLER)), name
        assert os.path.isdir(os.path.join(target, ".git")), name
    _each_shell(case)


def _newer(remote):
    """One more commit on the remote's main, whose installers say tag=newer."""
    for name, text in (("install.cmd", FAKE_CMD), ("install.sh", FAKE_SH)):
        with open(os.path.join(remote, name), "w", encoding="ascii", newline="") as f:
            f.write(text.replace("TAG", "newer"))
    _git(remote, "commit", "-q", "-a", "-m", "newer")


def t2_run_again_an_installed_folder_is_left_as_it_is_and_the_installer_starts_again():
    """A folder IgorLM was installed from (it has its .venv) is never changed here, also when
    the repository has newer code: `igorlmctl update` is what updates an install."""
    def case(name, shell, remote, tmp):
        target = os.path.join(tmp, "IgorLM")
        assert _run(shell, remote, target)[0] == 0
        os.makedirs(os.path.join(target, ".venv"))
        mine = os.path.join(target, "mine.txt")
        with open(mine, "w", encoding="utf-8") as f:
            f.write("kept")
        _newer(remote)
        rc, out = _run(shell, remote, target, args="--refresh")
        assert rc == 0 and "not changed here" in out, (name, rc, out)
        assert "downloading" not in out and "getting the newest" not in out, (name, out)
        assert "FAKE-INSTALLER tag=main args=--refresh" in out, (name, out)
        assert os.path.isfile(mine), name
    _each_shell(case)


def t2b_a_folder_that_was_only_downloaded_gets_the_newest_code_first():
    """An earlier run downloaded the code and the installer ended before its first change
    (something it needs was missing): nothing is installed from the folder, so "run the same
    command again" brings the newest code, with whatever was fixed since, and starts that
    installer. A folder that cannot be brought up to date is used as it is."""
    def case(name, shell, remote, tmp):
        target = os.path.join(tmp, "IgorLM")
        assert _run(shell, remote, target)[0] == 0
        _newer(remote)
        rc, out = _run(shell, remote, target)
        assert rc == 0 and "getting the newest" in out, (name, rc, out)
        assert "FAKE-INSTALLER tag=newer args=" in out, (name, out)
        shutil.rmtree(remote, onerror=_writable)             # the repository is gone
        rc, out = _run(shell, remote, target)
        assert rc == 0 and "going on with what is there" in out, (name, rc, out)
        assert "FAKE-INSTALLER tag=newer args=" in out, (name, out)
    _each_shell(case)


def _writable(function, path, _error):
    """shutil.rmtree's handler for git's read-only object files on Windows."""
    os.chmod(path, 0o700)
    function(path)


def t3_a_folder_that_is_not_igorlm_is_refused_and_left_alone():
    def case(name, shell, remote, tmp):
        target = os.path.join(tmp, "taken")
        os.makedirs(target)
        with open(os.path.join(target, "notes.txt"), "w", encoding="utf-8") as f:
            f.write("the user's")
        rc, out = _run(shell, remote, target)
        assert rc == 1, (name, rc, out)
        assert "is not IgorLM" in out and "IGORLM_GET_DIR" in out, (name, out)
        assert "FAKE-INSTALLER" not in out, (name, out)
        assert os.listdir(target) == ["notes.txt"], (name, os.listdir(target))
    _each_shell(case)


def t4_an_empty_folder_is_used_and_the_ref_names_the_branch():
    def case(name, shell, remote, tmp):
        target = os.path.join(tmp, "empty")
        os.makedirs(target)
        rc, out = _run(shell, remote, target, ref="other")
        assert rc == 0 and "FAKE-INSTALLER tag=other args=" in out, (name, rc, out)
    _each_shell(case)


def t5_the_installers_exit_code_is_the_commands_and_is_named():
    def case(name, shell, remote, tmp):
        rc, out = _run(shell, remote, os.path.join(tmp, "IgorLM"), args="--fail")
        assert rc == 7, (name, rc, out)
        assert "exit code 7" in out and "not installed yet" in out, (name, out)
    _each_shell(case)


def t6_a_clone_that_fails_installs_nothing_and_says_so():
    def case(name, shell, remote, tmp):
        target = os.path.join(tmp, "IgorLM")
        rc, out = _run(shell, os.path.join(tmp, "no-such-repository"), target)
        assert rc == 1, (name, rc, out)
        assert "failed" in out and "Nothing was installed" in out, (name, out)
        assert "FAKE-INSTALLER" not in out, (name, out)
        assert not os.path.exists(os.path.join(target, INSTALLER)), name
    _each_shell(case)


def t6b_a_download_with_no_installer_says_so_and_does_not_block_the_next_run():
    """The clone works, and what it brought has no installer for this system (the default
    branch from before Windows was supported, on 2026-12-24: the run said "git clone failed"
    and left the folder, and the next run, with the right branch named, was refused by that
    folder as "not IgorLM"). Now the run says what is missing, removes the folder it made,
    and the next run with a branch that has an installer goes through. A folder that was
    there before the run (empty, the user's) is not removed."""
    def case(name, shell, remote, tmp):
        _git(remote, "checkout", "-q", "-b", "bare")
        _git(remote, "rm", "-q", "install.cmd", "install.sh")
        with open(os.path.join(remote, "README"), "w", encoding="ascii") as f:
            f.write("no installer here\n")
        _git(remote, "add", "-A")
        _git(remote, "commit", "-q", "-m", "bare")
        _git(remote, "checkout", "-q", "main")
        target = os.path.join(tmp, "IgorLM")
        rc, out = _run(shell, remote, target, ref="bare")
        assert rc == 1, (name, rc, out)
        assert "has no installer" in out and "IGORLM_GET_REF" in out, (name, out)
        assert "git clone of" not in out, (name, "the clone did not fail", out)
        assert "FAKE-INSTALLER" not in out and not os.path.exists(target), (name, out)
        rc, out = _run(shell, remote, target)
        assert rc == 0 and "FAKE-INSTALLER tag=main args=" in out, (name, rc, out)
        mine = os.path.join(tmp, "mine")
        os.makedirs(mine)
        rc, out = _run(shell, remote, mine, ref="bare")
        assert rc == 1 and "has no installer" in out and os.path.isdir(mine), (name, rc, out)
    _each_shell(case)


def t7_without_git_nothing_is_downloaded_and_the_way_to_get_it_is_named():
    """A PATH with no git (on Windows: no python and no winget either, so nothing can be
    installed and nothing is asked): exit 1, the pages or the command that bring what is
    missing, and no folder."""
    def case(name, shell, remote, tmp):
        target = os.path.join(tmp, "IgorLM")
        if WINDOWS:
            system = os.environ.get("SystemRoot", r"C:\Windows")
            bare = os.pathsep.join([os.path.join(system, "System32"), system])
        else:
            bare = os.path.join(tmp, "no-programs")
            os.makedirs(bare)
        rc, out = _run(shell, remote, target, path=bare)
        assert rc == 1, (name, rc, out)
        assert "was not downloaded" in out, (name, out)
        if WINDOWS:
            assert "git-scm.com/download/win" in out and "python.org/downloads" in out, out
            assert "winget" in out, (name, out)
        else:
            assert "sudo apt install git" in out, (name, out)
        assert not os.path.exists(target), name
    _each_shell(case)


def t8_the_two_files_and_the_readme_name_the_same_things():
    """The README's two one-liners fetch these two files; both files clone the repository
    the README's own `git clone` names; the PowerShell file asks Python for the installer's
    own floor, is ASCII (Windows PowerShell 5.1 reads a file without a mark in the system's
    code page) and never calls `exit`, which under `iex` would close the user's window; the
    shell file parses and runs nothing before its last line."""
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    assert f"irm {RAW}get-igorlm.ps1 | iex" in readme
    assert f"curl -fsSL {RAW}get-igorlm.sh | sh" in readme
    assert f"git clone {CLONE_URL}" in readme
    with open(PS1, "rb") as f:
        ps1 = f.read()
    with open(SH, encoding="utf-8") as f:
        sh = f.read()
    ps1.decode("ascii")
    ps1 = ps1.decode("ascii")
    assert f"'{CLONE_URL}'" in ps1 and CLONE_URL in sh
    assert f"irm {RAW}get-igorlm.ps1 | iex" in ps1 and f"curl -fsSL {RAW}get-igorlm.sh | sh" in sh
    assert installer.FLOOR_CODE in ps1, "the Python floor is the installer's"
    assert not re.search(r"(?m)^\s*exit\b", ps1), "exit would close the user's window"
    assert sh.rstrip().endswith("\nmain"), "everything runs from the last line"
    assert "\r" not in sh, "a shell file has LF line ends"
    if not WINDOWS:
        subprocess.run(["sh", "-n", SH], check=True, timeout=30)


TESTS = [t1_one_command_clones_the_code_and_starts_the_installer_with_its_flags,
         t2_run_again_an_installed_folder_is_left_as_it_is_and_the_installer_starts_again,
         t2b_a_folder_that_was_only_downloaded_gets_the_newest_code_first,
         t3_a_folder_that_is_not_igorlm_is_refused_and_left_alone,
         t4_an_empty_folder_is_used_and_the_ref_names_the_branch,
         t5_the_installers_exit_code_is_the_commands_and_is_named,
         t6_a_clone_that_fails_installs_nothing_and_says_so,
         t6b_a_download_with_no_installer_says_so_and_does_not_block_the_next_run,
         t7_without_git_nothing_is_downloaded_and_the_way_to_get_it_is_named,
         t8_the_two_files_and_the_readme_name_the_same_things]

if __name__ == "__main__":
    fx.run(TESTS)
