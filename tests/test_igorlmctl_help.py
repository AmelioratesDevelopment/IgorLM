#!/usr/bin/env python3
"""bug_cli_help_keeper_tick_lows BUG A: `igorlmctl <verb> --help` prints help and does nothing.

Why this exists: the dispatch's no-argument arms never read their arguments, so
`igorlmctl restart --help` restarted the daemon (observed on the laptop, 0.9.10),
`uninstall --help` uninstalled with no confirmation, `register --help` re-registered and
`models reset --help` deleted the saved model list. One guard before the dispatch now prints the
verb's own lines from the help for -h/--help anywhere after any verb the command handles
itself, and the no-argument verbs refuse extra words with exit 2.

The command is igorlm/ctl.py (one body of code for Linux and Windows, behind bin/igorlmctl
and bin/igorlmctl.cmd); every case here runs it through the launcher of this system
(tests/ctl_fixture.py). Its help text is that module's docstring, the ONE source.

Pinned (the plan's Test Plan IDs):

  * RT-A1  `restart --help`, `stop --help`, `start -h` print the help's start|stop|restart
           entry and exit 0; no "command not found" (nothing was run);
  * RT-A2  `uninstall --help` keeps the launcher and the install pointer, exit 0, help printed;
  * RT-A3  every verb the command handles itself (the dispatch's own table, read from
           igorlm/ctl.py, so a new verb without help handling fails here), with --help and -h:
           its own block, exit 0, HOME unchanged; plus `models reset --help` beside a saved
           models.json, `restart now --help` and EC-2/EC-3 (`contribute -m --help`, `models
           vision -h`);
  * RT-A4  `restart --now`, `status x`, `restart --`, `stop ''` and `version
           --fetsh`: exit 2, the refusal on stderr, HOME unchanged, nothing run (EC-5);
  * RT-A5  the argparse verbs pass through: `catalog --help`, `lmstudio keeper --help`, `bench
           tiers --help` print argparse's usage (nothing contacted);
  * EC-1   `igorlmctl --help` is the whole help text, as before;
  * NFR-2  help and the refusals need only the system Python and the command's own module
           (no venv, no service manager's module, no release client): they work in a tree
           that holds nothing else. Without any Python on PATH the launcher says so, exits
           127 and has changed nothing.

SAFETY (NFR-1, NFR-2): every run uses a copy of bin/, lib/ and assets/ and of the command's
own modules in a temp tree, a temp HOME and TMPDIR, no XDG_RUNTIME_DIR or D-Bus address, and
a PATH that holds the system Python and a few named real tools, and no systemctl, schtasks,
claude, journalctl or curl. A regression in this file can therefore never restart, stop,
re-register or uninstall a real IgorLM. `_assert_safe` checks the PATH before each run.

MOCKING (RULE 5): none. The real command, its real launcher, real files.

Run: python3 tests/test_igorlmctl_help.py
"""
from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import ctl_fixture  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402

# FR-1: every verb the command handles itself. FR-4: the verbs argparse (or the installer)
# owns, which print their own help and must reach their program unchanged.
OWN_VERBS = ("status", "start", "stop", "restart", "logs", "savings", "version", "update",
             "migrate", "contribute", "mode", "models", "settings", "dashboard", "reload",
             "footer", "gates", "cost", "effectiveness", "register", "integration", "launcher",
             "headless", "uninstall")
ARGPARSE_VERBS = ("install", "doctor", "performance", "setup", "catalog", "lmstudio", "bench",
                  "open", "profile", "release", "rollback")
NO_ARG_VERBS = ("status", "start", "stop", "restart", "logs", "savings", "register", "launcher",
                "headless", "reload")
# Programs no run here may reach: the service managers, Claude Code, and what status probes with.
FORBIDDEN = ("systemctl", "schtasks", "claude", "journalctl", "curl", "ss", "lms")


# ---- fixtures -------------------------------------------------------------------------------
def _assert_safe(path: str) -> None:
    """NFR-1: refuse to run when a forbidden program is reachable on `path`."""
    reach = [t for t in FORBIDDEN if shutil.which(t, path=path)]
    assert not reach, f"unsafe PATH for igorlmctl: {reach} reachable on {path}"


def ctl_tree(tmp: str, *more: str) -> str:
    """A copy of this checkout's bin/, lib/ and assets/ and of the command's own modules
    (no .venv, and of igorlm/ only what `igorlmctl` itself imports): returns the tree."""
    tree = os.path.join(tmp, "tree")
    ctl_fixture.deploy(tree, "bin", "lib", "assets", *more)
    return tree


class Env:
    """One sandbox: the copied tree, a HOME with a launcher, a pointer and a saved model list,
    a TMPDIR, and the sealed PATH."""

    def __init__(self, tmp: str, *more: str) -> None:
        self.tmp = tmp
        self.tree = ctl_tree(tmp, *more)
        self.home = os.path.join(tmp, "home")
        self.tmpdir = os.path.join(tmp, "tmpdir")
        os.makedirs(self.tmpdir)
        self.path = ctl_fixture.sealed_path(tmp)
        self.launcher = _touch(launchers.entry_path(self.home, env={}),
                               "[Desktop Entry]\nName=IgorLM\n")
        self.pointer = _touch(os.path.join(self.home, ".local", "state", "igorlm",
                                           "install.json"),
                              '{"schema": 1, "root": "/nowhere", "contract": 1}\n')
        self.models = _touch(os.path.join(self.home, ".config", "igorlm", "models.json"),
                             '{"schema": 1, "version": 3, "models": []}\n')

    def run(self, *args: str, path: str | None = None) -> subprocess.CompletedProcess:
        path = self.path if path is None else path
        _assert_safe(path)
        env = ctl_fixture.env(self.home, path, TMPDIR=self.tmpdir,
                              IGORLM_MODELS_FILE=self.models)
        return subprocess.run(ctl_fixture.argv(self.tree, *args), env=env,
                              capture_output=True, text=True, encoding="utf-8", timeout=60,
                              stdin=subprocess.DEVNULL)

    def snapshot(self) -> dict[str, tuple[int, bytes]]:
        """Every file under HOME with its mode and content."""
        out: dict[str, tuple[int, bytes]] = {}
        for base, _dirs, files in os.walk(self.home):
            for name in files:
                p = os.path.join(base, name)
                with open(p, "rb") as f:
                    out[os.path.relpath(p, self.home)] = (os.stat(p).st_mode, f.read())
        return out


def _touch(path: str, text: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def in_tmp(fn: Callable[[str], None]) -> Callable[[], None]:
    """Run `fn(tmp)` in a fresh temp dir, removed afterwards."""
    def wrapped() -> None:
        tmp = tempfile.mkdtemp(prefix="igorlm-ctl-help-")
        try:
            fn(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    wrapped.__name__ = fn.__name__
    return wrapped


def dispatch_verbs() -> list[str]:
    """The verbs of the command's top-level dispatch: the keys of igorlm/ctl.py's VERBS
    table, read from the source."""
    with open(ctl_fixture.SOURCE, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    tables = [node.value for node in tree.body if isinstance(node, ast.Assign)
              and [t.id for t in node.targets if isinstance(t, ast.Name)] == ["VERBS"]]
    assert len(tables) == 1 and isinstance(tables[0], ast.Dict), "one VERBS = {...} table"
    return [key.value for key in tables[0].keys]


def source_argparse_verbs() -> tuple[str, ...]:
    """ARGPARSE_VERBS as igorlm/ctl.py itself has it (the verbs its help guard leaves alone)."""
    with open(ctl_fixture.SOURCE, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "ARGPARSE_VERBS":
            return tuple(ast.literal_eval(node.value))
    raise AssertionError("igorlm/ctl.py has no ARGPARSE_VERBS")


def full_help() -> str:
    """The help as `igorlmctl --help` prints it (EC-1): the docstring of igorlm/ctl.py."""
    return ctl_fixture.help_text()


def names_verb(stdout: str, verb: str) -> bool:
    """True when a printed usage line is `igorlmctl <verb>` (alone or in a|b|c)."""
    for line in stdout.splitlines():
        m = re.match(r"\s*igorlmctl (\S+)", line)
        if m and verb in m.group(1).split("|"):
            return True
    return False


def assert_help(r: subprocess.CompletedProcess, verb: str, args: tuple[str, ...]) -> None:
    assert r.returncode == 0, (args, r.returncode, r.stdout[-600:], r.stderr[-600:])
    assert r.stderr == "", (args, r.stderr[-600:])
    assert names_verb(r.stdout, verb), (args, r.stdout[-600:])
    assert len(r.stdout) < len(full_help()) / 3, (args, "the whole help, not the verb's")
    assert "command not found" not in r.stdout, (args, r.stdout[-600:])


# ---- RT-A1: start / stop / restart ------------------------------------------------------------
@in_tmp
def rt_a1_restart_stop_start_help_runs_nothing(tmp: str) -> None:
    env = Env(tmp)
    for args in (("restart", "--help"), ("stop", "--help"), ("start", "-h")):
        r = env.run(*args)
        assert_help(r, args[0], args)
        assert "igorlmctl start|stop|restart" in r.stdout, (args, r.stdout)


# ---- RT-A2: uninstall --help --------------------------------------------------------------------
@in_tmp
def rt_a2_uninstall_help_removes_nothing(tmp: str) -> None:
    env = Env(tmp)
    r = env.run("uninstall", "--help")
    assert os.path.exists(env.launcher), "uninstall --help removed the launcher"
    assert os.path.exists(env.pointer), "uninstall --help removed the install pointer"
    assert_help(r, "uninstall", ("uninstall", "--help"))


# ---- RT-A3: every bash verb ---------------------------------------------------------------------
def rt_a3_the_dispatch_holds_exactly_the_classified_verbs() -> None:
    """Prevention 1: a verb added to the dispatch must be classified here (the command's own
    or argparse's), and the command's own list of argparse verbs is this one."""
    got = dispatch_verbs()
    assert sorted(got) == sorted(OWN_VERBS + ARGPARSE_VERBS), (
        sorted(set(got) ^ set(OWN_VERBS + ARGPARSE_VERBS)))
    assert sorted(source_argparse_verbs()) == sorted(ARGPARSE_VERBS), source_argparse_verbs()


@in_tmp
def rt_a3_every_own_verb_prints_its_own_help(tmp: str) -> None:
    env = Env(tmp)
    before = env.snapshot()
    for verb in dispatch_verbs():
        if verb in ARGPARSE_VERBS:
            continue
        for flag in ("--help", "-h"):
            assert_help(env.run(verb, flag), verb, (verb, flag))
    assert env.snapshot() == before, "a --help run changed HOME"


@in_tmp
def rt_a3_help_anywhere_after_the_verb_wins(tmp: str) -> None:
    """FR-2, EC-2, EC-3: models reset --help keeps models.json; nothing is committed or saved."""
    env = Env(tmp)
    before = env.snapshot()
    for args in (("models", "reset", "--help"), ("models", "reload", "--help"),
                 ("models", "vision", "-h"), ("models", "connection", "--help"),
                 ("restart", "now", "--help"), ("contribute", "-m", "--help"),
                 ("register", "x", "-h"), ("uninstall", "--yes", "--help"),
                 ("mode", "local-only", "--help"), ("version", "--fetch", "-h")):
        assert_help(env.run(*args), args[0], args)
    assert os.path.exists(env.models), "models reset --help deleted the saved model list"
    assert env.snapshot() == before, "a --help run changed HOME"


# ---- RT-A4: no-argument verbs refuse extra words ------------------------------------------------
@in_tmp
def rt_a4_no_argument_verbs_refuse_extra_words(tmp: str) -> None:
    env = Env(tmp)
    before = env.snapshot()
    cases = [("restart", "--now"), ("status", "x"), ("restart", "--"),
             ("stop", ""), ("register", "--force")]
    cases += [(verb, "extra") for verb in NO_ARG_VERBS]
    for args in cases:
        r = env.run(*args)
        assert r.returncode == 2, (args, r.returncode, r.stdout[-400:], r.stderr[-400:])
        assert f"igorlmctl {args[0]}: takes no arguments (got '{args[1]}')" in r.stderr, \
            (args, r.stderr)
        assert f"igorlmctl {args[0]} --help" in r.stderr, (args, r.stderr)
        assert "command not found" not in r.stdout + r.stderr, (args, r.stdout, r.stderr)
    for args in (("version", "--fetsh"), ("version", "--fetch", "extra")):
        r = env.run(*args)
        assert r.returncode == 2, (args, r.returncode, r.stdout[-400:], r.stderr[-400:])
        assert "igorlmctl version: takes only --fetch" in r.stderr, (args, r.stderr)
        assert "command not found" not in r.stdout + r.stderr, (args, r.stdout, r.stderr)
    assert env.snapshot() == before, "a refused run changed HOME"
    assert os.path.exists(env.launcher) and os.path.exists(env.pointer)


@in_tmp
def rt_a4_uninstall_takes_flags_and_refuses_the_rest(tmp: str) -> None:
    """`uninstall` is not a no-argument verb: it takes --all | --keep and --yes, and refuses
    any other word, and --all with --keep, with exit 2 and the refusal on stderr."""
    env = Env(tmp)
    before = env.snapshot()
    assert "igorlmctl uninstall [--all | --keep] [--yes]" in full_help()
    for args, said in ((("uninstall", "extra"), "takes --all, --keep and --yes only (got 'extra')"),
                       (("uninstall", "--force"), "takes --all, --keep and --yes only (got '--force')"),
                       (("uninstall", "--all", "--keep"), "takes --all or --keep, not both"),
                       (("uninstall", "--keep", "--all", "--yes"), "takes --all or --keep, not both")):
        r = env.run(*args)
        assert r.returncode == 2, (args, r.returncode, r.stdout[-400:], r.stderr[-400:])
        assert f"igorlmctl uninstall: {said}" in r.stderr, (args, r.stderr)
        assert "igorlmctl uninstall --help" in r.stderr, (args, r.stderr)
    assert env.snapshot() == before, "a refused uninstall changed HOME"
    assert os.path.exists(env.launcher) and os.path.exists(env.pointer)


# ---- RT-A5: argparse verbs pass through ---------------------------------------------------------
@in_tmp
def rt_a5_argparse_verbs_keep_their_own_help(tmp: str) -> None:
    """The guard must not swallow them: their --help is argparse's (the system Python, the
    real modules of this checkout; --help exits before anything is read or contacted)."""
    # the argparse verbs run `python -m igorlm.<cli>` from the tree: give the copy the package
    env = Env(tmp, "igorlm")
    for args, usage in ((("catalog", "--help"), "usage: igorlmctl catalog"),
                        (("lmstudio", "keeper", "--help"), "usage: igorlmctl lmstudio keeper"),
                        (("bench", "tiers", "--help"), "usage: igorlmctl bench tiers")):
        r = env.run(*args)
        assert r.returncode == 0, (args, r.returncode, r.stdout[-400:], r.stderr[-600:])
        assert usage in r.stdout, (args, r.stdout[:400])


# ---- EC-1: the whole help ------------------------------------------------------------------------
@in_tmp
def ec1_bare_help_is_the_whole_header(tmp: str) -> None:
    env = Env(tmp)
    for flag in ("--help", "-h"):
        r = env.run(flag)
        assert r.returncode == 0 and r.stdout == full_help(), (flag, r.stdout[-400:], r.stderr)


def t_header_says_every_verb_takes_help() -> None:
    assert "every verb takes -h/--help" in full_help(), "the header names the rule"


@in_tmp
def nfr2_help_and_refusals_need_only_the_commands_own_module(tmp: str) -> None:
    """NFR-2: help and the refusals work where nothing but the system Python and the command's
    own file are there: no venv, no service manager's module, no release client, no lib/. (It
    was "the guard is plain bash, no python3" while the command was a bash script; a broken
    install must still be able to say how to use the command.)"""
    tree = os.path.join(tmp, "bare")
    for rel in (*ctl_fixture.LAUNCHERS, os.path.join("igorlm", "__init__.py"),
                os.path.join("igorlm", "ctl.py"), os.path.join("igorlm", "hostos")):
        src, dest = os.path.join(ROOT, rel), os.path.join(tree, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.isdir(src):
            shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dest)
    home, path = os.path.join(tmp, "home"), ctl_fixture.sealed_path(tmp)
    _assert_safe(path)

    def run(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(ctl_fixture.argv(tree, *args), env=ctl_fixture.env(home, path),
                              capture_output=True, text=True, encoding="utf-8", timeout=60,
                              stdin=subprocess.DEVNULL)
    r = run("--help")
    assert r.returncode == 0 and r.stdout == full_help() and r.stderr == "", (r.stdout[-300:],
                                                                             r.stderr)
    assert_help(run("uninstall", "--help"), "uninstall", ("uninstall", "--help"))
    r = run("restart", "--now")
    assert r.returncode == 2 and "takes no arguments (got '--now')" in r.stderr, r.stderr
    r = run("version", "--fetsh")
    assert r.returncode == 2 and "takes only --fetch" in r.stderr, r.stderr
    assert os.listdir(home) == [], f"a help or refusal run wrote to HOME: {os.listdir(home)}"


@in_tmp
def nfr2_without_python_the_launcher_says_so_and_changes_nothing(tmp: str) -> None:
    """The launcher's one job besides starting the command: with no Python on PATH it names
    what is missing, exits 127, and nothing in HOME has changed (uninstall included)."""
    env = Env(tmp)
    before = env.snapshot()
    no_python = ctl_fixture.sealed_path(tmp, python=False)
    assert no_python != env.path
    for args in (("--help",), ("uninstall",), ("status",)):
        r = env.run(*args, path=no_python)
        assert r.returncode == 127, (args, r.returncode, r.stdout, r.stderr)
        assert "Python 3.11 or newer is needed" in r.stderr and r.stdout == "", (args, r.stderr)
    assert env.snapshot() == before, "a run without Python changed HOME"


TESTS = [rt_a1_restart_stop_start_help_runs_nothing,
         rt_a2_uninstall_help_removes_nothing,
         rt_a3_the_dispatch_holds_exactly_the_classified_verbs,
         rt_a3_every_own_verb_prints_its_own_help,
         rt_a3_help_anywhere_after_the_verb_wins,
         rt_a4_no_argument_verbs_refuse_extra_words,
         rt_a4_uninstall_takes_flags_and_refuses_the_rest,
         rt_a5_argparse_verbs_keep_their_own_help,
         ec1_bare_help_is_the_whole_header,
         t_header_says_every_verb_takes_help,
         nfr2_help_and_refusals_need_only_the_commands_own_module,
         nfr2_without_python_the_launcher_says_so_and_changes_nothing]


def main() -> None:
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                                       # report and go on
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
