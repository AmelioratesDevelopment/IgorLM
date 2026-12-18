#!/usr/bin/env python3
"""bug_cli_help_keeper_tick_lows BUG A: `igorlmctl <verb> --help` prints help and does nothing.

Why this exists: the bash dispatch's no-argument arms never read their arguments, so
`igorlmctl restart --help` restarted the daemon (observed on the laptop, 0.9.10),
`uninstall --help` uninstalled with no confirmation, `register --help` re-registered and
`models reset --help` deleted the saved model list. One guard before the dispatch now prints the
verb's own lines from the header for -h/--help anywhere after any bash-handled verb, and the
no-argument verbs refuse extra words with exit 2.

Pinned (the plan's Test Plan IDs):

  * RT-A1  `restart --help`, `stop --help`, `start -h` print the header's start|stop|restart
           entry and exit 0; no "command not found" (nothing was run);
  * RT-A2  `uninstall --help` keeps the launcher and the install pointer, exit 0, help printed;
  * RT-A3  every bash-dispatched verb (the dispatch's own arms, parsed from bin/igorlmctl, so a
           new verb without help handling fails here), with --help and -h: its own block, exit 0,
           HOME unchanged; plus `models reset --help` beside a saved models.json, `restart now
           --help` and EC-2/EC-3 (`contribute -m --help`, `models vision -h`);
  * RT-A4  `restart --now`, `status x`, `uninstall --yes`, `restart --`, `stop ''` and `version
           --fetsh`: exit 2, the refusal on stderr, HOME unchanged, nothing run (EC-5);
  * RT-A5  the argparse verbs pass through: `catalog --help`, `lmstudio keeper --help`, `bench
           tiers --help` print argparse's usage (system python3 on PATH, nothing contacted);
  * EC-1   `igorlmctl --help` is the whole header, as before.

SAFETY (NFR-1, NFR-2): every run uses a copy of bin/, lib/ and assets/ in a temp tree, a temp
HOME and TMPDIR, no XDG_RUNTIME_DIR or D-Bus address, and a PATH directory of symlinked real
tools that holds no systemctl, claude, journalctl, curl or python3 (RT-A5 adds python3 alone,
for argparse). A regression in this file can therefore never restart, stop, re-register or
uninstall a real IgorLM. `_assert_safe` checks the PATH before each run.

MOCKING (RULE 5): none. The real script, real bash, real files.

Run: python3 tests/test_igorlmctl_help.py
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CTL = os.path.join(ROOT, "bin", "igorlmctl")

# FR-1: every verb the bash dispatch handles itself. FR-4: the verbs argparse (or install.sh)
# owns, which print their own help and must reach their program unchanged.
BASH_VERBS = ("status", "start", "stop", "restart", "logs", "savings", "version", "update",
              "migrate", "contribute", "mode", "models", "settings", "dashboard", "reload",
              "footer", "gates", "cost", "effectiveness", "register", "integration", "launcher",
              "headless", "uninstall")
ARGPARSE_VERBS = ("install", "doctor", "performance", "setup", "catalog", "lmstudio", "bench",
                  "open", "tui", "profile", "release", "rollback")
NO_ARG_VERBS = ("status", "start", "stop", "restart", "logs", "savings", "register", "launcher",
                "headless", "uninstall", "reload")
# Real tools by symlink: what the guard and the copied script's preamble need. Nothing here can
# reach a service, Claude Code or a python module.
SAFE_TOOLS = ("bash", "dirname", "readlink", "mktemp", "rm", "mkdir", "cp", "mv", "date",
              "basename", "cat", "sed", "grep")
FORBIDDEN = ("systemctl", "claude", "journalctl", "python3", "python", "curl", "ss")


# ---- fixtures -------------------------------------------------------------------------------
def safe_path(tmp: str, *extra: str) -> str:
    """A PATH directory holding SAFE_TOOLS (and `extra`) as symlinks to the real tools."""
    d = os.path.join(tmp, "safe-bin")
    os.makedirs(d, exist_ok=True)
    for tool in SAFE_TOOLS + extra:
        found = shutil.which(tool, path="/usr/bin:/bin")
        assert found, f"{tool} is not installed"
        if not os.path.lexists(os.path.join(d, tool)):
            os.symlink(found, os.path.join(d, tool))
    return d


def _assert_safe(path: str, allowed: tuple[str, ...] = ()) -> None:
    """NFR-1: refuse to run when a forbidden program is reachable on `path`."""
    reach = [t for t in FORBIDDEN if t not in allowed and shutil.which(t, path=path)]
    assert not reach, f"unsafe PATH for igorlmctl: {reach} reachable on {path}"


def ctl_tree(tmp: str) -> str:
    """A copy of this checkout's bin/, lib/ and assets/ (no .venv, no igorlm/): returns the
    copied bin/igorlmctl."""
    tree = os.path.join(tmp, "tree")
    for sub in ("bin", "lib", "assets"):
        shutil.copytree(os.path.join(ROOT, sub), os.path.join(tree, sub), symlinks=True)
    return os.path.join(tree, "bin", "igorlmctl")


class Env:
    """One sandbox: the copied tree, a HOME with a launcher, a pointer and a saved model list,
    a TMPDIR, and the safe PATH."""

    def __init__(self, tmp: str, *extra_tools: str) -> None:
        self.tmp = tmp
        self.ctl = ctl_tree(tmp)
        self.home = os.path.join(tmp, "home")
        self.tmpdir = os.path.join(tmp, "tmpdir")
        os.makedirs(self.tmpdir)
        self.path = safe_path(tmp, *extra_tools)
        self.allowed = extra_tools
        self.launcher = _touch(self.home, ".local/share/applications/igorlm.desktop",
                               "[Desktop Entry]\nName=IgorLM\n")
        self.pointer = _touch(self.home, ".local/state/igorlm/install.json",
                              '{"schema": 1, "root": "/nowhere", "contract": 1}\n')
        self.models = _touch(self.home, ".config/igorlm/models.json",
                             '{"schema": 1, "version": 3, "models": []}\n')

    def run(self, *args: str) -> subprocess.CompletedProcess:
        _assert_safe(self.path, self.allowed)
        env = {"HOME": self.home, "PATH": self.path, "TMPDIR": self.tmpdir, "LC_ALL": "C.UTF-8",
               "IGORLM_SKIP_SERVICES": "1", "IGORLM_MODELS_FILE": self.models}
        return subprocess.run([self.ctl, *args], env=env, capture_output=True, text=True,
                              timeout=60, stdin=subprocess.DEVNULL)

    def snapshot(self) -> dict[str, tuple[int, bytes]]:
        """Every file under HOME with its mode and content."""
        out: dict[str, tuple[int, bytes]] = {}
        for base, _dirs, files in os.walk(self.home):
            for name in files:
                p = os.path.join(base, name)
                with open(p, "rb") as f:
                    out[os.path.relpath(p, self.home)] = (os.stat(p).st_mode, f.read())
        return out


def _touch(home: str, rel: str, text: str) -> str:
    path = os.path.join(home, rel)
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
    """The verbs of bin/igorlmctl's top-level dispatch (its last `case "${1:-}" in`)."""
    with open(CTL, encoding="utf-8") as f:
        text = f.read()
    body = text[text.rindex('case "${1:-}" in'):]
    body = body[:body.index("\nesac")]
    return re.findall(r"^    ([a-z][a-z-]*)\)", body, re.M)


def full_help() -> str:
    """The header as `igorlmctl --help` prints it (EC-1)."""
    with open(CTL, encoding="utf-8") as f:
        lines = f.read().splitlines()[1:]
    out = []
    for line in lines:
        if line.startswith("# Created:"):
            break
        out.append(re.sub(r"^# ?", "", line))
    return "\n".join(out) + "\n"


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
    """Prevention 1: a verb added to the dispatch must be classified here (bash or argparse)."""
    got = dispatch_verbs()
    assert sorted(got) == sorted(BASH_VERBS + ARGPARSE_VERBS), (
        sorted(set(got) ^ set(BASH_VERBS + ARGPARSE_VERBS)))


@in_tmp
def rt_a3_every_bash_verb_prints_its_own_help(tmp: str) -> None:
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
    cases = [("restart", "--now"), ("status", "x"), ("uninstall", "--yes"), ("restart", "--"),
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


# ---- RT-A5: argparse verbs pass through ---------------------------------------------------------
@in_tmp
def rt_a5_argparse_verbs_keep_their_own_help(tmp: str) -> None:
    """The guard must not swallow them: their --help is argparse's (system python3, the real
    modules of this checkout; --help exits before anything is read or contacted)."""
    env = Env(tmp, "python3")
    # the argparse verbs run python3 -m igorlm.<cli> from the tree: give the copy the package
    shutil.copytree(os.path.join(ROOT, "igorlm"), os.path.join(tmp, "tree", "igorlm"),
                    ignore=shutil.ignore_patterns("__pycache__"))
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


def t_the_guard_is_plain_bash() -> None:
    """NFR-2: the help guard and its helpers never call python (help works without python3)."""
    with open(CTL, encoding="utf-8") as f:
        text = f.read()
    start = text.index("verb_help()")
    end = text.index("\n}\n", text.index("no_args()")) + 3
    code = [ln for ln in text[start:end].splitlines() if not ln.lstrip().startswith("#")]
    assert not [ln for ln in code if "python" in ln or "$PY" in ln], code


TESTS = [rt_a1_restart_stop_start_help_runs_nothing,
         rt_a2_uninstall_help_removes_nothing,
         rt_a3_the_dispatch_holds_exactly_the_classified_verbs,
         rt_a3_every_bash_verb_prints_its_own_help,
         rt_a3_help_anywhere_after_the_verb_wins,
         rt_a4_no_argument_verbs_refuse_extra_words,
         rt_a5_argparse_verbs_keep_their_own_help,
         ec1_bare_help_is_the_whole_header,
         t_header_says_every_verb_takes_help,
         t_the_guard_is_plain_bash]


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
