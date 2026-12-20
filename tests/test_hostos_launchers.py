#!/usr/bin/env python3
"""Tests for igorlm/hostos/launchers.py and igorlm/hostos/terminal.py: what starts IgorLM
from outside its tree (the launchers in it, the `igorlmctl` entry on the user's PATH, the
entry in the desktop's list of applications) and "is a person at this stream". One contract
on Linux and Windows; every case below makes the same assertion on both.

Pinned:

  * command() and script(): the launcher of a command and of a tree's shell script, by this
    system's naming, and script_argv(): an argument vector that really starts the tree's
    own scripts (bin/igorlmctl answers `headless`-style read-only verbs through it), None
    for a script that is not there;
  * typed(): the command line a person pastes to start a tree's script with some option
    words. Typed into each shell this system has (sh; cmd and both PowerShells), it starts
    that launcher with exactly those words: from a plain folder, where it is the launcher's
    own path and the words, from a folder with a space in its name, from one with `&` and
    brackets, and from one with an apostrophe;
  * python_utf8(): a Python started with the environment it returns writes "—" and "⚠" to
    a pipe as UTF-8, from an environment that names no encoding at all; a PYTHONUTF8 the
    user set is left as it is;
  * the entry on PATH: link_write() then link_text() gives the target back, as text (a
    relative one too); a regular file, a script without the mark, a directory and a missing
    path are no entry (None); a second link_write() replaces the first; link_twins() names
    what else link_write() made, and each twin states the same target;
  * marked_target() (pure): the mark is read in a launcher's first four lines and nowhere
    else; an empty target is none;
  * points_into() (pure): a tree and a separator, so a sibling whose name starts with the
    tree's is another tree;
  * claims(tree, home): where a unit is a file, the unit file or drop-in under `home` whose
    ExecStart= or WorkingDirectory= names the tree claims it, a sibling tree does not, and
    the answer is that file's name; where a unit is a scheduled task, a tree no task names is
    unclaimed (tests/test_ctl_link.py T-L7 registers a real task for the other half);
  * the app entry: entry_path() lies under the home it is given; write_entry() then
    read_entry() gives the entry's name, its description (the template's Comment) and what
    it starts, which names the tree; a tree under a path with a space in it stays one word;
    writing again replaces the entry and leaves no other file beside it; a path that is no
    entry reads None;
  * entry_fields() (pure): Exec is split before the tree is filled in;
  * terminal.interactive(): a stream redirected to nothing, a pipe and a file are not
    interactive, whatever isatty() says of them (on Windows it says True of NUL); a closed
    stream is not; on a system with pseudo-terminals, one is.

EVERYTHING IS WRITTEN UNDER A TEMPORARY DIRECTORY: no case touches the real ~/.local/bin,
the real Start Menu or the real ~/.local/share/applications (entry_path() is given the
scratch home and an empty environment), and nothing is started but this checkout's own
launchers with read-only arguments.

MOCKING (RULE 5): none.

Run: python3 tests/test_hostos_launchers.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import bench_fixture as fx  # noqa: E402
import ctl_fixture  # noqa: E402
import standin  # noqa: E402
from igorlm import service_control  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402
from igorlm.hostos import terminal  # noqa: E402

TEMPLATE = ("[Desktop Entry]\nType=Application\nName=IgorLM\n"
            "Comment=IgorLM dashboard: local-LLM offload for Claude Code\n"
            "Icon=__REPO__/assets/igorlm.png\nExec=__REPO__/bin/igorlmctl open\n"
            "Terminal=false\n")
UNIT_FILES = service_control.unit_path("igorlm.service") is not None


def in_tmp(test):
    def wrapper():
        with tempfile.TemporaryDirectory(prefix="igorlm-launchers-") as tmp:
            test(os.path.realpath(tmp))
    wrapper.__name__ = test.__name__
    return wrapper


# ---- launchers in the tree ---------------------------------------------------------------------
def t01_a_trees_launchers_are_named_and_started_as_this_system_does():
    assert launchers.command("igorlmctl") in ("igorlmctl", "igorlmctl.cmd")
    assert launchers.command(launchers.command("igorlmctl")) == launchers.command("igorlmctl")
    assert launchers.CTL_NAME == launchers.command("igorlmctl")
    script = os.path.join(ROOT, "bin", "igorlmctl")
    assert os.path.isfile(launchers.script(script)), "the tree ships its launcher"
    assert os.path.splitext(launchers.script(os.path.join(ROOT, "install.sh")))[0] == \
        os.path.join(ROOT, "install")
    argv = launchers.script_argv(script)
    assert argv, "this system cannot start bin/igorlmctl"
    with tempfile.TemporaryDirectory(prefix="igorlm-launchers-") as home:
        r = subprocess.run([*argv, "restart", "--help"], capture_output=True, text=True,
                           encoding="utf-8", timeout=60, stdin=subprocess.DEVNULL,
                           env=ctl_fixture.env(home))
    assert r.returncode == 0 and "igorlmctl start|stop|restart" in r.stdout, (r.stdout, r.stderr)
    assert launchers.script_argv(os.path.join(ROOT, "bin", "no-such-script.sh")) is None


# A launcher that records the arguments it was started with, beside itself.
RECORDS_ARGS = ("import json, sys\n"
                "with open(__file__ + '.args', 'w', encoding='utf-8') as f:\n"
                "    json.dump(sys.argv[1:], f)\n")


def _shells():
    """{name: argv prefix that runs one command line} for every shell a person types into
    on this system: cmd and PowerShell where there is a cmd.exe, else sh."""
    comspec = os.environ.get("COMSPEC")
    if comspec and os.path.isfile(comspec):
        shells = {"cmd": None}                          # subprocess's own shell=True
        for name in ("powershell", "pwsh"):
            found = shutil.which(name)
            if found:
                shells[name] = [found, "-NoProfile", "-NonInteractive", "-Command"]
        return shells
    return {"sh": ["sh", "-c"]}


@in_tmp
def t01c_the_typed_command_starts_the_launcher_in_every_shell(tmp):
    shells = _shells()
    assert shells, "no shell to type into"
    for folder in ("plain", "Application Support", "R&D (new)", "O'Brien"):
        os.makedirs(os.path.join(tmp, folder))
        script = os.path.join(tmp, folder, "install")
        launcher = standin.program(os.path.dirname(script), "install", RECORDS_ARGS)
        assert launcher == launchers.script(script), "the stand-in is this script's launcher"
        line = launchers.typed(script, "--refresh", "--force")
        if folder == "plain":
            assert line == launcher + " --refresh --force", "a plain path is typed as it is"
        else:
            assert not line.startswith(launcher), line
        record = standin.source_path(os.path.dirname(script), "install") + ".args"
        for name, prefix in shells.items():
            if os.path.exists(record):
                os.unlink(record)
            r = subprocess.run(line if prefix is None else [*prefix, line],
                               shell=prefix is None, capture_output=True, text=True,
                               timeout=120, stdin=subprocess.DEVNULL, cwd=tmp)
            assert r.returncode == 0 and os.path.isfile(record), (name, line, r.stdout,
                                                                 r.stderr)
            with open(record, encoding="utf-8") as f:
                assert json.load(f) == ["--refresh", "--force"], (name, line)


def t01b_a_python_child_writes_utf8_to_a_pipe():
    bare = {k: v for k, v in os.environ.items()
            if k.upper() in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP")}
    env = launchers.python_utf8(dict(bare))
    assert {k: v for k, v in env.items() if k != "PYTHONUTF8"} == bare, "only that one variable"
    r = subprocess.run([sys.executable, "-c", "print('\u2014 \u26a0 \u2500')"], env=env,
                       capture_output=True, timeout=60)
    assert r.returncode == 0 and r.stdout.decode("utf-8").split() == ["\u2014", "\u26a0",
                                                                      "\u2500"], (r.stdout,
                                                                                  r.stderr)
    kept = launchers.python_utf8({**bare, "PYTHONUTF8": "0"})
    assert kept["PYTHONUTF8"] == "0", "the user's own setting stands"


# ---- the entry on PATH -----------------------------------------------------------------------
@in_tmp
def t02_a_link_states_its_target_and_nothing_else_is_a_link(tmp):
    link = os.path.join(tmp, "home", ".local", "bin", launchers.CTL_NAME)
    target = os.path.join(tmp, "My Tree", "bin", "igorlmctl")
    assert launchers.link_text(link) is None, "a missing path is no link"
    launchers.link_write(link, target)
    assert launchers.link_text(link) == target, launchers.link_text(link)
    for twin in launchers.link_twins(link):
        assert launchers.link_text(twin) == target, (twin, launchers.link_text(twin))
    other = os.path.join(tmp, "other", "bin", "igorlmctl")
    launchers.link_write(link, other)
    assert launchers.link_text(link) == other, "a second write replaces the first"
    relative = os.path.join("..", "..", "tree", "bin", "igorlmctl")
    launchers.link_write(link, relative)
    assert launchers.link_text(link) == relative, "the text is kept as it was given"
    names = sorted(os.listdir(os.path.dirname(link)))
    assert names == sorted(os.path.basename(p) for p in [link, *launchers.link_twins(link)]), \
        f"a write left something else behind: {names}"
    plain = os.path.join(tmp, "plain", launchers.CTL_NAME)
    os.makedirs(os.path.dirname(plain))
    with open(plain, "w", encoding="utf-8") as f:
        f.write("@echo off\nrem somebody's own igorlmctl\n")
    assert launchers.link_text(plain) is None, "a script without the mark is not a link"
    assert launchers.link_text(os.path.dirname(plain)) is None, "a directory is not a link"
    assert launchers.NOT_A_LINK.startswith("it is not a"), launchers.NOT_A_LINK


def t03_the_target_mark_is_read_in_the_first_four_lines_only():
    mark = launchers.TARGET_MARK
    assert launchers.marked_target(f"@rem note\n@rem {mark}C:\\t\\bin\\igorlmctl\n@x\n") == \
        "C:\\t\\bin\\igorlmctl"
    assert launchers.marked_target(f"#!/bin/sh\n# note\n# {mark}/t/bin/igorlmctl \n") == \
        "/t/bin/igorlmctl"
    assert launchers.marked_target(f"1\n2\n3\n4\n# {mark}/late\n") is None
    assert launchers.marked_target(f"# {mark}\n") is None and launchers.marked_target("") is None


def t04_points_into_needs_the_tree_and_a_separator():
    tree = os.path.join(os.sep, "home", "u", "IgorLM")
    assert launchers.points_into(os.path.join(tree, "igorlm", "server.py") + " --port 1", tree)
    assert not launchers.points_into(tree + "-other" + os.sep + "x", tree)
    assert not launchers.points_into(tree, tree), "the tree's own name is not inside it"


@in_tmp
def t05_a_unit_that_names_the_tree_claims_it(tmp):
    tree, sibling, home = (os.path.join(tmp, n) for n in ("tree", "tree2", "home"))
    os.makedirs(os.path.join(tree, "igorlm"))
    assert launchers.claims(tree, home) is None, "no unit, no claim"
    if not UNIT_FILES:
        assert launchers.claims(tree) is None, "no scheduled task names a temp directory"
        return
    units = os.path.join(home, ".config", "systemd", "user")
    os.makedirs(os.path.join(units, "igorlm.service.d"))
    with open(os.path.join(units, "igorlm.service"), "w") as f:
        f.write(f"[Service]\nExecStart={sibling}/.venv/bin/python {sibling}/igorlm/server.py\n")
    assert launchers.claims(tree, home) is None, "a sibling tree claimed this one"
    with open(os.path.join(units, "igorlm-balancer.service"), "w") as f:
        f.write(f"[Service]\n  WorkingDirectory={tree}")            # indented, no newline
    assert launchers.claims(tree, home) == "igorlm-balancer.service"
    os.remove(os.path.join(units, "igorlm-balancer.service"))
    with open(os.path.join(units, "igorlm.service.d", "x.conf"), "w") as f:
        f.write(f"[Service]\nExecStart=\nExecStart=-{tree}/igorlm/server.py\n")
    assert launchers.claims(tree, home) == os.path.join("igorlm.service.d", "x.conf")


# ---- the app entry -----------------------------------------------------------------------------
@in_tmp
def t06_the_app_entry_is_written_under_the_home_and_read_back(tmp):
    home, repo = os.path.join(tmp, "home"), os.path.join(tmp, "My Tree")
    path = launchers.entry_path(home, env={})
    assert path.startswith(home + os.sep), f"the entry is outside the home it was given: {path}"
    assert launchers.read_entry(path) is None, "no entry yet"
    launchers.write_entry(path, TEMPLATE, repo)
    found = launchers.read_entry(path)
    assert found and found["name"] == "IgorLM", found
    assert found["comment"] == "IgorLM dashboard: local-LLM offload for Claude Code", found
    started = " ".join(found["exec"]) + " " + found.get("cwd", "")
    assert repo in started, f"the entry does not name the tree: {found}"
    assert all(word for word in found["exec"]), found
    launchers.write_entry(path, TEMPLATE, os.path.join(tmp, "elsewhere"))
    again = launchers.read_entry(path)
    assert os.path.join(tmp, "elsewhere") in " ".join(again["exec"]) + " " + again.get("cwd", "")
    assert os.listdir(os.path.dirname(path)) == [os.path.basename(path)], \
        "a write left a temporary file beside the entry"
    assert launchers.refresh_entries(path) in (True, False)
    assert launchers.read_entry(os.path.join(tmp, "no-such-entry")) is None


def t07_exec_is_split_before_the_tree_is_filled_in():
    fields = launchers.entry_fields(TEMPLATE, "/srv/a tree/IgorLM")
    assert fields["exec"] == ["/srv/a tree/IgorLM/bin/igorlmctl", "open"], fields
    assert fields["icon"] == "/srv/a tree/IgorLM/assets/igorlm.png", fields
    assert launchers.entry_fields("[Desktop Entry]\n") == {"name": "", "comment": "",
                                                           "exec": [], "icon": ""}
    assert launchers.entry_fields(TEMPLATE)["exec"][0] == "__REPO__/bin/igorlmctl"


# ---- is a person at this stream ------------------------------------------------------------
ASK = ("import sys; sys.path.insert(0, sys.argv[1])\n"
       "from igorlm.hostos import terminal\n"
       "print(terminal.interactive(), terminal.interactive(sys.stdin))\n")


def t08_nothing_a_pipe_and_a_file_are_not_a_terminal():
    for name, stdin in (("nothing", {"stdin": subprocess.DEVNULL}), ("a pipe", {"input": ""})):
        r = subprocess.run([sys.executable, "-c", ASK, ROOT], capture_output=True, text=True,
                           timeout=60, **stdin)
        assert r.stdout.split() == ["False", "False"], (name, r.stdout, r.stderr)
    with tempfile.TemporaryFile("w+") as f:
        assert terminal.interactive(f) is False
    assert terminal.interactive(f) is False, "a closed stream is not interactive"
    assert terminal.interactive(object()) is False, "nor is something that is no stream"


def t09_a_pseudo_terminal_is_one():
    try:
        import pty
    except ImportError:
        raise fx.Skip("this system has no pseudo-terminals for a test to open (Windows): the "
                      "console side of interactive() is not exercised here")
    main, other = pty.openpty()
    try:
        with os.fdopen(other, "r", closefd=False) as stream:
            assert terminal.interactive(stream) is True
    finally:
        os.close(main)
        os.close(other)


TESTS = [t01_a_trees_launchers_are_named_and_started_as_this_system_does,
         t01c_the_typed_command_starts_the_launcher_in_every_shell,
         t01b_a_python_child_writes_utf8_to_a_pipe,
         t02_a_link_states_its_target_and_nothing_else_is_a_link,
         t03_the_target_mark_is_read_in_the_first_four_lines_only,
         t04_points_into_needs_the_tree_and_a_separator,
         t05_a_unit_that_names_the_tree_claims_it,
         t06_the_app_entry_is_written_under_the_home_and_read_back,
         t07_exec_is_split_before_the_tree_is_filled_in,
         t08_nothing_a_pipe_and_a_file_are_not_a_terminal,
         t09_a_pseudo_terminal_is_one]

if __name__ == "__main__":
    fx.run(TESTS)
