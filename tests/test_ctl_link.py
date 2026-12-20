#!/usr/bin/env python3
"""The ~/.local/bin/igorlmctl link rules (bug_release_install_fresh_findings D2: FR-7, FR-8,
FR-10; RT-09..RT-11, plus the rules' own cases).

igorlm/ctl_link.py holds both sides of the rule, so install and uninstall cannot drift again:

  * ours(link, root): the link is this install's (its text is ROOT/bin/igorlmctl, or it
    resolves to the resolved ROOT's). `igorlmctl uninstall` removes it then, and only then;
  * stale(link, root, home): the link names an IgorLM bin/igorlmctl (or a tree that is gone)
    that no live install pointer and no igorlm unit claims. The installer's step 3 replaces
    it without --force (tests/test_install_release.py RT-12..RT-15 run the real installer).

What "the link" is differs by system and is the host layer's (igorlm/hostos/launchers.py): a
symbolic link on Linux, a launcher script that states its target on Windows. Every case
makes its link through that layer, so the same assertions hold on both systems.

Pinned here:

  * RT-09  a real `igorlmctl uninstall` from a git-like tree, IGORLM_SKIP_SERVICES=1, a
           scratch HOME and a sealed PATH: the link into that tree is gone and the output
           names it;
  * RT-10  the same from <app>/current/bin/igorlmctl of a real release layout, with a link
           whose text is <app>/current/bin/igorlmctl: removed;
  * RT-11  uninstall keeps a link to an unrelated program, a link into another IgorLM tree and
           a regular file, and says "kept" (EC-11..EC-13);
  * T-L1..T-L8  ctl_link.ours / ctl_link.stale on real temp trees (prefix siblings, dangling
           links, the pointer and the units, relative link text);
  * T-L9   lib/ctl_link.sh, which a shell installer sources, gives the module's answers (it
           runs the module's CLI and holds no rule of its own);
  * T-L10  the uninstall help and README's Uninstall section list the link (FR-10).
  * M3     (gate finding, 2026-12-17) a release uninstall names the app directory it leaves
           (every installed version and its venv): as ~/.local/share/igorlm/app/ in the
           aligned list when that is where it is, by its own path otherwise; a checkout's
           uninstall names none; README's Uninstall section names it too.
  * L1     (gate finding, 2026-12-17) a release tree that was extracted and never adopted
           lies at <x>/versions/<name> with no <x>/current: <x> is not an app directory, and
           its uninstall names none (with the download under ~/versions/ the line named the
           home directory).

The units that claim a tree (T-L7, T-L8): unit FILES under the scratch HOME where the
manager is systemd. On Windows a unit is a scheduled task, so T-L7 registers a real one
through tests/service_fixture.py (named IgorLM-test-*, never started, deleted again) whose
command names the tree; T-L8 and T-L8b are about unit files' spellings and run where units
are files.

MOCKING (RULE 5): none. Real links, the real igorlmctl through this system's launcher and
real release layouts (tests/ctl_fixture.py); no systemctl, schtasks or claude is on the
uninstall PATH.

Run: python3 tests/test_ctl_link.py
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
import ctl_fixture  # noqa: E402

ROOT = ctl_fixture.ROOT
from igorlm import ctl_link  # noqa: E402
from igorlm import service_control  # noqa: E402
from igorlm.release import layout  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402

LIB = os.path.join(ROOT, "lib", "ctl_link.sh")
UNIT_FILES = service_control.unit_path("igorlm.service") is not None    # a unit is a file here
NOT_FILES = ("this case is about unit FILES (their spellings, their drop-ins), and on this "
             "system a unit is a scheduled task: T-L7 covers the claim there")


# ---- fixtures -------------------------------------------------------------------------------

def safe_path(tmp: str) -> str:
    """A sealed PATH (ctl_fixture.sealed_path): the system Python and the launcher's own
    needs; no systemctl, schtasks or claude."""
    return ctl_fixture.sealed_path(tmp)


def bin_of(tree: str) -> str:
    """What a link to `tree` names: <tree>/bin/igorlmctl."""
    return ctl_link.target(tree)


def igorlm_tree(path: str) -> str:
    """A git-like IgorLM tree at `path`: the real command (launchers and modules), lib/, and
    an igorlm/launch.py (what makes a tree an IgorLM tree, FR-8 b). Returns `path`."""
    ctl_fixture.deploy(path, "lib", os.path.join("igorlm", "launch.py"))
    return path


def other_program(path: str) -> str:
    """An unrelated program that happens to be called igorlmctl. Returns its bin path."""
    os.makedirs(os.path.join(path, "bin"))
    exe = os.path.join(path, "bin", "igorlmctl")
    with open(exe, "w", newline="\n") as f:
        f.write("#!/bin/sh\necho someone else's igorlmctl\n")
    os.chmod(exe, 0o755)
    return exe


def link_at(home: str, target: str) -> str:
    """The user's igorlmctl link under `home`, standing for `target` (the text as given), as
    this system makes one. Returns the link path."""
    return ctl_fixture.link(home, target)


def plain_file_at(home: str) -> str:
    """A regular file where the link would be: a copy of the tree's own launcher."""
    path = ctl_link.link_path(home)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    shutil.copy2(ctl_fixture.CTL, path)
    return path


def write_pointer(home: str, root: str) -> None:
    """The install pointer as igorlm/integration.py writes it."""
    state = os.path.join(home, ".local", "state", "igorlm")
    os.makedirs(state, exist_ok=True)
    with open(os.path.join(state, "install.json"), "w") as f:
        json.dump({"schema": 1, "root": root, "contract": 1}, f)


def write_unit(home: str, name: str, tree: str) -> None:
    """A user unit file whose ExecStart names `tree` as install.sh renders it."""
    units = os.path.join(home, ".config", "systemd", "user")
    os.makedirs(units, exist_ok=True)
    with open(os.path.join(units, name), "w") as f:
        f.write(f"[Service]\nExecStart={tree}/.venv/bin/python {tree}/igorlm/server.py "
                "--port 1236\n")


def uninstall(ctl: str, home: str, path: str, **extra: str) -> subprocess.CompletedProcess:
    """A real `igorlmctl uninstall` (the launcher or link `ctl`, or the tree's) with a
    scratch HOME and no service calls."""
    return subprocess.run(ctl_fixture.argv(ctl, "uninstall"),
                          env=ctl_fixture.env(home, path, **extra), capture_output=True,
                          text=True, encoding="utf-8", timeout=120, stdin=subprocess.DEVNULL)


def stale(link: str, root: str, home: str) -> tuple[bool, str]:
    """ctl_link.stale(), as the installer asks it."""
    return ctl_link.stale(link, root, home)


def in_tmp(test: Callable[[str], None]) -> Callable[[], None]:
    """Run `test(tmp)` in a fresh temp dir; keeps the test's name for fx.run."""
    def wrapper() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            test(os.path.realpath(tmp))
    wrapper.__name__ = test.__name__
    return wrapper


# ---- uninstall (FR-7) -----------------------------------------------------------------------

@in_tmp
def rt09_uninstall_removes_the_link_into_its_own_checkout(tmp: str) -> None:
    tree = igorlm_tree(os.path.join(tmp, "IgorLM"))
    home = os.path.join(tmp, "home")
    link = link_at(home, bin_of(tree))
    r = uninstall(tree, home, safe_path(tmp))
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "command not found" not in out, f"uninstall needed a missing tool:\n{out}"
    assert not os.path.lexists(link), f"the link survived uninstall:\n{out}"
    assert "removed the igorlmctl link" in out and link in out, out
    left = [p for p in launchers.link_twins(link) if os.path.lexists(p)]
    assert not left, f"what was written beside the link stayed: {left}"


@in_tmp
def rt09b_uninstall_through_the_path_link_itself_removes_it(tmp: str) -> None:
    """As a user runs it: `igorlmctl uninstall` from PATH, i.e. through the link."""
    tree = igorlm_tree(os.path.join(tmp, "IgorLM"))
    home = os.path.join(tmp, "home")
    link = link_at(home, bin_of(tree))
    r = uninstall(link, home, safe_path(tmp))
    assert r.returncode == 0, r.stdout + r.stderr
    assert not os.path.lexists(link), r.stdout


@in_tmp
def rt10_release_uninstall_removes_the_current_link(tmp: str) -> None:
    app, home = os.path.join(tmp, "app"), os.path.join(tmp, "home")
    current = ctl_fixture.release_app(app, "0.9.9", "lib")
    link = link_at(home, bin_of(current))
    r = uninstall(current, home, safe_path(tmp), IGORLM_APP_DIR=app)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert not os.path.lexists(link), f"the release link survived uninstall:\n{out}"
    assert "removed the igorlmctl link" in out, out


def left_lines(out: str) -> list[str]:
    """What `uninstall` prints after its "left in place" line: one line per thing it leaves."""
    lines = out.splitlines()
    start = next(i for i, ln in enumerate(lines) if "left in place on purpose" in ln)
    return lines[start + 1:]


APP_LEFT = "every installed version and its .venv"
DEFAULT_APP = os.path.join(".local", "share", "igorlm", "app")


@in_tmp
def m3_release_uninstall_names_the_app_directory_it_leaves(tmp: str) -> None:
    """A release uninstall removes the registrations and leaves the app directory. Its list
    says so: the default place as ~/.local/share/igorlm/app/ in the list's own columns, any
    other place (IGORLM_APP_DIR) by its path."""
    home = os.path.join(tmp, "home")
    default, moved = os.path.join(home, DEFAULT_APP), os.path.join(tmp, "elsewhere", "app")
    for app, label, extra in ((default, "~/.local/share/igorlm/app/", {}),
                              (moved, moved + os.sep, {"IGORLM_APP_DIR": moved})):
        current = ctl_fixture.release_app(app, "0.9.9", "lib")
        r = uninstall(current, home, safe_path(tmp), **extra)
        out = r.stdout + r.stderr
        assert r.returncode == 0, out
        left = left_lines(out)
        named = [ln for ln in left if APP_LEFT in ln]
        assert len(named) == 1 and named[0].split()[0] == label, (label, left)
        assert os.path.isdir(os.path.join(app, "versions", "0.9.9")), "it is really left"
        starts = {m.end() for m in (re.match(r"  ~/\S+ +", ln) for ln in left) if m}
        assert len(starts) == 1, f"the list's second column is not aligned:\n" + "\n".join(left)


@in_tmp
def m3_checkout_uninstall_names_no_app_directory(tmp: str) -> None:
    tree = igorlm_tree(os.path.join(tmp, "IgorLM"))
    r = uninstall(tree, os.path.join(tmp, "home"), safe_path(tmp))
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "command not found" not in out, out
    left = left_lines(out)
    assert len(left) == 4 and not [ln for ln in left if APP_LEFT in ln], left


@in_tmp
def l1_an_unadopted_release_tree_under_versions_names_no_app_directory(tmp: str) -> None:
    """A release tree at <x>/versions/<name> with no <x>/current was never adopted, so <x>
    holds no install to leave behind: the "left in place" list is the four lines of a
    checkout, and <x> is not in it. Tried for a download directory and for the home itself."""
    home = os.path.join(tmp, "home")
    for parent in (os.path.join(tmp, "downloads"), home):
        tree = ctl_fixture.release_tree(os.path.join(parent, "versions", "igorlm-0.9.9"),
                                        "0.9.9", "lib")
        r = uninstall(tree, home, safe_path(tmp))
        out = r.stdout + r.stderr
        assert r.returncode == 0, out
        left = left_lines(out)
        assert not [ln for ln in left if APP_LEFT in ln or parent + os.sep in ln], (parent, left)
        assert len(left) == 4, left
        assert os.path.isdir(tree), "the tree itself is untouched"


@in_tmp
def l1_a_dangling_current_link_still_marks_the_app_directory(tmp: str) -> None:
    """The other side of L1: <app>/current that points at a version which is gone is still
    layout.py's link, so <app> is an app directory and the version left in it is named."""
    app, home = os.path.join(tmp, "elsewhere", "app"), os.path.join(tmp, "home")
    current = ctl_fixture.release_app(app, "0.9.9", "lib")
    layout.remove_link(current)
    gone = os.path.join(app, "versions", "0.9.8")
    os.makedirs(gone)
    layout._make_link(layout.Layout(app), "0.9.8", current)       # the layout's own link
    os.rmdir(gone)                                                # ... to a version that went
    assert os.path.lexists(current) and not os.path.exists(current), "a dangling current"
    r = uninstall(os.path.join(app, "versions", "0.9.9"), home, safe_path(tmp),
                  IGORLM_APP_DIR=app)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    named = [ln for ln in left_lines(out) if APP_LEFT in ln]
    assert len(named) == 1 and named[0].split()[0] == app + os.sep, out


def m3_readme_uninstall_section_names_the_app_directory() -> None:
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    section = readme[readme.index("## Uninstall"):readme.index("## Contributing")]
    assert "`~/.local/share/igorlm/app/`" in section and "IGORLM_APP_DIR" in section, section
    assert "the cloned repo directory" in section, "a git install's own leftover stays named"


@in_tmp
def rt11_uninstall_keeps_what_is_not_this_installs(tmp: str) -> None:
    """EC-11..EC-13: a link to an unrelated program, a link into another IgorLM tree (a
    release uninstall while the link names a git checkout) and a regular file are kept."""
    tree = igorlm_tree(os.path.join(tmp, "IgorLM"))
    other_tree = igorlm_tree(os.path.join(tmp, "IgorLM-other"))
    foreign = other_program(os.path.join(tmp, "opt", "other"))
    for case, target in (("unrelated", foreign), ("other-igorlm", bin_of(other_tree))):
        home = os.path.join(tmp, "home-" + case)
        link = link_at(home, target)
        r = uninstall(tree, home, safe_path(tmp))
        out = r.stdout + r.stderr
        assert r.returncode == 0, (case, out)
        assert launchers.link_text(link) == target, (case, out)
        assert "kept " + link in out and "not this install's" in out, (case, out)
    home = os.path.join(tmp, "home-file")
    copy = plain_file_at(home)
    r = uninstall(tree, home, safe_path(tmp))
    out = r.stdout + r.stderr
    assert r.returncode == 0 and os.path.isfile(copy) and not os.path.islink(copy), out
    assert launchers.link_text(copy) is None and "kept " + copy in out, out


@in_tmp
def rt11b_release_uninstall_keeps_a_link_to_a_git_checkout(tmp: str) -> None:
    """EC-13: a release uninstall while the link names a git checkout keeps it and says why."""
    checkout = igorlm_tree(os.path.join(tmp, "IgorLM"))
    app, home = os.path.join(tmp, "app"), os.path.join(tmp, "home")
    current = ctl_fixture.release_app(app, "0.9.9", "lib")
    link = link_at(home, bin_of(checkout))
    r = uninstall(current, home, safe_path(tmp), IGORLM_APP_DIR=app)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and launchers.link_text(link) == bin_of(checkout), out
    assert "kept " + link in out and "not this install's" in out, out


@in_tmp
def rt11c_uninstall_with_no_link_says_so(tmp: str) -> None:
    tree = igorlm_tree(os.path.join(tmp, "IgorLM"))
    home = os.path.join(tmp, "home")
    os.makedirs(home)
    r = uninstall(tree, home, safe_path(tmp))
    out = r.stdout + r.stderr
    assert r.returncode == 0 and f"no ~/.local/bin/{launchers.CTL_NAME} to remove" in out, out


# ---- the rules (igorlm/ctl_link.py) -----------------------------------------------------------

@in_tmp
def tl1_ours_by_text_or_by_resolution(tmp: str) -> None:
    app = os.path.join(tmp, "app")
    current = ctl_fixture.release_app(app, "0.9.9")
    version = os.path.join(app, "versions", "0.9.9")
    for case, target in (("text", bin_of(current)), ("resolved", bin_of(version)),
                         ("relative", os.path.relpath(bin_of(current),
                                                      os.path.join(tmp, "h-relative", ".local",
                                                                   "bin")))):
        link = link_at(os.path.join(tmp, "h-" + case), target)
        assert ctl_link.ours(link, current), (case, target)


@in_tmp
def tl2_not_ours(tmp: str) -> None:
    tree = igorlm_tree(os.path.join(tmp, "IgorLM"))
    sibling = igorlm_tree(os.path.join(tmp, "IgorLM2"))
    link = link_at(os.path.join(tmp, "h1"), bin_of(sibling))
    assert not ctl_link.ours(link, tree)
    plain = plain_file_at(os.path.join(tmp, "h2"))
    assert not ctl_link.ours(plain, tree), "a regular file is never ours"
    gone = link_at(os.path.join(tmp, "h3"), bin_of(os.path.join(tmp, "gone")))
    assert not ctl_link.ours(gone, tree)
    assert not ctl_link.ours(os.path.join(tmp, "h4", "absent"), tree)


@in_tmp
def tl3_stale_when_a_igorlm_tree_is_unclaimed(tmp: str) -> None:
    old = igorlm_tree(os.path.join(tmp, "old-checkout"))
    new = igorlm_tree(os.path.join(tmp, "new"))
    home = os.path.join(tmp, "home")
    link = link_at(home, bin_of(old))
    assert stale(link, new, home) == (True, "")
    # The pointer naming the tree being installed claims nothing else.
    write_pointer(home, new)
    assert stale(link, new, home) == (True, "")


@in_tmp
def tl4_dangling_link_is_stale(tmp: str) -> None:
    """EC-9: the old tree was deleted; a relative dangling text counts too."""
    new = igorlm_tree(os.path.join(tmp, "new"))
    home = os.path.join(tmp, "home")
    link = link_at(home, bin_of(os.path.join(tmp, "deleted")))
    assert stale(link, new, home)[0]
    home2 = os.path.join(tmp, "home2")
    link2 = link_at(home2, os.path.join("..", "..", "..", "deleted-too", "bin", "igorlmctl"))
    assert stale(link2, new, home2)[0]


@in_tmp
def tl5_unrelated_program_is_not_stale(tmp: str) -> None:
    """EC-12: an existing tree without igorlm/launch.py, or a name other than
    bin/igorlmctl, is somebody else's."""
    new = igorlm_tree(os.path.join(tmp, "new"))
    home = os.path.join(tmp, "home")
    link = link_at(home, other_program(os.path.join(tmp, "opt", "other")))
    is_stale, why = stale(link, new, home)
    assert not is_stale and "not an IgorLM tree" in why, why
    script = os.path.join(tmp, "scripts", "igorlmctl.sh")
    os.makedirs(os.path.dirname(script))
    with open(script, "w") as f:
        f.write("#!/bin/sh\n")
    home2 = os.path.join(tmp, "home2")
    is_stale, why = stale(link_at(home2, script), new, home2)
    assert not is_stale and "not an IgorLM bin/igorlmctl" in why, why
    home3 = os.path.join(tmp, "home3")
    is_stale, why = stale(plain_file_at(home3), new, home3)
    assert not is_stale and why == launchers.NOT_A_LINK, why
    assert why in ("it is not a symlink", "it is not an IgorLM launcher"), why


@in_tmp
def tl6_a_pointer_to_another_existing_tree_claims_it(tmp: str) -> None:
    """FR-8 c / RT-14: an install pointer naming another existing tree means that install is
    live; a pointer naming a tree that is gone does not."""
    old = igorlm_tree(os.path.join(tmp, "old-checkout"))
    new = igorlm_tree(os.path.join(tmp, "new"))
    home = os.path.join(tmp, "home")
    link = link_at(home, bin_of(old))
    write_pointer(home, old)
    is_stale, why = stale(link, new, home)
    assert not is_stale and "install pointer" in why, why
    write_pointer(home, os.path.join(tmp, "vanished"))
    assert stale(link, new, home)[0]


def _a_task_that_runs(tree: str, check: Callable[[str], None]) -> None:
    """Run `check(unit)` while a real scheduled task `unit` (IgorLM-test-*, registered through
    tests/service_fixture.py, never started) has a command that names `tree`, with
    IGORLM_DAEMON_UNIT naming it; the task is deleted afterwards."""
    import service_fixture
    stage = service_fixture.Stage()
    saved = os.environ.get(service_control.DAEMON_UNIT_ENV)
    try:
        unit = stage.register("ctllink", "sleep", os.path.join(tree, "igorlm", "server.py"),
                              at_logon=False)
        os.environ[service_control.DAEMON_UNIT_ENV] = unit
        check(unit)
    finally:
        if saved is None:
            os.environ.pop(service_control.DAEMON_UNIT_ENV, None)
        else:
            os.environ[service_control.DAEMON_UNIT_ENV] = saved
        stage.close()


@in_tmp
def tl7_a_unit_naming_the_tree_claims_it(tmp: str) -> None:
    """FR-8 d / EC-10: live units, no pointer (an install from before the pointer existed)."""
    old = igorlm_tree(os.path.join(tmp, "old-checkout"))
    new = igorlm_tree(os.path.join(tmp, "new"))
    if not UNIT_FILES:
        home = os.path.join(tmp, "home")
        link = link_at(home, bin_of(old))

        def check(unit: str) -> None:
            is_stale, why = stale(link, new, home)
            assert not is_stale and why == f"{unit} still runs {old}", why
            assert launchers.claims(new, home) is None, "the task names the old tree only"
        _a_task_that_runs(old, check)
        assert stale(link, new, home) == (True, ""), "the task is gone, and so is its claim"
        return
    for unit in ("igorlm.service", "igorlm-balancer.service"):
        home = os.path.join(tmp, "home-" + unit)
        link = link_at(home, bin_of(old))
        write_unit(home, unit, old)
        is_stale, why = stale(link, new, home)
        assert not is_stale and unit in why, (unit, why)


@in_tmp
def tl8_prefix_siblings_and_spellings(tmp: str) -> None:
    """EC-5: a unit naming old-checkout2 does not claim old-checkout. EC-3/EC-4: a unit naming
    the tree through a symlinked parent still claims it."""
    if not UNIT_FILES:
        raise fx.Skip(NOT_FILES)
    old = igorlm_tree(os.path.join(tmp, "real", "old-checkout"))
    new = igorlm_tree(os.path.join(tmp, "new"))
    home = os.path.join(tmp, "home")
    link = link_at(home, bin_of(old))
    write_unit(home, "igorlm.service", old + "2")
    assert stale(link, new, home)[0], "a sibling claimed the tree"
    os.symlink(os.path.join(tmp, "real"), os.path.join(tmp, "projects"))
    write_unit(home, "igorlm.service", os.path.join(tmp, "projects", "old-checkout"))
    assert not stale(link, new, home)[0], \
        "a unit spelling the tree through a symlink must claim it"


@in_tmp
def tl8b_hand_edited_units_and_drop_ins_still_claim(tmp: str) -> None:
    """A last ExecStart= line with no newline, an indented one, or a drop-in naming the tree
    claims it as the rendered unit does (NFR-6: when in doubt, keep)."""
    if not UNIT_FILES:
        raise fx.Skip(NOT_FILES)
    old = igorlm_tree(os.path.join(tmp, "old-checkout"))
    new = igorlm_tree(os.path.join(tmp, "new"))
    bodies = {"no-newline": ("igorlm.service", f"[Service]\nExecStart={old}/igorlm/server.py"),
              "indented": ("igorlm.service", f"[Service]\n  ExecStart={old}/igorlm/server.py\n"),
              "drop-in": ("igorlm.service.d/override.conf",
                          f"[Service]\nExecStart=\nExecStart={old}/igorlm/server.py\n")}
    for case, (rel, body) in bodies.items():
        home = os.path.join(tmp, "home-" + case)
        link = link_at(home, bin_of(old))
        path = os.path.join(home, ".config", "systemd", "user", rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(body)
        is_stale, why = stale(link, new, home)
        assert not is_stale and why == f"{rel} still runs {old}", (case, why)


def lib(call: str, *args: str) -> subprocess.CompletedProcess:
    """`call args...` with lib/ctl_link.sh sourced, in the bash IgorLM's scripts run in."""
    bash = hosttools.bash()
    assert bash, hosttools.BASH_FIX
    script = '. "$1" || exit 99; shift; "$@"'
    return subprocess.run([bash, "-c", script, "lib", hosttools.slashed(LIB), call, *args],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)


@in_tmp
def tl9_the_shell_library_gives_the_modules_answers(tmp: str) -> None:
    """lib/ctl_link.sh is what a shell installer sources. It holds no rule of its own (it
    was a second copy of them in plain shell, which is how the two sides drifted): each of
    its functions runs igorlm/ctl_link.py and returns its answer, the reason included."""
    old = igorlm_tree(os.path.join(tmp, "old-checkout"))
    new = igorlm_tree(os.path.join(tmp, "new"))
    home = os.path.join(tmp, "home")
    link = link_at(home, bin_of(old))
    assert lib("ctl_link_ours", link, old).returncode == 0
    assert lib("ctl_link_ours", link, new).returncode == 1
    r = lib("ctl_link_stale", link, new, home)
    assert (r.returncode, r.stdout) == (0, ""), (r.returncode, r.stdout, r.stderr)
    write_pointer(home, old)
    r = lib("ctl_link_stale", link, new, home)
    assert r.returncode == 1 and r.stdout.strip() == stale(link, new, home)[1], (r.stdout,
                                                                                r.stderr)
    assert "install pointer" in r.stdout, r.stdout
    with open(LIB, encoding="utf-8") as f:
        code = [ln for ln in f if not ln.lstrip().startswith("#")]
    assert not [ln for ln in code if "readlink" in ln or "jq" in ln or "sed " in ln], \
        "the library still holds rules of its own"


def tl10_header_and_readme_list_the_link() -> None:
    """FR-10: the uninstall help text and README's Uninstall section name the link."""
    text = ctl_fixture.help_text()
    header = text[text.index("  igorlmctl uninstall"):]
    assert "~/.local/bin/igorlmctl" in header, header
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    section = readme[readme.index("## Uninstall"):readme.index("## License")]
    assert "~/.local/bin/igorlmctl" in section, section


if __name__ == "__main__":
    fx.run([rt09_uninstall_removes_the_link_into_its_own_checkout,
            rt09b_uninstall_through_the_path_link_itself_removes_it,
            rt10_release_uninstall_removes_the_current_link,
            m3_release_uninstall_names_the_app_directory_it_leaves,
            m3_checkout_uninstall_names_no_app_directory,
            l1_an_unadopted_release_tree_under_versions_names_no_app_directory,
            l1_a_dangling_current_link_still_marks_the_app_directory,
            m3_readme_uninstall_section_names_the_app_directory,
            rt11_uninstall_keeps_what_is_not_this_installs,
            rt11b_release_uninstall_keeps_a_link_to_a_git_checkout,
            rt11c_uninstall_with_no_link_says_so,
            tl1_ours_by_text_or_by_resolution,
            tl2_not_ours,
            tl3_stale_when_a_igorlm_tree_is_unclaimed,
            tl4_dangling_link_is_stale,
            tl5_unrelated_program_is_not_stale,
            tl6_a_pointer_to_another_existing_tree_claims_it,
            tl7_a_unit_naming_the_tree_claims_it,
            tl8_prefix_siblings_and_spellings,
            tl8b_hand_edited_units_and_drop_ins_still_claim,
            tl9_the_shell_library_gives_the_modules_answers,
            tl10_header_and_readme_list_the_link])
