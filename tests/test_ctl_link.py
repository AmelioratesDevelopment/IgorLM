#!/usr/bin/env python3
"""The ~/.local/bin/igorlmctl link rules (bug_release_install_fresh_findings D2: FR-7, FR-8,
FR-10; RT-09..RT-11, plus the lib's own cases).

lib/ctl_link.sh holds both sides of the rule, so install and uninstall cannot drift again:

  * ctl_link_ours LINK ROOT: the link is this install's (its text is ROOT/bin/igorlmctl, or it
    resolves to the resolved ROOT's). `igorlmctl uninstall` removes it then, and only then;
  * ctl_link_stale LINK ROOT HOME: the link names an IgorLM bin/igorlmctl (or a tree that is
    gone) that no live install pointer and no igorlm unit claims. install.sh step 3 replaces it
    without --force (tests/test_install_release.py RT-12..RT-15 run the real installer).

Pinned here:

  * RT-09  a real `bin/igorlmctl uninstall` from a git-like tree, IGORLM_SKIP_SERVICES=1, a
           scratch HOME and a PATH with no python3: the link into that tree is gone and the
           output names it;
  * RT-10  the same from <app>/current/bin/igorlmctl of a real release layout, with a link
           whose text is <app>/current/bin/igorlmctl: removed;
  * RT-11  uninstall keeps a link to an unrelated program, a link into another IgorLM tree and
           a regular file, and says "kept" (EC-11..EC-13);
  * T-L1..T-L9  ctl_link_ours / ctl_link_stale on real temp trees (prefix siblings, dangling
           links, the pointer and the units, relative link text);
  * T-L10  the uninstall header and README's Uninstall section list the link (FR-10).
  * M3     (gate finding, 2026-12-17) a release uninstall names the app directory it leaves
           (every installed version and its venv): as ~/.local/share/igorlm/app/ in the
           aligned list when that is where it is, by its own path otherwise; a checkout's
           uninstall names none; README's Uninstall section names it too.
  * L1     (gate finding, 2026-12-17) a release tree that was extracted and never adopted
           lies at <x>/versions/<name> with no <x>/current: <x> is not an app directory, and
           its uninstall names none (with the download under ~/versions/ the line named the
           home directory).

MOCKING (RULE 5): none. Real bash, real symlinks, the real igorlmctl and real release trees
(tests/release_install_fixture.py); no systemctl or claude is on the uninstall PATH.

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
import release_install_fixture as rif  # noqa: E402

ROOT = rif.ROOT
LIB = os.path.join(ROOT, "lib", "ctl_link.sh")
CTL = os.path.join(ROOT, "bin", "igorlmctl")
# Real tools only, by symlink: what `igorlmctl uninstall` runs under IGORLM_SKIP_SERVICES=1
# for a checkout (tests/test_igorlmctl_update.py's SAFE_TOOLS). No python3, systemctl, claude.
SAFE_TOOLS = ("dirname", "readlink", "mktemp", "rm", "mkdir", "cp", "mv", "date", "basename",
              "cat", "jq")


# ---- fixtures -------------------------------------------------------------------------------

def safe_path(tmp: str) -> str:
    """A PATH directory holding SAFE_TOOLS and nothing else."""
    d = os.path.join(tmp, "safe-bin")
    os.makedirs(d, exist_ok=True)
    for tool in SAFE_TOOLS:
        found = shutil.which(tool)
        assert found, f"{tool} is not installed"
        if not os.path.exists(os.path.join(d, tool)):
            os.symlink(found, os.path.join(d, tool))
    return d


def igorlm_tree(path: str) -> str:
    """A git-like IgorLM tree at `path`: the real bin/igorlmctl and lib/, and an
    igorlm/launch.py (what makes a tree an IgorLM tree, FR-8 b). Returns `path`."""
    os.makedirs(os.path.join(path, "bin"))
    shutil.copy2(CTL, os.path.join(path, "bin", "igorlmctl"))
    shutil.copytree(os.path.join(ROOT, "lib"), os.path.join(path, "lib"))
    os.makedirs(os.path.join(path, "igorlm"))
    shutil.copy2(os.path.join(ROOT, "igorlm", "launch.py"),
                 os.path.join(path, "igorlm", "launch.py"))
    return path


def other_program(path: str) -> str:
    """An unrelated program that happens to be called igorlmctl. Returns its bin path."""
    os.makedirs(os.path.join(path, "bin"))
    exe = os.path.join(path, "bin", "igorlmctl")
    with open(exe, "w") as f:
        f.write("#!/bin/sh\necho someone else's igorlmctl\n")
    os.chmod(exe, 0o755)
    return exe


def link_at(home: str, target: str) -> str:
    """<home>/.local/bin/igorlmctl -> target (the text as given). Returns the link path."""
    link = os.path.join(home, ".local", "bin", "igorlmctl")
    os.makedirs(os.path.dirname(link), exist_ok=True)
    os.symlink(target, link)
    return link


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
    """A real `igorlmctl uninstall` with a scratch HOME and no service calls."""
    env = {"HOME": home, "PATH": path, "IGORLM_SKIP_SERVICES": "1", **extra}
    return subprocess.run([ctl, "uninstall"], env=env, capture_output=True, text=True,
                          timeout=120, stdin=subprocess.DEVNULL)


def lib(call: str, *args: str) -> subprocess.CompletedProcess:
    """`call args...` with lib/ctl_link.sh sourced, in a real bash."""
    script = '. "$1" || exit 99; shift; "$@"'
    return subprocess.run(["bash", "-c", script, "lib", LIB, call, *args],
                          capture_output=True, text=True, timeout=30)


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
    link = link_at(home, os.path.join(tree, "bin", "igorlmctl"))
    r = uninstall(os.path.join(tree, "bin", "igorlmctl"), home, safe_path(tmp))
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "command not found" not in out, f"uninstall needed a missing tool:\n{out}"
    assert not os.path.lexists(link), f"the link survived uninstall:\n{out}"
    assert "removed the igorlmctl link" in out and link in out, out


@in_tmp
def rt09b_uninstall_through_the_path_link_itself_removes_it(tmp: str) -> None:
    """As a user runs it: `igorlmctl uninstall` from PATH, i.e. through the link."""
    tree = igorlm_tree(os.path.join(tmp, "IgorLM"))
    home = os.path.join(tmp, "home")
    link = link_at(home, os.path.join(tree, "bin", "igorlmctl"))
    r = uninstall(link, home, safe_path(tmp))
    assert r.returncode == 0, r.stdout + r.stderr
    assert not os.path.lexists(link), r.stdout


@in_tmp
def rt10_release_uninstall_removes_the_current_link(tmp: str) -> None:
    app, home = os.path.join(tmp, "app"), os.path.join(tmp, "home")
    current = rif.release_app(app, "0.9.9")
    link = link_at(home, os.path.join(current, "bin", "igorlmctl"))
    r = uninstall(os.path.join(current, "bin", "igorlmctl"), home, rif.SYSTEM_PATH,
                  IGORLM_APP_DIR=app)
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
                              (moved, moved + "/", {"IGORLM_APP_DIR": moved})):
        current = rif.release_app(app, "0.9.9")
        r = uninstall(os.path.join(current, "bin", "igorlmctl"), home, rif.SYSTEM_PATH, **extra)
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
    r = uninstall(os.path.join(tree, "bin", "igorlmctl"), os.path.join(tmp, "home"),
                  safe_path(tmp))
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
        tree = rif.release_tree(os.path.join(parent, "versions", "igorlm-0.9.9"), "0.9.9")
        r = uninstall(os.path.join(tree, "bin", "igorlmctl"), home, rif.SYSTEM_PATH)
        out = r.stdout + r.stderr
        assert r.returncode == 0, out
        left = left_lines(out)
        assert not [ln for ln in left if APP_LEFT in ln or parent + "/" in ln], (parent, left)
        assert len(left) == 4, left
        assert os.path.isdir(tree), "the tree itself is untouched"


@in_tmp
def l1_a_dangling_current_link_still_marks_the_app_directory(tmp: str) -> None:
    """The other side of L1: <app>/current that points at a version which is gone is still
    layout.py's link, so <app> is an app directory and the version left in it is named."""
    app, home = os.path.join(tmp, "elsewhere", "app"), os.path.join(tmp, "home")
    current = rif.release_app(app, "0.9.9")
    os.remove(current)
    os.symlink(os.path.join("versions", "0.9.8"), current)
    ctl = os.path.join(app, "versions", "0.9.9", "bin", "igorlmctl")
    r = uninstall(ctl, home, rif.SYSTEM_PATH, IGORLM_APP_DIR=app)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    named = [ln for ln in left_lines(out) if APP_LEFT in ln]
    assert len(named) == 1 and named[0].split()[0] == app + "/", out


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
    ctl = os.path.join(tree, "bin", "igorlmctl")
    for case, target in (("unrelated", foreign),
                         ("other-igorlm", os.path.join(other_tree, "bin", "igorlmctl"))):
        home = os.path.join(tmp, "home-" + case)
        link = link_at(home, target)
        r = uninstall(ctl, home, safe_path(tmp))
        out = r.stdout + r.stderr
        assert r.returncode == 0, (case, out)
        assert os.path.islink(link) and os.readlink(link) == target, (case, out)
        assert "kept " + link in out and "not this install's" in out, (case, out)
    home = os.path.join(tmp, "home-file")
    copy = os.path.join(home, ".local", "bin", "igorlmctl")
    os.makedirs(os.path.dirname(copy))
    shutil.copy2(ctl, copy)
    r = uninstall(ctl, home, safe_path(tmp))
    out = r.stdout + r.stderr
    assert r.returncode == 0 and os.path.isfile(copy) and not os.path.islink(copy), out
    assert "kept " + copy in out, out


@in_tmp
def rt11b_release_uninstall_keeps_a_link_to_a_git_checkout(tmp: str) -> None:
    """EC-13: a release uninstall while the link names a git checkout keeps it and says why."""
    checkout = igorlm_tree(os.path.join(tmp, "IgorLM"))
    app, home = os.path.join(tmp, "app"), os.path.join(tmp, "home")
    current = rif.release_app(app, "0.9.9")
    link = link_at(home, os.path.join(checkout, "bin", "igorlmctl"))
    r = uninstall(os.path.join(current, "bin", "igorlmctl"), home, rif.SYSTEM_PATH,
                  IGORLM_APP_DIR=app)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and os.path.islink(link), out
    assert "kept " + link in out and "not this install's" in out, out


@in_tmp
def rt11c_uninstall_with_no_link_says_so(tmp: str) -> None:
    tree = igorlm_tree(os.path.join(tmp, "IgorLM"))
    home = os.path.join(tmp, "home")
    os.makedirs(home)
    r = uninstall(os.path.join(tree, "bin", "igorlmctl"), home, safe_path(tmp))
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "no ~/.local/bin/igorlmctl to remove" in out, out


# ---- lib/ctl_link.sh -------------------------------------------------------------------------

@in_tmp
def tl1_ours_by_text_or_by_resolution(tmp: str) -> None:
    app = os.path.join(tmp, "app")
    current = rif.release_app(app, "0.9.9")
    version = os.path.join(app, "versions", "0.9.9")
    for case, target in (("text", os.path.join(current, "bin", "igorlmctl")),
                         ("resolved", os.path.join(version, "bin", "igorlmctl")),
                         ("relative", os.path.relpath(os.path.join(current, "bin", "igorlmctl"),
                                                      os.path.join(tmp, "h-relative", ".local",
                                                                   "bin")))):
        link = link_at(os.path.join(tmp, "h-" + case), target)
        r = lib("ctl_link_ours", link, current)
        assert r.returncode == 0, (case, target, r.stdout, r.stderr)


@in_tmp
def tl2_not_ours(tmp: str) -> None:
    tree = igorlm_tree(os.path.join(tmp, "IgorLM"))
    sibling = igorlm_tree(os.path.join(tmp, "IgorLM2"))
    link = link_at(os.path.join(tmp, "h1"), os.path.join(sibling, "bin", "igorlmctl"))
    assert lib("ctl_link_ours", link, tree).returncode == 1
    plain = os.path.join(tmp, "h2", "igorlmctl")
    os.makedirs(os.path.dirname(plain))
    shutil.copy2(CTL, plain)
    assert lib("ctl_link_ours", plain, tree).returncode == 1, "a regular file is never ours"
    gone = link_at(os.path.join(tmp, "h3"), os.path.join(tmp, "gone", "bin", "igorlmctl"))
    assert lib("ctl_link_ours", gone, tree).returncode == 1


@in_tmp
def tl3_stale_when_a_igorlm_tree_is_unclaimed(tmp: str) -> None:
    old = igorlm_tree(os.path.join(tmp, "old-checkout"))
    new = igorlm_tree(os.path.join(tmp, "new"))
    home = os.path.join(tmp, "home")
    link = link_at(home, os.path.join(old, "bin", "igorlmctl"))
    r = lib("ctl_link_stale", link, new, home)
    assert r.returncode == 0, (r.stdout, r.stderr)
    # The pointer naming the tree being installed claims nothing else.
    write_pointer(home, new)
    assert lib("ctl_link_stale", link, new, home).returncode == 0


@in_tmp
def tl4_dangling_link_is_stale(tmp: str) -> None:
    """EC-9: the old tree was deleted; a relative dangling text counts too."""
    new = igorlm_tree(os.path.join(tmp, "new"))
    home = os.path.join(tmp, "home")
    link = link_at(home, os.path.join(tmp, "deleted", "bin", "igorlmctl"))
    assert lib("ctl_link_stale", link, new, home).returncode == 0
    home2 = os.path.join(tmp, "home2")
    link2 = link_at(home2, "../../../deleted-too/bin/igorlmctl")
    assert lib("ctl_link_stale", link2, new, home2).returncode == 0


@in_tmp
def tl5_unrelated_program_is_not_stale(tmp: str) -> None:
    """EC-12: an existing tree without igorlm/launch.py, or a name other than
    bin/igorlmctl, is somebody else's."""
    new = igorlm_tree(os.path.join(tmp, "new"))
    home = os.path.join(tmp, "home")
    link = link_at(home, other_program(os.path.join(tmp, "opt", "other")))
    r = lib("ctl_link_stale", link, new, home)
    assert r.returncode == 1 and "not an IgorLM tree" in r.stdout, (r.stdout, r.stderr)
    script = os.path.join(tmp, "scripts", "igorlmctl.sh")
    os.makedirs(os.path.dirname(script))
    with open(script, "w") as f:
        f.write("#!/bin/sh\n")
    home2 = os.path.join(tmp, "home2")
    r = lib("ctl_link_stale", link_at(home2, script), new, home2)
    assert r.returncode == 1, (r.stdout, r.stderr)
    plain = os.path.join(tmp, "home3", ".local", "bin", "igorlmctl")
    os.makedirs(os.path.dirname(plain))
    shutil.copy2(CTL, plain)
    r = lib("ctl_link_stale", plain, new, os.path.join(tmp, "home3"))
    assert r.returncode == 1 and "not a symlink" in r.stdout, (r.stdout, r.stderr)


@in_tmp
def tl6_a_pointer_to_another_existing_tree_claims_it(tmp: str) -> None:
    """FR-8 c / RT-14: an install pointer naming another existing tree means that install is
    live; a pointer naming a tree that is gone does not."""
    old = igorlm_tree(os.path.join(tmp, "old-checkout"))
    new = igorlm_tree(os.path.join(tmp, "new"))
    home = os.path.join(tmp, "home")
    link = link_at(home, os.path.join(old, "bin", "igorlmctl"))
    write_pointer(home, old)
    r = lib("ctl_link_stale", link, new, home)
    assert r.returncode == 1 and "install pointer" in r.stdout, (r.stdout, r.stderr)
    write_pointer(home, os.path.join(tmp, "vanished"))
    assert lib("ctl_link_stale", link, new, home).returncode == 0


@in_tmp
def tl7_a_unit_naming_the_tree_claims_it(tmp: str) -> None:
    """FR-8 d / EC-10: live units, no pointer (an install from before the pointer existed)."""
    old = igorlm_tree(os.path.join(tmp, "old-checkout"))
    new = igorlm_tree(os.path.join(tmp, "new"))
    for unit in ("igorlm.service", "igorlm-balancer.service"):
        home = os.path.join(tmp, "home-" + unit)
        link = link_at(home, os.path.join(old, "bin", "igorlmctl"))
        write_unit(home, unit, old)
        r = lib("ctl_link_stale", link, new, home)
        assert r.returncode == 1 and unit in r.stdout, (unit, r.stdout, r.stderr)


@in_tmp
def tl8_prefix_siblings_and_spellings(tmp: str) -> None:
    """EC-5: a unit naming old-checkout2 does not claim old-checkout. EC-3/EC-4: a unit naming
    the tree through a symlinked parent still claims it."""
    old = igorlm_tree(os.path.join(tmp, "real", "old-checkout"))
    new = igorlm_tree(os.path.join(tmp, "new"))
    home = os.path.join(tmp, "home")
    link = link_at(home, os.path.join(old, "bin", "igorlmctl"))
    write_unit(home, "igorlm.service", old + "2")
    assert lib("ctl_link_stale", link, new, home).returncode == 0, "a sibling claimed the tree"
    os.symlink(os.path.join(tmp, "real"), os.path.join(tmp, "projects"))
    write_unit(home, "igorlm.service", os.path.join(tmp, "projects", "old-checkout"))
    r = lib("ctl_link_stale", link, new, home)
    assert r.returncode == 1, "a unit spelling the tree through a symlink must claim it"


@in_tmp
def tl8b_hand_edited_units_and_drop_ins_still_claim(tmp: str) -> None:
    """A last ExecStart= line with no newline, an indented one, or a drop-in naming the tree
    claims it as the rendered unit does (NFR-6: when in doubt, keep)."""
    old = igorlm_tree(os.path.join(tmp, "old-checkout"))
    new = igorlm_tree(os.path.join(tmp, "new"))
    bodies = {"no-newline": ("igorlm.service", f"[Service]\nExecStart={old}/igorlm/server.py"),
              "indented": ("igorlm.service", f"[Service]\n  ExecStart={old}/igorlm/server.py\n"),
              "drop-in": ("igorlm.service.d/override.conf",
                          f"[Service]\nExecStart=\nExecStart={old}/igorlm/server.py\n")}
    for case, (rel, body) in bodies.items():
        home = os.path.join(tmp, "home-" + case)
        link = link_at(home, os.path.join(old, "bin", "igorlmctl"))
        path = os.path.join(home, ".config", "systemd", "user", rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(body)
        r = lib("ctl_link_stale", link, new, home)
        assert r.returncode == 1 and "still runs" in r.stdout, (case, r.stdout, r.stderr)


@in_tmp
def tl9_the_lib_needs_no_python(tmp: str) -> None:
    """NFR-4: the lib is plain shell; uninstall sources it with no python3 on PATH."""
    with open(LIB, encoding="utf-8") as f:
        code = [ln for ln in f if not ln.lstrip().startswith("#")]
    calls = [ln for ln in code if "python" in ln.split("#", 1)[0]]
    assert not calls, f"the lib's code mentions python: {calls}"


def tl10_header_and_readme_list_the_link() -> None:
    """FR-10: the uninstall help text and README's Uninstall section name the link."""
    with open(CTL, encoding="utf-8") as f:
        ctl = f.read()
    header = ctl[ctl.index("#   igorlmctl uninstall"):ctl.index("# Created:")]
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
            tl9_the_lib_needs_no_python,
            tl10_header_and_readme_list_the_link])
