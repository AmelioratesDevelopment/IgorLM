#!/usr/bin/env python3
"""Whose is the `igorlmctl` on the user's PATH: the ONE rule, for install and uninstall.

An install puts the command where the user's shell finds it: ~/.local/bin/igorlmctl, a link
to <tree>/bin/igorlmctl (on Windows ~/.local/bin/igorlmctl.cmd, a two-line launcher that
starts <tree>\\bin\\igorlmctl.cmd; igorlm/hostos/launchers.py has both mechanisms and reads a
link's text the same way on both). The installer writes that link and uninstall removes it,
and both must agree on whose a link is, or an uninstall deletes somebody else's command and
an install refuses to replace its own leftover (bug_release_install_fresh_findings D2: FR-7,
FR-8). So both ask here:

    path(home)               where the link is: <home>/.local/bin/<the command's launcher>
    target(root)             what the link of the install at `root` names
    ours(link, root)         True when `link` is the link of the install at `root`
                             (uninstall removes only that)
    stale(link, root, home)  (True, "") when `link` is a leftover IgorLM link that nothing
                             live claims (install replaces it without --force); otherwise
                             (False, why)
    write(link, root)        make `link` the link of the install at `root`

When in doubt a link is NOT ours and NOT stale (NFR-6): the callers then keep it.

ours(): `link` is a link (launchers.link_text reads it; a regular file or a copy is never
ours) whose text is target(root), or that resolves to the resolved root's launcher (a
release names <app>/current; a checkout may have been linked through a symlinked parent).

stale(): FR-8, `link` is stale when
  (a) it is a link whose target (resolved; its text when it dangles) is some tree's
      bin/<launcher>,
  (b) that tree is an IgorLM tree (igorlm/launch.py beside its bin/) or is gone,
  (c) no install pointer (<home>/.local/state/igorlm/install.json) names an existing tree
      other than `root`, and
  (d) no installed igorlm unit runs that tree (service_control.claims: the unit files and
      drop-ins under <home>/.config/systemd/user on Linux, the scheduled tasks on Windows).

CLI, for lib/ctl_link.sh (which install.sh sources):
    python3 igorlm/ctl_link.py ours LINK ROOT         exit 0 when ours, 1 when not
    python3 igorlm/ctl_link.py stale LINK ROOT HOME   exit 0 when stale; else 1 with the
                                                      reason on stdout
Exit 2 on a usage error.

Stdlib only, and it parses as Python 3.11: it runs on the system Python.
"""
import os
import sys

if __name__ == "__main__" and not __package__:
    # Started by its path (lib/ctl_link.sh): this file's own directory is then first on
    # sys.path. The checkout goes after the stdlib instead, never ahead of it (the gates' rule).
    _here = os.path.dirname(os.path.realpath(__file__))
    if sys.path and os.path.realpath(sys.path[0]) == _here:
        del sys.path[0]
    sys.path.append(os.path.dirname(_here))

import json  # noqa: E402

from igorlm import service_control  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402
from igorlm.release import layout  # noqa: E402

COMMAND = "igorlmctl"
BIN = "bin"
LINK_DIR = (".local", "bin")
POINTER = (".local", "state", "igorlm", "install.json")
TREE_MARK = ("igorlm", "launch.py")         # what makes a tree an IgorLM tree (FR-8 b)
OK, NO, USAGE = 0, 1, 2


def path(home=None):
    """Where the user's link is: <home>/.local/bin/igorlmctl (igorlmctl.cmd on Windows)."""
    return os.path.join(home or os.path.expanduser("~"), *LINK_DIR,
                        launchers.command(COMMAND))


def target(root):
    """What the link of the install at `root` names: <root>/bin/<the command's launcher>."""
    return os.path.join(root, BIN, launchers.command(COMMAND))


def _resolved(path_):
    """`path_` with every link resolved, as far as it exists (a path whose tail is gone
    still gets an absolute, normalised spelling), in the spelling identity is compared in
    (layout.canonical: case folded on Windows)."""
    return layout.canonical(path_)


def _beneath(path_, tree):
    """Whether the canonical `path_` is the canonical `tree` or lies inside it, with a
    separator boundary: a sibling such as <tree>2 never counts."""
    return path_ == tree or layout.is_beneath(path_, tree)


def ours(link, root):
    """True when `link` is the link of the install at `root`: its text is target(root), or
    it resolves to the resolved root's launcher. A regular file or a copy is never ours, and
    neither is a link whose target folder is gone (it cannot be told whose it was)."""
    text = launchers.link_text(link)
    if text is None:
        return False
    if text == target(root):
        return True
    named = launchers.link_target(link)
    if not os.path.isdir(root) or not os.path.isdir(os.path.dirname(os.path.realpath(named))):
        return False
    return _resolved(named) == _resolved(target(os.path.realpath(root)))


def pointer_root(home):
    """The "root" of the install pointer under `home` (igorlm/integration.py writes it), ""
    when there is none or it cannot be read."""
    try:
        with open(os.path.join(home, *POINTER), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return ""
    root = data.get("root") if isinstance(data, dict) else None
    return root if isinstance(root, str) else ""


def _claimed(words, tree):
    """Whether one of the absolute paths `words` a unit runs lies in the canonical `tree`.
    An interpreter link such as .venv/bin/python resolves out of the tree; its parent
    directory still says where it lives."""
    return any(_beneath(_resolved(word), tree) or _beneath(_resolved(os.path.dirname(word)), tree)
               for word in words)


def stale(link, root, home):
    """(True, "") when `link` is a leftover IgorLM link nothing live claims (module
    docstring, FR-8); otherwise (False, the reason it is not)."""
    named = launchers.link_target(link)
    if named is None:
        return False, f"it is not a {launchers.LINK_NOUN}"
    resolved = os.path.realpath(named)
    tail = os.sep + os.path.join(BIN, launchers.command(COMMAND))
    tree = resolved[:-len(tail)] if os.path.normcase(resolved).endswith(
        os.path.normcase(tail)) else ""
    if not tree:
        return False, f"it names {resolved or 'an unreadable path'}, not an IgorLM bin/igorlmctl"
    if os.path.exists(tree) and not os.path.isfile(os.path.join(tree, *TREE_MARK)):
        return False, f"{tree} is not an IgorLM tree"
    other = pointer_root(home)
    if other and os.path.isdir(other) and _resolved(other) != _resolved(root):
        return False, f"the install pointer names {other}, an IgorLM install that is still there"
    canonical = _resolved(tree)
    for label, words in service_control.claims(home):
        if _claimed(words, canonical):
            return False, f"{label} still runs {tree}"
    return True, ""


def write(link, root):
    """Make `link` the link of the install at `root` (launchers.write_link), replacing a
    link that is there. OSError when it could not be written."""
    launchers.write_link(link, target(root))


USAGE_TEXT = ("usage: python3 igorlm/ctl_link.py ours LINK ROOT | stale LINK ROOT HOME")


def main(argv):
    """The CLI (module docstring)."""
    if len(argv) == 3 and argv[0] == "ours":
        return OK if ours(argv[1], argv[2]) else NO
    if len(argv) == 4 and argv[0] == "stale":
        is_stale, why = stale(argv[1], argv[2], argv[3])
        if not is_stale:
            print(why)
        return OK if is_stale else NO
    print(USAGE_TEXT, file=sys.stderr)
    return USAGE


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
