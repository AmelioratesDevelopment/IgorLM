#!/usr/bin/env python3
"""The rules of the `igorlmctl` entry in ~/.local/bin: whose it is, and when it is stale
(bug_release_install_fresh_findings D2: FR-7, FR-8), for Linux and Windows.

The installer's step 3 puts `igorlmctl` on PATH; an uninstall takes it away again. Both need
the same two answers, and two copies of them drifted once:

    ours(link, root)    True when `link` is the entry of the install at `root` (an uninstall
                        removes only that)
    stale(link, root)   (True, "") when `link` is a leftover IgorLM entry that nothing live
                        claims (an install replaces it without --force); otherwise (False,
                        why), and the caller keeps it

What the entry IS differs by system and is the host layer's: a symbolic link on Linux, a
launcher script that states its target on Windows. link_text() there gives the entry's text
on both, so the rules below are one text. When in doubt an entry is NOT ours and NOT stale
(NFR-6): the callers then keep it.

`igorlmctl uninstall` (igorlm/ctl.py) imports this module. lib/ctl_link.sh, which a shell
installer sources, runs this file's CLI and holds no rule of its own:

    python3 igorlm/ctl_link.py ours LINK ROOT         exit 0 when ours, 1 when not
    python3 igorlm/ctl_link.py stale LINK ROOT HOME   exit 0 when stale; else 1 with the
                                                      reason on stdout
Exit 2 on a usage error.

Stdlib only, and it parses as Python 3.11: the installer and the control command run it on
the system Python.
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

# The host half of the entry (CTL_NAME, NOT_A_LINK, home, link_text, claims). The installer's
# host module, igorlm/hostos/install.py, gives the same names: where it is in the tree, it is
# the one to import here.
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import launchers as hostinstall  # noqa: E402

TAIL = os.path.join("bin", "igorlmctl")           # what an IgorLM entry's target ends in
TREE_MARK = os.path.join("igorlm", "launch.py")   # what makes a tree an IgorLM tree
OK, NO, USAGE = 0, 1, 2
USAGE_TEXT = "usage: python3 igorlm/ctl_link.py ours LINK ROOT | stale LINK ROOT HOME"


def link_path(home=None):
    """The entry's path: ~/.local/bin/igorlmctl (igorlmctl.cmd on Windows)."""
    return os.path.join(home or hostinstall.home(), ".local", "bin", hostinstall.CTL_NAME)


def target(root):
    """What the entry of the install at `root` stands for: <root>/bin/igorlmctl."""
    return os.path.join(root, TAIL)


def _canon(path):
    """`path` with every link resolved as far as it exists, as this system compares paths."""
    return os.path.normcase(os.path.realpath(path))


def _resolved(link, text):
    """The file an entry at `link` with the text `text` leads to (a relative text counts from
    the entry's own folder)."""
    return os.path.realpath(os.path.join(os.path.dirname(link), text))


def ours(link, root):
    """Whether `link` is the entry of the install at `root`: its text is <root>/bin/igorlmctl,
    or it leads to the resolved root's bin/igorlmctl (a release names <app>/current; a
    checkout may have been linked through a symlinked parent). A regular file or a copy is
    never ours."""
    text = hostinstall.link_text(link)
    if text is None:
        return False
    if text == target(root):
        return True
    return _canon(_resolved(link, text)) == _canon(target(os.path.realpath(root)))


def pointer_root(home=None):
    """The "root" of the install pointer (igorlm/integration.py writes it) under `home`; ""
    when there is none or it cannot be read."""
    path = os.path.join(home or hostinstall.home(), ".local", "state", "igorlm", "install.json")
    try:
        root = json.loads(hostfiles.read_replaced(path).decode("utf-8")).get("root")
    except (OSError, ValueError, AttributeError):
        return ""
    return root if isinstance(root, str) else ""


def stale(link, root, home=None):
    """(True, "") when `link` is stale (FR-8):
      (a) it is an entry (a link, a launcher) whose target ends in bin/igorlmctl,
      (b) that tree is an IgorLM tree (igorlm/launch.py beside bin/igorlmctl) or is gone,
      (c) no install pointer names an existing tree other than `root`, and
      (d) no installed igorlm unit still runs that tree (hostinstall.claims()).
    Otherwise (False, why it is kept)."""
    text = hostinstall.link_text(link)
    if text is None:
        return False, hostinstall.NOT_A_LINK
    leads_to = _resolved(link, text)
    tree, tail = leads_to[:-len(TAIL) - 1], leads_to[-len(TAIL) - 1:]
    if not tree or os.path.normcase(tail) != os.path.normcase(os.sep + TAIL):
        return False, f"it names {leads_to or 'an unreadable path'}, not an IgorLM bin/igorlmctl"
    if os.path.exists(tree) and not os.path.isfile(os.path.join(tree, TREE_MARK)):
        return False, f"{tree} is not an IgorLM tree"
    other = pointer_root(home)
    if other and os.path.isdir(other) and _canon(other) != _canon(root):
        return False, (f"the install pointer names {other}, an IgorLM install that is still "
                       "there")
    claimed = hostinstall.claims(tree, home)
    if claimed:
        return False, f"{claimed} still runs {tree}"
    return True, ""


def main(argv):
    """The CLI lib/ctl_link.sh runs (module docstring)."""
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
