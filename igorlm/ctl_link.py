"""The rules of the `igorlmctl` entry in ~/.local/bin: whose it is, and when it is stale
(bug_release_install_fresh_findings D2: FR-7, FR-8), for Linux and Windows.

The installer's step 3 puts `igorlmctl` on PATH; an uninstall takes it away again. Both need
the same two answers, and two copies of them drifted once:

    ours(link, root)    True when `link` is the entry of the install at `root` (an uninstall
                        removes only that)
    stale(link, root)   (True, "") when `link` is a leftover IgorLM entry that nothing live
                        claims (an install replaces it without --force); otherwise (False,
                        why), and the caller keeps it

What the entry IS differs by system and is the host layer's (igorlm/hostos/install.py): a
symbolic link on Linux, a launcher script that states its target on Windows. link_text()
there gives the entry's text on both, so the rules below are one text. When in doubt an
entry is NOT ours and NOT stale (NFR-6): the callers then keep it.

lib/ctl_link.sh is the same rules in plain shell, which bin/igorlmctl's `uninstall` still
sources; tests/test_ctl_link.py and tests/test_install_ctl_link.py hold the two to the same
cases.

Stdlib only: the installer runs it on the system Python.
"""
import json
import os

from igorlm.hostos import install as hostinstall

TAIL = os.path.join("bin", "igorlmctl")           # what an IgorLM entry's target ends in
TREE_MARK = os.path.join("igorlm", "launch.py")   # what makes a tree an IgorLM tree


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
        with open(path, encoding="utf-8") as f:
            root = json.load(f).get("root")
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
    claimed = hostinstall.claims(tree)
    if claimed:
        return False, f"{claimed} still runs {tree}"
    return True, ""
