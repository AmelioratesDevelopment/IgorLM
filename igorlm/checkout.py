"""What git said about a deployment's checkout, read by one rule each: why a fetch failed,
and which local changes a pull could clobber.

  failure_reason(text)    the reason in a failed git command's output, or None
  fetch_reason(text)      the same as `igorlmctl update` and `version --fetch` print it:
                          FETCH_FAILED when git gave none
  blocking(incoming, status)
                          the local changes, each marked a blocker or spare, by whether a
                          pull that brings `incoming` could clobber it
  capped(lines, most)     a list for the terminal: at most `most` lines, then how many more

The dashboard's Check for updates (igorlm/dashboard_state.py) and the control command
(igorlm/ctl.py) both print failure_reason()'s answer. It used to exist twice, as Python
there and as awk in bin/igorlmctl, pinned equal by a test; this is the one copy.

Pure functions over text: nothing here runs git. Stdlib only.
"""
from __future__ import annotations

from collections.abc import Iterable

DANGLING_HINT = "; try running"     # how git leads into a hint on its next line
NOT_A_REASON = ("warning:", "hint:")
FETCH_FAILED = "git fetch failed"
BLOCKER, SPARE = "B", "S"
UNTRACKED = "??"                    # `git status --porcelain`'s mark for an untracked file


def failure_reason(text: str) -> str | None:
    """The reason in a failed git command's output: its first non-empty line that is not a
    warning or a hint (any case, so ssh's "Warning: Permanently added ..." too), trimmed; None
    when there is none. Never git's last line, which is boilerplate ("and the repository
    exists.", the `git remote prune origin` hint).

    A reason that git ends with "; try running" loses that tail. Git 2.5x reports a partial
    fetch with nothing but "error: some local refs could not be updated; try running" and,
    on the next line, the prune hint (older gits printed "error: cannot lock ref ..." first),
    so the reason would otherwise stop in mid-sentence."""
    for line in text.split("\n"):
        line = line.strip()
        if line and not line.lower().startswith(NOT_A_REASON):
            return line.removesuffix(DANGLING_HINT).rstrip() or None
    return None


def fetch_reason(text: str) -> str:
    """failure_reason(text), or FETCH_FAILED when git's output holds no reason."""
    return failure_reason(text) or FETCH_FAILED


def _parents(path: str) -> Iterable[str]:
    """Every directory above the repository path `path`, nearest first."""
    while "/" in path:
        path = path.rsplit("/", 1)[0]
        yield path


def blocking(incoming: Iterable[str], status: Iterable[str]) -> list[tuple[str, str]]:
    """The local changes `status` (`git status --porcelain --untracked-files=all` lines, so
    every untracked file is listed, not just its directory), each as (BLOCKER | SPARE, line)
    by whether a pull that brings the paths `incoming` (`git diff --name-only HEAD <upstream>`)
    could clobber it.

    Blockers: every tracked change (modified, staged, deleted, renamed, conflicted), and an
    untracked file only when the incoming commits create that same path, create a file where
    one of its parent directories would be, or create a directory where it is. Spare: the
    other untracked files, which the pull never touches (one untracked log file once refused
    a whole update). Both listings must spell a path the same way (core.quotePath=false)."""
    files = {path for path in incoming if path}
    dirs = {parent for path in files for parent in _parents(path)}
    marked = []
    for line in status:
        if not line:
            continue
        if line[:2] != UNTRACKED:
            marked.append((BLOCKER, line))
            continue
        path = line[3:]
        hit = path in files or path in dirs or any(p in files for p in _parents(path))
        marked.append((BLOCKER if hit else SPARE, line))
    return marked


def capped(lines: list[str], most: int) -> list[str]:
    """`lines` indented four spaces, at most `most` of them, then "... and N more"."""
    shown = ["    " + line for line in lines[:most]]
    if len(lines) > most:
        shown.append(f"    ... and {len(lines) - most} more")
    return shown
