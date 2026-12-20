"""A temporary directory that no repository encloses, for the clew suites.

clew_state.repo_root answers "which repository is this path in" by walking up to the nearest
directory that holds `.git` or `.clew.yaml`. The clew suites stage their own repositories in
temporary directories and also pin the other answer: a directory with no marker in it or
above it is no repository root, and its "root" is the path itself. That is only true of a
temporary directory that lies in no repository. The system's one usually does; it does not
on a machine whose home directory is itself a checkout and whose temp directory is under it
(the usual place on Windows, `%USERPROFILE%\\AppData\\Local\\Temp`): there every such test
would be answered with the home directory, which the product rightly refuses to build.

    tempdir() -> a tempfile.TemporaryDirectory with no repository marker in any ancestor

The first of these that exists, has no marker in it or above it, and takes a new directory:
the system temp directory (so nothing changes where it already qualifies), then the places
both systems keep for files of any user: `%PUBLIC%` and `%ProgramData%` on Windows,
`/var/tmp` and `/dev/shm` on Linux. With none, RuntimeError names what was tried: the tests
that need such a directory then fail loudly instead of asserting about someone's checkout.

The walk here is this helper's own (it must not lean on the function under test). Stdlib
only; not a suite (no TESTS list).
"""
import os
import tempfile

MARKERS = (".git", ".clew.yaml")        # clew_state.repo_root's
_base = None                            # the chosen parent directory, found once per run


def enclosing(path):
    """The nearest directory at or above `path` (links resolved) that holds a repository
    marker, or None."""
    cur = os.path.realpath(path)
    while True:
        if any(os.path.exists(os.path.join(cur, m)) for m in MARKERS):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent


def _candidates():
    yield tempfile.gettempdir()
    for var in ("PUBLIC", "ProgramData"):
        if os.environ.get(var):
            yield os.environ[var]
    yield from ("/var/tmp", "/dev/shm")


def _usable(base):
    """Whether `base` is a directory outside every repository that takes a new directory."""
    if not os.path.isdir(base) or enclosing(base):
        return False
    try:
        os.rmdir(tempfile.mkdtemp(prefix="igorlm-test-", dir=base))
    except OSError:
        return False
    return True


def base():
    """The parent directory tempdir() creates in (see the module docstring)."""
    global _base
    if _base is None:
        tried = []
        for candidate in _candidates():
            if _usable(candidate):
                _base = candidate
                break
            tried.append(candidate)
        else:
            raise RuntimeError("no writable directory outside every repository (tried "
                               + ", ".join(tried) + ": each is missing, read-only, or has a "
                               "`.git` or `.clew.yaml` in it or above it), so the clew tests "
                               "of a directory in no repository cannot be staged here")
    return _base


def tempdir(prefix="igorlm-test-"):
    """A tempfile.TemporaryDirectory that no repository encloses."""
    return tempfile.TemporaryDirectory(prefix=prefix, dir=base())
