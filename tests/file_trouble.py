"""Troubles a file operation meets, made for real, the same on Linux and on Windows: a
directory that refuses new files, another process that has the target open, and a directory
that cannot be read.

    with refusing(directory) as refused:     the directory lets nobody create a file in it
        ...                                  until the block ends (`refused` False: this
                                             user cannot be refused, see below)
    with reader(path, hold_s=0.3):           a child process holds `path` open for reading,
        ...                                  for `hold_s` seconds from now, as a slow reader
                                             of a state file does
    with unlistable(directory) as closed:    the directory lets nobody list what is in it
        ...                                  until the block ends (`closed` False: this user
                                             cannot be kept out, see below)

A directory that refuses files:
  Linux    mode 0500. Root writes anyway: `refused` is then False and the test says it could
           not make the case, instead of passing without having tested anything.
  Windows  a deny entry for this user in the directory's access list (`icacls /deny` of
           "add file" and "add subdirectory"), which is what a folder under another account,
           or one a policy locked, looks like. The read-only FLAG would not do: Windows
           ignores it on a directory. The entry is removed when the block ends.

A directory that cannot be read:
  Linux    mode 000. Root reads it anyway: `closed` is then False.
  Windows  a deny entry for this user for "list folder" (`icacls /deny` of RD), which is what
           another account's private folder looks like. chmod would not do: Windows keeps no
           permission bits, so a mode 000 directory is listed as before. The entry is removed
           when the block ends.

A reader: Python opens a file without delete sharing on Windows, so while the child holds
`path` a plain os.replace() onto it fails there with PermissionError (and never on Linux).
The child prints a line once the file is open, so the block starts with the file held.

Test helpers, not product code. Stdlib and igorlm.hostos only; not a suite (no TESTS list).
"""
import contextlib
import os
import stat
import subprocess
import sys

from igorlm.hostos import WINDOWS      # the repo root is on sys.path of every suite
from igorlm.hostos import procs as hostprocs

TOOL_TIMEOUT_S = 30
_HOLD = ("import sys, time\n"
         "f = open(sys.argv[1], 'rb')\n"
         "print('held', flush=True)\n"
         "time.sleep(float(sys.argv[2]))\n")
_ADD = "(WD,AD)"                       # icacls: on a directory, "add file" and "add subdirectory"
_LIST = "(RD)"                         # icacls: on a directory, "list folder"


def _icacls(directory, *args):
    r = subprocess.run(["icacls", directory, *args], capture_output=True, text=True,
                       timeout=TOOL_TIMEOUT_S)
    if r.returncode != 0:
        raise OSError(f"icacls {' '.join(args)} failed on {directory}: {r.stdout}{r.stderr}")


def _can_create(directory):
    probe = os.path.join(directory, ".file-trouble-probe")
    try:
        os.close(os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except OSError:
        return False
    os.unlink(probe)
    return True


@contextlib.contextmanager
def refusing(directory):
    """Make `directory` refuse new files and subdirectories for the block. Yields whether
    it now does."""
    if WINDOWS:
        who = "*" + hostprocs.me()
        _icacls(directory, "/deny", who + ":" + _ADD)
    else:
        mode = stat.S_IMODE(os.stat(directory).st_mode)
        os.chmod(directory, 0o500)
    try:
        yield not _can_create(directory)
    finally:
        if WINDOWS:
            _icacls(directory, "/remove:d", who)
        else:
            os.chmod(directory, mode)


def _can_list(directory):
    try:
        os.listdir(directory)
    except OSError:
        return False
    return True


@contextlib.contextmanager
def unlistable(directory):
    """Make `directory` refuse to list its entries for the block. Yields whether it now
    does."""
    if WINDOWS:
        who = "*" + hostprocs.me()
        _icacls(directory, "/deny", who + ":" + _LIST)
    else:
        mode = stat.S_IMODE(os.stat(directory).st_mode)
        os.chmod(directory, 0)
    try:
        yield not _can_list(directory)
    finally:
        if WINDOWS:
            _icacls(directory, "/remove:d", who)
        else:
            os.chmod(directory, mode)


@contextlib.contextmanager
def reader(path, hold_s=0.3):
    """Another process holds `path` open for reading for `hold_s` seconds from the moment
    the block starts. The child is stopped and collected when the block ends."""
    child = subprocess.Popen([sys.executable, "-c", _HOLD, path, str(hold_s)],
                             stdout=subprocess.PIPE, text=True)
    try:
        line = child.stdout.readline()
        if line.strip() != "held":
            raise OSError(f"the reader of {path} did not start: {line!r}")
        yield child
    finally:
        child.kill()
        child.wait(timeout=TOOL_TIMEOUT_S)
        child.stdout.close()
