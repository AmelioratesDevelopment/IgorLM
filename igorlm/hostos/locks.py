"""An exclusive, non-blocking lock on an open file, the same contract on Linux and Windows.

  acquire(fd)   take the lock, or raise BlockingIOError when another holder has it
  release(fd)   give it up (closing the descriptor does too)
  held(fd)      take it and report whether that worked, never raising for a busy lock

The contract every caller relies on, on both systems:

  * exclusive between open files: a second open of the same file, in this process or another,
    cannot take the lock while the first holds it;
  * non-blocking: a busy lock is BlockingIOError at once (an OSError, so `except OSError`
    still catches it);
  * dropped by the operating system when the descriptor is closed or the holder dies;
  * advisory for the file's CONTENT: holding it never stops anyone reading the file or
    appending to it.

Linux: flock(2). Windows has no flock, so one byte far past the end of the file is locked
(msvcrt.locking, a mandatory byte-range lock). A range the file never reaches keeps the last
rule true: the lock means only what this module says it means. The file position is put back,
so a descriptor used for reading or appending behaves as it did. (Renaming or replacing a
file that is open is a separate matter, and not this lock's: see hostos.files.)

Not carried over from flock: a lock here is not inherited by a child process, and a duplicated
descriptor is not a second handle on the same lock. No caller relies on either.

Stdlib only.
"""
import errno
import os

from igorlm.hostos import WINDOWS

# The locked byte on Windows: far past any lock file or log this code locks (they stay under a
# megabyte), and below 2 GiB so that it is a valid offset for every C runtime.
LOCK_OFFSET = 0x7FFF0000
_BUSY_ERRNOS = frozenset({errno.EACCES, errno.EAGAIN, errno.EDEADLK})

if WINDOWS:
    import msvcrt

    def _at_lock_byte(fd, mode):
        """Run msvcrt.locking(fd, mode, 1) at LOCK_OFFSET, restoring the file position."""
        before = os.lseek(fd, 0, os.SEEK_CUR)
        try:
            os.lseek(fd, LOCK_OFFSET, os.SEEK_SET)
            msvcrt.locking(fd, mode, 1)
        finally:
            os.lseek(fd, before, os.SEEK_SET)

    def acquire(fd):
        """Take the exclusive lock on `fd`.

        Raises:
            BlockingIOError: another open file holds it.
            OSError: `fd` cannot be locked at all (a closed descriptor, for example).
        """
        try:
            _at_lock_byte(fd, msvcrt.LK_NBLCK)
        except OSError as e:
            if e.errno in _BUSY_ERRNOS:
                raise BlockingIOError(errno.EAGAIN, "the lock is held by another open file") from e
            raise

    def release(fd):
        """Give up the lock on `fd`. Releasing a lock that is not held does nothing."""
        try:
            _at_lock_byte(fd, msvcrt.LK_UNLCK)
        except OSError as e:
            if e.errno not in _BUSY_ERRNOS:      # "not locked" reads as EACCES here
                raise
else:
    import fcntl

    def acquire(fd):
        """Take the exclusive lock on `fd`.

        Raises:
            BlockingIOError: another open file holds it.
            OSError: `fd` cannot be locked at all (a closed descriptor, for example).
        """
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def release(fd):
        """Give up the lock on `fd`. Releasing a lock that is not held does nothing."""
        fcntl.flock(fd, fcntl.LOCK_UN)


def held(fd):
    """Take the lock on `fd`: True when this call got it, False when another open file holds
    it. Any other failure is the caller's OSError."""
    try:
        acquire(fd)
    except BlockingIOError:
        return False
    return True
