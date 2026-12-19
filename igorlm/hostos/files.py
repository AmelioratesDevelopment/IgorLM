"""File operations whose rules differ between Linux and Windows.

  private(fd, mode)     chmod an open file to `mode` where permission bits mean something
  replace(src, dst)     os.replace that outlasts a reader holding `dst` open for a moment
  open_append(path, mode)
                        a descriptor whose every write lands whole at the end of the file,
                        and which does not stop the file being renamed while it is open
  O_BINARY              the os.open flag that stops Windows rewriting "\\n" as "\\r\\n" (0 on Linux)

Permissions. On Linux a state file is private because its mode is 0600. Windows has no mode
bits (os.chmod there only sets the read-only flag): a file is private because it lies under
the user's profile, whose access list admits that user, SYSTEM and administrators only, and
every file created there inherits it. So `private` sets the mode on Linux and has nothing to
do on Windows; `MODES_ENFORCED` says which, for a caller (or a test) that reads the mode back.

Replacing. On Linux os.replace always succeeds over a file someone is reading. On Windows it
fails with PermissionError while another process has the destination open without delete
sharing, which is how Python opens files. IgorLM's readers hold a state file for milliseconds,
so `replace` tries again for a short, bounded time before it lets the error through.

Appending. IgorLM's logs (the gate journal, the subagent briefing log) are appended to by
several processes at once and rotated by renaming the full file while writers still hold it.
On Linux that is O_APPEND: each write is placed at the end atomically, and a rename never
minds open descriptors. On Windows the C runtime's O_APPEND is a seek followed by a write (two
writers can interleave), it rewrites line endings unless told not to, and a file opened the
usual way cannot be renamed. `open_append` therefore opens the file there with append-only
access, which makes the system itself place each write at the end, and with delete sharing,
which lets it be renamed while open.

Stdlib only.
"""
import os
import time

from igorlm.hostos import WINDOWS

# Whether the permission bits of a file are what keeps it private on this system.
MODES_ENFORCED = not WINDOWS
REPLACE_WAIT_S = 2.0            # how long replace() keeps trying on Windows
REPLACE_POLL_S = 0.02
# os.open on Windows opens in text mode unless this is given: os.write(fd, b"a\n") would store
# "a\r\n". Every os.open of a file IgorLM writes bytes to carries it.
O_BINARY = getattr(os, "O_BINARY", 0)

if WINDOWS:
    import _winapi
    import msvcrt

    _FILE_READ_DATA = 0x0001          # needed to lock a byte range (hostos.locks)
    _FILE_APPEND_DATA = 0x0004        # without FILE_WRITE_DATA: every write goes to the end
    _FILE_READ_ATTRIBUTES = 0x0080    # os.fstat
    _SYNCHRONIZE = 0x00100000
    _SHARE_ALL = 0x0001 | 0x0002 | 0x0004        # read | write | delete
    _OPEN_ALWAYS = 4
    _FILE_ATTRIBUTE_NORMAL = 0x0080

    def open_append(path, mode=0o600):
        """An append-only descriptor on `path`, created when absent. `mode` is unused here
        (see "Permissions" above). Raises OSError."""
        handle = _winapi.CreateFile(
            path, _FILE_APPEND_DATA | _FILE_READ_DATA | _FILE_READ_ATTRIBUTES | _SYNCHRONIZE,
            _SHARE_ALL, 0, _OPEN_ALWAYS, _FILE_ATTRIBUTE_NORMAL, 0)
        try:
            return msvcrt.open_osfhandle(handle, os.O_APPEND | os.O_BINARY)
        except BaseException:
            _winapi.CloseHandle(handle)
            raise
else:
    def open_append(path, mode=0o600):
        """An append-only descriptor on `path`, created with `mode` when absent. Raises
        OSError."""
        return os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, mode)


def private(fd, mode):
    """Give the open file `fd` the permission bits `mode` (None: leave them alone). On Windows
    this does nothing: see the module docstring for what keeps the file private there."""
    if mode is None or not MODES_ENFORCED:
        return
    os.fchmod(fd, mode)


def replace(src, dst, wait_s=REPLACE_WAIT_S):
    """os.replace(src, dst). On Windows a PermissionError (a reader has `dst` open, or a
    scanner has `src`) is retried for up to `wait_s` seconds; then it is raised."""
    if not WINDOWS:
        os.replace(src, dst)
        return
    deadline = time.monotonic() + wait_s
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(REPLACE_POLL_S)
