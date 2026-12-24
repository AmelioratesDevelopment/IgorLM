"""File operations whose rules differ between Linux and Windows.

  private(fd, mode)     chmod an open file to `mode` where permission bits mean something
  replace(src, dst)     os.replace that outlasts a reader holding `dst` open for a moment
  read_replaced(path)   the bytes of a file another process may be replacing right now
  retry_refused(read)   the same retry for a reader that opens the file its own way
  create_temp(directory, prefix, suffix)
                        tempfile.mkstemp in `directory`, which fails at once where the
                        directory refuses the file
  create_temp_dir(directory, prefix, suffix)
                        tempfile.mkdtemp in `directory`, with the same promise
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

Reading what is replaced. The other side of the same rule: a reader that opens a state file at
the very instant a writer replaces it is refused on Windows (PermissionError, a sharing
violation; measured: 27 of 5,319 reads of a file replaced in a loop), where on Linux a
replaced file is never refused. Most readers take any OSError for "there is no record", so for
that instant the record would read as absent. `read_replaced` is the one way to get the bytes
of such a file: on Windows a PermissionError on the open is tried again READ_TRIES times,
READ_RETRY_S apart, before it is raised; FileNotFoundError and every other error are raised at
once; on Linux it is a plain read. The caller keeps its own meaning of missing, unreadable and
malformed.

Temporary files. Every atomic write starts with a uniquely named file beside its target.
tempfile.mkstemp does that on Linux and fails at once in a directory that refuses writes. On
Windows it does not: a refusal there may also mean "that name is taken by a directory", so
mkstemp (and mkdtemp) tries the next name, up to os.TMP_MAX (2^31) of them, whenever
os.access() calls the directory writable. os.access() reads only the read-only flag on
Windows, never the access list, so in a directory whose access list refuses new files the
caller hung (measured: still running after 15 s, against 0.2 ms for the refusal itself).
`create_temp` and `create_temp_dir` are the same loop with the same kind of name, mode and
flags, and they stop at the second refusal on both systems: the caller gets the
PermissionError it already handles.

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
import errno
import os
import time

from igorlm.hostos import WINDOWS

# Whether the permission bits of a file are what keeps it private on this system.
MODES_ENFORCED = not WINDOWS
REPLACE_WAIT_S = 2.0            # how long replace() keeps trying on Windows
REPLACE_POLL_S = 0.02
READ_TRIES, READ_RETRY_S = 5, 0.01    # read_replaced(): a file caught while it is replaced
# os.open on Windows opens in text mode unless this is given: os.write(fd, b"a\n") would store
# "a\r\n". Every os.open of a file IgorLM writes bytes to carries it.
O_BINARY = getattr(os, "O_BINARY", 0)
TEMP_NAME_TRIES = 100           # unused names create_temp() looks for before it gives up
_TEMP_FLAGS = os.O_RDWR | os.O_CREAT | os.O_EXCL | O_BINARY | getattr(os, "O_NOFOLLOW", 0)
_TEMP_NAME_BYTES = 4            # 8 hex characters between prefix and suffix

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


def retry_refused(read):
    """read(), a call that opens a file another process may be replacing and returns what it
    got. On Windows a PermissionError is retried (READ_TRIES tries, READ_RETRY_S apart) and
    then raised; any other error is raised at once. On Linux it is a single call. For a
    reader that opens the file its own way (read_replaced is the plain one)."""
    for attempt in range(READ_TRIES if WINDOWS else 1):
        try:
            return read()
        except PermissionError:
            if not WINDOWS or attempt + 1 >= READ_TRIES:
                raise
            time.sleep(READ_RETRY_S)


def read_replaced(path):
    """The bytes of `path`, a file another process may be replacing at this moment (see
    "Reading what is replaced" above and retry_refused). Raises OSError."""
    def read():
        with open(path, "rb") as f:
            return f.read()
    return retry_refused(read)


def _unused_name(directory, prefix, suffix, create):
    """(create(path), path) for the first name `prefix` + 8 random characters + `suffix` in
    `directory` that `create` can make. Raises PermissionError when the directory refuses
    it, on both systems without delay (module docstring); FileNotFoundError when there is no
    such directory; FileExistsError when TEMP_NAME_TRIES names in a row were taken."""
    directory = os.path.abspath(directory)
    refused = False
    for _ in range(TEMP_NAME_TRIES):
        path = os.path.join(directory, prefix + os.urandom(_TEMP_NAME_BYTES).hex() + suffix)
        try:
            return create(path), path
        except FileExistsError:
            continue
        except PermissionError:
            # Windows says this too for a name that is a directory, or a file being deleted:
            # one more name tells that from a directory that refuses every file.
            if refused:
                raise
            refused = True
    raise FileExistsError(errno.EEXIST, "no unused temporary name was found", directory)


def create_temp(directory, prefix="", suffix=""):
    """A new, empty file in `directory`, as (descriptor, absolute path): what
    tempfile.mkstemp returns, opened for reading and writing bytes, mode 0600, not inherited
    by child processes. The caller closes the descriptor and removes or renames the file.
    Raises as _unused_name() does: an unwritable directory is a prompt PermissionError."""
    return _unused_name(directory, prefix, suffix,
                        lambda path: os.open(path, _TEMP_FLAGS, 0o600))


def create_temp_dir(directory, prefix="", suffix=""):
    """A new, empty directory in `directory`, mode 0700, as its absolute path: what
    tempfile.mkdtemp returns. The caller removes it. Raises as _unused_name() does."""
    return _unused_name(directory, prefix, suffix, lambda path: os.mkdir(path, 0o700))[1]
