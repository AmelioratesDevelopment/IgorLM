"""Facts about a path that the two systems keep differently: who owns it, whether this user
may write in it, and the version a program file states about itself. Read-only.

  owner(path)            the identity of the user who owns `path`, or None when it cannot be
                         read. The same kind of value as hostos.procs.me(), to compare with
                         == (a numeric uid on Linux, a SID string on Windows).
  administrator(who)     whether the identity `who` is the system's own administrator: the one
                         a system-wide install belongs to
  owner_text(who)        the identity in words for a message ("uid 1001",
                         "BUILTIN\\Administrators")
  writable(path)         whether this user may create a file in the directory `path`; None when
                         that cannot be told (no such directory)
  program_version(path)  the version the program file `path` states about itself, or None
                         when it states none

Owner and administrator. Linux: the file's uid, and root (uid 0). Windows: the owner in the
file's security descriptor, and the three identities that own what an installer puts on the
machine for every user: the Administrators group (an elevated installer's files belong to the
group, not to the person), SYSTEM and TrustedInstaller. (os.stat's st_uid is always 0 on
Windows and says nothing.)

Writable. Linux: access(2) with W_OK. Windows: os.access only reads the read-only flag there,
which a folder under Program Files does not carry, so the system itself is asked: the folder
is opened for "add a file", which runs the real access check (the user's token as it is now,
elevated or not) and creates nothing.

Program version. Windows program files carry a version resource; its FileVersion text is the
answer. Linux program files state no version, so the answer there is always None and callers
read the version from wherever that program keeps it.

A path as text. Linux has one separator and compares names byte for byte. Windows takes
`\\` and `/` alike, ignores letter case, and starts a path at a drive (`C:\\x`) or a share
(`\\\\server\\share\\x`): there `\\x`, `/x` (the current drive's) and `C:x` depend on where the
process happens to stand. These functions read the text only; no file is touched, so links and
short names are not resolved (os.path.realpath first, where they matter):

  key(path)              `path` as this system compares paths: `.`, `..` and doubled separators
                         folded; on Windows also one separator and one letter case. Two
                         spellings the system takes for one path have one key.
  same(a, b)             whether the two spellings name one path (key(a) == key(b))
  names(path, token)     whether `token` names `path`: the same path, or its last components at
                         a separator (`sub/a.py` names `/repo/sub/a.py`, never `/repo/xsub/a.py`)
  absolute(path)         whether `path` names one place wherever the process stands: `/x` on
                         Linux; `C:\\x`, `C:/x` and a share on Windows. `~` is not expanded.
  unrooted(path)         `path` without the root it starts at (`/`, `\\`, `C:\\`, `C:`), or None
                         when it starts at none; `//a/b` is `a/b` on both systems
  below(path, root)      `path` relative to the directory `root` when it is `root` (".") or
                         lies below it, else None (also for a path on another drive)
  shown(path)            the ONE spelling IgorLM prints for a path in an answer: the path as it
                         is on Linux, and with forward slashes on Windows (`C:/dir/a.py`).
                         Windows and its programs take that spelling, Claude Code's Read tool
                         included, so an answer reads the same on both systems and a relative
                         path in it is the same text on both.

Stdlib only (ctypes on Windows). Nothing is written.
"""
import os

from igorlm.hostos import WINDOWS

if WINDOWS:
    import ctypes
    from ctypes import wintypes

    _adv = ctypes.WinDLL("advapi32", use_last_error=True)
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ver = ctypes.WinDLL("version", use_last_error=True)

    _SE_FILE_OBJECT = 1
    _OWNER_INFORMATION = 0x1             # OWNER_SECURITY_INFORMATION
    _FILE_ADD_FILE = 0x0002              # on a directory: create a file in it
    _SHARE_ALL = 0x1 | 0x2 | 0x4         # read | write | delete: never in anyone's way
    _OPEN_EXISTING = 3
    _BACKUP_SEMANTICS = 0x02000000       # FILE_FLAG_BACKUP_SEMANTICS: needed to open a directory
    _INVALID_HANDLE = wintypes.HANDLE(-1).value
    _ACCESS_DENIED = 5
    _NAME_MAX = 256
    # Administrators, SYSTEM, TrustedInstaller: well-known identities, the same on every Windows.
    _ADMINISTRATORS = frozenset({
        "S-1-5-32-544", "S-1-5-18",
        "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"})

    _adv.GetNamedSecurityInfoW.argtypes = (
        wintypes.LPCWSTR, ctypes.c_int, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
    _adv.GetNamedSecurityInfoW.restype = wintypes.DWORD
    _adv.ConvertSidToStringSidW.argtypes = (ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR))
    _adv.ConvertStringSidToSidW.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p))
    _adv.LookupAccountSidW.argtypes = (
        wintypes.LPCWSTR, ctypes.c_void_p, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
        wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(ctypes.c_int))
    _k32.LocalFree.argtypes = (ctypes.c_void_p,)
    _k32.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                 ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                 wintypes.HANDLE)
    _k32.CreateFileW.restype = wintypes.HANDLE
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _ver.GetFileVersionInfoSizeW.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD))
    _ver.GetFileVersionInfoSizeW.restype = wintypes.DWORD
    _ver.GetFileVersionInfoW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                         ctypes.c_void_p)
    _ver.VerQueryValueW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR,
                                    ctypes.POINTER(ctypes.c_void_p),
                                    ctypes.POINTER(wintypes.UINT))

    def owner(path):
        """The identity (a SID string) of `path`'s owner, or None."""
        sid, descriptor = ctypes.c_void_p(), ctypes.c_void_p()
        if _adv.GetNamedSecurityInfoW(str(path), _SE_FILE_OBJECT, _OWNER_INFORMATION,
                                      ctypes.byref(sid), None, None, None,
                                      ctypes.byref(descriptor)) != 0:
            return None
        try:
            text = wintypes.LPWSTR()
            if not sid or not _adv.ConvertSidToStringSidW(sid, ctypes.byref(text)):
                return None
            try:
                return text.value
            finally:
                _k32.LocalFree(text)
        finally:
            _k32.LocalFree(descriptor)

    def administrator(who):
        """Whether `who` is Administrators, SYSTEM or TrustedInstaller."""
        return who in _ADMINISTRATORS

    def owner_text(who):
        """The account `who` names ("BUILTIN\\Administrators"), or the identity itself when
        the system has no name for it."""
        sid = ctypes.c_void_p()
        if not isinstance(who, str) or not _adv.ConvertStringSidToSidW(who, ctypes.byref(sid)):
            return str(who)
        try:
            name = ctypes.create_unicode_buffer(_NAME_MAX)
            domain = ctypes.create_unicode_buffer(_NAME_MAX)
            n, d, use = wintypes.DWORD(_NAME_MAX), wintypes.DWORD(_NAME_MAX), ctypes.c_int()
            if not _adv.LookupAccountSidW(None, sid, name, ctypes.byref(n), domain,
                                          ctypes.byref(d), ctypes.byref(use)):
                return who
            return f"{domain.value}\\{name.value}" if domain.value else name.value
        finally:
            _k32.LocalFree(sid)

    def writable(path):
        """Whether this user may create a file in the directory `path`, or None."""
        if not os.path.isdir(path):
            return None
        handle = _k32.CreateFileW(str(path), _FILE_ADD_FILE, _SHARE_ALL, None, _OPEN_EXISTING,
                                  _BACKUP_SEMANTICS, None)
        if handle is None or handle == _INVALID_HANDLE:
            return False if ctypes.get_last_error() == _ACCESS_DENIED else None
        _k32.CloseHandle(handle)
        return True

    def _version_text(block, name):
        """One string of a version resource, in the first language it lists, or None."""
        value, length = ctypes.c_void_p(), wintypes.UINT()
        if not _ver.VerQueryValueW(block, "\\VarFileInfo\\Translation", ctypes.byref(value),
                                   ctypes.byref(length)) or length.value < 4:
            return None
        language, codepage = (ctypes.c_ushort * 2).from_address(value.value)
        key = f"\\StringFileInfo\\{language:04x}{codepage:04x}\\{name}"
        if not _ver.VerQueryValueW(block, key, ctypes.byref(value), ctypes.byref(length)) \
                or not length.value:
            return None
        return ctypes.wstring_at(value.value, length.value).rstrip("\0").strip() or None

    def program_version(path):
        """The FileVersion text of the program file `path` ("0.3.39"), or None."""
        unused = wintypes.DWORD()
        size = _ver.GetFileVersionInfoSizeW(str(path), ctypes.byref(unused))
        if not size:
            return None
        block = ctypes.create_string_buffer(size)
        if not _ver.GetFileVersionInfoW(str(path), 0, size, block):
            return None
        return _version_text(block, "FileVersion")
else:
    def owner(path):
        """The identity (the numeric uid) of `path`'s owner, or None."""
        try:
            return os.stat(path).st_uid
        except OSError:
            return None

    def administrator(who):
        """Whether `who` is root."""
        return who == 0 and not isinstance(who, bool)

    def owner_text(who):
        """The identity in words: "uid 1001"."""
        return f"uid {who}"

    def writable(path):
        """Whether this user may create a file in the directory `path`, or None."""
        if not os.path.isdir(path):
            return None
        return os.access(path, os.W_OK)

    def program_version(path):
        """None: a Linux program file states no version."""
        return None


# ---- a path as text -------------------------------------------------------------------------
_SEPS = os.sep + (os.altsep or "")


def key(path):
    """`path` as this system compares paths (see the module docstring). Text only."""
    return os.path.normcase(os.path.normpath(path))


def same(a, b):
    """Whether the spellings `a` and `b` name one path on this system."""
    return key(a) == key(b)


def names(path, token):
    """Whether `token` names `path`: the same path, or its last components at a separator."""
    path, token = key(path), key(token)
    return path == token or path.endswith(os.sep + token)


def absolute(path):
    """Whether `path` names one place wherever the process stands (and, on Windows, whatever
    its current drive is)."""
    drive, rest = os.path.splitdrive(path)
    return rest[:1] != "" and rest[0] in _SEPS and (bool(drive) or not WINDOWS)


def unrooted(path):
    """`path` without the root it starts at (leading separators, a drive letter, or both), or
    None when it starts at none: what is left can be looked for below any directory. Only
    the text is read, so `//a/b` is `a/b` on both systems (on Windows it could also name a
    share: its server and share names stay in what is left)."""
    drive, rest = os.path.splitdrive(path)
    if drive[1:2] != ":":                   # no drive letter: nothing, or a share's names
        drive, rest = "", path
    tail = rest.lstrip(_SEPS)
    return tail if drive or tail != rest else None


def below(path, root):
    """`path` relative to the directory `root` when it is `root` itself (".") or lies below
    it, else None. Never raises: a path on another drive is simply not below."""
    try:
        rel = os.path.relpath(path, root)
    except ValueError:
        return None
    return None if rel == os.pardir or rel.startswith(os.pardir + os.sep) else rel


if WINDOWS:
    def shown(path):
        """`path` as IgorLM prints it in an answer: with forward slashes."""
        return path.replace("\\", "/")
else:
    def shown(path):
        """`path` as IgorLM prints it in an answer: as it is."""
        return path
# ---- what the keeper lease needs (igorlm/keeper_lease.py) --------------------------------
#
#   open_nofollow(path)   a read-only, binary descriptor on the file that is AT `path`, never
#                         on what a link there points to, opened without waiting: a FIFO or a
#                         device at `path` opens at once (the caller refuses it by its type
#                         before reading). Raises OSError: FileNotFoundError when nothing is
#                         there, and an error naming the link when `path` is one.
#   opened_owner(fd)      the identity of the owner of the open file `fd`, or None: owner()
#                         for a file that is already open, so the answer is about the very
#                         file that will be read (a path can be swapped between two calls)
#   runtime_dir(me, env)  the directory, private to the user `me`, under which the keeper
#                         lease's `igorlm/` directory lives when nothing else is configured.
#                         IgorLM never creates it.
#
# Never through a link. Linux: O_NOFOLLOW (a symbolic link as the last part of the path is an
# error), with O_NONBLOCK (a FIFO without a writer does not block the open) and O_CLOEXEC.
# Windows: the path is opened with FILE_FLAG_OPEN_REPARSE_POINT, which opens a link itself
# and not its target, and the open is refused when what was opened is a reparse point: a
# symbolic link, a junction, a mount point, or any other (a cloud placeholder). Opening never
# waits there; a pipe or a device at the path is handed back like a FIFO on Linux. The file is
# opened sharing reading, writing and deleting, so while it is open another program can still
# write it, rename it away or delete it (measured). What Windows does not allow on any open
# file is renaming ANOTHER file over it: that fails with "access denied" until the descriptor
# is closed, so a caller holds it for one short read, and a writer that replaces the file
# tries again for a moment, as igorlm.hostos.files.replace does.
#
# The runtime directory. Linux: $XDG_RUNTIME_DIR's default, /run/user/<uid>, which the
# system creates at login with mode 0700 and keeps in memory: it is gone after a reboot.
# Windows has no such directory. IgorLM's state lives under the user profile there, so the
# answer is <profile>\.local\state, the parent of IgorLM's state directory: private by the
# profile's access list (the user, SYSTEM and administrators), and on disk, so a file in it
# is still there after a reboot.
import errno  # noqa: E402  (used by this appended part only)

if WINDOWS:
    import msvcrt

    _GENERIC_READ = 0x80000000
    _OPEN_REPARSE_POINT = 0x00200000     # FILE_FLAG_OPEN_REPARSE_POINT
    _ATTRIBUTE_REPARSE_POINT = 0x0400    # FILE_ATTRIBUTE_REPARSE_POINT
    _FILE_TYPE_DISK = 1

    class _FileInformation(ctypes.Structure):
        _fields_ = [("dwFileAttributes", wintypes.DWORD),
                    ("ftCreationTime", wintypes.FILETIME),
                    ("ftLastAccessTime", wintypes.FILETIME),
                    ("ftLastWriteTime", wintypes.FILETIME),
                    ("dwVolumeSerialNumber", wintypes.DWORD),
                    ("nFileSizeHigh", wintypes.DWORD), ("nFileSizeLow", wintypes.DWORD),
                    ("nNumberOfLinks", wintypes.DWORD),
                    ("nFileIndexHigh", wintypes.DWORD), ("nFileIndexLow", wintypes.DWORD)]

    _k32.GetFileType.argtypes = (wintypes.HANDLE,)
    _k32.GetFileType.restype = wintypes.DWORD
    _k32.GetFileInformationByHandle.argtypes = (wintypes.HANDLE,
                                                ctypes.POINTER(_FileInformation))
    _adv.GetSecurityInfo.argtypes = (
        wintypes.HANDLE, ctypes.c_int, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
    _adv.GetSecurityInfo.restype = wintypes.DWORD

    def open_nofollow(path):
        """A read-only binary descriptor on the file at `path` itself. Raises OSError."""
        handle = _k32.CreateFileW(str(path), _GENERIC_READ, _SHARE_ALL, None, _OPEN_EXISTING,
                                  _OPEN_REPARSE_POINT, None)
        if handle is None or handle == _INVALID_HANDLE:
            error = ctypes.WinError(ctypes.get_last_error())
            error.filename = str(path)
            raise error
        try:
            info = _FileInformation()
            if _k32.GetFileType(handle) == _FILE_TYPE_DISK and (
                    not _k32.GetFileInformationByHandle(handle, ctypes.byref(info))
                    or info.dwFileAttributes & _ATTRIBUTE_REPARSE_POINT):
                raise OSError(errno.ELOOP, "it is a link (a reparse point), and links are "
                                           "not followed", str(path))
            return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            _k32.CloseHandle(handle)
            raise

    def opened_owner(fd):
        """The identity (a SID string) of the owner of the open file `fd`, or None."""
        try:
            handle = msvcrt.get_osfhandle(fd)
        except OSError:
            return None
        sid, descriptor = ctypes.c_void_p(), ctypes.c_void_p()
        if _adv.GetSecurityInfo(handle, _SE_FILE_OBJECT, _OWNER_INFORMATION, ctypes.byref(sid),
                                None, None, None, ctypes.byref(descriptor)) != 0:
            return None
        try:
            text = wintypes.LPWSTR()
            if not sid or not _adv.ConvertSidToStringSidW(sid, ctypes.byref(text)):
                return None
            try:
                return text.value
            finally:
                _k32.LocalFree(text)
        finally:
            _k32.LocalFree(descriptor)

    def runtime_dir(me, env):
        """<the user profile>\\.local\\state. `env` is the environment to read the profile
        from (USERPROFILE); without it, this process's own home."""
        home = env.get("USERPROFILE") or os.path.expanduser("~")
        return os.path.join(home, ".local", "state")
else:
    def open_nofollow(path):
        """A read-only binary descriptor on the file at `path` itself. Raises OSError."""
        return os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)

    def opened_owner(fd):
        """The identity (the numeric uid) of the owner of the open file `fd`, or None."""
        try:
            return os.fstat(fd).st_uid
        except OSError:
            return None

    def runtime_dir(me, env):
        """/run/user/<uid>: where the system puts a user's runtime directory."""
        return f"/run/user/{me}"
