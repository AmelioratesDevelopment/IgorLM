"""A name for a directory that lives somewhere else: a symbolic link on Linux, a directory
junction on Windows.

  directory(target, link)   make `link` name the existing directory `target`
  point(target, link)       make `link` name the directory `target` whether or not `link`
                            already names another: the switch of a link that is in use. A
                            plain file of that name is replaced; a real directory is refused
  is_link(path)             whether `path` is itself such a name (not what it names)
  remove(path)              remove the name, never what it names; whether one was removed

The contract every caller relies on, on both systems:

  * a program that opens `<link>/sub/file` reads `<target>/sub/file`, and os.path.realpath of
    anything under the link is the path under the target;
  * making one needs no rights beyond writing in the link's folder;
  * removing the link leaves the target and everything in it untouched. remove() only ever
    removes a link: a real directory or file at `path` is left alone and reads as False.

Linux: os.symlink. Windows has symbolic links too, but creating one needs a privilege an
ordinary account lacks (or Developer Mode), so the link is a directory junction: no privilege,
absolute target, directories on this machine's own volumes only, which is all IgorLM links.
shutil.rmtree does not enter either kind (it removes the link), but a caller that deletes a
tree holding a link to something precious calls remove() on the link first, so no tool's
idea of a junction stands between a clean-up and the user's files.

Switching a link that is in use (point). A program may open `<link>/sub/file` at any moment,
so the link must name the old directory or the new one at every instant, never nothing, and
a crash must leave it naming one of the two. Files already open through the old target stay
open and are not touched: nothing under either target is renamed or replaced, so a running
program (a python.exe that Windows will not let anyone replace) is never in the way.

  Linux    a new symbolic link is made beside the link, as `<link>.new`, and renamed over it
           (rename(2) replaces a link in one step).
  Windows  a junction cannot be renamed over another: the rename is refused while the old
           name exists, and removing the old name first leaves a moment with no link (measured
           here: a reader missed it in 3 of 4 looks while links were switched that way). The
           junction's target is therefore rewritten where it stands, by one
           FSCTL_SET_REPARSE_POINT call on the junction itself (measured here: 1000 switches,
           no look missed, 0.2 ms each; a file open below the link, or a process whose
           working directory is the link, does not block it). A link that does not exist yet
           is made as `<link>.new` and renamed into place.

On both systems a crash can leave `<link>.new` behind, itself a link to `target`, beside a
link that names the old or the new directory. The next point() of that link removes it; a
caller that wants it gone before then removes it itself (igorlm/release/layout.py repair()). `relative=True` asks for a link that
still holds after the folder containing both the link and its target is moved: a symbolic
link then stores the target's path relative to its own folder. A junction can only store an
absolute path, so on Windows a moved folder needs its link pointed again (MOVABLE says
which this system is).

Stdlib only.
"""
import os
import stat
import time

from igorlm.hostos import WINDOWS

NEW_SUFFIX = ".new"             # point()'s scratch name beside the link
# Whether a link made with relative=True still holds after the folder containing the link and
# its target is moved or renamed.
MOVABLE = not WINDOWS
RETARGET_WAIT_S = 2.0           # how long point() waits for a program holding the junction open
RETARGET_POLL_S = 0.02

if WINDOWS:
    import _winapi

    _GENERIC_WRITE = 0x40000000
    _SHARE_ALL = 0x0001 | 0x0002 | 0x0004            # read | write | delete
    _OPEN_EXISTING = 3
    _FILE_FLAG_BACKUP_SEMANTICS = 0x02000000         # needed to open a directory
    _FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000       # the junction itself, not its target
    _FSCTL_SET_REPARSE_POINT = 0x000900A4
    _NT_PREFIX = "\\??\\"                             # what a junction's target starts with
    _kernel32 = None

    def _kernel():
        """kernel32 with the three calls _retarget() makes, loaded at the first switch: this
        module is imported by every hook (through igorlm/release/layout.py), and a hook
        switches nothing, so it does not pay for ctypes."""
        global _kernel32
        if _kernel32 is None:
            import ctypes
            from ctypes import wintypes
            dll = ctypes.WinDLL("kernel32", use_last_error=True)
            dll.CreateFileW.restype = wintypes.HANDLE
            dll.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                        wintypes.HANDLE)
            dll.DeviceIoControl.restype = wintypes.BOOL
            dll.DeviceIoControl.argtypes = (wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p,
                                            wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                            ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p)
            dll.CloseHandle.argtypes = (wintypes.HANDLE,)
            _kernel32 = dll
        return _kernel32

    def _junction_data(target):
        """The REPARSE_DATA_BUFFER of a junction to the absolute path `target`: the tag, the
        data length, then the mount point's two names (the one the system follows, with the
        NT prefix, and the one it shows) as offsets and lengths into UTF-16 text."""
        import struct
        if target.startswith("\\\\?\\"):
            target = target[4:]
        followed = (_NT_PREFIX + target).encode("utf-16-le")
        shown = target.encode("utf-16-le")
        names = followed + b"\0\0" + shown + b"\0\0"
        data = struct.pack("<HHHH", 0, len(followed), len(followed) + 2, len(shown)) + names
        return struct.pack("<LHH", stat.IO_REPARSE_TAG_MOUNT_POINT, len(data), 0) + data

    def _retarget(link, target):
        """Rewrite the junction `link` to name `target`, in place. Raises OSError."""
        import ctypes
        from ctypes import wintypes
        kernel32, data = _kernel(), _junction_data(target)
        handle = kernel32.CreateFileW(
            link, _GENERIC_WRITE, _SHARE_ALL, None, _OPEN_EXISTING,
            _FILE_FLAG_BACKUP_SEMANTICS | _FILE_FLAG_OPEN_REPARSE_POINT, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            done = wintypes.DWORD()
            if not kernel32.DeviceIoControl(handle, _FSCTL_SET_REPARSE_POINT, data, len(data),
                                            None, 0, ctypes.byref(done), None):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            kernel32.CloseHandle(handle)

    def _is_junction(path):
        try:
            st = os.lstat(path)
        except OSError:
            return False
        return bool(st.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT) \
            and st.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT

    def directory(target, link):
        """Make `link` a junction to the directory `target`. Raises OSError (FileExistsError
        when `link` exists, NotADirectoryError when `target` is no directory)."""
        target = os.path.abspath(target)
        if not os.path.isdir(target):
            raise NotADirectoryError(f"{target} is not a directory")
        _winapi.CreateJunction(target, link)

    def point(target, link, relative=False):
        """Make `link` name the directory `target`, in one step for every reader (module
        docstring). `relative` changes nothing here: a junction's target is absolute.
        Raises OSError (NotADirectoryError when `target` is no directory; a real directory
        where the link goes is left alone)."""
        if not os.path.isdir(target):
            raise NotADirectoryError(f"{os.path.abspath(target)} is not a directory")
        # The directory's own full name, not the caller's spelling of it: a junction keeps
        # the text it is given, and a short name in it (PROGRA~1; a hosted runner's temp
        # folder is spelled that way) stops naming the directory when short names go.
        target = os.path.realpath(target)
        if _is_junction(link):
            remove(link + NEW_SUFFIX)          # what an earlier, interrupted call may have left
            deadline = time.monotonic() + RETARGET_WAIT_S
            while True:
                try:
                    _retarget(link, target)
                    return
                except PermissionError:        # another program holds the junction itself open
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(RETARGET_POLL_S)
        if os.path.isdir(link) and not os.path.islink(link):
            raise IsADirectoryError(f"{link} is a directory, not a link")
        scratch = link + NEW_SUFFIX
        remove(scratch)
        _winapi.CreateJunction(target, scratch)
        # What else may stand there is no junction and no directory: a plain file, or a
        # symbolic link somebody made by hand. Nothing can be renamed over it here, so it
        # goes first; no reader was resolving a directory through a plain file.
        if not remove(link) and os.path.lexists(link):
            os.unlink(link)
        os.rename(scratch, link)

    def is_link(path):
        """Whether `path` is a junction or a symbolic link."""
        return os.path.islink(path) or _is_junction(path)

    def remove(path):
        """Remove the link at `path` (not its target). False when `path` is no link."""
        if os.path.islink(path):
            try:
                os.unlink(path)
            except OSError:
                os.rmdir(path)                 # a symbolic link to a directory
            return True
        if _is_junction(path):
            os.rmdir(path)                     # removes the junction; never enters it
            return True
        return False
else:
    def directory(target, link):
        """Make `link` a symbolic link to the directory `target`. Raises OSError
        (FileExistsError when `link` exists, NotADirectoryError when `target` is no
        directory)."""
        if not os.path.isdir(target):
            raise NotADirectoryError(f"{target} is not a directory")
        os.symlink(target, link, target_is_directory=True)

    def point(target, link, relative=False):
        """Make `link` name the directory `target`, in one step for every reader (module
        docstring). `relative`: store the target's path relative to the link's folder.
        Raises OSError (NotADirectoryError when `target` is no directory; a real directory
        where the link goes is left alone)."""
        if not os.path.isdir(target):
            raise NotADirectoryError(f"{target} is not a directory")
        target = os.path.abspath(target)
        if relative:
            target = os.path.relpath(target, os.path.dirname(os.path.abspath(link)))
        scratch = link + NEW_SUFFIX
        remove(scratch)
        os.symlink(target, scratch, target_is_directory=True)
        os.replace(scratch, link)

    def is_link(path):
        """Whether `path` is a symbolic link."""
        return os.path.islink(path)

    def remove(path):
        """Remove the link at `path` (not its target). False when `path` is no link."""
        if not os.path.islink(path):
            return False
        os.unlink(path)
        return True
