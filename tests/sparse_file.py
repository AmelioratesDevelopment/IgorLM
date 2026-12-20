"""A file of a given size that stores none of it: the stand-in for a pinned model file.

Suites that judge "is the approved model's file on disk at its pinned size" need a 13 GB file
and must never write one. make(path, size) creates a file whose size is `size` and whose
content reads as zeros, without storing the zeros, on Linux and on Windows:

  Linux    truncate() past the end leaves a hole: nothing is written.
  Windows  truncate() there WRITES the zeros (the C runtime extends a file by writing; measured
           2 s and 1 GiB of disk per GiB, and a suite that stages three such files took
           minutes and left 37 GB behind). So the file is first marked sparse, then its end
           is set where the size says: half a millisecond and no disk for 14 GiB.

A test helper, not product code: IgorLM never creates such a file. Stdlib only (ctypes on
Windows).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from igorlm.hostos import WINDOWS  # noqa: E402

if WINDOWS:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _SET_SPARSE = 0x000900C4                 # FSCTL_SET_SPARSE
    _k32.DeviceIoControl.argtypes = (
        wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p)
    _k32.SetEndOfFile.argtypes = (wintypes.HANDLE,)

    def _extend(f, size):
        handle = msvcrt.get_osfhandle(f.fileno())
        done = wintypes.DWORD()
        if not _k32.DeviceIoControl(handle, _SET_SPARSE, None, 0, None, 0,
                                    ctypes.byref(done), None):
            f.truncate(size)                 # a file system without sparse files: write them
            return
        f.seek(size)
        if not _k32.SetEndOfFile(handle):
            raise ctypes.WinError(ctypes.get_last_error())
else:
    def _extend(f, size):
        f.truncate(size)


def make(path, size):
    """Create (or replace) `path` as a file of `size` bytes that stores none of them.
    Returns `path`."""
    with open(path, "wb") as f:
        if size:
            _extend(f, size)
    return path
