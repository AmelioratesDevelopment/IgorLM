r"""A Windows shell shortcut (`.lnk`) written and read through the shell's own IShellLink
object: the mechanism behind igorlm.hostos.launchers' app entry on Windows. Imported only
there, and only on Windows.

  write(path, program, arguments, description="", cwd="", icon="", show=SHOW_MINIMISED)
  read(path) -> {"path", "arguments", "description", "cwd", "icon", "show"}

Both raise OSError (with the HRESULT) when the shell refuses. COM is initialised for the
call and released again, so a caller with its own apartment keeps it. ctypes only: the
interfaces are called through their vtables, in the order shobjidl_core.h and objidl.h
declare them.
"""
import ctypes
from ctypes import wintypes

SHOW_NORMAL, SHOW_MINIMISED = 1, 7          # SW_SHOWNORMAL, SW_SHOWMINNOACTIVE
_CLSCTX_INPROC_SERVER = 1
_COINIT_APARTMENTTHREADED = 2
_RPC_E_CHANGED_MODE = -2147417850           # COM is already up in another mode: use it
_STGM_READ = 0
_MAX = 1024
_SLGP_RAWPATH = 4

# IUnknown: QueryInterface, AddRef, Release.   IShellLinkW and IPersistFile follow it.
_RELEASE = 2
_GET_PATH, _GET_DESCRIPTION, _SET_DESCRIPTION = 3, 6, 7
_GET_WORKDIR, _SET_WORKDIR, _GET_ARGUMENTS, _SET_ARGUMENTS = 8, 9, 10, 11
_GET_SHOW, _SET_SHOW, _GET_ICON, _SET_ICON, _SET_PATH = 14, 15, 16, 17, 20
_LOAD, _SAVE = 5, 6


class _GUID(ctypes.Structure):
    _fields_ = (("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD),
                ("d", ctypes.c_ubyte * 8))

    def __init__(self, text):
        super().__init__()
        ctypes.WinDLL("ole32").CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(self))


def _method(pointer, index, restype, *argtypes):
    """The method at `index` of the COM object `pointer`, as a callable bound to it."""
    vtable = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    proto = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    func = proto(vtable[index])
    return lambda *args: func(pointer, *args)


def _check(hresult, what):
    if hresult < 0:
        raise OSError(f"{what} failed (HRESULT {hresult & 0xFFFFFFFF:#010x})")


class _Link:
    """One IShellLinkW with its IPersistFile, inside an initialised COM apartment."""

    def __enter__(self):
        self._ole = ctypes.WinDLL("ole32")
        self._ole.CoInitializeEx.restype = ctypes.c_long
        self._ole.CoCreateInstance.restype = ctypes.c_long
        started = self._ole.CoInitializeEx(None, _COINIT_APARTMENTTHREADED)
        self._release_com = started >= 0
        if started < 0 and started != _RPC_E_CHANGED_MODE:
            raise OSError(f"COM could not be started (HRESULT {started & 0xFFFFFFFF:#010x})")
        self.link, self.file = ctypes.c_void_p(), ctypes.c_void_p()
        try:
            _check(self._ole.CoCreateInstance(
                ctypes.byref(_GUID("{00021401-0000-0000-C000-000000000046}")), None,
                _CLSCTX_INPROC_SERVER,
                ctypes.byref(_GUID("{000214F9-0000-0000-C000-000000000046}")),
                ctypes.byref(self.link)), "creating the shell link object")
            query = _method(self.link, 0, ctypes.c_long, ctypes.POINTER(_GUID),
                            ctypes.POINTER(ctypes.c_void_p))
            _check(query(ctypes.byref(_GUID("{0000010b-0000-0000-C000-000000000046}")),
                         ctypes.byref(self.file)), "asking the shell link for its file")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_exc):
        for pointer in (self.file, self.link):
            if pointer:
                _method(pointer, _RELEASE, ctypes.c_ulong)()
        if self._release_com:
            self._ole.CoUninitialize()

    def set(self, index, text, what):
        _check(_method(self.link, index, ctypes.c_long, ctypes.c_wchar_p)(text), what)

    def get(self, index):
        buf = ctypes.create_unicode_buffer(_MAX)
        _check(_method(self.link, index, ctypes.c_long, ctypes.c_wchar_p, ctypes.c_int)(
            buf, _MAX), "reading the shortcut")
        return buf.value


def write(path, program, arguments="", description="", cwd="", icon="", show=SHOW_MINIMISED):
    """Write the shortcut `path`: it starts `program` with the argument text `arguments` in
    the folder `cwd`, in the window state `show`, with `description` as its tooltip and the
    `.ico` file `icon` (none: the program's own). An existing shortcut is replaced."""
    with _Link() as link:
        link.set(_SET_PATH, program, "naming the shortcut's program")
        link.set(_SET_ARGUMENTS, arguments, "naming the shortcut's arguments")
        if description:
            link.set(_SET_DESCRIPTION, description[:259], "describing the shortcut")
        if cwd:
            link.set(_SET_WORKDIR, cwd, "naming the shortcut's folder")
        if icon:
            _check(_method(link.link, _SET_ICON, ctypes.c_long, ctypes.c_wchar_p,
                           ctypes.c_int)(icon, 0), "naming the shortcut's icon")
        _check(_method(link.link, _SET_SHOW, ctypes.c_long, ctypes.c_int)(show),
               "setting the shortcut's window state")
        _check(_method(link.file, _SAVE, ctypes.c_long, ctypes.c_wchar_p, wintypes.BOOL)(
            path, True), f"saving {path}")


def read(path):
    """The shortcut at `path` as {"path", "arguments", "description", "cwd", "icon",
    "show"}. OSError when it is not there or not a shortcut."""
    with _Link() as link:
        _check(_method(link.file, _LOAD, ctypes.c_long, ctypes.c_wchar_p, wintypes.DWORD)(
            path, _STGM_READ), f"reading {path}")
        program = ctypes.create_unicode_buffer(_MAX)
        _check(_method(link.link, _GET_PATH, ctypes.c_long, ctypes.c_wchar_p, ctypes.c_int,
                       ctypes.c_void_p, wintypes.DWORD)(program, _MAX, None, _SLGP_RAWPATH),
               "reading the shortcut's program")
        icon, index = ctypes.create_unicode_buffer(_MAX), ctypes.c_int()
        _check(_method(link.link, _GET_ICON, ctypes.c_long, ctypes.c_wchar_p, ctypes.c_int,
                       ctypes.POINTER(ctypes.c_int))(icon, _MAX, ctypes.byref(index)),
               "reading the shortcut's icon")
        show = ctypes.c_int()
        _check(_method(link.link, _GET_SHOW, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(
            ctypes.byref(show)), "reading the shortcut's window state")
        return {"path": program.value, "arguments": link.get(_GET_ARGUMENTS),
                "description": link.get(_GET_DESCRIPTION), "cwd": link.get(_GET_WORKDIR),
                "icon": icon.value, "show": show.value}
