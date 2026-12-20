"""Facts about processes, and ending them: what /proc and signals give IgorLM on Linux, with
the same answers from the Windows API.

Facts (each is None, or empty, when the process is gone or may not be read: never a guess):

  me()                 this user's identity, to compare with owner()
  owner(pid)           the identity of the user `pid` runs as
  alive(pid)           whether `pid` names a process that has not exited
  exe(pid)             the absolute path of the program `pid` runs
  cmdline(pid)         its argument list
  parent(pid)          its parent's pid
  started(pid)         when it started: an opaque value that is equal for the same process and
                       differs for another process that later got the same pid
  pids()               every pid on the machine
  children(pid)        the pids whose parent is `pid`
  memory()             Memory(total, available, swap_free), in bytes

Ending processes:

  terminate(pid)       ask `pid` to stop (SIGTERM | TerminateProcess: Windows has no polite
                       signal for a process without a window, so there it is immediate)
  kill(pid)            stop `pid` now (SIGKILL | TerminateProcess)
  group_kwargs()       Popen keyword arguments that make the child the head of its own group
  kill_group(proc)     stop a Popen started with group_kwargs(), and everything it started

Identity. `me()` and `owner()` return a value to compare with ==, nothing else: a numeric uid
on Linux, a SID string on Windows. `exe()` paths compare through same_exe(), which resolves
links and, on Windows, ignores case.

Stdlib only (ctypes on Windows; no pywin32, no psutil): the gates and `igorlmctl` import it.
"""
import collections
import os
import signal
import subprocess

from igorlm.hostos import WINDOWS

Memory = collections.namedtuple("Memory", "total available swap_free")
KILLED_EXIT = 137            # the exit code kill() gives a process on Windows (128 + SIGKILL)
DELETED = " (deleted)"       # Linux marks the exe link of a program replaced on disk


def valid_pid(pid):
    """True for a positive int (a bool is not a pid)."""
    return isinstance(pid, int) and not isinstance(pid, bool) and pid > 0


def same_exe(a, b):
    """Whether two executable paths name the same program file: links resolved, and compared
    as this system compares file names (case ignored on Windows)."""
    if not a or not b:
        return False
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def stat_parent(stat_text):
    """The parent pid in a Linux /proc/<pid>/stat line, or None. The process name (field 2)
    may hold spaces and brackets, so the fields are counted from the LAST ')'. Pure."""
    try:
        return int(stat_text.rsplit(")", 1)[1].split()[1]) or None
    except (IndexError, ValueError, AttributeError):
        return None


def stat_started(stat_text):
    """The start time (clock ticks since boot, field 22) in a Linux /proc/<pid>/stat line, or
    None. Pure."""
    try:
        return int(stat_text.rsplit(")", 1)[1].split()[19])
    except (IndexError, ValueError, AttributeError):
        return None


if WINDOWS:
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _adv = ctypes.WinDLL("advapi32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")
    _shell = ctypes.WinDLL("shell32", use_last_error=True)

    _QUERY_LIMITED = 0x1000              # PROCESS_QUERY_LIMITED_INFORMATION
    _TERMINATE = 0x0001                  # PROCESS_TERMINATE
    _SYNCHRONIZE = 0x00100000
    _STILL_ACTIVE = 259
    _TOKEN_QUERY = 0x0008
    _TOKEN_USER = 1                      # TokenUser
    _SNAP_PROCESS = 0x00000002           # TH32CS_SNAPPROCESS
    _INVALID_HANDLE = wintypes.HANDLE(-1).value
    _CMDLINE_CLASS = 60                  # ProcessCommandLineInformation (Windows 8.1 and later)
    _WAIT_TIMEOUT = 0x102

    class _ProcessEntry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_void_p),
                    ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", wintypes.LONG), ("dwFlags", wintypes.DWORD),
                    ("szExeFile", wintypes.WCHAR * 260)]

    class _MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    class _UnicodeString(ctypes.Structure):
        _fields_ = [("Length", wintypes.USHORT), ("MaximumLength", wintypes.USHORT),
                    ("Buffer", ctypes.c_void_p)]

    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _k32.GetCurrentProcess.restype = wintypes.HANDLE
    _k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    _k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    _k32.WaitForSingleObject.restype = wintypes.DWORD
    _k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _k32.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD,
                                                wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD))
    _k32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
    _k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _k32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    _k32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ProcessEntry))
    _k32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ProcessEntry))
    _k32.GlobalMemoryStatusEx.argtypes = (ctypes.POINTER(_MemoryStatus),)
    _k32.LocalFree.argtypes = (ctypes.c_void_p,)
    _adv.OpenProcessToken.argtypes = (wintypes.HANDLE, wintypes.DWORD,
                                      ctypes.POINTER(wintypes.HANDLE))
    _adv.GetTokenInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                         wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
    _adv.ConvertSidToStringSidW.argtypes = (ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR))
    _ntdll.NtQueryInformationProcess.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                 wintypes.ULONG, ctypes.POINTER(wintypes.ULONG))
    _ntdll.NtQueryInformationProcess.restype = ctypes.c_long
    _shell.CommandLineToArgvW.restype = ctypes.POINTER(wintypes.LPWSTR)
    _shell.CommandLineToArgvW.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int))

    class _Handle:
        """A process handle opened with `access`, closed on exit; None when it cannot be
        opened (no such process, or not ours to open)."""

        def __init__(self, pid, access=_QUERY_LIMITED | _SYNCHRONIZE):
            self.pid, self.access, self.handle = pid, access, None

        def __enter__(self):
            if valid_pid(self.pid):
                self.handle = _k32.OpenProcess(self.access, False, self.pid) or None
            return self.handle

        def __exit__(self, *exc):
            if self.handle:
                _k32.CloseHandle(self.handle)
            return False

    def _running(handle):
        """Whether the process behind an open handle has not exited. A handle keeps an exited
        process's pid reserved, so "it opened" alone does not mean alive."""
        return _k32.WaitForSingleObject(handle, 0) == _WAIT_TIMEOUT

    def _token_sid(process_handle):
        token = wintypes.HANDLE()
        if not _adv.OpenProcessToken(process_handle, _TOKEN_QUERY, ctypes.byref(token)):
            return None
        try:
            size = wintypes.DWORD()
            _adv.GetTokenInformation(token, _TOKEN_USER, None, 0, ctypes.byref(size))
            buf = ctypes.create_string_buffer(size.value)
            if not _adv.GetTokenInformation(token, _TOKEN_USER, buf, size, ctypes.byref(size)):
                return None
            sid = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]     # TOKEN_USER.User.Sid
            text = wintypes.LPWSTR()
            if not _adv.ConvertSidToStringSidW(sid, ctypes.byref(text)):
                return None
            try:
                return text.value
            finally:
                _k32.LocalFree(text)
        finally:
            _k32.CloseHandle(token)

    def me():
        """This user's identity (a SID string)."""
        return _token_sid(_k32.GetCurrentProcess())

    def owner(pid):
        """The identity of the user `pid` runs as, or None."""
        with _Handle(pid) as h:
            return _token_sid(h) if h and _running(h) else None

    def alive(pid):
        """Whether `pid` names a process that has not exited. A process this user may not
        open at all (a protected system process) still counts as alive."""
        if not valid_pid(pid):
            return False
        with _Handle(pid) as h:
            if h:
                return _running(h)
        return ctypes.get_last_error() == 5 and pid in _snapshot()       # ERROR_ACCESS_DENIED

    def exe(pid):
        """The absolute path of the program `pid` runs, or None."""
        with _Handle(pid) as h:
            if not h or not _running(h):
                return None
            size = wintypes.DWORD(32768)
            buf = ctypes.create_unicode_buffer(size.value)
            if not _k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                return None
            return buf.value or None

    def cmdline(pid):
        """The argument list of `pid`, or None."""
        with _Handle(pid) as h:
            if not h or not _running(h):
                return None
            need = wintypes.ULONG()
            _ntdll.NtQueryInformationProcess(h, _CMDLINE_CLASS, None, 0, ctypes.byref(need))
            if not need.value:
                return None
            buf = ctypes.create_string_buffer(need.value)
            if _ntdll.NtQueryInformationProcess(h, _CMDLINE_CLASS, buf, need,
                                                ctypes.byref(need)) != 0:
                return None
            ustr = _UnicodeString.from_buffer(buf)
            text = ctypes.wstring_at(ustr.Buffer, ustr.Length // 2) if ustr.Buffer else ""
        return _split(text)

    def _split(text):
        """A Windows command line as its arguments (the system's own rules)."""
        if not text.strip():
            return []
        count = ctypes.c_int()
        argv = _shell.CommandLineToArgvW(text, ctypes.byref(count))
        if not argv:
            return None
        try:
            return [argv[i] for i in range(count.value)]
        finally:
            _k32.LocalFree(argv)

    def _snapshot():
        """{pid: parent pid} of every process."""
        snap = _k32.CreateToolhelp32Snapshot(_SNAP_PROCESS, 0)
        if not snap or snap == _INVALID_HANDLE:
            return {}
        try:
            entry = _ProcessEntry()
            entry.dwSize = ctypes.sizeof(_ProcessEntry)
            found = {}
            more = _k32.Process32FirstW(snap, ctypes.byref(entry))
            while more:
                if entry.th32ProcessID:
                    found[entry.th32ProcessID] = entry.th32ParentProcessID
                more = _k32.Process32NextW(snap, ctypes.byref(entry))
            return found
        finally:
            _k32.CloseHandle(snap)

    def pids():
        """Every pid on the machine, sorted."""
        return sorted(_snapshot())

    def started(pid):
        """When `pid` started (100 ns ticks since 1601), or None."""
        with _Handle(pid) as h:
            if not h or not _running(h):
                return None
            times = [wintypes.FILETIME() for _ in range(4)]
            if not _k32.GetProcessTimes(h, *[ctypes.byref(t) for t in times]):
                return None
            return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime

    def parent(pid):
        """The parent's pid, or None. Windows keeps the number even after the parent has
        exited and the number was given to another process, so a parent that started after
        its child is not that child's parent and reads as None."""
        ppid = _snapshot().get(pid) if valid_pid(pid) else None
        if not ppid:
            return None
        born, parent_born = started(pid), started(ppid)
        if born is not None and parent_born is not None and parent_born > born:
            return None
        return ppid

    def parents():
        """{pid: parent pid} of every process, from one snapshot. A link to a parent that
        started after its child (a reused number, see parent()) is left out; a link that
        cannot be checked, because one side may not be read, is kept."""
        snap, born, table = _snapshot(), {}, {}

        def when(pid):
            if pid not in born:
                born[pid] = started(pid)
            return born[pid]

        for pid, ppid in snap.items():
            if not ppid or ppid not in snap:
                continue
            child, par = when(pid), when(ppid)
            if child is None or par is None or par <= child:
                table[pid] = ppid
        return table

    def children(pid):
        """The pids whose parent is `pid` (see parent() for a reused number)."""
        snap = _snapshot()
        return sorted(p for p, pp in snap.items() if pp == pid and parent(p) == pid)

    def memory():
        """Memory(total, available, swap_free) in bytes, or None. `swap_free` is the commit
        room left beyond physical memory (the page file's share)."""
        st = _MemoryStatus()
        st.dwLength = ctypes.sizeof(_MemoryStatus)
        if not _k32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        return Memory(st.ullTotalPhys, st.ullAvailPhys,
                      max(0, st.ullAvailPageFile - st.ullAvailPhys))

    def _end(pid):
        with _Handle(pid, _TERMINATE | _SYNCHRONIZE) as h:
            if not h and ctypes.get_last_error() == 5 and pid in _snapshot():
                raise PermissionError(f"process {pid} is not this user's to stop")
            if not h or not _running(h):
                raise ProcessLookupError(f"no process {pid}")
            if not _k32.TerminateProcess(h, KILLED_EXIT):
                raise PermissionError(f"could not stop process {pid}")

    def terminate(pid):
        """Stop `pid`. Raises ProcessLookupError when it is gone, PermissionError when it is
        not this user's to stop."""
        _end(pid)

    def kill(pid):
        """Stop `pid` now. Raises as terminate() does."""
        _end(pid)

    def group_kwargs():
        """Popen keyword arguments that make the child the head of its own process group."""
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}

    def _descendants(pid):
        found, todo = [], [pid]
        while todo:
            for child in children(todo.pop()):
                if child not in found:
                    found.append(child)
                    todo.append(child)
        return found

    def kill_group(proc):
        """Stop a Popen started with group_kwargs() and every process it started. The
        descendants are listed before the head is stopped, while the parent links exist."""
        for pid in [*reversed(_descendants(proc.pid)), proc.pid]:
            try:
                _end(pid)
            except OSError:
                pass
else:
    def me():
        """This user's identity (the numeric uid)."""
        return os.getuid()

    def owner(pid):
        """The identity of the user `pid` runs as, or None."""
        if not valid_pid(pid):
            return None
        try:
            return os.stat(f"/proc/{pid}").st_uid
        except OSError:
            return None

    def alive(pid):
        """Whether `pid` names a process that has not exited."""
        return valid_pid(pid) and os.path.exists(f"/proc/{pid}")

    def exe(pid):
        """The absolute path of the program `pid` runs, or None. A program replaced on disk
        since it started reads as its old path with DELETED appended, as the kernel says."""
        if not valid_pid(pid):
            return None
        try:
            return os.readlink(f"/proc/{pid}/exe")
        except OSError:
            return None

    def cmdline(pid):
        """The argument list of `pid`, or None."""
        if not valid_pid(pid):
            return None
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read()
        except OSError:
            return None
        parts = raw.split(b"\0")
        if parts and parts[-1] == b"":
            parts.pop()
        return [p.decode("utf-8", "surrogateescape") for p in parts]

    def _stat(pid):
        """The text of /proc/<pid>/stat, or None."""
        if not valid_pid(pid):
            return None
        try:
            with open(f"/proc/{pid}/stat") as f:
                return f.read()
        except OSError:
            return None

    def pids():
        """Every pid on the machine, sorted."""
        try:
            return sorted(int(n) for n in os.listdir("/proc") if n.isdigit())
        except OSError:
            return []

    def started(pid):
        """When `pid` started (clock ticks since boot, field 22 of its stat line), or None."""
        return stat_started(_stat(pid))

    def parent(pid):
        """The parent's pid, or None."""
        return stat_parent(_stat(pid))

    def parents():
        """{pid: parent pid} of every process that has a parent."""
        table = {}
        for pid in pids():
            ppid = parent(pid)
            if ppid:
                table[pid] = ppid
        return table

    def children(pid):
        """The pids whose parent is `pid`."""
        return sorted(p for p, pp in parents().items() if pp == pid)

    def memory():
        """Memory(total, available, swap_free) in bytes from /proc/meminfo, or None."""
        try:
            with open("/proc/meminfo") as f:
                rows = dict(line.split(":", 1) for line in f if ":" in line)
            kb = {k: int(v.split()[0]) for k, v in rows.items() if v.split()[:1]}
            return Memory(kb["MemTotal"] * 1024, kb["MemAvailable"] * 1024,
                          kb.get("SwapFree", 0) * 1024)
        except (OSError, KeyError, ValueError):
            return None

    def terminate(pid):
        """Ask `pid` to stop (SIGTERM). Raises ProcessLookupError when it is gone,
        PermissionError when it is not this user's to stop."""
        os.kill(pid, signal.SIGTERM)

    def kill(pid):
        """Stop `pid` now (SIGKILL). Raises as terminate() does."""
        os.kill(pid, signal.SIGKILL)

    def group_kwargs():
        """Popen keyword arguments that make the child the head of its own process group."""
        return {"start_new_session": True}

    def kill_group(proc):
        """Stop a Popen started with group_kwargs() and every process in its group."""
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass


# ---- what the daemon's own internals need (igorlm/server.py) -----------------------------
#
#   killed(returncode)       whether a Popen return code is that of a process this module
#                            stopped with kill(), kill_group() or stop_tree()
#   died_of(returncode)      the name of what ended a process abnormally ("SIGABRT" |
#                            "STATUS_DLL_NOT_FOUND"), "" for an ordinary exit code
#   running_since(pid)       started(pid) while `pid` still runs; None once it has exited,
#                            also before its parent has collected it (a Linux zombie)
#   environ(pid)             its environment, {name: value}, or None
#   orphaned(pid)            whether the process that started `pid` has exited
#   lock_holders(path)       the pids holding a whole-file lock (empty when not known)
#   meminfo()                the host's memory as a /proc/meminfo text, or None
#   end_group(pid, now)      stop `pid` together with the process group it leads
#   start_tree(argv, **kw)   subprocess.Popen whose whole tree stop_tree() can end
#   stop_tree(proc)          stop a start_tree() process and everything it started
#   detached_kwargs()        Popen keyword arguments for a child that outlives this process
#   ABORTED_EXIT             the return code of a program that called abort()
#   LOCK_HOLDERS_KNOWN       whether lock_holders() can know a holder on this system
import weakref  # noqa: E402  (used by this appended part only)

_trees = {}                  # Windows: id(Popen) -> its Job Object; see start_tree()


def killed(returncode):
    """Whether `returncode` (Popen.returncode) is the one a process gets when this module
    stops it at once: kill(), kill_group() or stop_tree(). Minus SIGKILL on Linux,
    KILLED_EXIT on Windows. Popen.kill() itself leaves exit code 1 on Windows, which is
    also an ordinary exit code, so a caller that must tell a kill from an exit stops the
    process through this module."""
    if WINDOWS:
        return returncode == KILLED_EXIT
    return returncode == -signal.SIGKILL


if WINDOWS:
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)

    _VM_READ = 0x0010                    # PROCESS_VM_READ
    _SET_QUOTA = 0x0100                  # PROCESS_SET_QUOTA (to put a process in a job)
    _SUSPEND_RESUME = 0x0800             # PROCESS_SUSPEND_RESUME
    _CREATE_SUSPENDED = 0x00000004
    _BASIC_INFO_CLASS = 0                # ProcessBasicInformation
    _ENV_MAX = 4 * 1024 * 1024           # bytes of an environment block read at most
    _WIDE = ctypes.sizeof(ctypes.c_void_p) == 8
    # Offsets inside the PEB and RTL_USER_PROCESS_PARAMETERS of a process of this Python's
    # own word size (unchanged from Windows Vista to 11): where the parameters pointer, the
    # environment pointer and the environment's size in bytes are.
    _PEB_PARAMS, _PARAMS_ENV, _PARAMS_ENV_SIZE = (0x20, 0x80, 0x3F0) if _WIDE \
        else (0x10, 0x48, 0x290)
    # What ends a Windows program abnormally: the NTSTATUS the system gives as exit code.
    _STATUS_NAMES = {
        0xC0000005: "STATUS_ACCESS_VIOLATION", 0xC0000006: "STATUS_IN_PAGE_ERROR",
        0xC0000017: "STATUS_NO_MEMORY", 0xC000001D: "STATUS_ILLEGAL_INSTRUCTION",
        0xC0000094: "STATUS_INTEGER_DIVIDE_BY_ZERO", 0xC00000FD: "STATUS_STACK_OVERFLOW",
        0xC0000135: "STATUS_DLL_NOT_FOUND", 0xC0000139: "STATUS_ENTRYPOINT_NOT_FOUND",
        0xC000013A: "STATUS_CONTROL_C_EXIT", 0xC0000142: "STATUS_DLL_INIT_FAILED",
        0xC0000374: "STATUS_HEAP_CORRUPTION", 0xC0000409: "STATUS_STACK_BUFFER_OVERRUN",
        0xC0000420: "STATUS_ASSERTION_FAILURE"}

    class _BasicInfo(ctypes.Structure):
        _fields_ = [("ExitStatus", ctypes.c_void_p), ("PebBaseAddress", ctypes.c_void_p),
                    ("AffinityMask", ctypes.c_void_p), ("BasePriority", ctypes.c_void_p),
                    ("UniqueProcessId", ctypes.c_void_p),
                    ("InheritedFromUniqueProcessId", ctypes.c_void_p)]

    class _PageFile(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("Reserved", wintypes.DWORD),
                    ("TotalSize", ctypes.c_size_t), ("TotalInUse", ctypes.c_size_t),
                    ("PeakUsage", ctypes.c_size_t)]

    class _SystemInfo(ctypes.Structure):
        _fields_ = [("wProcessorArchitecture", wintypes.WORD), ("wReserved", wintypes.WORD),
                    ("dwPageSize", wintypes.DWORD), ("lpMinimumApplicationAddress",
                                                     ctypes.c_void_p),
                    ("lpMaximumApplicationAddress", ctypes.c_void_p),
                    ("dwActiveProcessorMask", ctypes.c_void_p),
                    ("dwNumberOfProcessors", wintypes.DWORD),
                    ("dwProcessorType", wintypes.DWORD),
                    ("dwAllocationGranularity", wintypes.DWORD),
                    ("wProcessorLevel", wintypes.WORD), ("wProcessorRevision", wintypes.WORD)]

    _PageFileCallback = ctypes.WINFUNCTYPE(wintypes.BOOL, ctypes.c_void_p,
                                           ctypes.POINTER(_PageFile), wintypes.LPCWSTR)
    _psapi.EnumPageFilesW.argtypes = (_PageFileCallback, ctypes.c_void_p)
    _psapi.EnumPageFilesW.restype = wintypes.BOOL
    _k32.GetSystemInfo.argtypes = (ctypes.POINTER(_SystemInfo),)
    _k32.ReadProcessMemory.argtypes = (wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t))
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    _k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _ntdll.NtResumeProcess.argtypes = (wintypes.HANDLE,)
    _ntdll.NtResumeProcess.restype = ctypes.c_long

    def died_of(returncode):
        """The name of what ended a process abnormally, "" for an ordinary exit code: the
        system status a crashed Windows program leaves as its exit code (for example
        STATUS_DLL_NOT_FOUND for a program whose library is missing)."""
        if not isinstance(returncode, int) or isinstance(returncode, bool):
            return ""
        return _STATUS_NAMES.get(returncode & 0xFFFFFFFF, "")

    def running_since(pid):
        """started(pid) while `pid` still runs; None once it has exited."""
        return started(pid)

    def _read(handle, address, size):
        """`size` bytes of another process's memory at `address`, or None."""
        buf, got = ctypes.create_string_buffer(size), ctypes.c_size_t()
        if not address or not _k32.ReadProcessMemory(handle, address, buf, size,
                                                     ctypes.byref(got)):
            return None
        return buf.raw[:got.value] if got.value == size else None

    def _pointer(handle, address):
        raw = _read(handle, address, ctypes.sizeof(ctypes.c_void_p))
        return int.from_bytes(raw, "little") if raw else None

    def environ(pid):
        """The environment of `pid` as {name: value}, or None when it is gone or may not be
        read (another user's process, or one of another word size than this Python). Read
        from the process's own parameter block: what it was started with, as the system
        keeps it."""
        with _Handle(pid, _QUERY_LIMITED | _VM_READ | _SYNCHRONIZE) as h:
            if not h or not _running(h):
                return None
            info = _BasicInfo()
            if _ntdll.NtQueryInformationProcess(h, _BASIC_INFO_CLASS, ctypes.byref(info),
                                                ctypes.sizeof(info), None) != 0:
                return None
            if not info.PebBaseAddress:
                return None
            params = _pointer(h, info.PebBaseAddress + _PEB_PARAMS)
            if not params:
                return None
            block = _pointer(h, params + _PARAMS_ENV)
            size = _pointer(h, params + _PARAMS_ENV_SIZE)
            if not block or not size or size > _ENV_MAX:
                return None
            raw = _read(h, block, size)
        if raw is None:
            return None
        env = {}
        for item in raw.decode("utf-16-le", "replace").split("\0"):
            name, sep, value = item.partition("=")
            if sep and name:                 # "=C:=C:\dir" (a drive's directory) has no name
                env[name] = value
        return env

    def orphaned(pid):
        """Whether the process that started `pid` has exited, so nothing tracks `pid` any
        more. Windows keeps the dead parent's number: the parent is gone when no process
        has that number, or when the one that has it started after `pid` did. False when
        `pid` is gone, and when either start time cannot be read (never a guess)."""
        snap = _snapshot()
        ppid = snap.get(pid) if valid_pid(pid) else None
        born = started(pid) if ppid else None
        if born is None:
            return False
        if ppid not in snap:
            return True
        parent_born = started(ppid)
        return parent_born is not None and parent_born > born

    def lock_holders(path=None):
        """The pids holding a whole-file lock. Windows has no table of them a user may
        read, so this is always the empty set there: "not known"."""
        return set()

    def meminfo():
        """The host's memory as a /proc/meminfo text (`Key:  N kB` lines), or None: the
        four keys IgorLM's memory rules read. MemTotal and MemAvailable are physical
        memory; SwapTotal and SwapFree are the page files' size and what of it is not in
        use."""
        st = _MemoryStatus()
        st.dwLength = ctypes.sizeof(_MemoryStatus)
        if not _k32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        info = _SystemInfo()
        _k32.GetSystemInfo(ctypes.byref(info))
        pages = [0, 0]                       # the page files' total and in-use pages

        def each(_context, entry, _name):
            pages[0] += entry.contents.TotalSize
            pages[1] += entry.contents.TotalInUse
            return True

        if not _psapi.EnumPageFilesW(_PageFileCallback(each), None):
            pages = [0, 0]
        rows = (("MemTotal", st.ullTotalPhys), ("MemAvailable", st.ullAvailPhys),
                ("SwapTotal", pages[0] * info.dwPageSize),
                ("SwapFree", max(0, pages[0] - pages[1]) * info.dwPageSize))
        return "".join(f"{key + ':':<16}{value // 1024:>12} kB\n" for key, value in rows)

    def end_group(pid, now=False):
        """Stop `pid`. Windows has no process group a pid leads, so this is the process
        alone and always at once; a caller that needs its descendants lists them first.
        Never raises for a process that is gone or not this user's."""
        try:
            _end(pid)
        except OSError:
            pass

    def start_tree(argv, **kwargs):
        """subprocess.Popen(argv, **kwargs), started so that stop_tree() ends it together
        with every process it starts, however they are related by then. The process is put
        in a Job Object before it runs its first instruction (started suspended, assigned,
        resumed): parent links alone lose a child whose own parent has exited, which is how
        a Git Bash script's background jobs and pipelines look. Without a job (the system
        refused one) stop_tree() falls back to the parent links."""
        flags = kwargs.pop("creationflags", 0) | subprocess.CREATE_NEW_PROCESS_GROUP
        proc = subprocess.Popen(argv, creationflags=flags | _CREATE_SUSPENDED, **kwargs)
        job = _k32.CreateJobObjectW(None, None) or None
        with _Handle(proc.pid, _SET_QUOTA | _TERMINATE | _SUSPEND_RESUME) as h:
            if job and not (h and _k32.AssignProcessToJobObject(job, h)):
                _k32.CloseHandle(job)
                job = None
            if not h or _ntdll.NtResumeProcess(h) != 0:
                proc.kill()
                if job:
                    _k32.CloseHandle(job)
                raise OSError(f"could not start {argv[0]}: the suspended process did not "
                              "resume")
        if job:
            _trees[id(proc)] = job
            weakref.finalize(proc, _forget_tree, id(proc))
        return proc

    def _forget_tree(key):
        """Close the job of a tree that was never stopped (its Popen is gone). Closing the
        handle ends nothing: the processes keep running, as a finished script's background
        jobs do on Linux."""
        job = _trees.pop(key, None)
        if job:
            _k32.CloseHandle(job)

    def stop_tree(proc):
        """Stop now a process started with start_tree() and every process it started.
        Each gets KILLED_EXIT as its exit code (see killed())."""
        job = _trees.pop(id(proc), None)
        if job:
            _k32.TerminateJobObject(job, KILLED_EXIT)
            _k32.CloseHandle(job)
        kill_group(proc)                     # a tree without a job, and never an error
else:
    def died_of(returncode):
        """The name of what ended a process abnormally, "" for an ordinary exit code: the
        signal behind a negative Popen return code ("SIGABRT" for -6)."""
        if not isinstance(returncode, int) or isinstance(returncode, bool) or returncode >= 0:
            return ""
        try:
            return signal.Signals(-returncode).name
        except ValueError:
            return ""

    def running_since(pid):
        """started(pid) while `pid` still runs; None once it has exited, also while it is a
        zombie (exited, not yet collected by its parent)."""
        text = _stat(pid)
        try:
            state = text.rsplit(")", 1)[1].split()[0]
        except (IndexError, AttributeError):
            return None
        return None if state in ("Z", "X") else stat_started(text)

    def environ(pid):
        """The environment of `pid` as {name: value}, or None when it is gone or may not be
        read (another user's process): what it was started with (/proc/<pid>/environ)."""
        if not valid_pid(pid):
            return None
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                raw = f.read()
        except OSError:
            return None
        env = {}
        for item in raw.split(b"\0"):
            name, sep, value = item.decode("utf-8", "surrogateescape").partition("=")
            if sep and name:
                env[name] = value
        return env

    def orphaned(pid):
        """Whether the process that started `pid` has exited, so nothing tracks `pid` any
        more. Linux hands such a process to init (pid 1) or to the user's service manager
        (a process named systemd). False when `pid` is gone or its parent cannot be read."""
        ppid = parent(pid)
        if not ppid:
            return False
        if ppid == 1:
            return True
        try:
            with open(f"/proc/{ppid}/comm") as f:
                return f.read().strip() == "systemd"
        except OSError:
            return False

    def lock_holders(path=None):
        """The pids holding a whole-file lock (flock) on `path`, or on any file when `path`
        is None, from /proc/locks. The empty set when that cannot be read: "not known"."""
        try:
            lid = None
            if path is not None:
                st = os.stat(path)
                lid = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
            with open("/proc/locks") as f:
                rows = [line.split() for line in f]
            return {int(r[4]) for r in rows if len(r) >= 6 and "->" not in r
                    and r[1] == "FLOCK" and (lid is None or r[5] == lid)}
        except (OSError, ValueError):
            return set()

    def meminfo():
        """The host's memory as the /proc/meminfo text (`Key:  N kB` lines), or None when
        it cannot be read."""
        try:
            with open("/proc/meminfo", encoding="ascii", errors="replace") as f:
                return f.read()
        except OSError:
            return None

    def end_group(pid, now=False):
        """Stop `pid` (SIGTERM; SIGKILL with `now`), together with the process group it
        leads when it leads one other than this process's own. Never raises for a process
        that is gone or not this user's."""
        sig = signal.SIGKILL if now else signal.SIGTERM
        try:
            if os.getpgid(pid) == pid and pid != os.getpgrp():
                os.killpg(pid, sig)
            else:
                os.kill(pid, sig)
        except OSError:
            pass

    def start_tree(argv, **kwargs):
        """subprocess.Popen(argv, **kwargs), started so that stop_tree() ends it together
        with every process it starts: the head of its own session and process group."""
        return subprocess.Popen(argv, start_new_session=True, **kwargs)

    def stop_tree(proc):
        """Stop now (SIGKILL) a process started with start_tree() and every process in its
        group (see killed())."""
        kill_group(proc)


def detached_kwargs():
    """Popen keyword arguments for a child that must outlive this process and whatever
    started this process: a new session on Linux; on Windows its own process group and no
    console of its own to inherit, so closing the console this process runs in does not end
    it (and a console program started by a windowless daemon opens no window)."""
    if WINDOWS:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP
                | subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


# The return code Popen reports for a program that called abort() (a failed assertion in an
# engine): minus SIGABRT on Linux; on Windows the status the C runtime's abort() raises.
ABORTED_EXIT = 0xC0000409 if WINDOWS else -signal.SIGABRT

# Whether lock_holders() can know a holder on this system (Linux: /proc/locks). Where it is
# False an empty answer means "not known", and a caller must not read it as "nobody".
LOCK_HOLDERS_KNOWN = not WINDOWS


# ---- what the model keeper and the LM Studio owner detection need (igorlm/keeper.py,
# igorlm/lmstudio_owner.py) ---------------------------------------------------------------
#
#   STARTED_UNIT           the name of the unit started() counts in on this system. started()
#                          is opaque inside one system, but a value that is WRITTEN DOWN (the
#                          keeper's state file) can be read back on the other one: the name
#                          beside it says whose value it is. BOOT_TICKS on Linux (clock ticks
#                          since boot), FILETIME on Windows (100 ns since 1601).
#   zombie(pid)            whether `pid` has exited and only waits for its parent to collect
#                          it. Linux: state Z or X in its stat line. Windows keeps no such
#                          process: one that has exited is not alive() at all, so always False.
#   started_at(pid)        when `pid` started on the wall clock (epoch seconds), or None.
#                          Linux: the boot time plus its start ticks, so a clock step since
#                          moves it and it is whole seconds exact. Windows: the creation time
#                          the system recorded.
#   cgroup(pid)            the text of the process's control-group record (Linux:
#                          /proc/<pid>/cgroup, at most 4096 characters), or None when it
#                          cannot be read. Always None on Windows, which has no cgroups.
#   service_session(pid)   whether `pid` runs in the session the system keeps for services
#                          alone, where no person's desktop program runs (Windows: session
#                          0, the home of the Service Control Manager's services and of
#                          tasks that run whether or not anyone is logged on). None when not
#                          known. Always None on Linux, which has no such session: there
#                          cgroup() names the service a process belongs to.
BOOT_TICKS, FILETIME = "ticks-since-boot", "100ns-since-1601"
STARTED_UNIT = FILETIME if WINDOWS else BOOT_TICKS

if WINDOWS:
    _FILETIME_EPOCH = 116444736000000000        # 1970-01-01 in 100 ns since 1601
    _wts = ctypes.WinDLL("wtsapi32", use_last_error=True)

    class _SessionEntry(ctypes.Structure):           # WTS_PROCESS_INFOW
        _fields_ = [("SessionId", wintypes.DWORD), ("ProcessId", wintypes.DWORD),
                    ("pProcessName", wintypes.LPWSTR), ("pUserSid", ctypes.c_void_p)]

    _k32.ProcessIdToSessionId.argtypes = (wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
    _k32.ProcessIdToSessionId.restype = wintypes.BOOL
    _wts.WTSEnumerateProcessesW.argtypes = (
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
        ctypes.POINTER(ctypes.POINTER(_SessionEntry)), ctypes.POINTER(wintypes.DWORD))
    _wts.WTSEnumerateProcessesW.restype = wintypes.BOOL
    _wts.WTSFreeMemory.argtypes = (ctypes.c_void_p,)

    def zombie(pid):
        """False: Windows keeps no exited process waiting (see alive())."""
        return False

    def started_at(pid):
        """When `pid` started (epoch seconds), or None."""
        born = started(pid)
        return None if born is None else (born - _FILETIME_EPOCH) / 1e7

    def cgroup(pid):
        """None: Windows has no control groups."""
        return None

    def _listed_session(pid):
        """The session of `pid` from the system's list of every process, or None. The list
        names the processes of other accounts too, which may not be asked one by one."""
        entries, count = ctypes.POINTER(_SessionEntry)(), wintypes.DWORD()
        if not _wts.WTSEnumerateProcessesW(None, 0, 1, ctypes.byref(entries),
                                           ctypes.byref(count)):
            return None
        try:
            for i in range(count.value):
                if entries[i].ProcessId == pid:
                    return entries[i].SessionId
            return None
        finally:
            _wts.WTSFreeMemory(entries)

    def service_session(pid):
        """Whether `pid` runs in session 0, the services' session; None when not known (no
        such process, or one that has exited). A process of this user is asked directly; one
        of another account (most services) is looked up in the system's list of processes."""
        if not alive(pid):
            return None
        session = wintypes.DWORD()
        if _k32.ProcessIdToSessionId(pid, ctypes.byref(session)):
            return session.value == 0
        if ctypes.get_last_error() != 5:                 # not ERROR_ACCESS_DENIED: no process
            return None
        listed = _listed_session(pid)
        return None if listed is None else listed == 0
else:
    def zombie(pid):
        """Whether `pid` has exited and only waits to be collected (state Z or X)."""
        text = _stat(pid)
        try:
            return text.rsplit(")", 1)[1].split()[0] in ("Z", "X")
        except (IndexError, AttributeError):
            return False

    def _boot_time():
        """When the system booted (epoch seconds, whole), or None."""
        try:
            with open("/proc/stat", encoding="ascii") as f:
                for line in f:
                    if line.startswith("btime "):
                        return float(line.split()[1])
        except (OSError, ValueError, IndexError):
            return None
        return None

    def started_at(pid):
        """When `pid` started (epoch seconds), or None."""
        ticks, boot = started(pid), _boot_time()
        try:
            hertz = os.sysconf("SC_CLK_TCK")
        except (ValueError, OSError):
            return None
        if ticks is None or boot is None or hertz <= 0:
            return None
        return boot + ticks / hertz

    def cgroup(pid):
        """The text of /proc/<pid>/cgroup (at most 4096 characters), or None."""
        if not valid_pid(pid):
            return None
        try:
            with open(f"/proc/{pid}/cgroup", encoding="utf-8", errors="replace") as f:
                return f.read(4096)
        except OSError:
            return None

    def service_session(pid):
        """None: Linux has no session kept for services (see cgroup())."""
        return None


# ---- a tree that is asked before it is ended (igorlm/lmstudio_jobs.py's local verbs) --------
#
#   end_tree(proc, grace_s)  stop a start_tree() process and everything it started, asking
#                            first where the system can ask: SIGTERM to the whole group on
#                            Linux, `grace_s` for every member to be gone, then SIGKILL to
#                            whoever is left (one that ignores SIGTERM) and the same wait.
#                            Windows has no request a tree without a window can receive, so
#                            there the tree is ended at once (stop_tree). Returns once the
#                            head has ended (or `grace_s` after the last step); the head is
#                            collected. Never raises for a tree that is already gone.
import time  # noqa: E402  (used by this appended part only)

if WINDOWS:
    class _JobPids(ctypes.Structure):
        _fields_ = [("NumberOfAssignedProcesses", wintypes.DWORD),
                    ("NumberOfProcessIdsInList", wintypes.DWORD),
                    ("ProcessIdList", ctypes.c_size_t * 1024)]

    _k32.QueryInformationJobObject.argtypes = (
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD))

    def _job_members(job):
        """Open handles (to wait on) of the processes a Job Object holds now."""
        info, got = _JobPids(), wintypes.DWORD()
        if not _k32.QueryInformationJobObject(job, 3, ctypes.byref(info),    # the pid list
                                              ctypes.sizeof(info), ctypes.byref(got)):
            return []
        pids = info.ProcessIdList[:min(info.NumberOfProcessIdsInList, 1024)]
        return [h for h in (_k32.OpenProcess(_SYNCHRONIZE, False, pid) for pid in pids) if h]

    def end_tree(proc, grace_s=2.0):
        """Stop a start_tree() process and everything it started, at once (see above), and
        wait (at most `grace_s`) until each of them has ended: a process that has ended has
        let go of its files, which a caller removes next (the end of a job's processes is
        not instant)."""
        job = _trees.get(id(proc))
        members = _job_members(job) if job else []
        deadline = time.monotonic() + grace_s
        stop_tree(proc)
        for handle in members:
            left_ms = max(0, int((deadline - time.monotonic()) * 1000))
            _k32.WaitForSingleObject(handle, left_ms)
            _k32.CloseHandle(handle)
        try:
            proc.wait(max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
else:
    def _group_left(proc):
        """Whether any member of the group `proc` leads is left. The head is collected
        first, so a head that has exited but was not waited for does not count."""
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def end_tree(proc, grace_s=2.0):
        """Stop a start_tree() process and everything it started: SIGTERM to the group,
        then SIGKILL after `grace_s` if any member is left (see above)."""
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            except PermissionError:
                pass
            deadline = time.monotonic() + grace_s
            while time.monotonic() < deadline and _group_left(proc):
                time.sleep(0.05)
            if not _group_left(proc):
                break
        try:
            proc.wait(grace_s)
        except subprocess.TimeoutExpired:
            pass
