"""The hardware on this machine's PCI bus, as the bus itself reports it: read-only, and true
whether or not a device has a driver.

  display_vendors()    the PCI vendor ids ("0x10de" is NVIDIA) of every display controller
                       on the bus, as a set; None when the bus could not be read

Why the bus and not the driver: IgorLM words "an NVIDIA card is present but its driver is
not installed" from this. Asking the driver (nvidia-smi) cannot say that.

  Linux    /sys/bus/pci/devices/<slot>/vendor and class (base class 03: display controller).
           sysfs_display_vendors(root) reads a tree given to it, so it is tested on either
           system over a tree a test writes.
  Windows  the device tree's present PCI devices and their hardware ids (SetupAPI), which
           the PCI bus driver writes: "PCI\\VEN_10DE&DEV_2C39&CC_030000" names the vendor and
           the same class code. Measured on a Windows 11 machine with an Intel and an NVIDIA
           display controller, both with their drivers; a card WITHOUT a driver was not
           available to measure.

Stdlib only (ctypes on Windows). Nothing is written and no command runs.
"""
import os
import re

from igorlm.hostos import WINDOWS

PCI_DEVICES = "/sys/bus/pci/devices"
DISPLAY_CLASS_PREFIX = "0x03"          # PCI base class 03: display controller (VGA, 3D, other)


def _read_text(path):
    """A small sysfs file's stripped text, "" when it cannot be read."""
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            return f.read(64).strip().lower()
    except OSError:
        return ""


def sysfs_display_vendors(root=PCI_DEVICES):
    """display_vendors() over a /sys/bus/pci/devices tree, or None when `root` cannot be
    listed."""
    try:
        slots = os.listdir(root)
    except OSError:
        return None
    return {_read_text(os.path.join(root, s, "vendor")) for s in slots
            if _read_text(os.path.join(root, s, "class")).startswith(DISPLAY_CLASS_PREFIX)} - {""}


if WINDOWS:
    import ctypes
    from ctypes import wintypes

    _setup = ctypes.WinDLL("setupapi", use_last_error=True)

    _PRESENT_ALL_CLASSES = 0x2 | 0x4     # DIGCF_PRESENT | DIGCF_ALLCLASSES
    _HARDWARE_ID = 1                     # SPDRP_HARDWAREID
    _INVALID_HANDLE = wintypes.HANDLE(-1).value
    _IDS_MAX = 4096                      # characters: a device's hardware ids are a few lines
    # One hardware id that names both the vendor and a display class code.
    _DISPLAY_ID = re.compile(r"VEN_([0-9A-F]{4})&.*CC_03", re.IGNORECASE)

    class _DeviceInfo(ctypes.Structure):     # SP_DEVINFO_DATA
        _fields_ = [("size", wintypes.DWORD), ("class_guid", ctypes.c_ubyte * 16),
                    ("instance", wintypes.DWORD), ("reserved", ctypes.c_void_p)]

    _setup.SetupDiGetClassDevsW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR, wintypes.HWND,
                                            wintypes.DWORD)
    _setup.SetupDiGetClassDevsW.restype = wintypes.HANDLE
    _setup.SetupDiEnumDeviceInfo.argtypes = (wintypes.HANDLE, wintypes.DWORD,
                                             ctypes.POINTER(_DeviceInfo))
    _setup.SetupDiGetDeviceRegistryPropertyW.argtypes = (
        wintypes.HANDLE, ctypes.POINTER(_DeviceInfo), wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD))
    _setup.SetupDiDestroyDeviceInfoList.argtypes = (wintypes.HANDLE,)

    def display_vendors():
        """The PCI vendor ids of the display controllers present on the bus, or None."""
        devices = _setup.SetupDiGetClassDevsW(None, "PCI", None, _PRESENT_ALL_CLASSES)
        if not devices or devices == _INVALID_HANDLE:
            return None
        try:
            found, info, index = set(), _DeviceInfo(), 0
            info.size = ctypes.sizeof(_DeviceInfo)
            ids = ctypes.create_unicode_buffer(_IDS_MAX)
            while _setup.SetupDiEnumDeviceInfo(devices, index, ctypes.byref(info)):
                index += 1
                if not _setup.SetupDiGetDeviceRegistryPropertyW(
                        devices, ctypes.byref(info), _HARDWARE_ID, None, ids,
                        ctypes.sizeof(ids), None):
                    continue
                # A list of strings, each ended by a NUL and the list by one more.
                for hardware_id in ids[:].split("\0\0", 1)[0].split("\0"):
                    match = _DISPLAY_ID.search(hardware_id)
                    if match:
                        found.add("0x" + match.group(1).lower())
            return found
        finally:
            _setup.SetupDiDestroyDeviceInfoList(devices)
else:
    def display_vendors():
        """The PCI vendor ids of the display controllers on the bus, or None."""
        return sysfs_display_vendors()
