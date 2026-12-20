"""What this machine is, for a record of where something was measured: the operating system's
name and version, and the processor's name. Read-only.

  os_release()    an /etc/os-release text (`KEY="value"` lines) with at least PRETTY_NAME (the
                  system as a person names it) and VERSION_ID, or None when the system does
                  not say
  cpuinfo()       a /proc/cpuinfo text with at least one `model name : ...` line (the
                  processor as its maker names it), or None when it cannot be read

Both are texts in the form Linux keeps them, on both systems, like hostos.procs.meminfo():
the readers that parse them are pure and are tested over fixed texts, and one parser serves
every system.

  Linux    the two files as they are.
  Windows  os_release: Python's `platform` (the release, the edition and the build:
           `PRETTY_NAME="Windows 11 Professional"`, `VERSION_ID="10.0.26100"`).
           cpuinfo: the name the processor reports about itself, which the system keeps in
           the registry (HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0,
           ProcessorNameString); platform.processor() only gives its family and stepping.

Stdlib only (winreg on Windows). Nothing is written and no command runs.
"""
import platform

from igorlm.hostos import WINDOWS

OS_RELEASE_FILE = "/etc/os-release"
CPUINFO_FILE = "/proc/cpuinfo"


def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


if WINDOWS:
    import winreg

    _CPU_KEY = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"

    def os_release():
        """This system's name and version as an os-release text, or None."""
        release, version = platform.release(), platform.version()
        if not release:
            return None
        try:
            edition = platform.win32_edition() or ""
        except OSError:
            edition = ""
        pretty = " ".join(word for word in ("Windows", release, edition) if word)
        return (f'NAME="Windows"\nPRETTY_NAME="{pretty}"\n'
                + (f'VERSION_ID="{version}"\n' if version else ""))

    def cpuinfo():
        """This machine's processor as a cpuinfo text, or None."""
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _CPU_KEY) as key:
                name, _kind = winreg.QueryValueEx(key, "ProcessorNameString")
        except OSError:
            return None
        name = name.strip() if isinstance(name, str) else ""
        return f"model name\t: {name}\n" if name else None
else:
    def os_release():
        """This system's /etc/os-release, or None."""
        return _read(OS_RELEASE_FILE)

    def cpuinfo():
        """This machine's /proc/cpuinfo, or None."""
        return _read(CPUINFO_FILE)
