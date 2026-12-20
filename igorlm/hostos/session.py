"""Is there a desktop session to show a window in: the one answer for both systems.

IgorLM starts LM Studio's desktop app only where the app can open its window. Started
without a desktop it dies at once (on Linux with SIGSEGV a second after its start: 22
launches from the boot-started daemon failed that way, bug_lmstudio_autostart_vram_order),
so the launcher asks first and refuses with the reason.

    desktop(env=None) -> (ok, why)

`ok` says whether a program started with the environment `env` (text of NAME=VALUE lines or
a dict; default: this process's own) gets a desktop session. `why` names what was found, for
the journal and for the refusal a caller reads. Never raises.

  Linux     the session is in the ENVIRONMENT: WAYLAND_DISPLAY with its socket (under
            XDG_RUNTIME_DIR unless absolute), or a local DISPLAY (`:N`, `unix:N`) with its X
            socket. A variable whose socket is gone (a session that ended) does not count.
            That is why the launcher passes the user manager's environment: a unit gets
            that one, not the daemon's.
  Windows   the session is the PROCESS's own, whatever its environment says, and a child
            (a transient service's supervisor too) is started in the same one: `env` is
            not read. It is a desktop session when the process is outside session 0 (where
            services run, and what an OpenSSH login gets) and its window station is the
            interactive one, WinSta0. A locked or disconnected session still has its
            desktop; a window opened there is shown when the user is back.

parse_env() reads the NAME=VALUE text both callers have (`systemctl show-environment`,
`systemctl show`). Stdlib only (ctypes on Windows).
"""
import os
import re

from igorlm.hostos import WINDOWS

X11_DIR = "/tmp/.X11-unix"
INTERACTIVE_STATION = "WinSta0"
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def parse_env(text):
    """KEY=VALUE lines (`systemctl --user show-environment`, `systemctl show -p`) as a dict;
    a $'...' value is unwrapped, other lines are ignored. Pure."""
    env = {}
    for line in (text or "").splitlines():
        key, sep, value = line.partition("=")
        if not sep or not _ENV_NAME.fullmatch(key):
            continue
        if value.startswith("$'") and value.endswith("'"):
            value = value[2:-1]
        env[key] = value
    return env


def _wayland_socket(env):
    """WAYLAND_DISPLAY's socket (under XDG_RUNTIME_DIR unless absolute) when it exists."""
    wl, rt = env.get("WAYLAND_DISPLAY"), env.get("XDG_RUNTIME_DIR")
    if not wl or not (os.path.isabs(wl) or rt):
        return None
    sock = wl if os.path.isabs(wl) else os.path.join(rt, wl)
    return sock if os.path.exists(sock) else None


def _x11_socket(env, x11_dir):
    """A local DISPLAY's X socket (`:N` or `unix:N`, any screen) when it exists."""
    m = re.fullmatch(r"(?:unix)?:(\d+)(?:\.\d+)?", env.get("DISPLAY") or "")
    sock = os.path.join(x11_dir, "X" + m.group(1)) if m else None
    return sock if sock and os.path.exists(sock) else None


def sockets(env, x11_dir=X11_DIR):
    """The Linux rule, on every system (it reads files only, so its tests run everywhere):
    (ok, why) for an environment (text or dict) by its display sockets."""
    if isinstance(env, str):
        env = parse_env(env)
    sock = _wayland_socket(env)
    if sock:
        return True, f"Wayland socket {sock}"
    if _x11_socket(env, x11_dir):
        return True, f"X display {env['DISPLAY']}"
    wl, disp = env.get("WAYLAND_DISPLAY"), env.get("DISPLAY")
    if wl or disp:
        return False, f"WAYLAND_DISPLAY={wl or '-'} / DISPLAY={disp or '-'} name no live socket"
    return False, "no WAYLAND_DISPLAY or DISPLAY"


def interactive(session_id, station):
    """The Windows rule, on every system (pure): (ok, why) for a process in the session
    `session_id` (None: not known) whose window station is named `station`."""
    if session_id is None or not station:
        return False, "this process's session could not be read"
    if session_id == 0:
        return False, ("this process runs in session 0 (a service, or a remote shell), "
                       "which has no desktop")
    if station != INTERACTIVE_STATION:
        return False, (f"this process's window station is {station}, not the interactive "
                       f"{INTERACTIVE_STATION} (session {session_id})")
    return True, f"interactive session {session_id} (window station {station})"


if WINDOWS:
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _UOI_NAME = 2

    _k32.GetCurrentProcessId.restype = wintypes.DWORD
    _k32.ProcessIdToSessionId.argtypes = (wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
    _user32.GetProcessWindowStation.restype = wintypes.HANDLE
    _user32.GetUserObjectInformationW.argtypes = (
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD))

    def where():
        """(this process's session id or None, its window station's name or "")."""
        sid = wintypes.DWORD()
        session = sid.value if _k32.ProcessIdToSessionId(
            _k32.GetCurrentProcessId(), ctypes.byref(sid)) else None
        name, need = ctypes.create_unicode_buffer(256), wintypes.DWORD()
        station = _user32.GetProcessWindowStation()
        if not station or not _user32.GetUserObjectInformationW(
                station, _UOI_NAME, name, ctypes.sizeof(name), ctypes.byref(need)):
            return session, ""
        return session, name.value

    def desktop(env=None, x11_dir=X11_DIR):
        """(ok, why): whether a program this process starts gets a desktop session. `env`
        and `x11_dir` are not read here (module docstring)."""
        try:
            return interactive(*where())
        except OSError as e:
            return False, f"this process's session could not be read: {e}"
else:
    def desktop(env=None, x11_dir=X11_DIR):
        """(ok, why): whether a program started with `env` (text or dict; default: this
        process's environment) gets a desktop session, by its display sockets."""
        return sockets(os.environ if env is None else env, x11_dir)
