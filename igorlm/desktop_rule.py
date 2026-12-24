"""Is this process on the desktop: the ONE rule, for everything that would open a page.

A browser opened from an ssh session, a service or a timer is not on anybody's screen, so
every place that would open one asks here first, and prints the reason when the answer is no:

  away_reason(env)        why this process is not the desktop session, or None when it is
                          (`igorlmctl headless`; the installer's "is this host headless")
  no_desktop_reason(env)  the same, after the opener's switch: IGORLM_NO_OPEN=1 forbids
                          opening anything, whatever the desktop (the Performance report,
                          the launcher)
  environment_reason(env) the rule over the environment alone (pure)
  remote_hint(url)        what a person on such a host does instead: the one line every
                          "nothing was opened here" message ends in

Where the system itself knows whether a process has a desktop (Windows: its window station,
igorlm.hostos.desktop.session), that is the answer, and the environment is not read: its
variables do not exist there, and reading them said "no display" on every Windows desktop.
Where the system does not know (Linux), the environment decides. `ssh -X` sets DISPLAY to a
FORWARDED display, so an ssh session counts as headless unless it plainly sits inside a
local graphical login: logind sets XDG_SESSION_TYPE to x11 or wayland there (and "tty" for
ssh), with a local display.

`igorlmctl headless` used to answer with a bash copy of the environment rule and
igorlm/performance.py with a Python one, pinned equal by a test; both now call this module
(tests/test_performance_refresh.py still runs the two against each other).

Stdlib only, and light to import: the control command asks it on the system Python.
"""
from __future__ import annotations

import os
import urllib.parse
from collections.abc import Mapping

from igorlm.hostos import desktop as hostdesktop

NO_DISPLAY = "no display here (DISPLAY and WAYLAND_DISPLAY unset)"
GRAPHICAL_SESSIONS = ("x11", "wayland")
DAEMON_PORT = 1236                  # the daemon's port when the address names none


def remote_hint(url: str = "") -> str:
    """What to do on a host with no desktop, in one line: reach the daemon's page from your
    own machine through an SSH tunnel to the port `url` names (the daemon's default when it
    names none), or use the terminal commands. The daemon answers on loopback only, so the
    tunnel is the way in; its bind is never widened for this (README, "The settings page")."""
    try:
        port = urllib.parse.urlsplit(url).port or DAEMON_PORT
    except ValueError:
        port = DAEMON_PORT
    return (f"from your own machine: ssh -L {port}:127.0.0.1:{port} <this host>, then open "
            f"http://127.0.0.1:{port}/dashboard there; in this terminal: igorlmctl status, "
            "igorlmctl models")


def environment_reason(env: Mapping[str, str] | None = None) -> str | None:
    """The desktop rule over the environment `env` alone (pure): why a process with these
    variables is not on the desktop, or None when it is.

    An ssh session counts as headless unless it plainly sits inside a local graphical login
    (logind sets XDG_SESSION_TYPE to x11/wayland there, and "tty" for ssh) with a local
    display."""
    env = os.environ if env is None else env
    if not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        return NO_DISPLAY
    if not (env.get("SSH_CONNECTION") or env.get("SSH_TTY")):
        return None
    session = env.get("XDG_SESSION_TYPE", "")
    if session in GRAPHICAL_SESSIONS and (env.get("WAYLAND_DISPLAY")
                                          or env.get("DISPLAY", "").startswith(":")):
        return None
    return (f"this is an ssh session (SSH_CONNECTION/SSH_TTY set, XDG_SESSION_TYPE="
            f"{session or 'unset'}), not the desktop — even with X forwarding a browser opened "
            "here is not on the desktop")


def away_reason(env: Mapping[str, str] | None = None) -> str | None:
    """Why this process is not the desktop session, or None when it is: the system's own
    answer where it has one (hostdesktop.session), else environment_reason(env). The
    opener's switch is not read: this is about the session, not about a test run."""
    on_desktop = hostdesktop.session()
    if on_desktop is None:
        return environment_reason(env)
    return None if on_desktop else hostdesktop.NO_SESSION


def no_desktop_reason(env: Mapping[str, str] | None = None) -> str | None:
    """Why nothing is opened from this process, or None when a page may be: IGORLM_NO_OPEN=1
    in `env` first (hostdesktop.switched_off; every test run sets it), then away_reason()."""
    return hostdesktop.switched_off(env) or away_reason(env)
