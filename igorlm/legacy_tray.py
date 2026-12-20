"""Step 8a of the installer: retire the legacy GTK tray (feature_dashboard FR-17).

IgorLM used to ship a Linux-only tray indicator (igorlm/tray.py), started at login by
~/.config/autostart/igorlm-tray.desktop. The dashboard replaced it (`igorlmctl open`, the
/dashboard page, and the daemon's history scan), and its code is gone. An install from before
that still has the autostart entry, which would fail at every login, and may still run a tray
on old code. This step removes both. Nothing in it fails the install.

    entry_is_ours(path)   whether an autostart entry starts an IgorLM tray (uninstall asks too)
    pids(pattern)         this user's running legacy trays
    stop(pattern)         end them
    step(say, ...)        the whole step, reporting through `say`

The tray never ran on Windows; the installer skips the step there (hostinstall.LEGACY_TRAY).
Process facts come from igorlm.hostos.procs, so nothing here names a system.

Stdlib only.
"""
import fnmatch
import os
import re
import time

from igorlm.hostos import procs as hostprocs

# What a legacy tray's argv[1] looks like: an absolute path ending in /igorlm/tray.py, from
# any checkout. Matched as a shell pattern against the argv word, never as a regex.
PATTERN = "/*/igorlm/tray.py"
ENTRY_TAIL = "/igorlm/tray.py"
_PYTHON3 = re.compile(r"python3(\.[0-9].*)?")
TERM_WAIT_S, KILL_WAIT_S, POLL_S = 5.0, 1.0, 0.2


def autostart(home):
    """The legacy tray's autostart entry under `home`."""
    return os.path.join(home, ".config", "autostart", "igorlm-tray.desktop")


def entry_is_ours(path):
    """Whether the entry's first Exec= line ends in /igorlm/tray.py, the only line the
    installer ever wrote there (Exec=/usr/bin/python3 <checkout>/igorlm/tray.py). An entry of
    the same name that starts anything else is not ours and is never removed."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            first = next((line.rstrip("\n") for line in f if line.startswith("Exec=")), None)
    except OSError:
        return False
    return first is not None and first.endswith(ENTRY_TAIL)


def pids(pattern=None):
    """The pids of THIS user's legacy trays: processes whose argv is exactly `<python3>
    <path>`, with <path> matching `pattern` (default PATTERN). Compared word by word, so a
    command line that merely CONTAINS a tray path (a shell, an editor, `python3 -c ...`)
    never matches. None when the process list cannot be read: "cannot tell" is never
    reported as "none"."""
    pattern = pattern or PATTERN
    listed = hostprocs.pids()
    if not listed:
        return None
    me, found = hostprocs.me(), []
    for pid in listed:
        if hostprocs.owner(pid) != me:
            continue
        argv = hostprocs.cmdline(pid)
        if not argv or len(argv) != 2 or not fnmatch.fnmatchcase(argv[1], pattern):
            continue
        if _PYTHON3.fullmatch(os.path.basename(argv[0])):
            found.append(pid)
    return found


def _wait_gone(seconds, pattern):
    """Poll until no legacy tray is left; False when one is, or the list cannot be read."""
    deadline = time.monotonic() + seconds
    while True:
        left = pids(pattern)
        if left is None:
            return False
        if not left:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(POLL_S)


def stop(pattern=None):
    """Ask every legacy tray to stop, wait up to 5 s, then end the rest and wait 1 s. False
    if one is still alive, or if the process list cannot be read. Ending a tray does not run
    its own Quit (which also stopped the daemon), so the daemon stays up."""
    for end, wait in ((hostprocs.terminate, TERM_WAIT_S), (hostprocs.kill, KILL_WAIT_S)):
        found = pids(pattern)
        if found is None:
            return False
        if not found:
            return True
        for pid in found:
            try:
                end(pid)
            except OSError:
                pass
        if _wait_gone(wait, pattern):
            return True
    return False


def _shown(found):
    return " ".join(str(pid) for pid in found)


def autostart_step(say, home, check):
    """The autostart entry: gone already, not ours, would go, or goes."""
    entry = autostart(home)
    if not os.path.lexists(entry):
        say.ok("no legacy tray autostart entry")
    elif not entry_is_ours(entry):
        say.todo(f"{entry} does not start an IgorLM tray — left alone")
    elif check:
        say.todo(f"would remove the legacy tray autostart entry ({entry})")
    else:
        try:
            os.unlink(entry)
            say.ok(f"removed the legacy tray autostart entry ({entry})")
        except OSError:
            say.todo(f"could not remove the legacy tray autostart entry {entry} — delete it "
                     "by hand")


def process_step(say, check, skip_services, pattern=None):
    """A running legacy tray: none, would stop, left running (the tests' switch), or stops."""
    found = pids(pattern)
    if found is None:
        say.todo("cannot read the process list (/proc) — check by hand: pgrep -af "
                 "igorlm/tray.py")
    elif not found:
        say.ok("no legacy tray running")
    elif check:
        say.todo(f"would stop the legacy tray (pid {_shown(found)})")
    elif skip_services:
        say.todo(f"IGORLM_SKIP_SERVICES=1 — the legacy tray (pid {_shown(found)}) left running")
    elif stop(pattern):
        say.ok(f"stopped the legacy tray (pid {_shown(found)}); the dashboard replaces it: "
               "igorlmctl open")
    else:
        say.todo(f"⚠ the legacy tray (pid {_shown(pids(pattern) or [])}) survived SIGTERM and "
                 "SIGKILL — stop it by hand")


def step(say, home, check=False, skip_services=False, pattern=None):
    """The whole step. `say` has ok(text) and todo(text) (the installer's reporters).
    `pattern` narrows the process match (the tests pass their own staged path); the installer
    passes nothing, which means every checkout's tray."""
    autostart_step(say, home, check)
    process_step(say, check, skip_services, pattern)
