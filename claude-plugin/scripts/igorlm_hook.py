#!/usr/bin/env python3
"""igorlm_hook.py — the IgorLM Claude Code plugin's launcher (every hook in hooks.json).

The plugin carries no gate code. This launcher finds the IgorLM checkout installed on this
machine through the install pointer that ./install.sh writes,

    ~/.local/state/igorlm/install.json   {"schema": 1, "root": <checkout>, "contract": <int>}

and hands the hook, in this same process, to <root>/igorlm/gates/plugin_entry.py. So the gates,
their state and the doctrine always belong to the daemon that is actually running, whatever
version of the plugin Claude Code has cached.

Contract v1 with the entry: argv [<entry>, <hook name>]; stdin the hook's JSON, untouched;
stdout passed through; exit 0. CONTRACT below must equal the install's; on a mismatch the
plugin stays inert and session-start says which side to update.

Inert (prints nothing; session-start prints one systemMessage naming the fix) when there is
no pointer, it is unreadable, it names a checkout that is gone, the contract differs, or
python3 is older than 3.11. Exits 0 whatever happens, so it can never block a tool (exit 2
would). Stdlib only, and it must parse on Python 3.8 so an old python3 reaches the version
check instead of a SyntaxError (NFR-4). Linux only for now (feature_cross_platform H-1..H-3).
"""
import json
import os
import runpy
import sys
from typing import Optional, Tuple      # not tuple[...]: this file must run its check on 3.8

CONTRACT = 1
MIN_PYTHON = (3, 11)
POINTER_SCHEMA = 1
# The pointer's place: igorlm/integration.py pointer_path(), under briefing_log.state_dir().
# A literal, because this file must find the checkout before it can import anything from it;
# tests/test_plugin_package.py T-17 pins the two equal.
POINTER = os.path.join("~", ".local", "state", "igorlm", "install.json")
SESSION_START = "session-start"
INSTALL = "clone the IgorLM repo to a stable path and run ./install.sh --plugin there"
UPDATE_PLUGIN = ("update the plugin: /plugin marketplace update igorlm, then /plugin update "
                 "igorlm@igorlm (or Update in /plugin), then restart Claude Code")


def pointer_path() -> str:
    """The install pointer under the current HOME."""
    return os.path.expanduser(POINTER)


def _read_pointer(path: str) -> Tuple[Optional[dict], str]:
    """(record, problem): the pointer's content, or None and the message to show."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None, ("IgorLM plugin: daemon not installed (no " + path + ") — run "
                      "./install.sh --plugin in your IgorLM checkout, or " + INSTALL)
    except (OSError, ValueError):
        data = None
    if (isinstance(data, dict) and type(data.get("schema")) is int
            and data["schema"] > POINTER_SCHEMA):
        return None, ("IgorLM plugin inactive: " + path + " was written by a newer "
                      "IgorLM (schema %d) — %s" % (data["schema"], UPDATE_PLUGIN))
    if (not isinstance(data, dict) or data.get("schema") != POINTER_SCHEMA
            or not isinstance(data.get("root"), str) or not os.path.isabs(data["root"])
            or type(data.get("contract")) is not int):
        return None, ("IgorLM plugin inactive: " + path + " is unreadable — re-run "
                      "./install.sh in your IgorLM checkout")
    return data, ""


def locate() -> Tuple[Optional[str], str]:
    """(entry path, problem): the installed entry to hand the hook to, or None and why not."""
    if sys.version_info < MIN_PYTHON:
        return None, ("IgorLM plugin inactive: python3 is " + sys.executable + " "
                      + ".".join(str(n) for n in sys.version_info[:3]) + "; IgorLM needs "
                      "Python 3.11 or newer as python3 on Claude Code's PATH")
    path = pointer_path()
    data, problem = _read_pointer(path)
    if data is None:
        return None, problem
    if data["contract"] > CONTRACT:
        return None, ("IgorLM plugin inactive: the install (contract %d) is newer than this "
                      "plugin (contract %d) — %s" % (data["contract"], CONTRACT, UPDATE_PLUGIN))
    if data["contract"] < CONTRACT:
        return None, ("IgorLM plugin inactive: this plugin (contract %d) is newer than the "
                      "install (contract %d) — update IgorLM: igorlmctl update"
                      % (CONTRACT, data["contract"]))
    entry = os.path.join(data["root"], "igorlm", "gates", "plugin_entry.py")
    if not os.path.isfile(entry):
        return None, ("IgorLM plugin inactive: " + path + " names " + data["root"] + ", "
                      "which holds no IgorLM checkout (moved or deleted?) — re-run "
                      "./install.sh in the checkout you use, or " + INSTALL)
    return entry, ""


def main() -> int:
    """Hand the hook to the installed entry, or stay inert. Always returns 0."""
    hook = sys.argv[1] if len(sys.argv) == 2 else ""
    try:
        entry, problem = locate()
        if entry is None:
            if hook == SESSION_START:
                sys.stdout.write(json.dumps({"systemMessage": problem}) + "\n")
                sys.stdout.flush()
            return 0
        sys.argv = [entry, hook]
        runpy.run_path(entry, run_name="__main__")
    except SystemExit:              # the entry's own exit, of any code: never block a tool
        pass
    except BaseException:           # anything else, a closed stdout pipe included
        _silence_stdout()
    return 0


def _silence_stdout() -> None:
    """Point stdout at /dev/null, so the interpreter's exit flush of output the reader never
    took cannot turn the exit status non-zero or print to stderr (plugin_entry's rule)."""
    try:
        null = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(null, sys.stdout.fileno())
        finally:
            os.close(null)
    except Exception:
        pass


if __name__ == "__main__":
    sys.exit(main())
