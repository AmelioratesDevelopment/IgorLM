#!/usr/bin/env python3
"""plugin_entry.py — the IgorLM Claude Code plugin's entry point inside this checkout.

WHY THIS EXISTS (feature_claude_code_plugin FR-7, FR-8). The plugin (claude-plugin/) carries
no gate code: its launcher finds this checkout through the install pointer and hands every
hook here, so the gates, their state formats and the doctrine are always the ones of the
daemon that is actually installed. Contract v1 with the launcher:

    argv   [<this file>, <hook name>]      read | bash | powershell | clew | subagent |
                                           session-start (launch.py's GATES, and that one)
    stdin  the hook's JSON, untouched      (the gates read it themselves)
    stdout what the hook prints            (whole, or nothing)
    exit   0, always                       (NFR-2: a plugin failure never blocks a tool)

What it does depends on the wiring mode (igorlm/integration.py, the only reader):

    settings  defer: the settings.json hooks and the CLAUDE.md block do the work. The gate
              hooks print nothing; session-start prints one systemMessage saying so.
    plugin    the gate hooks run the existing gate script in this process with runpy, with
              the outcome settings.json gets (read_gate.py directly: where settings.json
              registers read_gate.sh, the shim only adds the "always exit 0" this entry
              already guarantees); session-start emits the
              doctrine (docs/claude-instructions.md) as additionalContext, records the
              heartbeat doctor reads, and adds a systemMessage when the daemon does not answer.

A gate's stdout is collected and written only when the gate finished as Claude Code would
read it from settings.json: returned or exited 0, or any exit for read (the Read hook exits 0
whatever read_gate.py did, on every system: igorlm/gates/launch.py). Claude Code ignores the JSON of a hook that exits non-zero, and this
entry always exits 0, so for the other gates a non-zero exit, like a raise, prints nothing. A doctrine
over Claude Code's 10,000-character SessionStart cap is never injected: past the cap Claude
Code keeps only a 2,000-character preview, so the entry says so instead (plan F-7, EC-8).

Stdlib only, on the system Python (python3 on Linux, python on Windows), which the
launcher's hooks.json command picks; the gates' scripts are launch.py's table.
"""
import contextlib
import io
import json
import os
import runpy
import sys
import types

# The checkout this file lives in; its package goes after the stdlib on sys.path, never ahead.
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.append(_REPO)

# Hooks whose settings.json command exits 0 whatever the gate did (the Read hook's promise).
ALWAYS_EXIT_ZERO = frozenset({"read"})
SESSION_START = "session-start"
DOCTRINE = os.path.join(_REPO, "docs", "claude-instructions.md")
SESSIONSTART_CAP = 10_000       # Claude Code's additionalContext limit (F-7)
DEFER_MESSAGE = ("IgorLM plugin installed but this machine uses settings.json wiring; run "
                 "`igorlmctl integration plugin`")
DAEMON_DOWN_MESSAGE = "IgorLM daemon not answering — `igorlmctl doctor`"


def run_gate(name: str) -> str:
    """The stdout of gate `name` run in-process as __main__ (stdin is the hook's), as Claude
    Code would take it from the settings.json hook: "" when the gate raised, and "" when it
    exited non-zero unless `name` is in ALWAYS_EXIT_ZERO."""
    buffer = io.StringIO()
    try:
        from igorlm.gates import launch
        with contextlib.redirect_stdout(buffer):
            try:
                runpy.run_path(launch.script(name, _REPO), run_name="__main__")
            except SystemExit as stop:
                if stop.code not in (None, 0) and name not in ALWAYS_EXIT_ZERO:
                    return ""
    except BaseException:           # a broken or missing gate: fail open, print nothing
        return ""
    return buffer.getvalue()


def _doctrine() -> tuple[str, str]:
    """(text, problem): the doctrine, or "" and why it is not injected."""
    try:
        with open(DOCTRINE, encoding="utf-8") as f:
            text = f.read()
    except (OSError, ValueError) as e:
        return "", f"IgorLM doctrine not injected: {DOCTRINE} unreadable ({type(e).__name__})"
    if not text.strip():
        return "", f"IgorLM doctrine not injected: {DOCTRINE} is empty"
    # Characters of the string, as the cap counts them (F-7: the additionalContext string). The
    # JSON escaping of the non-ASCII characters adds ~3%; T-10's 9,900 leaves room for it.
    if len(text) > SESSIONSTART_CAP:
        return "", (f"IgorLM doctrine not injected: {DOCTRINE} is {len(text):,} characters, "
                    f"over Claude Code's {SESSIONSTART_CAP:,}-character SessionStart limit "
                    "(trim it; tests/test_doctrine_budget.py)")
    return text, ""


def _daemon_up() -> bool:
    """subagent_brief's liveness probe (the gates' rule); a broken probe counts as down."""
    try:
        from igorlm.gates import subagent_brief
        return subagent_brief.daemon_up()
    except Exception:
        return False


def _heartbeat(integration: types.ModuleType) -> None:
    """Record this session start for doctor; a state error never costs the doctrine."""
    try:
        integration.write_heartbeat(os.environ.get("CLAUDE_PLUGIN_ROOT", ""))
    except Exception:
        pass


def session_start(mode: str, integration: types.ModuleType) -> dict:
    """The SessionStart hook output for `mode`."""
    if mode != integration.PLUGIN_MODE:
        return {"systemMessage": DEFER_MESSAGE}
    _heartbeat(integration)
    text, problem = _doctrine()
    out, messages = {}, [problem] if problem else []
    if text:
        out["hookSpecificOutput"] = {"hookEventName": "SessionStart", "additionalContext": text}
    if not _daemon_up():
        messages.append(DAEMON_DOWN_MESSAGE)
    if messages:
        out["systemMessage"] = "\n".join(messages)
    return out


def dispatch(argv: list[str]) -> str:
    """What to print for the hook named in argv (contract v1); "" for anything unknown."""
    from igorlm.gates import launch
    if len(argv) != 2 or (argv[1] not in launch.GATES and argv[1] != SESSION_START):
        return ""
    from igorlm import integration
    mode = integration.mode()
    if argv[1] == SESSION_START:
        return json.dumps(session_start(mode, integration)) + "\n"
    if mode != integration.PLUGIN_MODE:
        return ""
    return run_gate(argv[1])


def main(argv: list[str] | None = None) -> int:
    """Print the hook's output (whole, or nothing) and return 0, whatever happens."""
    try:
        text = dispatch(sys.argv if argv is None else argv)
        if text:
            sys.stdout.write(text)
            sys.stdout.flush()
    except BaseException:           # NFR-2: never a traceback, never a non-zero exit
        _silence_stdout()
    return 0


def _silence_stdout() -> None:
    """Point stdout at /dev/null (subagent_brief's rule, copied: it must work when that module
    cannot be imported), so the interpreter's exit flush of output the reader never took
    cannot turn the exit status non-zero."""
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
