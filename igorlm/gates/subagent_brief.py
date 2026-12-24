#!/usr/bin/env python3
"""subagent_brief.py — SubagentStart hook (user-scope ~/.claude/settings.json, all agents).

WHY THIS EXISTS. Measured 2026-10-13 over a month of transcripts: subagents make 5.1
IgorLM calls per 100 direct reads against 8.9 in main sessions, and they do about 90% of
all direct reads. The doctrine sits in ~/.claude/CLAUDE.md, far from a subagent's task
prompt. This hook puts a ~300-word briefing (docs/subagent-briefing.md, read from this
checkout at run time, never copied) into every subagent's context at launch:

    {"hookSpecificOutput":{"hookEventName":"SubagentStart","additionalContext":<briefing>}}

It briefs only while the daemon port answers (the gates' rule: never steer Claude to a dead
IgorLM), and never the built-in agents that have no MCP tools. Every firing appends one
line to the briefing log (igorlm/briefing_log.py), which the effectiveness report reads
to split briefed from unbriefed subagents (R4).

NEVER BREAKS A LAUNCH. Bad input, a missing or oversized doc, an unwritable state dir or any
other error: exit 0, and stdout is either the whole payload or nothing. A state error still
briefs. Stdlib only, on the system Python, importing nothing but igorlm.briefing_log and,
when it probes, the host layer's port probe (igorlm.hostos.ports: about a millisecond whether
the port is open or closed, on Linux and on Windows); measured median ~20 ms on Linux
(tests/test_subagent_brief.py T-17).
"""
import json
import os
import sys

# Imported the bash_gate/clew_state way, after the stdlib on sys.path. Any failure (the hook
# copied alone, a broken checkout) means no log line, never a crash and never a lost briefing.
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.path.append(_REPO)                        # after the stdlib, never ahead of it
    from igorlm import briefing_log
except Exception:
    briefing_log = None

DOC = os.path.join(_REPO, "docs", "subagent-briefing.md")
# The daemon's port, overridable like bash_gate's so a test can point at a throwaway stub.
DEFAULT_DAEMON_PORT = 1236
MAX_CHARS = 3000                # NFR-2: ~750 tokens; a longer doc injects nothing, never a cut
# Built-in agent types that get no MCP tools, so a briefing about IgorLM would only mislead.
NO_MCP_AGENTS = frozenset({"statusline-setup", "claude-code-guide"})


def payload(text):
    """The exact stdout Claude Code reads: compact JSON, the doc as additionalContext."""
    return json.dumps({"hookSpecificOutput": {"hookEventName": "SubagentStart",
                                              "additionalContext": text}},
                      separators=(",", ":"))


def daemon_up():
    """True when something accepts a TCP connection on the daemon port (the host layer's
    bounded probe, imported here so that a firing that never probes does not pay for it) and
    Claude Code has IgorLM's server (gates/client.py: a subagent without the tools gets no
    briefing about them). A malformed IGORLM_DAEMON_PORT, or a checkout without the probe,
    is an error main() swallows, so it can never fail the launch."""
    port = int(os.environ.get("IGORLM_DAEMON_PORT") or DEFAULT_DAEMON_PORT)
    from igorlm.gates import client
    from igorlm.hostos import ports
    return ports.port_open(port) and client.has_server(port)


def _read_input():
    """The hook's stdin as a JSON object, or None for empty, malformed or non-object input."""
    try:
        inp = json.loads(sys.stdin.buffer.read())     # bytes: UTF-8 on every system
    except ValueError:
        return None
    return inp if isinstance(inp, dict) else None


def _read_doc():
    """The briefing text, or "" when the doc is missing or unreadable."""
    try:
        with open(DOC, encoding="utf-8") as f:
            return f.read()
    except (OSError, ValueError):
        return ""


def decide(inp, text, is_up=daemon_up):
    """(briefed, why) for one firing. Cheap checks first; the port is probed last."""
    if inp is None:
        return False, "bad-input"
    agent_type = inp.get("agent_type")
    if isinstance(agent_type, str) and agent_type in NO_MCP_AGENTS:
        return False, "no-mcp-tools"
    if not text.strip():
        return False, "no-doc"
    if len(text) > MAX_CHARS:
        return False, "oversize"
    if not is_up():
        return False, "daemon-down"
    return True, "ok"


def _log(inp, briefed, why):
    """One log line; any failure (no module, unwritable state) is swallowed."""
    try:
        briefing_log.append(briefing_log.record(inp, briefed, why))
    except Exception:
        pass


def _silence_stdout():
    """Point stdout at /dev/null, so the interpreter's exit flush of a payload the reader
    never took cannot fail the exit status (120) after main() has returned 0."""
    try:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except Exception:
        pass


def _emit(text):
    """Write the whole payload; on a closed pipe, silence stdout and carry on to the log."""
    try:
        sys.stdout.write(payload(text) + "\n")
        sys.stdout.flush()
    except OSError:
        _silence_stdout()


def main():
    """Brief (maybe), then log. Always returns 0; prints the whole payload or nothing."""
    try:
        inp = _read_input()
        text = _read_doc()
        briefed, why = decide(inp, text)
        if briefed:
            _emit(text)
        _log(inp, briefed, why)
    except BaseException:
        _silence_stdout()
    return 0


if __name__ == "__main__":
    sys.exit(main())
