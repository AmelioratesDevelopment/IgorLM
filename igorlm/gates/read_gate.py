#!/usr/bin/env python3
"""read_gate.py — the Read gate's decision (PreToolUse hook on Read: run by read_gate.sh on
Linux, the path registered there since 2026-08-20, and started directly on Windows, which has
no `#!` and needs no bash for it; igorlm/gates/launch.py states both commands).

Two rules, both redirecting understanding-reads to the local LLM, both inert while IgorLM
is down (the daemon's port or the balancer's /status does not answer):

  * whole-file (since 2026-08-20, decisions unchanged): a Read without offset/limit of a
    file over 300 lines or 32 KB that fits the local window is sent to locate (WHERE) or
    digest (HOW). Images, PDFs and notebooks pass: Read renders them.
  * ranged (feature_igorlm_share_boost FR-8, 2026-10-19): a Read with offset/limit whose
    span is over 120 lines AND over 6 KB (the defaults; view_policy's knob changes them, and
    the denial text quotes the number in force) is sent to locate, whose excerpt=True hands
    the verified lines back in the same call, unless igorlm/view_policy
    exempts it: an instruction path, a file modified in the last 20 minutes, a range
    IgorLM cited in the last 30 minutes (±20 lines), an IgorLM failure on it in the last
    10 minutes, a file over locate's 200 KB cap, or the identical Read denied in the last
    120 s (the insist escape: repeat the Read to get exact text to edit or quote). Each
    denial is journaled first; when that cannot be written, the Read passes, since its
    escape could not work.

<state>/gates.off turns every gate off. NEVER BREAKS A READ: bad input, a missing file or
package, any exception, a stdout Claude Code already closed: no output, exit 0. This file
keeps that promise itself (main() lets nothing out), so it holds where the shim is not in
front of it; the shim adds only "exit 0 even without python3".
"""
import json
import os
import sys

# Imported the bash_gate/clew_state way, after the stdlib on sys.path. Any failure (the gate
# copied alone, a broken checkout) means no decision: the Read passes.
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.path.append(_REPO)                        # after the stdlib, never ahead of it
    from igorlm import gate_journal, gate_kinds, view_policy
    from igorlm.gates import launch
except Exception:
    view_policy = None

WHOLE_LINES, WHOLE_BYTES = 300, 32768
LINE_SCAN_BYTES = 300_000                         # lines are counted in this much of the file
MEDIA_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg", ".pdf", ".ipynb")


def _is_set(value):
    """The shell gate's jq rule: null, false and "" are unset; 0 is set. Never `in` a tuple
    holding False: 0 == False in Python (quality gate H1)."""
    return not (value is None or value is False or value == "")


def _ranged(tool_input):
    """A Read is ranged when offset or limit is set."""
    return _is_set(tool_input.get("offset")) or _is_set(tool_input.get("limit"))


def _count_lines(path):
    with open(path, "rb") as f:
        return f.read(LINE_SCAN_BYTES).count(b"\n")


def _whole_candidate(path):
    """(bytes, lines) of a file over the whole-file limits that Read cannot render itself
    (images, PDFs, notebooks), else None."""
    if not os.path.isfile(path) or path.lower().endswith(MEDIA_EXTS):
        return None
    size, lines = os.path.getsize(path), _count_lines(path)
    return None if lines <= WHOLE_LINES and size <= WHOLE_BYTES else (size, lines)


def _budget_chars(health):
    """The local window in chars (the shell gate's integer formula), None when the daemon or
    the balancer does not answer."""
    tokens = health.budget_tokens() if health.daemon_up() else None
    return None if tokens is None else (tokens - 15000) * 33 // 10


def whole_file_reason(path, health):
    """The whole-file rule's denial text, or None (decisions as read_gate.sh made them)."""
    found = _whole_candidate(path)
    budget = _budget_chars(health) if found else None
    if budget is None or found[0] > budget:
        return None
    size, lines = found
    return gate_kinds.read_whole(path, lines, size // 1024, budget // 1024,
                                 view_policy.lines_max())


def ranged_reason(path, tool_input, session, health):
    """The ranged rule's denial text, or None. A denial is journaled before it is given."""
    offset, limit = tool_input.get("offset"), tool_input.get("limit")
    steps = view_policy.read_steps(offset, limit)
    if steps is None:
        return None
    def key():                                    # asked only when the journal is consulted
        return gate_journal.input_key(session, os.path.realpath(path), offset, limit)

    verdict = view_policy.decide(path, steps, view_policy.READ, insist_key=key)
    if not verdict.deny or not health.up():
        return None
    try:
        gate_journal.write([gate_journal.record(gate_journal.DENY, path, session=session or None,
                                                key=key())])
    except OSError:
        return None                               # EC-A7: no escape could be offered
    s = verdict.span
    return gate_kinds.read_range(os.path.abspath(path), s.first, s.last, s.lines,
                                 s.nbytes // 1024, view_policy.lines_max())


def reason(inp):
    """The denial text for one hook input, or None to let the Read through."""
    if view_policy is None or not isinstance(inp, dict):
        return None
    tool_input = inp.get("tool_input") or {}
    path = tool_input.get("file_path")
    if not isinstance(path, str) or not path or view_policy.killed():
        return None
    health = view_policy.Health()
    if _ranged(tool_input):
        return ranged_reason(path, tool_input, inp.get("session_id"), health)
    return whole_file_reason(path, health)


def main():
    """Read the hook input, print a deny when a rule fires; never raise, never block, and
    leave nothing for the interpreter's exit to fail on: the exit status is 0."""
    try:
        text = reason(json.load(sys.stdin.buffer))     # bytes: UTF-8 on every system
        if text:
            sys.stdout.write(json.dumps(
                {"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                        "permissionDecision": "deny",
                                        "permissionDecisionReason": text}}) + "\n")
            sys.stdout.flush()
    except BaseException:                         # NFR-2: a gate that raises blocks the Read
        try:
            launch.silence_stdout()               # a deny the reader never took: exit 0, not 120
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
