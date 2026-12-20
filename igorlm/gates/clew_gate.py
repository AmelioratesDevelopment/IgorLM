#!/usr/bin/env python3
"""clew_gate.py — the clew gate (PreToolUse hook on clew's `dossier`, matcher
`mcp__(plugin_clew_)?clew__dossier`; feature_offset_gaps_round2 FR-3.3, 2026-11-06).

WHY. A direct dossier pulls 10-40 KB of clew JSON into Claude's context, and over 30 days
direct dossier calls (674, 1.9M tokens) still outnumbered clew_digest (577), which answers
the same structural question server-side and returns only the answer. The gate sends a
direct dossier in a clew-INDEXED repo to clew_digest (clew_explore for a walk, depth >= 2).

The decision, cheapest first; every escape lets the dossier through:
  * the kill switch <state>/gates.off,
  * not a dossier input (another tool, or no subject clew would take),
  * the repo: `target` when it names a path, else the hook's cwd, up to its root
    (clew_state.repo_root, the root clew_digest derives); a slug target allows,
  * not indexed (clew_state.lookup, the same rule clew_digest accepts),
  * a grant on that root from the last 10 minutes: the daemon writes one when clew_digest
    or clew_explore failed or found nothing (NOT_FOUND), so the fallback dossier passes,
  * the identical call from the same session repeated 1-120 s after its denial (the insist
    escape: Claude needs the verbatim body to edit or quote),
  * IgorLM down (the daemon's port or the balancer's /status), asked last, so an allow
    never waits on the probe.
Otherwise the denial is journaled (a `deny` record, so the repeat can pass) and then given:
gate_kinds.clew_dossier's redirect, within 400 chars unless the call itself needs more. A journal that cannot be written or
read allows. NEVER BREAKS A DOSSIER: bad input, a missing package, any exception: no
output, exit 0. Stdlib only: it runs on the system python3.
"""
import json
import os
import re
import sys
import time

# Imported the read_gate way, after the stdlib on sys.path. Any failure (the gate copied
# alone, a broken checkout) means no decision: the dossier passes.
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.path.append(_REPO)                        # after the stdlib, never ahead of it
    from igorlm import clew_state, gate_journal, gate_kinds, view_policy
except Exception:
    view_policy = None

DOSSIER_TOOL = re.compile(r"mcp__(plugin_clew_)?clew__dossier")   # the registered matcher


def _subjects(tool_input):
    """The dossier's subject as a list of names, or None when it has none clew takes."""
    subject = tool_input.get("subject")
    names = [subject] if isinstance(subject, str) else subject
    if not isinstance(names, list) or not names:
        return None
    if not all(isinstance(n, str) and n.strip() for n in names):
        return None
    return [n.strip() for n in names]


def _int_arg(tool_input, key, default):
    value = tool_input.get(key, default)
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def repo_for(tool_input, cwd):
    """The repo root a dossier call asks about: its `target` when that is a path on this
    host, else the hook's cwd; None when the target is not a path (a clew slug)."""
    target = tool_input.get("target")
    where = target if target not in (None, "") else cwd
    if not isinstance(where, str):
        return None
    path = os.path.expanduser(where)
    if not (os.path.isabs(path) and os.path.exists(path)):
        return None
    return clew_state.repo_root(path)


def _target_root(inp, tool_input):
    """The clew-indexed repo root this dossier asks about, else None (not a path, or not
    indexed: clew_state.lookup, the rule clew_digest accepts)."""
    root = repo_for(tool_input, inp.get("cwd") or os.getcwd())
    return root if root is not None and clew_state.lookup(root).indexed else None


def _insist_key(inp, tool_input):
    """The key of this exact call: the session and the canonical tool input."""
    canonical = json.dumps(tool_input, sort_keys=True, default=str)
    return gate_journal.input_key(inp.get("session_id"), gate_kinds.CLEW_DOSSIER, canonical)


def _escaped(records, root, key, now):
    """An unreadable journal (None), a fresh grant on the root, or the insist repeat."""
    return (records is None or gate_journal.has_grant(records, root, now)
            or gate_journal.denied_recently(records, key, now))


def _deny(inp, tool_input, subjects, root, key, state, now):
    """Journal the denial, then return its text; None when the record cannot be written
    (no repeat could pass, so the dossier does now)."""
    record = gate_journal.record(gate_journal.DENY, root, session=inp.get("session_id") or None,
                                 key=key, now=now)
    try:
        gate_journal.write([record], state)
    except OSError:
        return None
    qualified = tool_input.get("qualified")
    return gate_kinds.clew_dossier(root, subjects, _int_arg(tool_input, "depth", 1),
                                   qualified if isinstance(qualified, str) else "")


def decide(inp, up, state=None, now=None):
    """The denial text for one hook input, or None to let the dossier through. `up` says
    whether IgorLM answers: a bool, or a callable asked only when about to deny. `state`
    is the gate journal's directory (default ~/.local/state/igorlm), `now` the clock."""
    if view_policy is None or not isinstance(inp, dict) or view_policy.killed(state):
        return None
    tool_input = inp.get("tool_input")
    if not (isinstance(tool_input, dict) and DOSSIER_TOOL.fullmatch(str(inp.get("tool_name")))):
        return None
    subjects = _subjects(tool_input)
    root = _target_root(inp, tool_input) if subjects else None
    if root is None:
        return None
    now = time.time() if now is None else now
    key = _insist_key(inp, tool_input)
    if _escaped(gate_journal.tail_records(state), root, key, now):
        return None
    if not (up() if callable(up) else up):
        return None
    return _deny(inp, tool_input, subjects, root, key, state, now)


def main():
    """Read the hook input, print a deny when the rule fires; never raise, never block."""
    try:
        text = decide(json.load(sys.stdin.buffer), up=view_policy.Health().up)   # UTF-8 bytes
    except Exception:                             # NFR-G2: a gate that raises blocks the call
        return
    if text:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                                 "permissionDecision": "deny",
                                                 "permissionDecisionReason": text}}))


if __name__ == "__main__":
    main()
