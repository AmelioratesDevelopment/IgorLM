#!/usr/bin/env python3
"""capacity — the capacity footer's policy: what the tag says, when, and to whom.

WHY (feature_offset_gaps_phase5). Claude uses IgorLM one call at a time even when the local
stack has engines to spare. Every answer already ends with `[ms:<call_id>]`; this module lets
that tag carry one short, factual note, `[ms:<id> · k of n engines idle · w waiting]`: counts
only, no instruction, never an engine name, at most 80 characters inside the bracket. It is
switchable (off, on, auto), assigned to A/B arms, and measured in the effectiveness report's
`footer_ab` block against a holdout that gets the plain tag.

Pure policy, no network (server.py fetches the balancer's /status):

  snapshot(status)      the balancer's /status dict -> Capacity(idle, total, waiting); an engine
                        is "idle" when it is healthy, not found unreachable by the balancer's
                        probe (`reachable: false`; null or absent counts as before), and has a
                        free slot (spare capacity, so a two-slot engine with one call in flight
                        still counts); `waiting` is the balancer's queue length, None when the
                        balancer does not report one
  note(cap)             the counts as the footer's note
  should_show(mode, cap) off never, on always, auto when an engine is idle or the queue is empty
  decide(mode, cap, state, now, env)
                        (note or None, the ledger row's footer_* fields): arm `off` when the
                        mode or the counts say stay quiet or the balancer did not answer; else
                        the arm of the 30-minute time slot, `on` (shown) or `holdout` (the
                        plain tag), so the two arms compare like with like (EXPERIMENT)
  mode_setting / footer_mode / main
                        the mode as a Setting (<state>/footer, IGORLM_FOOTER, default auto)
                        and `igorlmctl footer`: switching needs no restart, the daemon reads
                        the file on every answer.

Stdlib only: `igorlmctl` runs it on the system python3. The command line runs as a
module from the repo root, `python3 -m igorlm.capacity [list|get|off|on|auto]` (what
`igorlmctl footer` does), not as a script: this module adds nothing to sys.path.
"""
import os
import sys
from typing import NamedTuple

from igorlm import answer_signals as sig
from igorlm import briefing_log
from igorlm import holdout
from igorlm import setting

MODES = ("off", "on", "auto")
DEFAULT_MODE = "auto"
MODE_ENV, MODE_FILE = "IGORLM_FOOTER", "footer"
MODE_HELP = {"auto": "show it only when an engine is idle or the queue is empty (default)",
             "on": "show it on every answer",
             "off": "never: the plain tag"}
MODE_LABELS = {"auto": "Auto (when an engine is idle)", "on": "On (every answer)",
               "off": "Off"}
NOTE_MAX = sig.FOOTER_NOTE_MAX
COUNT_CAP = 9_999                    # a larger count is shown as 9999+, so the note always fits
# The A/B (user decision 2026-11-06): 30% of 30-minute slots get the plain tag, for 14 days
# from the first call the footer would have been shown on; its own stamp and env prefix.
EXPERIMENT = holdout.Experiment("footer-holdout.json", "IGORLM_FOOTER", 0.30, 14)
BUCKET_S = 30 * 60


class Capacity(NamedTuple):
    """What the balancer reported: engines with a free slot, engines, queued requests
    (None when unreported)."""
    idle: int
    total: int
    waiting: object = None

    @property
    def known(self):
        """True when the payload listed at least one engine."""
        return self.total > 0


UNKNOWN = Capacity(0, 0, None)


def _is_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def is_answering(engine):
    """An engine the balancer has not marked down (`healthy`) and whose last probe did not
    find it refused or unreachable (`reachable`). An absent or null field counts as yes, so
    an older balancer's payload reads as it always did (bug_dashboard_followups FR-C4)."""
    return engine.get("healthy", True) is not False and engine.get("reachable") is not False


def _has_slot(engine):
    inflight = engine.get("inflight")
    return is_answering(engine) and (inflight if _is_count(inflight) else 0) < engine["limit"]


def _engines(status):
    """The engines in a /status payload: the backends that have slots (`limit` > 0), as the
    daemon's budget reading counts them; [] for anything unusable."""
    backends = status.get("backends") if isinstance(status, dict) else None
    if not isinstance(backends, list):
        return []
    return [b for b in backends
            if isinstance(b, dict) and _is_count(b.get("limit")) and b["limit"] > 0]


def snapshot(status):
    """The Capacity in a balancer /status payload. Anything unusable (not a dict, no engines,
    junk fields) is UNKNOWN, and a `waiting` that is not a count is None."""
    engines = _engines(status)
    if not engines:
        return UNKNOWN
    waiting = status.get("waiting")
    return Capacity(sum(1 for b in engines if _has_slot(b)), len(engines),
                    waiting if _is_count(waiting) else None)


def _count(n):
    return str(n) if n <= COUNT_CAP else f"{COUNT_CAP}+"


def note(cap):
    """The footer's note for `cap`: `k of n engines idle`, then ` · w waiting` when the
    balancer reports a queue. Counts only; fits NOTE_MAX characters whatever the numbers."""
    text = f"{_count(cap.idle)} of {_count(cap.total)} engines idle"
    if cap.waiting is not None:
        text += f"{sig.FOOTER_SEP}{_count(cap.waiting)} waiting"
    return text


def should_show(mode, cap):
    """Does `mode` put the note on this answer. `on` always; `auto` when the counts are known
    and an engine is idle or nothing is queued; `off` never."""
    if mode == "on":
        return True
    if mode != "auto":
        return False
    return cap.known and (cap.idle > 0 or cap.waiting == 0)


def _quiet(**fields):
    return None, dict({"footer_arm": "off", "footer_shown": False}, **fields)


def _counts(cap):
    fields = {"footer_idle": cap.idle, "footer_total": cap.total}
    if cap.waiting is not None:
        fields["footer_waiting"] = cap.waiting
    return fields


def decide(mode, cap, state, now=None, env=None):
    """(note or None, footer_* row fields) for one answer. `cap` is None when the balancer did
    not answer in time: the plain tag whatever the mode. Arm `off` also covers a mode that
    says stay quiet for these counts; the row still records them. A mode that says show gets
    the arm of the call's 30-minute slot: `on` shows the note, `holdout` withholds it. The
    window is stamped by the first such call."""
    if mode == "off" or cap is None:
        return _quiet()
    if not should_show(mode, cap):
        return _quiet(**_counts(cap))
    shown = EXPERIMENT.arm(state, now, env, bucket_s=BUCKET_S) == holdout.ARM_ON
    return (note(cap) if shown else None), dict(
        {"footer_arm": holdout.ARM_ON if shown else holdout.ARM_HOLDOUT,
         "footer_shown": shown}, **_counts(cap))


def mode_setting(state=None):
    """The footer mode as a Setting: <state>/footer, then IGORLM_FOOTER, then DEFAULT_MODE."""
    return setting.Setting("footer mode", DEFAULT_MODE, MODE_ENV,
                           os.path.join(state or briefing_log.state_dir(), MODE_FILE),
                           values=MODES)


def footer_mode(state=None, env=None):
    """The footer mode in force. Never raises: a bad value is the default (mode_setting()
    .read() says why)."""
    return mode_setting(state).read(env)[0]


# ---- `igorlmctl footer` ---------------------------------------------------------------------
USAGE = "usage: footer [list | get | off | on | auto]"


def _list(state):
    current, note_text = mode_setting(state).read()
    print("capacity footer: [ms:<id> · k of n engines idle · w waiting] — counts "
          "only, never an engine name")
    for mode in ("auto", "on", "off"):
        print(f"{'*' if mode == current else ' '} {mode:5} {MODE_HELP[mode]}")
    if note_text:
        print(note_text, file=sys.stderr)
    return 0


def main(argv, state=None):
    """The `igorlmctl footer` command: list the modes (the current one marked), print the
    current one (`get`), or set it. Applies to the next answer, no restart. Exit 0, or 2 for
    bad usage or an unknown mode."""
    cmd = argv[0] if argv else "list"
    if len(argv) > 1 or cmd not in ("list", "get") + MODES:
        if len(argv) == 1:
            print(f"error: unknown footer mode {cmd!r}; expected one of: {', '.join(MODES)}",
                  file=sys.stderr)
        else:
            print(USAGE, file=sys.stderr)
        return 2
    knob = mode_setting(state)
    if cmd == "list":
        return _list(state)
    if cmd == "get":
        value, note_text = knob.read()
        print(value)
        if note_text:
            print(note_text, file=sys.stderr)
        return 0
    knob.write(cmd)
    print(f"footer: {cmd} — {MODE_HELP[cmd]}")
    return 0


if __name__ == "__main__":
    from igorlm.hostos import terminal as hostterminal
    hostterminal.utf8_streams()
    sys.exit(main(sys.argv[1:]))
