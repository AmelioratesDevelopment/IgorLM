#!/usr/bin/env python3
"""IgorLM routing mode — which balancer policy ids the daemon sends work to.

One IgorLM daemon serves every Claude Code session on the machine, so the mode is a
DAEMON-WIDE setting, not a per-call parameter: the dashboard and
`igorlmctl mode` write it to a state file and server.py reads that file on every
call — switching never needs a restart. Stdlib plus igorlm.backends: `igorlmctl`
runs it on the system python3, the daemon on its venv, and both import this file.

Modes map Claude's two model keys ("fast" = reasoning suppressed, the default for
extraction; "smart" = reasoning on, for judgment calls) onto the balancer's policy ids
(igorlm/balancer.py POLICIES, derived from backends.toml — see backends.py). Every
mode needs BOTH a fast and a smart policy that route the same way. An engine serves fast
work by one of two methods (backends.fast_method): its runtime honours
reasoning_effort=none (suppresses_reasoning = true), or, for an engine reached through
LM Link, which strips that field, the balancer appends an empty-think assistant prefill
(suppression = "assistant-prefill", feature_fast_overflow_remote). With either on the
remote engine every mode is available, and local-first's fast work overflows to it.

    local-first   least-busy, ties → local; the remote engine takes overflow (default)
    remote-first  least-busy, ties → the remote engine; local takes overflow
    balanced      round-robin — every request alternates machines
    local-only    pinned to this machine
    remote-only   pinned to the remote engine

A mode is AVAILABLE only when BOTH policy ids it names exist in the derived table, and
there are two independent ways for one to be missing — see unavailable_reason(), which
tells them apart because they need opposite fixes:

  * the SMART id is missing  -> the engine that mode routes to is not configured at all
                                (add [engine.remote] to backends.toml)
  * the FAST id is missing   -> no configured engine that could serve it has a fast
                                method, so no "*-fast" id is derivable. Adding an engine
                                cannot help; the fix is a fast method on an engine:
                                suppresses_reasoning = true where the runtime really does
                                honour reasoning_effort, else suppression =
                                "assistant-prefill".

The second case is reachable from a perfectly legal single-engine config — README.md
explicitly invites suppresses_reasoning = false when a runtime ignores reasoning_effort
— and it leaves ALL FIVE modes unavailable, local-only included. Refusing is correct
(NFR-4: never silently downgrade "fast" to a reasoning policy); blaming a missing
[engine.remote] was not.

Once a model list is saved (models.json exists, feature_lmstudio_multi_engine FR-3/EC-18),
routing follows that list and the mode no longer applies: write_mode() refuses, naming the
Settings page and `igorlmctl models`, and writes nothing. Before a save it is unchanged.

CLI:  routing_mode.py get | set <mode> | list
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import backends
from igorlm import setting

MODES = {
    "local-first":  {"label": "Local first, overflow → the remote engine",
                     "fast": "balanced-fast",        "smart": "balanced"},
    "remote-first": {"label": "The remote engine first, overflow → local",
                     "fast": "balanced-remote-fast", "smart": "balanced-remote"},
    "balanced":     {"label": "Balanced (round-robin)",
                     "fast": "balanced-rr-fast",     "smart": "balanced-rr"},
    "local-only":   {"label": "Local only",
                     "fast": "local-fast",           "smart": "local"},
    "remote-only":  {"label": "The remote engine only",
                     "fast": "remote-fast",          "smart": "remote"},
}
DEFAULT = "local-first"
STATE_FILE = os.environ.get("IGORLM_MODE_FILE",
                            os.path.expanduser("~/.local/state/igorlm/mode"))


def policies(mode):
    m = MODES[mode]
    return {"fast": m["fast"], "smart": m["smart"]}


def label(mode):
    return MODES[mode]["label"]


def available(engines=None):
    """Which modes are usable right now, as a full {mode: bool} dict — ALWAYS all
    five keys, so callers (the page, the CLI) never need to special-case a missing
    one. A mode is available when both policy ids it names (fast and smart) exist
    in backends.policies_for(), which is derived from configured engine NAMES only
    — engines may be name-only dicts like [{"name": "local"}].

    On backends.ConfigError (no usable backends.toml) only the two modes that need
    no remote engine — local-first and local-only — are reported available."""
    if engines is None:
        try:
            engines = backends.load()
        except backends.ConfigError:
            return {"local-first": True, "remote-first": False, "balanced": False,
                    "local-only": True, "remote-only": False}
    pol = backends.policies_for(engines)
    return {mode: spec["fast"] in pol and spec["smart"] in pol
            for mode, spec in MODES.items()}


# The two ways an engine becomes fast-capable (backends.fast_method), named in every refusal.
_FAST_METHODS = ("Set suppresses_reasoning = true only if its runtime really honours "
                 "reasoning_effort; if it does not (e.g. an engine reached through LM Link), "
                 'declare suppression = "assistant-prefill" with the model family\'s empty '
                 "think block as suppression_prefill")


def unavailable_reason(mode, engines=None):
    """Why `mode` cannot be used, as (short, fix) — ("", "") when it IS available.

    `short` is a menu-width phrase for a greyed-out choice; `fix` is the
    sentence to put in a refusal. Both name the ACTUAL cause: which of the two failures
    happened is derived, not hardcoded, from which of the mode's two policy ids the
    table is missing (see the module docstring).

    A smart id is emitted for every configured engine unconditionally, so a missing
    smart id can only mean that engine is absent from backends.toml. A missing fast id
    with the smart id present can only mean suppression — and the smart twin, which we
    DO have, carries the "pin" that says whether one named engine or every engine is at
    fault.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of: {', '.join(MODES)}")
    spec = MODES[mode]
    if engines is None:
        try:
            engines = backends.load()
        except backends.ConfigError as e:
            return "needs an engine config", f"no usable backends.toml: {e}"
    pol = backends.policies_for(engines)
    if spec["smart"] not in pol:
        absent = [n for n in backends.VALID_NAMES
                  if n not in {e["name"] for e in engines}]
        names = ", ".join(f"[engine.{n}]" for n in absent) or "another engine"
        return (f"needs {names}",
                f"add {names} to backends.toml to unlock it — {mode!r} routes to an "
                f"engine that is not configured, so its {spec['smart']!r} policy id "
                f"does not exist")
    if spec["fast"] not in pol:
        pin = pol[spec["smart"]].get("pin")
        if pin:
            return ("needs a fast method",
                    f"give [engine.{pin}] in backends.toml a fast method — it has none "
                    f"today, so the pinned {spec['fast']!r} policy id cannot exist. "
                    f"{_FAST_METHODS} (see docs/remote-engine.md); adding another engine "
                    f"cannot create a pinned fast id")
        return ("needs a fast method",
                f"give an engine a fast method — no configured engine has one, so NO "
                f"'*-fast' policy id is derivable and every mode, including local-only, is "
                f"unavailable. {_FAST_METHODS}. Adding [engine.remote] cannot create "
                f"{spec['fast']!r}")
    return "", ""


def _setting():
    """The mode as a setting.Setting (state file > $IGORLM_MODE > DEFAULT). The path is read
    at call time: STATE_FILE is a module attribute that tests and engine_mix re-point."""
    return setting.Setting("mode", DEFAULT, "IGORLM_MODE", lambda: STATE_FILE, values=MODES)


def read_mode():
    """(mode, note). The state file wins, then $IGORLM_MODE, then DEFAULT. Garbage in
    either falls back to the next source and DEFAULT, with a note naming the offender —
    never silently, so doctor()/status can show why the mode is not what someone set."""
    return _setting().read()


SAVED_REFUSAL = "routing follows your model list now: igorlmctl models / Settings"


def write_mode(mode, engines=None):
    """Write `mode` to the state file, or ValueError naming the fix: an unknown or unavailable
    mode, or a saved model list (the one refusal every writer shares)."""
    if backends.selection_source() == "saved":
        raise ValueError(SAVED_REFUSAL)
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of: {', '.join(MODES)}")
    if not available(engines)[mode]:
        # NOT a fixed "add [engine.remote]": with suppresses_reasoning = false on the
        # only engine, that advice is simply wrong — no remote engine can create
        # `local-fast`. unavailable_reason() distinguishes the two causes.
        _short, fix = unavailable_reason(mode, engines)
        raise ValueError(f"{mode!r} is not available — {fix}")
    _setting().write(mode)                 # atomic: the daemon never sees a torn write


def _print_list():
    """`list`: every mode, the current one starred; after a save, the pointer to the model
    list instead (exit 1)."""
    if backends.selection_source() == "saved":
        print(SAVED_REFUSAL, file=sys.stderr)
        return 1
    cur, _ = read_mode()
    avail = available()
    for m, spec in MODES.items():
        suffix = "" if avail[m] else f"  ⚠ {unavailable_reason(m)[0]}"
        print(f"{'*' if m == cur else ' '} {m:13} {spec['label']:40} "
              f"fast→{spec['fast']}  smart→{spec['smart']}{suffix}")
    return 0


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "get"
    if cmd == "get":
        mode, note = read_mode()
        print(mode)
        if note:
            print(note, file=sys.stderr)
        return 0
    if cmd == "list":
        return _print_list()
    if cmd == "set" and len(argv) == 3:
        try:
            write_mode(argv[2])
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"mode: {argv[2]} — {label(argv[2])}")
        return 0
    print(__doc__.strip().splitlines()[-1], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
