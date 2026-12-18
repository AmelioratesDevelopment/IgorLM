"""integration — who wires Claude Code to IgorLM, and the switch between the two ways.

WHY (feature_claude_code_plugin). IgorLM reaches Claude Code in one of two ways, never both:

    settings  install.sh step 10 writes this checkout's four hooks (the Read, Bash and clew
              gates and the SubagentStart briefing) into ~/.claude/settings.json, and step 11
              writes the doctrine block into ~/.claude/CLAUDE.md. The default.
    plugin    the IgorLM Claude Code plugin (claude-plugin/) runs the same gates and injects
              the doctrine at SessionStart. It finds this checkout through the install pointer
              ~/.local/state/igorlm/install.json.

A plugin's hook and an identical settings.json hook both run (plan fact F-4), so the mode is
ONE setting and this module is its only reader: install.sh steps 10-11, `igorlmctl
integration/update/uninstall`, server.doctor() and igorlm/gates/plugin_entry.py all ask
here. Both switches write the mode LAST, after the files are in the new shape:

  * to `plugin` (retire): back up, take out exactly this checkout's hooks and the managed
    doctrine block, then write the mode. A retire that fails part-way leaves the mode as it
    was. From settings it refuses, changing nothing, when CLAUDE.md holds a doctrine copy it
    cannot safely edit; already in plugin mode it still retires re-added hooks and only warns
    about such a copy.
  * to `settings`: install.sh's own steps 10-11 put the hooks and the doctrine back
    (`install.sh --claude-only --settings`, what `igorlmctl integration settings` runs), and
    only then does switch() write the mode, after checking that they are back.

Edits to settings.json and CLAUDE.md go through lib/hooks.sh and lib/doctrine.sh, one helper
each (_hooks_sh, _doctrine_sh), so the rules stay the installer's. Reading settings.json to
ask "is our hook there" is done here in Python (wired_hooks), with hooks_has's exact-command
rule; tests/test_integration_mode.py pins the two readers to the same files. A symlinked
settings.json or CLAUDE.md is edited at its target, so the link survives.

Linux only for now (hand-off H-1, H-4 and H-8 to feature_cross_platform). Stdlib only: the
plugin entry imports it on the system python3.

CLI (`python3 -m igorlm.integration ...`, run from the checkout):
    mode                     the resolved mode, alone on stdout (a note goes to stderr)
    show                     the mode, where it came from, and what it means
    switch plugin|settings [--check]
    pointer show|write|remove [--check]
    doctor                   the lines server.doctor() shows
Exit codes: 0 done, 1 failed, 2 usage, 3 refused (nothing changed).
"""
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from typing import NamedTuple

from igorlm import briefing_log, statefile
from igorlm.release import layout as release_layout
from igorlm.setting import Setting

# The root every registration names (feature_release_updates FR-12): <app>/current on a release
# install, whichever path this process was started through, else this checkout (resolved).
REPO = release_layout.stable_root(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SETTINGS_MODE, PLUGIN_MODE = MODES = ("settings", "plugin")
MODE_ENV = "IGORLM_CLAUDE_INTEGRATION"
MODE_FILE = "claude-integration"
POINTER_FILE = "install.json"
HEARTBEAT_FILE = "plugin-heartbeat.json"
BACKUP_SUBDIR = "backups"
POINTER_SCHEMA = 1
HEARTBEAT_SCHEMA = 1
# The launcher <-> entry contract (argv, stdin, exit code). Bumped only when that contract
# changes; the launcher (claude-plugin/scripts/igorlm_hook.py) carries its own copy and stays
# inert on a mismatch (FR-3).
CONTRACT = 1
HEARTBEAT_MAX_AGE_S = 7 * 24 * 3600     # FR-10: older than this, the plugin probably stopped
BASH_TIMEOUT_S = 30
OK, FAILED, USAGE, REFUSED = 0, 1, 2, 3
MANAGED_STATES = ("managed-current", "managed-stale")
UNSAFE_STATES = ("unmanaged", "duplicate")       # a copy retire must not edit (EC-6)
DOCTRINE_STATES = ("absent", "none") + UNSAFE_STATES + MANAGED_STATES
DOCTOR_INDENT = " " * 13                 # under the value column of doctor's "label      : "
WIRING_HELP = {
    SETTINGS_MODE: "this checkout's hooks in ~/.claude/settings.json, the doctrine in "
                   "~/.claude/CLAUDE.md",
    PLUGIN_MODE: "the IgorLM Claude Code plugin runs the hooks and injects the doctrine",
}


class WiringError(Exception):
    """A precondition or an edit of the Claude Code wiring failed; the message says which."""


class Hook(NamedTuple):
    """One row of lib/hooks.sh's hooks_table."""
    event: str
    matcher: str
    command: str
    name: str
    label: str
    timeout: int


class Outcome(NamedTuple):
    """What a switch did: an exit code (OK, FAILED, REFUSED, USAGE) and the lines to show."""
    code: int
    lines: list[str]


class _RetirePlan(NamedTuple):
    """What _apply changes: the files (link targets), this checkout's hooks present in
    settings.json, CLAUDE.md's new text (None: leave it), a line about a doctrine copy left
    alone (or ""), and the mode in force before the switch."""
    settings: str
    doc: str
    hooks: list[Hook]
    new_doc: str | None
    doc_note: str
    was: str


# ---- paths and the mode -----------------------------------------------------------------
def state_dir() -> str:
    """~/.local/state/igorlm under the current HOME: briefing_log's definition."""
    return briefing_log.state_dir()


def pointer_path() -> str:
    """The install pointer the plugin's launcher reads (FR-2)."""
    return os.path.join(state_dir(), POINTER_FILE)


def heartbeat_path() -> str:
    """Written by the plugin entry at each SessionStart in plugin mode (FR-8)."""
    return os.path.join(state_dir(), HEARTBEAT_FILE)


def backup_dir() -> str:
    """Where install.sh and this module copy settings.json and CLAUDE.md before an edit."""
    return os.path.join(state_dir(), BACKUP_SUBDIR)


def settings_path() -> str:
    """Claude Code's user settings file, ~/.claude/settings.json."""
    return os.path.join(os.path.expanduser("~"), ".claude", "settings.json")


def claude_md_path() -> str:
    """Claude Code's user memory file, ~/.claude/CLAUDE.md (where step 11 puts the doctrine)."""
    return os.path.join(os.path.expanduser("~"), ".claude", "CLAUDE.md")


def doctrine_src(root: str = REPO) -> str:
    """The doctrine text of the checkout at `root`."""
    return os.path.join(root, "docs", "claude-instructions.md")


def mode_setting() -> Setting:
    """The `claude-integration` setting: state file > IGORLM_CLAUDE_INTEGRATION > settings."""
    return Setting("claude integration", SETTINGS_MODE, MODE_ENV,
                   lambda: os.path.join(state_dir(), MODE_FILE), values=MODES)


def mode() -> str:
    """The mode in force now: "settings" or "plugin"."""
    return mode_setting().read()[0]


# ---- the install pointer -------------------------------------------------------------------
def pointer_record(root: str = REPO) -> dict:
    """The pointer's content for the checkout at `root`."""
    return {"schema": POINTER_SCHEMA, "root": root, "contract": CONTRACT}


def write_pointer(root: str = REPO) -> str:
    """Write the pointer for the checkout at `root` atomically (tmp, fsync, replace; no .bak)
    and return its path. OSError when it cannot be written."""
    path = pointer_path()
    statefile.save_text(path, json.dumps(pointer_record(root)) + "\n")
    return path


def read_pointer(path: str | None = None) -> tuple[dict | None, str]:
    """(record, note). record is {"schema", "root", "contract"} or None; note is "" when the
    file is simply absent, else why it was not usable (it names the file)."""
    path = path or pointer_path()
    try:
        with open(path, encoding="utf-8") as f:
            raw = f.read()
    except FileNotFoundError:
        return None, ""
    except (OSError, UnicodeDecodeError) as e:
        return None, f"{path} unreadable ({e})"
    try:
        data = json.loads(raw)
    except ValueError:
        return None, f"{path} is not JSON"
    problem = _pointer_problem(data)
    if problem:
        return None, f"{path}: {problem}"
    return {k: data[k] for k in ("schema", "root", "contract")}, ""


def _pointer_problem(data) -> str:
    if not isinstance(data, dict):
        return "not a JSON object"
    if type(data.get("schema")) is not int or data["schema"] != POINTER_SCHEMA:
        return f"schema {data.get('schema')!r}, this checkout reads {POINTER_SCHEMA}"
    if not isinstance(data.get("root"), str) or not os.path.isabs(data["root"]):
        return "root is not an absolute path"
    if type(data.get("contract")) is not int:
        return "contract is not an integer"
    return ""


def remove_pointer() -> bool:
    """Delete the pointer; True when there was one."""
    try:
        os.unlink(pointer_path())
        return True
    except FileNotFoundError:
        return False


# ---- the heartbeat -------------------------------------------------------------------------
def write_heartbeat(plugin_root: str, now: float | None = None) -> None:
    """Record a plugin SessionStart: when, and from which plugin directory."""
    stamp = time.time() if now is None else now
    record = {"schema": HEARTBEAT_SCHEMA, "ts": stamp, "plugin_root": plugin_root or ""}
    statefile.save_text(heartbeat_path(), json.dumps(record) + "\n")


def read_heartbeat() -> dict | None:
    """The last heartbeat record, or None when there is none or it is unreadable."""
    try:
        with open(heartbeat_path(), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("ts"), (int, float)):
        return None
    return data


# ---- the bash libs, one helper each --------------------------------------------------------
def _bash_lib(lib, script, *args, root=REPO):
    """`script` in bash with <root>/lib/<lib>.sh sourced, `args` as $1...; CompletedProcess.
    WiringError when bash cannot run or the lib cannot be sourced."""
    path = os.path.join(root, "lib", lib + ".sh")
    try:
        r = subprocess.run(["bash", "-c", 'set -uo pipefail; . "$0" || exit 99; ' + script,
                            path, *args], capture_output=True, text=True,
                           timeout=BASH_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as e:
        raise WiringError(f"could not run lib/{lib}.sh ({e})") from None
    if r.returncode == 99:
        raise WiringError(f"could not load {path}")
    return r


def _hooks_sh(script, *args, root=REPO):
    """The one way into lib/hooks.sh (feature_cross_platform H-4 replaces it here)."""
    return _bash_lib("hooks", script, *args, root=root)


def _doctrine_sh(script, *args, root=REPO):
    """The one way into lib/doctrine.sh (feature_cross_platform H-4 replaces it here)."""
    return _bash_lib("doctrine", script, *args, root=root)


# ---- hooks ---------------------------------------------------------------------------------
def hook_table(root: str = REPO, lib_root: str | None = None) -> list[Hook]:
    """lib/hooks.sh's hooks_table for `root`, as Hook rows, from `lib_root`'s lib/hooks.sh
    (`root`'s own by default). WiringError when it is unusable."""
    r = _hooks_sh('hooks_table "$1"', root, root=lib_root or root)
    if r.returncode != 0:
        raise WiringError(f"hooks_table failed: {r.stderr.strip()}")
    rows = []
    for line in r.stdout.splitlines():
        parts = line.split("|")
        if len(parts) != 6 or not parts[5].isdigit():
            raise WiringError(f"malformed hooks_table line {line!r}")
        rows.append(Hook(*parts[:5], int(parts[5])))
    if not rows:
        raise WiringError("hooks_table listed no hooks")
    return rows


def wired_hooks(rows: list[Hook], settings: str | None = None) -> list[Hook]:
    """The rows whose exact command is registered for their event in settings.json (the rule
    of lib/hooks.sh's hooks_has). WiringError when the file exists but is not JSON."""
    settings = settings or settings_path()
    try:
        with open(settings, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as e:
        raise WiringError(f"{settings} is not readable JSON ({e})") from None
    hooks = data.get("hooks") if isinstance(data, dict) else None
    return [row for row in rows if row.command in _commands(hooks, row.event)]


def _commands(hooks, event):
    """Every hook command registered for `event` in a settings.json "hooks" object."""
    groups = hooks.get(event) if isinstance(hooks, dict) else None
    if not isinstance(groups, list):
        return set()
    found = set()
    for group in groups:
        entries = group.get("hooks") if isinstance(group, dict) else None
        if isinstance(entries, list):
            found.update(h.get("command") for h in entries if isinstance(h, dict))
    return found


def _backup(path, dest=None):
    """Copy `path` into `dest` (backup_dir() by default) through hooks_backup; the copy's path.
    WiringError."""
    r = _hooks_sh('hooks_backup "$1" "$2"', path, dest or backup_dir())
    copy = r.stdout.strip()
    if r.returncode != 0 or not copy:
        raise WiringError(f"could not back up {path}")
    return copy


def retire_root_hooks(old_root: str, settings: str | None = None,
                      backups: str | None = None) -> list[str]:
    """Take ANOTHER root's IgorLM hooks out of settings.json (feature_release_updates FR-15:
    the checkout a migration leaves, or the release install a migration back to git leaves).
    The table and the edits are this tree's lib/hooks.sh, applied to `old_root`'s commands;
    settings.json is backed up (into `backups`) before the first edit, and hooks that are not
    `old_root`'s are never touched. Lines saying what was done; WiringError when the file
    cannot be read, backed up or edited."""
    settings = settings or settings_path()
    present = wired_hooks(hook_table(old_root, lib_root=REPO), settings)
    if not present:
        return [f"no hooks of {old_root} in {settings}"]
    if shutil.which("jq") is None:
        raise WiringError("jq is needed to edit settings.json (apt install jq)")
    lines = [f"backed up settings.json -> {_backup(settings, backups)}"]
    for hook in present:
        r = _hooks_sh('hooks_remove "$1" "$2" "$3"', settings, hook.event, hook.command)
        if r.returncode != 0:
            raise WiringError(f"could not edit {settings} to retire the {hook.name} hook of "
                              f"{old_root}")
        lines.append(f"retired the {hook.name} hook of {old_root}")
    return lines


# ---- the doctrine --------------------------------------------------------------------------
def doctrine_state(doc: str, src: str) -> str:
    """lib/doctrine.sh's classification of `doc` against the doctrine source `src`."""
    state = _doctrine_sh('doctrine_state "$1" "$2"', doc, src).stdout.strip()
    if state not in DOCTRINE_STATES:
        raise WiringError(f"doctrine_state gave {state!r} for {doc}")
    return state


def doctrine_advice(state: str, doc: str) -> str:
    """lib/doctrine.sh's one-line remediation for `state`."""
    return _doctrine_sh('doctrine_advice "$1" "$2"', state, doc).stdout.strip()


def stripped_doctrine(doc: str) -> str:
    """`doc`'s text without its managed block and without the one blank line install.sh step
    11 put before the block, so a later step 11 writes the block back where it was (exactly,
    when the text before the block ended in a newline, as step 11's own output does).
    WiringError unless `doc` holds exactly one BEGIN line followed by exactly one END line and
    lib/doctrine.sh's doctrine_unmarked agrees on the result (an unmatched BEGIN makes it drop
    everything after BEGIN, plan row 1.3)."""
    marks = _doctrine_sh('printf "%s\\n%s\\n" "$BEGIN_MARK" "$END_MARK"').stdout.splitlines()
    if len(marks) != 2:
        raise WiringError("lib/doctrine.sh does not define BEGIN_MARK and END_MARK")
    with open(doc, encoding="utf-8", newline="") as f:
        lines = f.read().splitlines(keepends=True)
    bare = [line.rstrip("\n") for line in lines]
    begins = [i for i, line in enumerate(bare) if line == marks[0]]
    ends = [i for i, line in enumerate(bare) if line == marks[1]]
    if len(begins) != 1 or len(ends) != 1 or ends[0] < begins[0]:
        raise WiringError(f"{doc} does not hold exactly one IGORLM:BEGIN ... END block; "
                          "remove the doctrine between the markers by hand")
    keep = lines[:begins[0]] + lines[ends[0] + 1:]
    unmarked = _doctrine_sh('doctrine_unmarked "$1"', doc)
    if unmarked.returncode != 0 or unmarked.stdout != "".join(keep):
        raise WiringError(f"lib/doctrine.sh reads the block in {doc} differently; "
                          "remove the doctrine between the markers by hand")
    if begins[0] > 0 and keep[begins[0] - 1] == "\n":
        del keep[begins[0] - 1]
    return "".join(keep)


# ---- retire (to plugin) --------------------------------------------------------------------
def _retire_plan(root):
    """(plan, refusal lines): what retire changes, or why it refuses. Raises WiringError for
    a precondition that fails (also a refusal: nothing has been written yet)."""
    was = mode()
    doc, settings = os.path.realpath(claude_md_path()), os.path.realpath(settings_path())
    state = doctrine_state(doc, doctrine_src(root))
    note = ""
    if state in UNSAFE_STATES:
        advice = (f"{doctrine_advice(state, doc)} (then switch: igorlmctl integration "
                  "plugin)")
        if was != PLUGIN_MODE:
            return None, [advice, f"Claude Code wiring stays {was}: nothing was changed"]
        note = f"{advice}; until then Claude sees the doctrine twice"
    present = wired_hooks(hook_table(root), settings)
    if present and shutil.which("jq") is None:
        raise WiringError("jq is needed to edit settings.json (apt install jq)")
    # A duplicate already in plugin mode still loses its managed block (well-formed, or
    # stripped_doctrine refuses); only the hand-pasted copy is left for the operator.
    strip = state in MANAGED_STATES or (state == "duplicate" and was == PLUGIN_MODE)
    new_doc = stripped_doctrine(doc) if strip else None
    return _RetirePlan(settings, doc, present, new_doc, note, was), []


def _planned_lines(plan):
    """The --check report of a retire plan."""
    lines = [f"would retire the {h.name} hook from {plan.settings}" for h in plan.hooks]
    lines += [] if plan.hooks else ["no settings.json hooks of this checkout to retire"]
    lines.append(_doc_line(plan, f"would remove the IgorLM doctrine block from {plan.doc}"))
    lines.append("would set Claude Code wiring: plugin")
    return lines


def _doc_line(plan, removed):
    """The CLAUDE.md line of a retire report: `removed` (with the note on a hand-pasted copy
    left alone, if any), that note alone, or that there is no block."""
    if plan.new_doc is not None:
        return removed + (f"; {plan.doc_note}" if plan.doc_note else "")
    return plan.doc_note or f"no IgorLM doctrine block in {plan.doc}"


def _apply(plan):
    """Back up, remove the hooks, strip the block, then write the mode (last)."""
    lines = []
    try:
        if plan.hooks:
            lines.append(f"backed up settings.json -> {_backup(plan.settings)}")
        if plan.new_doc is not None:
            lines.append(f"backed up CLAUDE.md -> {_backup(plan.doc)}")
    except WiringError as e:
        return Outcome(FAILED, lines + [f"{e}, so nothing was changed"])
    for hook in plan.hooks:
        r = _hooks_sh('hooks_remove "$1" "$2" "$3"', plan.settings, hook.event, hook.command)
        if r.returncode != 0:
            return Outcome(FAILED, lines + [_partial(f"could not edit {plan.settings} to retire "
                                                     f"the {hook.name} hook", plan.was)])
        lines.append(f"retired the {hook.name} hook from {plan.settings}")
    if not plan.hooks:
        lines.append("no settings.json hooks of this checkout to retire")
    elif wired_hooks(plan.hooks, plan.settings):
        return Outcome(FAILED, lines + [_partial(f"{plan.settings} still runs this checkout's "
                                                 "hooks", plan.was)])
    if plan.new_doc is not None:
        try:
            statefile.save_text(plan.doc, plan.new_doc,
                                mode=stat.S_IMODE(os.stat(plan.doc).st_mode))
        except OSError as e:
            return Outcome(FAILED, lines + [_partial(f"could not rewrite {plan.doc} ({e})",
                                                     plan.was)])
    lines.append(_doc_line(plan, f"removed the IgorLM doctrine block from {plan.doc} (the "
                                 "plugin's SessionStart hook delivers it)"))
    try:
        mode_setting().write(PLUGIN_MODE)
    except OSError as e:
        return Outcome(FAILED, lines + [_partial(f"could not write the mode ({e})", plan.was)])
    return Outcome(OK, lines + ["Claude Code wiring: plugin"])


def _partial(what, was):
    """The failure line of a retire that changed some files before it stopped."""
    return (f"{what}. Claude Code wiring stays {was}; put the settings.json wiring back with "
            "`igorlmctl integration settings`, or fix the cause and run "
            "`igorlmctl integration plugin` again")


def retire(check: bool = False, root: str = REPO) -> Outcome:
    """Switch to plugin: retire this checkout's hooks and the managed doctrine block, then
    write the mode. Idempotent. `check` reports and changes nothing. REFUSED (nothing changed)
    for an unmanaged or duplicate doctrine when the mode is not plugin yet, a malformed block
    or settings.json, or no jq."""
    try:
        plan, refusal = _retire_plan(root)
    except (OSError, WiringError) as e:
        return Outcome(REFUSED, [f"{e}", f"Claude Code wiring stays {mode()}: nothing was "
                                         "changed"])
    if refusal:
        return Outcome(REFUSED, refusal)
    if check:
        return Outcome(OK, _planned_lines(plan))
    return _apply(plan)


# ---- restore (to settings) -----------------------------------------------------------------
def settings_wiring_gaps(root: str = REPO) -> list[str]:
    """What the settings.json wiring still lacks for the checkout at `root`: each hook not
    registered, and a CLAUDE.md with no doctrine. Empty when steps 10-11 put it all back."""
    rows = hook_table(root)
    present = wired_hooks(rows)
    gaps = [f"the {h.name} hook is not in {settings_path()}" for h in rows if h not in present]
    if doctrine_state(claude_md_path(), doctrine_src(root)) in ("absent", "none"):
        gaps.append(f"{claude_md_path()} holds no IgorLM doctrine")
    return gaps


def _restore(check):
    """Write `settings` once steps 10-11 have put the wiring back; the mode stays otherwise,
    so the plugin keeps running the gates."""
    if check:
        return Outcome(OK, ["would set Claude Code wiring: settings"])
    try:
        gaps = settings_wiring_gaps()
    except WiringError as e:
        gaps = [str(e)]
    if gaps:
        return Outcome(FAILED, gaps + [f"Claude Code wiring stays {mode()}: steps 10-11 did not "
                                       "put the settings.json wiring back (is the claude CLI "
                                       "on PATH?)"])
    try:
        mode_setting().write(SETTINGS_MODE)
    except OSError as e:
        return Outcome(FAILED, [f"could not write the mode ({e})"])
    return Outcome(OK, ["Claude Code wiring: settings"])


def switch(target: str, check: bool = False) -> Outcome:
    """Switch the wiring to `target`. To settings, the hooks and the doctrine must already be
    back (install.sh --claude-only --settings runs its steps 10-11 first, then this)."""
    if target == PLUGIN_MODE:
        return retire(check)
    if target == SETTINGS_MODE:
        return _restore(check)
    return Outcome(USAGE, [f"unknown wiring {target!r}: settings or plugin"])


# ---- doctor --------------------------------------------------------------------------------
def doctor_lines(now: float | None = None) -> list[str]:
    """server.doctor()'s "wiring" lines: the mode and its source and, in plugin mode, a
    warning for an unusable pointer, a missing or stale heartbeat, and this checkout's hooks
    still in settings.json (every gate would run twice). Never raises."""
    try:
        value, note, source = mode_setting().resolve()
        head = (f"wiring     : {value} ({source}) — {WIRING_HELP[value]}; igorlmctl "
                "integration" + (f"  {note}" if note else ""))
        if value != PLUGIN_MODE:
            return [head]
        return [head] + [DOCTOR_INDENT + w for w in _plugin_warnings(now)]
    except (OSError, ValueError, WiringError) as e:
        return [f"wiring     : unknown ({type(e).__name__}: {e})"]


# Each warning below is a literal starting "⚠ ", so tests/test_answer_signals.py T-07 checks
# it against answer_signals.WARNING_PHRASES (listed there as doctor lines, unflagged).
def _plugin_warnings(now):
    warnings = []
    pointer, note = read_pointer()
    if pointer is None:
        warnings.append(f"⚠ no usable install pointer ({note or pointer_path() + ' is missing'}), "
                        "so the plugin stays inert: run ./install.sh")
    elif os.path.realpath(pointer["root"]) != os.path.realpath(REPO):
        warnings.append(f"⚠ install pointer {pointer_path()} points at {pointer['root']}, not "
                        "this checkout: the plugin runs that checkout's gates")
    warnings += _heartbeat_warnings(time.time() if now is None else now)
    try:
        present = wired_hooks(hook_table())
    except WiringError as e:
        return warnings + [f"⚠ could not check settings.json for duplicate hooks ({e})"]
    if present:
        names = ", ".join(h.name for h in present)
        warnings.append(f"⚠ this checkout's hooks are still in {settings_path()} ({names}) and "
                        "the plugin runs them too, so each runs twice: igorlmctl "
                        "integration plugin retires them")
    return warnings


def _heartbeat_warnings(now):
    beat = read_heartbeat()
    back = "or go back to settings.json wiring: igorlmctl integration settings"
    if beat is None:
        return ["⚠ no plugin heartbeat yet: no Claude Code session has started the IgorLM "
                f"plugin, so no gates run. Install it (README), {back}"]
    age = now - beat["ts"]
    if age <= HEARTBEAT_MAX_AGE_S:
        return []
    return [f"⚠ last plugin heartbeat {int(age // 86400)} days ago: the plugin may be disabled "
            f"or uninstalled, so no gates run. Check /plugin, {back}"]


# ---- CLI -----------------------------------------------------------------------------------
def _show():
    """`show`: the mode, its source, any note, and how to switch."""
    value, note, source = mode_setting().resolve()
    print(f"Claude Code wiring: {value} ({source})")
    print(f"  {WIRING_HELP[value]}")
    if note:
        print(f"  {note}")
    print("  switch with: igorlmctl integration plugin | igorlmctl integration settings")
    return OK


def _pointer_cli(action, check):
    """`pointer show|write|remove [--check]` (install.sh step 8c runs `write`)."""
    if action == "show":
        record, note = read_pointer()
        print(f"install pointer {pointer_path()} -> {record['root']}" if record else
              note or f"no install pointer ({pointer_path()})")
        return OK
    if action == "remove":
        if check:
            print(f"would remove the install pointer {pointer_path()}")
        else:
            print(f"removed the install pointer {pointer_path()}" if remove_pointer() else
                  f"no install pointer to remove ({pointer_path()})")
        return OK
    if read_pointer()[0] == pointer_record():
        print(f"install pointer up to date ({pointer_path()} -> {REPO})")
    elif check:
        print(f"would write install pointer {pointer_path()} -> {REPO}")
    else:
        try:
            print(f"wrote install pointer {write_pointer()} -> {REPO}")
        except OSError as e:
            print(f"could not write the install pointer {pointer_path()} ({e})")
            return FAILED
    return OK


USAGE_TEXT = ("usage: python3 -m igorlm.integration mode | show | doctor | "
              "switch settings|plugin [--check] | pointer show|write|remove [--check]")
NO_ARG_COMMANDS = ("mode", "show", "doctor")


def _no_arg(command):
    if command == "mode":
        value, note = mode_setting().read()
        if note:
            print(note, file=sys.stderr)
        print(value)
        return OK
    if command == "show":
        return _show()
    print("\n".join(doctor_lines()))
    return OK


def main(argv: list[str]) -> int:
    """The CLI behind install.sh steps 8c/10/11 and `igorlmctl integration`."""
    check = "--check" in argv
    args = [a for a in argv if a != "--check"]
    command, rest = (args[0], args[1:]) if args else ("", [])
    if command in NO_ARG_COMMANDS and not rest and not check:
        return _no_arg(command)
    if command == "switch" and len(rest) == 1:
        outcome = switch(rest[0], check)
        for line in outcome.lines:
            print(line)
        return outcome.code
    if command == "pointer" and len(rest) == 1 and rest[0] in ("show", "write", "remove"):
        return _pointer_cli(rest[0], check)
    print(USAGE_TEXT, file=sys.stderr)
    return USAGE


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
