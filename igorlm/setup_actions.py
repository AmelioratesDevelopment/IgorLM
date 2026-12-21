"""
The setup checklist's confirmed actions (feature_lmstudio_setup_assistant Phase 3, FR-S4).

This module is the one site that confirms, gates, runs and journals an ACT fix, for both the
Settings route (POST /settings/api/setup/act) and `igorlmctl setup --fix ID`:

  A1  Start LM Studio's server (shown on S5 and S6; its target is S6): the healer's own
      launcher, server._ensure_lmstudio(force=True), under the launch flock. Setup adds no
      second launcher, and the healer's automatic start is unchanged (D-S4).
  A2  Turn LM Link off (S9): `lms link disable` through the daemon's gated server._lms.
  A3  Turn LM Link on (S9): `lms link enable`. Offered only once IgorLM itself turned LM Link
      off (this journal says so) and nothing shows it on.
  A5  Verify now (S14, VERIFY_CHAT; bug_release_install_fresh_findings D3): starts the
      catalog's existing install job (catalog_jobs.Runner.start) for the approved chat entry,
      through the `install` port, in the job's verify-only mode. Offered only when every pinned
      file is on disk at its pinned size and only the verify record is missing, so the job
      goes checking -> verifying and downloads nothing. It is disabled while any install job
      runs (one slot per host) and while the catalog gate is closed (facts["actions"]). The
      action ran once the job started; S14 then waits on the job and turns ok when it writes
      the record. Never run on its own (OD-1: button only).

A4, the runtime select, is not built: it waits for spike step S-14.

The LM Studio tab's management actions (feature_lmstudio_management, D-M11) join this site as a
second target kind, a card fact instead of a check: manage_offer() and run_manage(), the same
confirmation, fingerprint and journal. M1 (Check for runtime updates) is the one built: it runs
`lms runtime get --list` through the gated lms port and keeps the result
(lmstudio_manage.record_check). Its fingerprint covers what the card showed (the last check's
time, will_run, undo). The confirm dialog's "when" (Now / When idle / Unload first, FR-14) is
when_refusal(): a non-disruptive action takes none; a disruptive one (Phase 3-4's select,
remove, update and restart) is refused "busy" for Now while LM Studio is in use, with the
reasons. run_manage() refuses, in this order: unknown-action, view-only (the card's gate, then
the live `applies` port), disabled, stale, bad-when, busy; the refusals call no port but that
live `applies` gate.

What an act fix shows (offer(), merged into the fix by setup_check.evaluate()): its label,
`will_run` (what IgorLM will run, in plain words), `undo`, `fingerprint`, `enabled` and the
`reason` it cannot run. Every action is confirmed first (D-S2): in the Settings dialog, or with
a y/N in a terminal. There is no unconfirmed path and no --yes (D-S9).

The confirmation fingerprint (this settles the Phase 2 evaluator's L4): sha256 over the action
id, the action's TARGET check (its id, status and detail) and the will_run and undo texts the
user was shown. A confirmation is for what the user saw: when the target check's facts change,
or what would run changes (A1's launch plan), between the dialog and the click, the fingerprint
no longer matches and run() refuses as stale. A change in an unrelated check (free disk, lms on
PATH) does not. The checklist's own "fingerprint" (setup_check.fingerprint, kept in the summary
file) covers every check and is never what a confirmation compares.

run() refuses, in this order, and journals each refusal as "refused:<why>":
  unknown-action  the id is not A1-A3 or A5
  daemon-only     a CLI confirmation of an action whose work runs only in the daemon
                  (IN_DAEMON_ONLY: A5); it names Settings, LM Studio instead, or says
                  already-ok when the target check already is (one checklist read, no port)
  link-in-use     A2 (turn LM Link off) while an enabled engine is reached over LM Link (S9's
                  "link_engines"): it would cut IgorLM off from that engine
                  (bug_setup_runtime_and_link_rules FR-6). S9 is then ok, so without this
                  the refusal would read the false "already off".
  already-ok      the target check already shows what the action would bring about
  not-offered     the fresh checklist offers no such fix now
  view-only       the host is view-only (the checklist's note), or, checked again right before
                  anything runs, catalog.view_only_reason() over the live `applies` port: no
                  action ever runs on a host the catalog gate calls view-only
  disabled        the fix is shown but cannot run, with its reason (EC-S7, EC-S8)
  stale           the fingerprint does not match the fresh checklist's
Only then does it run the one action, re-evaluate, and journal "ran" or "failed". The
refusals call no port.

LM Link is never parsed here. `lms link status`'s output is unrecorded (spike S-13), so A2 and
A3 run their verb and then re-read the existing LM Link fact (discovery's rows,
setup_facts.link_fact()): "on" when a model another device serves is listed, else "unknown".
Parsing the status, and with it a real "off", waits for S-13.

The journal is <state>/setup-actions.jsonl: one JSON line per attempt (briefing_log's
O_APPEND, 0600, rotated at 512 KB to `.1`), with NFR-S4's fields: the action and its target
check, the argv or the launch plan, who confirmed it ("settings" or "cli"), the outcome, rc and
detail, the target check before and after, and the undo text.

Ports, so this module runs nothing itself (FR-S10: no OS branch here either): ensure_lmstudio
(server._ensure_lmstudio(force=True)), lms (server._lms, called as lms(*args, timeout=s)),
applies (server._lmstudio_applies_here), state_dir and install (A5's start: the daemon's
catalog_jobs.Runner.start in its verify-only mode, which never downloads; where a process
has no such port, A5 fails with catalog_jobs.READ_ONLY). Stdlib only.
"""
from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import os
import shlex
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

from igorlm import briefing_log
from igorlm import catalog
from igorlm import catalog_jobs
from igorlm import lmstudio
from igorlm import lmstudio_manage
from igorlm import service_control
from igorlm import setup_fixes
from igorlm.hostos import terminal as hostterminal

START_SERVER, LINK_OFF, LINK_ON = (setup_fixes.START_SERVER, setup_fixes.LINK_OFF,
                                   setup_fixes.LINK_ON)
VERIFY_CHAT = setup_fixes.VERIFY_CHAT
JOURNAL_FILE = "setup-actions.jsonl"
LINK_TIMEOUT_S = 30.0                      # one `lms link ...` (the plan's Task 3.3)
SETTINGS, CLI = "settings", "cli"          # who confirmed it
RAN, FAILED, REFUSED, DECLINED = "ran", "failed", "refused", "declined"
UNKNOWN_ACTION, ALREADY_OK, NOT_OFFERED = "unknown-action", "already-ok", "not-offered"
LINK_IN_USE = "link-in-use"
DAEMON_ONLY = "daemon-only"
# Actions whose work runs only in the http daemon (A5 starts its catalog install job): the
# terminal points at Settings for them, and a CLI confirmation is refused as DAEMON_ONLY.
IN_DAEMON_ONLY = frozenset({VERIFY_CHAT})
SETTINGS_LMSTUDIO = "Settings, LM Studio (igorlmctl settings lmstudio)"
VIEW_ONLY, DISABLED, STALE, NO_TERMINAL = "view-only", "disabled", "stale", "no-terminal"
LAUNCH_PLANS = frozenset({"server-start", "daemon-up", "launch-app", "owner-start"})
STALE_TEXT = ("The checklist changed since you confirmed (what would run, or the check it "
              "fixes): nothing was run. Look at it again and confirm once more.")
NEEDS_TERMINAL = ("igorlmctl setup --fix needs a terminal: it shows what IgorLM will run "
                  "and asks you to confirm, and there is no --yes. Run it in a terminal, or "
                  "use Settings, LM Studio (igorlmctl settings lmstudio).")
PROMPT = "Run it? [y/N] "
DETAIL_MAX = 400                           # the tail of a command's output kept in the journal
_YES = ("y", "yes")
# One action at a time in this process: a second confirmation (a double click, two tabs) waits,
# then is judged against the checklist the first one left, so it is a no-op or stale.
_RUN_LOCK = threading.Lock()


class Ports(NamedTuple):
    """What an action may call. Each is None where the caller has none; a refusal calls
    none of them.

    Attributes:
        ensure_lmstudio: () -> (ok, detail), the healer's launcher with force=True.
        lms: (*args, timeout=seconds) -> (rc, output), the daemon's gated lms runner.
        applies: () -> bool, whether IgorLM manages this host's LM Studio (the live gate).
        state_dir: () -> the state directory the journal lives in.
        timeout_s: the bound of one lms call.
        install: (entry id) -> the started job: the daemon's catalog_jobs.Runner.start in its
            verify-only mode (A5), which never downloads; it raises catalog_jobs.JobError
            when it cannot start one. None where the process has none: A5 then fails.
        lifecycle_refusal: (action) -> why IgorLM may not change this LM Studio's own state
            (another system owns it, feature_shared_lmstudio_keeper FR-K4: its LM Link
            pairing is the owner's), or None.
    """
    ensure_lmstudio: Callable[[], tuple[bool, str]] | None
    lms: Callable[..., tuple[int, str]] | None
    applies: Callable[[], bool] | None
    state_dir: Callable[[], str]
    timeout_s: float = LINK_TIMEOUT_S
    install: Callable[[str], Mapping] | None = None
    lifecycle_refusal: Callable[[str], str | None] = lambda _action: None


class Ran(NamedTuple):
    """One action's result: the exit code (0 or 1 for the launcher), whether it worked, and
    what it said."""
    rc: int
    ok: bool
    detail: str


class Action(NamedTuple):
    """One confirmed action.

    Attributes:
        id: A1, A2, A3 or A5.
        check_id: the check whose status says whether the action is needed (its target).
        label: the button's and the prompt's title.
        done_when: the target check's statuses that make the action a no-op.
        done_text: why it is not needed then.
        will_run: facts -> what IgorLM will run, in plain words.
        undo: facts -> how to undo it.
        blocker: facts -> why it cannot run now, or None.
        argv: facts -> the command it runs, for the journal, or None (A1: the launch plan).
        execute: (ports, runs) -> Ran; `runs` is the confirmed fix's "runs" (what the
            journal records), so it acts on what the user saw.
        judged_from_journal: True when its target check reads this journal (S9 offers A3
            from it), so the checklist an action answers with is judged after its line is
            written.
        runs: facts -> the fix's "runs" when it is neither an argv nor A1's launch plan (A5:
            the install job and its entry), or None.
    """
    id: str
    check_id: str
    label: str
    done_when: frozenset[str]
    done_text: str
    will_run: Callable[[Mapping], str]
    undo: Callable[[Mapping], str]
    blocker: Callable[[Mapping], str | None]
    argv: Callable[[Mapping], list[str] | None]
    execute: Callable[[Ports, Mapping], Ran]
    judged_from_journal: bool = False
    runs: Callable[[Mapping], dict] | None = None


# ---- the facts each action reads ------------------------------------------------------------
def _lm(facts: Mapping) -> Mapping:
    return facts.get("lmstudio") or {}


def _lms(facts: Mapping) -> str:
    """The lms an action runs: the runner's own binary where the launch preview names it
    (server.LMS_BIN; H1 may have found another copy, evaluator M1), else H1's path."""
    return _launch(facts).get("lms") or _lm(facts).get("lms") or "lms"


def _launch(facts: Mapping) -> Mapping:
    """The launch preview: what _ensure_lmstudio(force=True) would do now (server's
    _launch_preview(), via Panel), or {} where none was asked."""
    return (facts.get("setup") or {}).get("launch") or {}


_LAUNCH_WAIT = (f"then waits for its API to answer (at most {lmstudio.LAUNCH_WAIT_S} s). It is "
                "the launcher IgorLM uses when it starts LM Studio on demand.")


def _start_will_run(facts: Mapping) -> str:
    plan, lms = _launch(facts).get("plan"), _lms(facts)
    if plan == "server-start":
        what = f"IgorLM runs `{lms} server start` (LM Studio is running with its server off)"
    elif plan == "daemon-up":
        what = f"IgorLM runs `{lms} daemon up` (the headless LM Studio, llmster)"
    elif plan == "owner-start":
        what = ("IgorLM starts LM Studio's owner unit (`systemctl --user start`; another "
                "system owns LM Studio here)")
    elif plan == "launch-app":
        app = _lm(facts).get("app") or "the LM Studio app"
        # the service manager's own words for the run: `systemd-run --user --unit=...` on
        # Linux, a supervised run of that name on Windows
        how = service_control.transient_text(lmstudio.UNIT)
        what = (f"IgorLM starts {app} in your desktop session ({how}, or directly where "
                "there is no user manager)")
    else:
        what = "IgorLM asks its launcher to start LM Studio"
    return f"{what}, {_LAUNCH_WAIT}"


def _start_undo(facts: Mapping) -> str:
    if _launch(facts).get("plan") == "owner-start":
        return ("Stop it with `systemctl --user stop` of its owner unit yourself; IgorLM never "
                "stops LM Studio's owner")
    if _launch(facts).get("plan") == "daemon-up" or _lm(facts).get("kind") == "llmster":
        return f"Run: {_lms(facts)} daemon down"
    return "From its tray icon, quit LM Studio."


def _start_blocker(facts: Mapping) -> str | None:
    launch = _launch(facts)
    if not launch:
        return "IgorLM cannot tell here how it would start LM Studio; start it yourself"
    if launch.get("in_progress"):
        return "LM Studio is already starting: a launch is in progress"
    plan = launch.get("plan")
    if plan == "none":
        return "LM Studio's API already answers on this machine"
    if plan not in LAUNCH_PLANS:
        return str(launch.get("detail") or plan)
    return None


def _start(ports: Ports, _runs: Mapping) -> Ran:
    ok, detail = ports.ensure_lmstudio()
    return Ran(0 if ok else 1, bool(ok), str(detail))


def _no_lms(facts: Mapping) -> str | None:
    """Why a link verb cannot run: the runner's lms is missing, or no lms was found (S3)."""
    launch = _launch(facts)
    if launch.get("lms") and launch.get("lms_found") is False:
        return f"IgorLM runs lms from {launch['lms']}, and it is not there"
    if not _lm(facts).get("lms"):
        return "the lms command does not exist yet (S3)"
    return None


def _link_verb(verb: str) -> Callable[[Ports, Mapping], Ran]:
    def run_verb(ports: Ports, _runs: Mapping) -> Ran:
        refused = ports.lifecycle_refusal(f"`lms link {verb}`")
        if refused:
            return Ran(1, False, refused[:DETAIL_MAX])
        rc, out = ports.lms("link", verb, timeout=ports.timeout_s)
        return Ran(rc, rc == 0, str(out).strip()[-DETAIL_MAX:] or f"lms link {verb}: rc {rc}")
    return run_verb


def _link_action(action_id: str, verb: str, other: str, label: str,
                 done_status: str, done_text: str) -> Action:
    return Action(
        action_id, "S9", label, frozenset({done_status}), done_text,
        will_run=lambda f: f"IgorLM runs `{_lms(f)} link {verb}`.",
        undo=lambda f: (f"Turn it {'on' if verb == 'disable' else 'off'} again here "
                        f"(IgorLM runs `{_lms(f)} link {other}`), or from LM Studio's LM "
                        f"Link page."),
        blocker=_no_lms, argv=lambda f: [_lms(f), "link", verb], execute=_link_verb(verb),
        judged_from_journal=True)


def _chat(facts: Mapping) -> Mapping:
    return facts.get("approved_chat") or {}


def _verify_will_run(facts: Mapping) -> str:
    entry = _chat(facts)
    total = sum(f["size"] for f in entry.get("files") or ())
    return (f"IgorLM starts the Model catalog's install job for "
            f"{entry.get('display_name') or 'the approved chat model'}. Every file is already "
            f"on disk at its pinned size, so nothing is downloaded: it reads "
            f"{setup_fixes.gb_text(total)} from "
            f"{facts.get('models_dir') or 'the models folder'}, "
            f"checks each file's sha256 against the catalog and records the result. It asks "
            f"LM Studio's API first, as Install does.")


def _verify_undo(_facts: Mapping) -> str:
    return ("Nothing to undo: no model file changes and nothing is downloaded. IgorLM only "
            f"records each file's sha256 in its {catalog.HASH_CACHE_FILE}.")


def _verify_blocker(facts: Mapping) -> str | None:
    """Why A5 cannot run now: no approved entry, the catalog gate is closed (its reason), or
    an install job runs (one slot per host, EC-18)."""
    if not _chat(facts):
        return "the catalog has no approved chat model"
    gate = facts.get("actions") or {}
    if not gate.get("ok"):
        return str(gate.get("reason") or "the Model catalog's actions are not available here")
    job = facts.get("job") or {}
    if job.get("state") in catalog_jobs.NON_TERMINAL:
        return (f"the install job for {job.get('entry')} is running ({job['state']}); Verify "
                f"now can start once it ends")
    return None


def _verify_runs(facts: Mapping) -> dict:
    return {"job": "install", "entry": _chat(facts).get("id")}


def _verify_chat(ports: Ports, runs: Mapping) -> Ran:
    """A5: start the verify-only install job for the confirmed entry through the install
    port. Ran ok once it started; S14 follows the job from there. No port (a process that
    only shows jobs): failed with catalog_jobs.READ_ONLY."""
    if ports.install is None:
        return Ran(1, False, catalog_jobs.READ_ONLY)
    try:
        job = ports.install(str(runs.get("entry")))
    except catalog_jobs.JobError as exc:
        return Ran(1, False, str(exc))
    return Ran(0, True, f"The install job started for {job.get('entry')} ({job.get('state')}): "
                        f"it checks the files already on disk and downloads nothing. The Model "
                        f"catalog tab shows its progress.")


ACTIONS: dict[str, Action] = {
    START_SERVER: Action(
        START_SERVER, "S6", "Start LM Studio's server", frozenset({"ok"}),
        "LM Studio's server already answers (S6)", _start_will_run, _start_undo,
        _start_blocker, argv=lambda _f: None, execute=_start),
    # S9 is ok when LM Link is off and warns when it is on (setup_check._s9). S9 is also ok
    # while LM Link is on for an enabled engine; _refusal() then refuses A2 as link-in-use
    # before this "already off" text could be shown.
    LINK_OFF: _link_action(LINK_OFF, "disable", "enable", "Turn LM Link off", "ok",
                           "LM Link is already off (S9)"),
    LINK_ON: _link_action(LINK_ON, "enable", "disable", "Turn LM Link on", "warn",
                          "LM Link is already on (S9)"),
    VERIFY_CHAT: Action(
        VERIFY_CHAT, "S14", "Verify now", frozenset({"ok"}),
        "Every file of the approved chat model is already verified (S14)", _verify_will_run,
        _verify_undo, _verify_blocker, argv=lambda _f: None, execute=_verify_chat,
        runs=_verify_runs),
}


# ---- what a fix shows -----------------------------------------------------------------------
def fingerprint(action_id: str, check: Mapping, will_run: str, undo: str) -> str:
    """The confirmation fingerprint: sha256 over the action id, its target check (id, status,
    detail) and the will_run and undo texts shown. Equal for equal facts; changed by the
    target check or by what would run, never by an unrelated check (see the module
    docstring)."""
    text = json.dumps([action_id, check.get("id"), check.get("status"), check.get("detail"),
                       will_run, undo])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def offer(action_id: str, facts: Mapping, checks: Mapping[str, Mapping],
          gate: str | None) -> dict:
    """The fields setup_check merges into an act fix: label, will_run, undo, fingerprint,
    enabled, reason (None when it can run) and runs ({"argv"}, {"plan"} for A1, or the
    action's own, A5's {"job", "entry"}: what the journal records and execute acts on).

    Args:
        action_id: the fix's action.
        facts: the facts the checklist was judged from.
        checks: every check of this evaluation, by id.
        gate: why no action can run on this host (no engine configured, or view-only), or
            None.
    """
    action = ACTIONS[action_id]
    target = checks[action.check_id]
    will, undo = action.will_run(facts), action.undo(facts)
    done = action.done_text if target["status"] in action.done_when else None
    why = gate or done or action.blocker(facts)
    return {"label": action.label, "will_run": will, "undo": undo,
            "fingerprint": fingerprint(action_id, target, will, undo),
            "enabled": why is None, "reason": why, "runs": _runs(action, facts)}


def _runs(action: Action, facts: Mapping) -> dict:
    """An offer's "runs": the action's own, else its argv, else A1's launch plan."""
    if action.runs is not None:
        return action.runs(facts)
    argv = action.argv(facts)
    return {"argv": argv} if argv is not None else {"plan": _launch(facts).get("plan")}


def _by_id(result: Mapping) -> dict[str, Mapping]:
    return {c["id"]: c for c in result.get("checks") or ()}


def find_offer(result: Mapping, action_id: str) -> dict | None:
    """The act fix for `action_id` in an evaluation, or None when nothing offers it."""
    for check in result.get("checks") or ():
        fix = check.get("fix")
        if fix and fix.get("kind") == setup_fixes.ACT and fix.get("action") == action_id:
            return fix
    return None


def resolve(result: Mapping, ident: str) -> str:
    """`--fix ID`'s action: an action id as it is; a check id names the action its fix
    offers now, else the one its fix table row would offer; anything else unchanged (run()
    then refuses it as unknown)."""
    if ident in ACTIONS:
        return ident
    check = _by_id(result).get(ident)
    fix = (check or {}).get("fix") or {}
    if fix.get("kind") == setup_fixes.ACT:
        return fix["action"]
    row = setup_fixes.fix_for(result.get("system", ""), ident) if check else None
    return row.action_id if row is not None and row.action_id else ident


# ---- management actions (feature_lmstudio_management, D-M11) --------------------------------
CHECK_RUNTIMES = "M1"
MANAGE_ROUTE = "/settings/api/lmstudio/act"
BUSY, BAD_WHEN = "busy", "bad-when"
WHEN_CHOICES = ("now", "when-idle", "unload-first")   # lmstudio_jobs.WHENS, in dialog order
CHECK_TIMEOUT_S = 60.0                     # `lms runtime get --list` asks LM Studio's servers
CHECK_UNDO = ("Nothing changes: this only asks LM Studio which runtime versions it offers (it "
              "contacts LM Studio's servers). Nothing is downloaded or selected.")


class ManageAction(NamedTuple):
    """One management action (a card fact is its target, not a check).

    Attributes:
        id: M1..M7.
        label: the button and the dialog's title.
        disruptive: it waits for idle and holds LM Studio (FR-14, FR-15): the dialog offers
            WHEN_CHOICES.
        argv: card -> the argv the dialog shows.
        undo: what undoes it, as the dialog shows it.
        execute: (ports, card) -> Ran.
    """
    id: str
    label: str
    disruptive: bool
    argv: Callable[[Mapping], list[str]]
    undo: str
    execute: Callable[[Ports, Mapping], Ran]


def _check_runtimes(ports: Ports, _card: Mapping) -> Ran:
    """M1: `lms runtime get --list` through the gated lms port; the result is kept with its
    time, or the previous one kept with "Could not check" (EC-10)."""
    rc, out = ports.lms(*lmstudio_manage.CHECK_ARGV[1:], timeout=CHECK_TIMEOUT_S)
    doc = lmstudio_manage.record_check(ports.state_dir(), rc, out, time.time())
    return Ran(rc, doc.get("error") is None, lmstudio_manage.check_text(doc))


MANAGE_ACTIONS: dict[str, ManageAction] = {
    CHECK_RUNTIMES: ManageAction(CHECK_RUNTIMES, "Check for runtime updates", False,
                                 lambda card: lmstudio_manage.check_argv(card.get("lms")),
                                 CHECK_UNDO, _check_runtimes),
}


def manage_offer(action_id: str, card: Mapping, busy: Sequence[str] = ()) -> dict:
    """What the card's button and the confirm dialog show: label, will_run, undo, fingerprint
    (over the card facts seen, will_run and undo), enabled, reason, disruptive, whens (the
    dialog's choices, empty for a non-disruptive action), busy (why Now is not available) and
    route. `card` is lmstudio_manage.action_card()'s dict."""
    action = MANAGE_ACTIONS[action_id]
    will = shlex.join(action.argv(card))
    text = json.dumps([action_id, card.get("seen"), will, action.undo], sort_keys=True)
    why = card.get("gate")
    return {"action": action_id, "label": action.label, "will_run": will, "undo": action.undo,
            "fingerprint": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "enabled": why is None, "reason": why, "disruptive": action.disruptive,
            "whens": list(WHEN_CHOICES) if action.disruptive else [],
            "busy": list(busy) if action.disruptive else [], "route": MANAGE_ROUTE}


def when_refusal(disruptive: bool, when: Any, busy: Sequence[str]) -> tuple[str, str] | None:
    """The dialog's "when" rule (FR-14), or None when it may go on. Pure."""
    if not disruptive:
        if when in (None, "now"):
            return None
        return BAD_WHEN, "this action runs at once: it takes no \"when\""
    if when not in WHEN_CHOICES:
        return BAD_WHEN, f"choose when it runs: one of {', '.join(WHEN_CHOICES)}"
    if when == "now" and busy:
        return BUSY, ("LM Studio is in use, so it cannot run now: " + "; ".join(busy) +
                      ". Choose \"When idle\" or \"Unload first\".")
    return None


def _manage_entry(action_id: str, confirmed_by: str, outcome: str, offer: Mapping | None,
                  detail: str, when: Any = None, rc: int | None = None) -> dict:
    entry = {"t": _now(), "action": action_id, "check": None, "target": "runtimes",
             "confirmed_by": confirmed_by, "outcome": outcome, "detail": detail}
    if offer:
        entry.update(will_run=offer.get("will_run"), undo=offer.get("undo"))
    if when is not None:
        entry["when"] = when
    if rc is not None:
        entry["rc"] = rc
    return entry


def _manage_refusal(action: ManageAction, offer: Mapping, given: Any, ports: Ports,
                    when: Any, busy: Sequence[str]) -> tuple[str, str] | None:
    """(why, detail) in run_manage()'s order, or None. Calls only the live `applies` gate."""
    if offer.get("reason") and str(offer["reason"]).startswith(VIEW_ONLY):
        return VIEW_ONLY, str(offer["reason"])
    live = catalog.view_only_reason(bool(ports.applies and ports.applies()))
    if live:
        return VIEW_ONLY, f"{VIEW_ONLY}: {live}"
    if not offer.get("enabled"):
        return DISABLED, str(offer.get("reason") or "this action cannot run now")
    if not _matches(given, offer):
        return STALE, STALE_TEXT
    return when_refusal(action.disruptive, when, busy)


def run_manage(action_id: Any, given_fingerprint: Any, ports: Ports, confirmed_by: str,
               card: Callable[[], Mapping], when: Any = None,
               busy: Callable[[], Sequence[str]] = lambda: ()) -> dict:
    """Run one confirmed management action, or refuse it (the order is in the module
    docstring). `card` () -> lmstudio_manage.action_card() read now; `busy` () -> why LM
    Studio may not be disturbed now (asked only for a disruptive action).

    Returns:
        {"action", "outcome" (ran | failed | refused), "why", "detail", "rc", "journaled"}.
    """
    action = MANAGE_ACTIONS.get(action_id) if isinstance(action_id, str) else None
    if action is None:
        detail = (f"There is no LM Studio action {action_id!r}; the actions are "
                  f"{', '.join(MANAGE_ACTIONS)}")
        entry = _manage_entry(str(action_id), confirmed_by, f"{REFUSED}:{UNKNOWN_ACTION}",
                              None, detail)
        return {"action": action_id, "outcome": REFUSED, "why": UNKNOWN_ACTION,
                "detail": detail, "rc": None, "journaled": _write(ports.state_dir(), entry)}
    with _RUN_LOCK:
        reasons = list(busy()) if action.disruptive else []
        seen = card()
        offer = manage_offer(action.id, seen, reasons)
        refused = _manage_refusal(action, offer, given_fingerprint, ports, when, reasons)
        if refused is not None:
            why, detail = refused
            entry = _manage_entry(action.id, confirmed_by, f"{REFUSED}:{why}", offer, detail,
                                  when)
            return {"action": action.id, "outcome": REFUSED, "why": why, "detail": detail,
                    "rc": None, "journaled": _write(ports.state_dir(), entry)}
        ran = action.execute(ports, seen)
        outcome = RAN if ran.ok else FAILED
        entry = _manage_entry(action.id, confirmed_by, outcome, offer, ran.detail, when, ran.rc)
        return {"action": action.id, "outcome": outcome, "why": None, "detail": ran.detail,
                "rc": ran.rc, "journaled": _write(ports.state_dir(), entry)}


# ---- the journal ----------------------------------------------------------------------------
def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _brief(check: Mapping | None) -> dict | None:
    if not check:
        return None
    return {"status": check.get("status"), "detail": check.get("detail")}


def _write(state_dir: str, entry: Mapping) -> bool:
    """Append one journal line. False when it cannot be written: the outcome still returns."""
    try:
        os.makedirs(state_dir, mode=briefing_log.DIR_MODE, exist_ok=True)
        line = json.dumps(entry, separators=(",", ":")) + "\n"
        briefing_log.append_bytes(os.path.join(state_dir, JOURNAL_FILE), line.encode("utf-8"))
    except (OSError, TypeError, ValueError):
        return False
    return True


def read_journal(state_dir: str) -> list[dict]:
    """Every readable journal line, oldest first (the rotated `.1`, then the current file);
    a partial or corrupt line is skipped."""
    path = os.path.join(state_dir, JOURNAL_FILE)
    rows = []
    for name in (path + ".1", path):
        try:
            with open(name, encoding="utf-8") as f:
                lines = f.readlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def last_link_change(state_dir: str) -> dict | None:
    """The last LM Link action IgorLM ran with rc 0: {"action": A2 | A3, "t"}, or None.
    S9 offers A3 from it while nothing shows LM Link on. Only the current file and its one
    rotation are read: an A2 rotated out twice is forgotten, and A3 is then not offered."""
    changes = [r for r in read_journal(state_dir)
               if r.get("action") in (LINK_OFF, LINK_ON) and r.get("outcome") == RAN
               and r.get("rc") == 0]
    return {"action": changes[-1]["action"], "t": changes[-1].get("t")} if changes else None


def _entry(action_id: str, confirmed_by: str, outcome: str, before: Mapping | None,
           fix: Mapping | None, facts_view: Mapping | None = None) -> dict:
    """A journal line's common fields."""
    action = ACTIONS.get(action_id)
    entry: dict[str, Any] = {"t": _now(), "action": action_id,
                             "check": action.check_id if action else None,
                             "confirmed_by": confirmed_by, "outcome": outcome}
    if fix:
        entry.update(will_run=fix.get("will_run"), undo=fix.get("undo"))
    if before is not None and action:
        entry["before"] = _brief(_by_id(before).get(action.check_id))
    if facts_view:
        entry.update(facts_view)
    return entry


# ---- run ------------------------------------------------------------------------------------
def _outcome(action_id: str, outcome: str, detail: str, result: Mapping | None,
             why: str | None = None, rc: int | None = None, journaled: bool = True) -> dict:
    action = ACTIONS.get(action_id)
    return {"action": action_id, "check": action.check_id if action else None,
            "outcome": outcome, "why": why, "detail": detail, "rc": rc, "setup": result,
            "journaled": journaled}


def _refuse(ports: Ports, confirmed_by: str, action_id: str, result: Mapping | None,
            fix: Mapping | None, why: str, detail: str) -> dict:
    entry = _entry(action_id, confirmed_by, f"{REFUSED}:{why}", result, fix)
    entry["detail"] = detail
    written = _write(ports.state_dir(), entry)
    return _outcome(action_id, REFUSED, detail, result, why=why, journaled=written)


def _link_in_use(action: Action, target: Mapping) -> str | None:
    """The refusal text when `action` turns LM Link off while S9 (`target`) names enabled
    engines IgorLM reaches over LM Link, else None. Only engines KNOWN to use LM Link count
    (the user's answer to Q-3, 2026-11-23)."""
    users = [str(u) for u in target.get("link_engines") or ()]
    if action.id != LINK_OFF or not users:
        return None
    that = "that engine" if len(users) == 1 else "those engines"
    return (f"IgorLM uses LM Link for {', '.join(users)}: turning it off would cut IgorLM "
            f"off from {that}. To turn LM Link off anyway, first disable {that} in Settings, "
            f"Models (igorlmctl settings models), or turn it off in LM Studio's LM Link page.")


def _refusal(action: Action, result: Mapping, fix: Mapping | None,
             given: Any) -> tuple[str, str] | None:
    """(why, detail) when the fresh checklist `result` refuses the action, else None. Pure:
    it calls no port."""
    target = _by_id(result).get(action.check_id) or {}
    in_use = _link_in_use(action, target)
    if in_use is not None:
        return LINK_IN_USE, in_use
    if target.get("status") in action.done_when:
        return ALREADY_OK, action.done_text
    if fix is None:
        return NOT_OFFERED, (f"Nothing offers \"{action.label}\" now ({action.check_id}: "
                             f"{target.get('detail') or 'not shown'})")
    if result.get("note"):
        return VIEW_ONLY, str(fix.get("reason") or catalog.MANAGED_ELSEWHERE)
    if not fix.get("enabled"):
        return DISABLED, str(fix.get("reason") or "this action cannot run now")
    if not _matches(given, fix):
        return STALE, STALE_TEXT
    return None


def _matches(given: Any, fix: Mapping) -> bool:
    """Whether the confirmed fingerprint is the fresh fix's (a constant-time compare)."""
    return isinstance(given, str) and hmac.compare_digest(
        given.encode("utf-8"), str(fix.get("fingerprint")).encode("utf-8"))


def run(action_id: str, given_fingerprint: Any, ports: Ports, confirmed_by: str,
        checklist: Callable[[], Mapping]) -> dict:
    """Run one confirmed action, or refuse it (see the module docstring for the order).

    Args:
        action_id: A1, A2, A3 or A5.
        given_fingerprint: the fingerprint of the fix the user confirmed.
        ports: see Ports.
        confirmed_by: SETTINGS or CLI.
        checklist: () -> a FRESH evaluation (setup_check.evaluate()'s dict); asked once
            before, and once after an action ran (twice for A2 and A3, whose check also reads
            the journal line the action wrote).

    Returns:
        {"action", "check", "outcome" (ran | failed | refused), "why" (a refusal's), "detail",
        "rc", "setup" (the checklist after the action, or the one that refused it; None for
        an unknown action), "journaled"}.
    """
    action = ACTIONS.get(action_id)
    if action is None:
        return _refuse(ports, confirmed_by, str(action_id), None, None, UNKNOWN_ACTION,
                       f"There is no setup action {action_id!r}; the actions are "
                       f"{', '.join(ACTIONS)}")
    if confirmed_by == CLI and action.id in IN_DAEMON_ONLY:
        return _refuse_daemon_only(action, ports, checklist())
    with _RUN_LOCK:
        return _judge_and_run(action, given_fingerprint, ports, confirmed_by, checklist)


def _refuse_daemon_only(action: Action, ports: Ports, before: Mapping) -> dict:
    """A CLI confirmation of an IN_DAEMON_ONLY action: "already ok" when its target check
    says so (evaluator L2), else daemon-only, naming Settings. No port is called."""
    target = _by_id(before).get(action.check_id) or {}
    if target.get("status") in action.done_when:
        return _refuse(ports, CLI, action.id, before, None, ALREADY_OK, action.done_text)
    return _refuse(ports, CLI, action.id, before, None, DAEMON_ONLY,
                   daemon_only_text(action.id))


def daemon_only_text(action_id: str) -> str:
    """Where to run an IN_DAEMON_ONLY action instead of the terminal."""
    label = ACTIONS[action_id].label
    return (f"\"{label}\" runs in the IgorLM daemon, not in this terminal: open "
            f"{SETTINGS_LMSTUDIO} and press {label} there.")


def _judge_and_run(action: Action, given_fingerprint: Any, ports: Ports, confirmed_by: str,
                   checklist: Callable[[], Mapping]) -> dict:
    """run() under the lock: judge against a fresh checklist, then run or refuse."""
    action_id = action.id
    before = checklist()
    fix = find_offer(before, action_id)
    refused = _refusal(action, before, fix, given_fingerprint)
    if refused is None:            # no applies port: treated as view-only (evaluator L4)
        live = catalog.view_only_reason(bool(ports.applies and ports.applies()))
        refused = (VIEW_ONLY, live) if live else None
    if refused is not None:
        return _refuse(ports, confirmed_by, action_id, before, fix, *refused)
    return _execute(action, ports, confirmed_by, before, fix, checklist)


def _execute(action: Action, ports: Ports, confirmed_by: str, before: Mapping,
             fix: Mapping, checklist: Callable[[], Mapping]) -> dict:
    """Run the action once, re-evaluate, journal. An exception from a port (they are
    documented never to raise) is journaled as failed, then re-raised."""
    facts_view = dict(fix.get("runs") or {})
    try:
        ran = action.execute(ports, facts_view)
    except Exception as exc:          # journal the attempt whatever happens, then re-raise
        entry = _entry(action.id, confirmed_by, FAILED, before, fix, facts_view)
        entry["detail"] = f"{type(exc).__name__}: {exc}"
        _write(ports.state_dir(), entry)
        raise
    after = checklist()
    outcome = RAN if ran.ok else FAILED
    entry = _entry(action.id, confirmed_by, outcome, before, fix, facts_view)
    entry.update(rc=ran.rc, detail=ran.detail,
                 after=_brief(_by_id(after).get(action.check_id)))
    written = _write(ports.state_dir(), entry)
    if ran.ok and written and action.judged_from_journal:
        after = checklist()          # the line just written is a fact its check reads
    return _outcome(action.id, outcome, ran.detail, after, rc=ran.rc, journaled=written)


def decline(action_id: str, result: Mapping, confirmed_by: str, ports: Ports) -> dict:
    """The user answered no: journal "declined"; nothing runs."""
    fix = find_offer(result, action_id)
    written = _write(ports.state_dir(), _entry(action_id, confirmed_by, DECLINED, result, fix))
    return _outcome(action_id, DECLINED, "Nothing was run.", result, journaled=written)


def refuse_without_terminal(ident: str, ports_state_dir: Callable[[], str]) -> dict:
    """D-S9: `--fix` with no terminal. Journaled before anything is evaluated, so this
    process spawns nothing."""
    entry = _entry(ident, CLI, f"{REFUSED}:{NO_TERMINAL}", None, None)
    entry["detail"] = NEEDS_TERMINAL
    written = _write(ports_state_dir(), entry)
    return {"action": ident, "outcome": REFUSED, "why": NO_TERMINAL, "detail": NEEDS_TERMINAL,
            "rc": None, "setup": None, "journaled": written}


# ---- igorlmctl setup --fix ID (Task 3.5) ----------------------------------------------------
def local_ports() -> Ports:
    """The daemon's own ports, built in this process as the daemon builds them
    (server._setup_ports()).

    Raises:
        ImportError: the daemon's Python environment is not installed.
    """
    from igorlm import server          # late: importing the daemon is heavy
    return server._setup_ports()


def _target_line(out: Mapping) -> str | None:
    check = _by_id(out.get("setup") or {}).get(out.get("check"))
    if not check:
        return None
    return f"{check['id']} {check['title']}: {check['status']}. {check['detail']}"


def _print_outcome(out: Mapping) -> None:
    if out["outcome"] == REFUSED:
        print(f"Not run ({out['why']}): {out['detail']}")
        return
    head = "Done" if out["outcome"] == RAN else f"It did not work (rc {out['rc']})"
    print(f"{head}: {out['detail']}")
    line = _target_line(out)
    if line:
        print(f"Now: {line}")
    if not out.get("journaled"):
        print("(The setup journal could not be written.)")


def _confirmed() -> bool:
    """The y/N prompt: only y or yes runs; anything else, or end of input, does not."""
    try:
        answer = input(PROMPT)
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer.strip().lower() in _YES


def fix_from_terminal(ident: str, write: bool = True) -> int:
    """`igorlmctl setup --fix ID`: show what one fix will run and how to undo it, ask
    y/N, and run it through run() only on a yes. ID is a check id (S5, S6, S9, S14) or an
    action id (A1-A3, A5). An IN_DAEMON_ONLY action (A5, S14's Verify now) is refused as
    daemon-only without a prompt: it names Settings, LM Studio. Without a terminal it refuses
    before evaluating anything (D-S9); there is no --yes.

    Returns:
        0 when the action ran and worked; 1 otherwise (refused, declined or failed).
    """
    # hostterminal.interactive, not isatty(): on Windows isatty() is true of NUL too, and a
    # command started with no input would then ask a question nobody can answer.
    if not hostterminal.interactive(sys.stdin):
        refuse_without_terminal(ident, briefing_log.state_dir)
        print(NEEDS_TERMINAL)
        return 1
    from igorlm import setup_facts     # late: it builds a Panel over the daemon's ports
    try:
        panel, ports = setup_facts.local_panel(), local_ports()
    except ImportError as exc:
        print(f"LM Studio setup: nothing was run. IgorLM's Python environment is incomplete "
              f"({exc}); run ./install.sh first.")
        return 1
    result = panel.fresh_checklist(write=write)
    action_id = resolve(result, ident)
    fix = find_offer(result, action_id)
    if fix is None or not fix.get("enabled") or action_id in IN_DAEMON_ONLY:
        # No confirmation is passed (None never matches), so this refuses whatever the order
        # of run()'s checks.
        out = run(action_id, None, ports, CLI, lambda: result)
        _print_outcome(out)
        return 1
    print(fix["label"])
    print(f"  IgorLM will run: {fix['will_run']}")
    print(f"  To undo: {fix['undo']}")
    if not _confirmed():
        decline(action_id, result, CLI, ports)
        print("Nothing was run.")
        return 1
    out = run(action_id, fix["fingerprint"], ports, CLI,
              lambda: panel.fresh_checklist(write=write))
    _print_outcome(out)
    return 0 if out["outcome"] == RAN else 1
