"""The activate transaction, used for update and rollback alike (feature_release_updates FR-7,
FR-8, D-A5, D-A8; Task 2.4, register rows 2.4). **The only code that stops or starts the
services for an update or a rollback.**

    6  ops.stop_all()                    the services stop BEFORE the switch: a running daemon
                                         reads shipped files lazily through current/ (D-A5)
       prepare()                         optional: a rollback's state restore, while stopped
    7  layout.switch(current -> target)
    8  ops.refresh(<app>/current)        the target tree's installer, through the stable root
    9  ops.start_all(); health()
   10  state: current = target, previous = old; prune all but those two

A failure at prepare or 7-9 switches back: stop (when a start was attempted), current -> old,
prepare's undo, refresh(<app>/current), start, health, and the result is "rolled back to <old>:
<why>". Every undo step is attempted even when an earlier one failed, and the start always is
(registrations name <app>/current, so the old units work even if the refresh failed). A failure
while stopping switches nothing and starts the old services again. A rollback that itself fails
is FAILED with every reason, never reported as rolled back. Every step is logged through `log`
with igorlm.update_result's lines.

The ServiceOps and the health probe are parameters (dependency inversion), which is what lets
TM-1 drive every failure path.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from igorlm import update_result as ur
from igorlm.release import layout as lo
from igorlm.release import state as st
from igorlm.release import tree
from igorlm.release.health import Probe
from igorlm.release.service_ops import OpsError, ServiceOps

UPDATED, REVERTED, ROLLED_BACK, FAILED = "updated", "reverted", "rolled-back", "failed"
UPDATE, ROLLBACK = "update", "rollback"
Log = Callable[[str], None]
Undo = Callable[[], None]
Prepare = Callable[[], "Undo | None"]
_STEP_ERRORS = (OpsError, lo.LayoutError, OSError)


@dataclass(frozen=True)
class Activation:
    """How the transaction ended: ok, its outcome (updated / reverted for a requested rollback /
    rolled-back after a failure / failed), the version `current` now names, and the outcome line."""

    ok: bool
    outcome: str
    current: str | None
    message: str


@dataclass(frozen=True)
class _Txn:
    """One transaction's collaborators."""

    lay: lo.Layout
    ops: ServiceOps
    health: Probe
    log: Log


class _Unhealthy(Exception):
    """The started version did not pass the health check."""


def _failed(log: Log, why: str, current: str | None) -> Activation:
    line = ur.failed(why)
    log(line)
    return Activation(False, FAILED, current, line.strip())


def _record(t: _Txn, *, new: str, old: str, how: str) -> None:
    """Step 10: remember the activation, then prune everything but `new` and `old`. Runs after a
    healthy start, so a failure here is logged, not fatal: the next command's repair() makes the
    state agree with the link."""
    try:
        known = st.load(t.lay.state_file)
        if known is None:
            t.log(ur.step("release state is unreadable; the next command's repair rebuilds it"))
        else:
            st.save(t.lay.state_file, st.record_activation(known, new=new, old=old,
                                                           when=st.now_utc(), how=how))
        pruned = lo.prune(t.lay, keep={new, old})
    except (OSError, lo.LayoutError) as e:
        t.log(ur.step(f"recording the activation failed ({e}); repair corrects it next run"))
        return
    if pruned.removed:
        t.log(ur.step(f"removed old versions: {', '.join(pruned.removed)}"))
    if pruned.busy:
        t.log(ur.step(f"could not remove yet (in use, retried next time): "
                      f"{', '.join(pruned.busy)}"))


def _undo(t: _Txn, *, old: str, why: str, started: bool, undo_prepare: Undo | None) -> Activation:
    """Switch back to `old` after a failure at steps 7-9 (module docstring). Every step is
    attempted even when an earlier one failed, and a start is always attempted, so IgorLM is
    never left stopped by a failing refresh."""
    t.log(ur.step(f"activation failed ({why}); switching back to {old}"))
    errors: list[str] = []

    def attempt(label: str, step: Callable[[], object]) -> None:
        try:
            step()
        except _STEP_ERRORS as e:
            errors.append(f"{label}: {e}")

    if started:
        attempt("stopping again", t.ops.stop_all)
    if lo.current_version(t.lay) != old:
        attempt("switching back", lambda: lo.switch(t.lay, old))
    if undo_prepare is not None:
        attempt("putting the settings back", undo_prepare)
    attempt("refreshing", lambda: t.ops.refresh(t.lay.current))
    attempt("starting", t.ops.start_all)
    if errors:
        return _failed(t.log, f"{why}; rolling back to {old} also failed: {'; '.join(errors)}",
                       lo.current_version(t.lay))
    h = t.health()
    note = "" if h.ok else f" ({old} is not answering either: {h.detail})"
    line = ur.rolled_back(old, why + note)
    t.log(line)
    return Activation(False, ROLLED_BACK, old, line.strip())


def _precheck(lay: lo.Layout, target: str) -> tuple[str | None, str | None]:
    """(old version, refusal) before anything is stopped."""
    old = lo.current_version(lay)
    if old is None:
        return None, "there is no current version to switch from"
    if old == target:
        return old, f"{target} is already current"
    try:
        vdir = lay.version_dir(target)
    except lo.LayoutError as e:
        return old, str(e)
    if not tree.is_complete(vdir):
        return old, f"version {target} is not complete: {tree.why_incomplete(vdir)}"
    return old, None


def _stop(t: _Txn, old: str) -> Activation | None:
    """Step 6; on failure nothing is switched, the old services are started again, and the
    failed Activation is returned."""
    t.log(ur.step(f"stopping IgorLM ({t.ops.name})"))
    try:
        t.ops.stop_all()
    except OpsError as e:
        try:
            t.ops.start_all()
        except OpsError as e2:
            t.log(ur.step(f"starting {old} again also failed: {e2}"))
        return _failed(t.log, f"could not stop IgorLM: {e}; nothing was switched", old)
    return None


def activate(lay: lo.Layout, target: str, *, ops: ServiceOps, health: Probe, log: Log,
             how: str = UPDATE, prepare: Prepare | None = None) -> Activation:
    """Make `target` (a complete versions/<target>) the running version (module docstring).

    Args:
        lay: The app layout.
        target: The version to activate (the new one, or the previous for a rollback).
        ops: The host's ServiceOps.
        health: The post-start health probe.
        log: Receives every progress and outcome line.
        how: "update" or "rollback" (recorded in the history; chooses the success line).
        prepare: Runs once the services are stopped and before the switch (a rollback's state
            restore); it may return an undo that a failed activation runs after switching back.
    """
    t = _Txn(lay, ops, health, log)
    old, refusal = _precheck(lay, target)
    if refusal or old is None:
        return _failed(log, f"{refusal}; nothing was stopped", old)
    stopped = _stop(t, old)
    if stopped is not None:
        return stopped
    started, undo_prepare = False, None
    try:
        if prepare is not None:
            undo_prepare = prepare()
        log(ur.step(f"switching current to {target}"))
        lo.switch(lay, target)
        log(ur.step(f"refreshing registrations from {lay.current}"))
        ops.refresh(lay.current)
        log(ur.step(f"starting IgorLM {target}"))
        started = True
        ops.start_all()
        h = health()
        if not h.ok:
            raise _Unhealthy(f"{target} is not healthy: {h.detail}")
    except (*_STEP_ERRORS, _Unhealthy) as e:
        return _undo(t, old=old, why=str(e), started=started, undo_prepare=undo_prepare)
    _record(t, new=target, old=old, how=how)
    line = ur.rolled_back_by_request(target, old) if how == ROLLBACK else ur.updated(target, old)
    if not ops.manages_services:
        log(ur.step(ops.note))
    log(line)
    return Activation(True, REVERTED if how == ROLLBACK else UPDATED, target, line.strip())
