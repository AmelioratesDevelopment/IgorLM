"""Is a stored bench run a valid measurement (bug_bench_host_ram_and_dead_session Phase 1,
FR-1, FR-2, FR-3).

WHY THIS EXISTS. A bench run whose chat engine, LM Studio or benchmark session died kept going:
every later call failed in a fraction of a second, the runner recorded the failures as task
results, the run got a tier verdict ("within budget") and the CLI exited 0. Such a run measured
a dead stack. This module says, from the run document alone, whether a run is valid, and why
not; every consumer of stored runs (the report, `bench compare`, the tier approval, the room
check's measured need, `bench list`) asks it, so an old run file is judged the same way as a
new one without being rewritten (EC-9).

A run is INVALID when any of these holds (FR-2):
  * it was aborted (`aborted`, or `earlier_aborts` of a resumed run): the runner stopped it
    because its chat stack went down or its engine process exited (FR-1);
  * a swapped benchmark session (its own or one before a resume) has a restore that is not
    known (the end failed, or never answered) or not exact, or the session's lease was lost;
  * its tasks show the chat stack down: DEAD_STACK_AFTER stack-death errors in a row, or a
    stack-death error the run never recovered from (fewer than DEAD_STACK_AFTER answered calls
    of a chat tool after it; EC-1, EC-2);
  * a stored `validity` block says invalid and none of the rules above finds a reason (a
    newer writer's reason is kept, never turned valid).

A stack-death error is an IGORLM ERROR answer naming the stack's death: the worker's
StackDown (it never heals the stack), "No models loaded", RemoteDisconnected, a refused
connection, or LM Studio's "terminated" (Design Risk Register 1.1).

Pure and stdlib only: it runs on system python3 and reads its arguments only (NFR-3).
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from igorlm.answer_signals import ERROR_MARK

DEAD_STACK_AFTER = 3                      # stack-death errors in a row stop a run (FR-1)
STACK_DEATH_RE = re.compile(
    r"StackDown|No models loaded|RemoteDisconnected|ConnectionRefused|Connection refused"
    r"|\bterminated\b|a bench run never heals the stack")
NON_CHAT_TOOLS = frozenset({"describe_image"})   # answered by the CPU vision engine
WORKER_EXITED = f"{ERROR_MARK}: the bench worker exited"   # bench_run's own answer, not LM Studio
STACK_DOWN_AT = "the chat stack went down at task {task}"
ENGINE_EXITED = "the chat engine process exited (seen after task {task})"
INVALID_TAIL = "this run cannot approve a tier or be compared"


def stack_dead(answer: Any) -> bool:
    """True when `answer` is an IGORLM ERROR naming the chat stack's death."""
    text = str(answer or "").lstrip()
    return text.startswith(ERROR_MARK) and bool(STACK_DEATH_RE.search(text))


def task_stack_dead(task: Any) -> bool:
    """True for a stored (or just recorded) chat-tool task record whose answer is a
    stack-death error. A describe_image error is the CPU vision engine's, not the chat
    stack's; the worker's own exit answer may quote a stderr tail, so it never counts."""
    if not isinstance(task, Mapping) or task.get("timeout") or task.get("corpus_error"):
        return False
    answer = str(task.get("answer") or "").lstrip()
    return (task.get("tool") not in NON_CHAT_TOOLS and not answer.startswith(WORKER_EXITED)
            and stack_dead(answer))


def _items(value: Any) -> list:
    """A list or tuple field of a run document as a list; anything else (a damaged record) as
    no item."""
    return list(value) if isinstance(value, (list, tuple)) else []


def _answered_chat(task: Mapping) -> bool:
    """A chat tool's call that the stack answered (pass or graded fail, never an error)."""
    return (task.get("tool") not in NON_CHAT_TOOLS and not task.get("error")
            and not task.get("timeout") and not task.get("corpus_error"))


def _stack_episode(tasks: Iterable[Any]) -> tuple[Any, int] | None:
    """(the task the chat stack went down at, its stack errors), or None: an episode starts at
    a stack-death error and ends when DEAD_STACK_AFTER chat calls are answered after it
    (recovered, EC-1); it fails at DEAD_STACK_AFTER errors in a row, or when the run ends
    inside it (EC-2). A failed episode never recovers; its errors are all counted."""
    down_at, errors, streak, answered, failed = None, 0, 0, 0, False
    for t in tasks:
        if not isinstance(t, Mapping):
            continue
        if task_stack_dead(t):
            if down_at is None:
                down_at, errors = t.get("id"), 0
            errors, streak, answered = errors + 1, streak + 1, 0
            failed = failed or streak >= DEAD_STACK_AFTER
            continue
        streak = 0
        if down_at is not None and not failed and _answered_chat(t):
            answered += 1
            if answered >= DEAD_STACK_AFTER:
                down_at = None
    return None if down_at is None else (down_at, errors)


def _abort_reasons(run: Mapping) -> tuple[list[str], set[Any]]:
    """(each abort's reason, the tasks the aborts name)."""
    aborts = [*_items(run.get("earlier_aborts")), run.get("aborted")]
    found = [a for a in aborts if isinstance(a, Mapping)]
    return ([f"aborted: {a.get('reason') or 'no reason recorded'}" for a in found],
            {a.get("at_task") for a in found})


def _session_reasons(run: Mapping) -> list[str]:
    """A swapped session's restore not known or not exact; a lost lease."""
    sessions = [*_items(run.get("earlier_sessions")), run.get("session")]
    out = []
    for s in sessions:
        if not isinstance(s, Mapping):
            continue
        name = f"benchmark session {s.get('id')}"
        if s.get("lost"):
            out.append(f"{name}: the lease was lost ({s['lost']})")
        if not s.get("swapped"):
            continue
        restore = s.get("restore")
        if not isinstance(restore, Mapping):
            why = f" ({s['error']})" if s.get("error") else ""
            out.append(f"{name}: restore not known{why}")
        elif restore.get("ok") is not True:
            out.append(f"{name}: restore not exact")
    return out


def _stored_reasons(run: Mapping) -> list[str]:
    stored = run.get("validity")
    if not isinstance(stored, Mapping) or stored.get("valid") is not False:
        return []
    return [str(r) for r in _items(stored.get("reasons"))] or ["recorded as invalid"]


def validity_of(run: Mapping) -> dict:
    """{"valid": bool, "reasons": [str]} for a run document (module docstring). Pure."""
    reasons, named = _abort_reasons(run)
    reasons += _session_reasons(run)
    episode = _stack_episode(_items(run.get("tasks")))
    if episode is not None and episode[0] not in named:      # an abort already names it
        task, errors = episode
        reasons.append(f"{STACK_DOWN_AT.format(task=task)} "
                       f"({errors} stack error{'s' * (errors != 1)})")
    reasons = reasons or _stored_reasons(run)
    return {"valid": not reasons, "reasons": reasons}


def reasons_text(validity: Mapping) -> str:
    """A validity block's reasons in one phrase ("; " between them)."""
    return "; ".join(str(r) for r in validity.get("reasons") or ())


def invalid_line(validity: Mapping) -> str:
    """FR-3's report line for an invalid run."""
    return f"INVALID RUN: {reasons_text(validity)}: {INVALID_TAIL}"
