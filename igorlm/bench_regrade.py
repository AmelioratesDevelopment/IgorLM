"""Re-grade stored IgorLM bench runs with today's grader, from the answers they stored
(bug_bench_search_clew_checks, user decision OD-A2, 2026-11-25).

WHY THIS EXISTS. A run record keeps each task's checks and pass as the grader of its day
decided them. Grader 1 (every record without `grader_version`, through 0.9.5) failed every
search answer that cited a line, because it read only the evidence fence and search verifies
its citations in its hits fence. A record also keeps the full answer, so the fix can be
applied to old runs without re-running a model:

  * regrade(run, tasks) re-grades every task entry with bench_grade.grade(): the stored
    answer (its {corpus}/{stage} tokens pointed at a stand-in stage, as the grader saw an
    absolute staged path), the stored timeout and error flags, the draft's stored output,
    and the ledger signals the record kept (`signals`, since grader 2), else the one a
    grader-1 grade read, recovered from that grade (bench_grade.grader1_signals). It rewrites
    checks, pass, invented and details; everything else (answers, timings, judge verdicts)
    is kept. The scores are always computed from those fields (bench_score), so there are
    no stored aggregates to rewrite. Pure and deterministic.
  * regrade_stored(store, run_id, load_corpus) refuses a run whose stored answer does not
    match its answer_sha256 or whose corpus content is not the installed one, skips a run
    already graded by this grader, then writes a byte-identical backup of the original
    record to <state>/bench/backups/ and saves the re-graded run (atomic, index updated)
    stamped with GRADER_VERSION and a `regrades` log entry.

`igorlmctl bench regrade RUN_ID... | --all [--dry-run]` (bench_cli) is the command. Stdlib
only, so it runs on a release install's system python3.
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

from igorlm import bench_grade
from igorlm import bench_run

STAND_IN = bench_run.Workspace(corpus="/tmp/igorlm-bench-regrade/corpus",
                               work="/tmp/igorlm-bench-regrade/work",
                               root="/tmp/igorlm-bench-regrade")
BACKUP_DIR = "backups"
GRADED = ("checks", "pass", "invented", "details")      # the fields a regrade rewrites

# (version, split) -> bench_corpus.Corpus; raises RegradeError when that corpus does not load
LoadCorpus = Callable[[str, str], Any]


class RegradeError(Exception):
    """This run cannot be re-graded; the message says why. Nothing was written."""


class TaskChange(NamedTuple):
    """One task whose grade changed: its pass before and after, and the checks that moved."""
    id: str
    tool: str
    was: bool
    now: bool
    checks: tuple[str, ...]


class Outcome(NamedTuple):
    """A re-graded copy of the run, what changed, and the judged tasks that now pass their
    checks in a judged run but carry no verdict (they wait for `bench judge`)."""
    run: dict
    changes: list[TaskChange]
    awaiting_judge: list[str]


class Stored(NamedTuple):
    """regrade_stored's result: the outcome (None when skipped), the backup written (None on a
    dry run or a skip), and why the run was skipped (None when it was re-graded)."""
    outcome: Outcome | None
    backup: str | None
    skipped: str | None

    @property
    def changes(self) -> list[TaskChange]:
        return self.outcome.changes if self.outcome else []


def _unstage(text: Any) -> Any:
    """A stored text with {corpus}/{stage} pointed at the stand-in stage (bench_run.relativize's
    inverse), so the grader sees an absolute staged path, as it did in the run. An answer
    that itself wrote the literal text `{corpus}` gets a path there too: relativize cannot be
    undone exactly, and no check reads such a token."""
    if not isinstance(text, str):
        return text
    return (text.replace(bench_run.SCRIPT_TOKEN, STAND_IN.corpus)
            .replace(bench_run.STAGE_TOKEN, STAND_IN.root))


def _signals(rec: Mapping, task: Mapping, answer: str) -> dict:
    """What result_record handed the grader, from what the record kept."""
    signals: dict[str, Any] = {"timeout": bool(rec.get("timeout")),
                               "error": bool(rec.get("error"))}
    if "output" in rec:
        signals["output_text"] = _unstage(rec["output"])
    stored = rec.get("signals")
    if isinstance(stored, Mapping):
        signals.update(stored)
    else:
        signals.update(bench_grade.grader1_signals(task, answer, rec.get("checks") or {},
                                                   rec.get("details") or {}))
    return signals


def _regrade_task(rec: dict, task: Mapping) -> TaskChange | None:
    """Re-grade one task entry in place; the change, or None when its grade is the same."""
    answer = _unstage(rec.get("answer") or "")
    graded = bench_grade.grade(task, answer, _signals(rec, task, answer))
    new = {"checks": dict(graded["checks"]), "pass": bool(graded["pass"]),
           "invented": bool(graded["invented"]),
           "details": {k: bench_run.relativize(str(v), STAND_IN)
                       for k, v in (graded.get("details") or {}).items()}}
    old = {"checks": dict(rec.get("checks") or {}), "pass": bool(rec.get("pass")),
           "invented": bool(rec.get("invented")), "details": dict(rec.get("details") or {})}
    rec.update(new)
    if old == new:
        return None
    moved = tuple(n for n in sorted(set(old["checks"]) | set(new["checks"]))
                  if old["checks"].get(n) != new["checks"].get(n))
    return TaskChange(str(rec.get("id")), rec.get("tool", "?"), old["pass"], new["pass"], moved)


def _check_answer(rec: Mapping) -> None:
    stored = rec.get("answer") or ""
    if hashlib.sha256(stored.encode()).hexdigest() != rec.get("answer_sha256"):
        raise RegradeError(f"task {rec.get('id')}: its stored answer does not match its "
                           "answer_sha256 (the record was edited): not re-graded")


def regrade(run: Mapping, tasks: Mapping[str, Mapping]) -> Outcome:
    """A copy of `run` with every graded task re-graded against `tasks` (id -> corpus task).

    Raises:
        RegradeError: a task the corpus does not hold, or a stored answer that does not
            match its answer_sha256.
    """
    doc = copy.deepcopy(dict(run))
    changes: list[TaskChange] = []
    for rec in doc.get("tasks") or []:
        if not isinstance(rec, dict):
            raise RegradeError("a task entry is not an object: the run file is damaged")
        if rec.get("corpus_error"):
            continue                                 # never graded: no answer was asked for
        task = tasks.get(rec.get("id"))
        if task is None:
            raise RegradeError(f"task {rec.get('id')} is not in the corpus: not re-graded")
        _check_answer(rec)
        change = _regrade_task(rec, task)
        if change:
            changes.append(change)
    judged_run = bool(doc.get("judge"))
    waiting = [c.id for c in changes if judged_run and c.now and not c.was
               and _task(doc, c.id).get("judged") and _task(doc, c.id).get("verdict") is None]
    doc["grader_version"] = bench_grade.GRADER_VERSION
    return Outcome(doc, changes, waiting)


def _task(doc: Mapping, task_id: str) -> Mapping:
    return next(t for t in doc["tasks"] if t.get("id") == task_id)


def _corpus_tasks(run: Mapping, load_corpus: LoadCorpus) -> dict[str, Mapping]:
    """The run's corpus tasks by id, from the installed corpus with the run's content."""
    block = run.get("corpus") or {}
    version, split = block.get("version"), block.get("split") or "public"
    corpus = load_corpus(version, split)
    want = block.get("content_sha256")
    same = (corpus.content_sha256 == want) if want else (corpus.sha256 == block.get("sha256"))
    if not same:
        raise RegradeError(f"the installed corpus {version} ({split}) is not the corpus this "
                           "run answered (its content identity differs): not re-graded")
    return {t.id: t for t in corpus.tasks}


def backup_path(store: bench_run.RunStore, run: Mapping, now: datetime.datetime) -> str:
    """<state>/bench/backups/<run_id>.grader-<version or none>.<UTC stamp>.json, unused."""
    version = run.get("grader_version")
    stem = os.path.join(store.base, BACKUP_DIR, f"{run['run_id']}.grader-"
                        f"{'none' if version is None else version}.{now:%Y%m%dT%H%M%SZ}")
    path, n = stem + ".json", 1
    while os.path.exists(path):
        n += 1
        path = f"{stem}-{n}.json"
    return path


def regrade_stored(store: bench_run.RunStore, run_id: str, load_corpus: LoadCorpus, *,
                   dry_run: bool = False) -> Stored:
    """Re-grade the stored run `run_id` and save it, after a backup of the original.

    Raises:
        bench_run.UnknownRun: no stored run has this id.
        RegradeError: the run cannot be re-graded (nothing was written).
    """
    try:
        run = store.load(run_id)
    except ValueError as e:                          # json.JSONDecodeError: a damaged file
        raise RegradeError(f"its run file does not parse ({e})") from None
    if not isinstance(run, dict) or run.get("run_id") != run_id \
            or not isinstance(run.get("corpus"), dict):
        raise RegradeError("its run file does not hold a run (no matching run_id or corpus)")
    if run.get("grader_version") == bench_grade.GRADER_VERSION:
        return Stored(None, None, f"already graded by grader {bench_grade.GRADER_VERSION}")
    outcome = regrade(run, _corpus_tasks(run, load_corpus))
    if dry_run:
        return Stored(outcome, None, None)
    now = datetime.datetime.now(datetime.timezone.utc)
    backup = backup_path(store, run, now)
    outcome.run.setdefault("regrades", []).append(
        {"at": f"{now:%Y-%m-%dT%H:%M:%SZ}", "from": run.get("grader_version"),
         "to": bench_grade.GRADER_VERSION, "changed": [c.id for c in outcome.changes],
         "backup": os.path.basename(backup)})
    try:
        os.makedirs(os.path.dirname(backup), exist_ok=True)
        shutil.copy2(store.path(run_id), backup)
        store.save(outcome.run)                      # atomic: the original stays on failure
    except OSError as e:
        raise RegradeError(f"could not write the backup or the run ({e}): the run file or "
                           f"its index entry may not be updated; {backup}, when it exists, "
                           "holds the original") from None
    return Stored(outcome, backup, None)


def report_lines(run_id: str, result: Stored, dry_run: bool = False) -> list[str]:
    """What `bench regrade` prints for one run."""
    outcome = result.outcome
    if outcome is None:
        return [f"{run_id}: {result.skipped}: left as it is"]
    n = sum(1 for t in outcome.run.get("tasks") or () if not t.get("corpus_error"))
    verb = "would be re-graded" if dry_run else "re-graded"
    lines = [f"{run_id}: {verb} with grader {bench_grade.GRADER_VERSION}; "
             f"{len(outcome.changes)} of {n} tasks changed"]
    lines += [f"  {c.id} {c.tool}: {_word(c.was)} -> {_word(c.now)} ({', '.join(c.checks)})"
              for c in outcome.changes]
    if outcome.awaiting_judge:
        lines.append(f"  {len(outcome.awaiting_judge)} judged task(s) now pass their checks "
                     f"and wait for the judge ({', '.join(outcome.awaiting_judge)}): the "
                     f"score leaves them out until `igorlmctl bench judge {run_id}` judges "
                     "them")
    if result.backup:
        lines.append(f"  backup of the original: {result.backup}")
    return lines


def _word(passed: bool) -> str:
    return "pass" if passed else "fail"


def run_ids_for(store: bench_run.RunStore, run_ids: Sequence[str], every: bool) -> list[str]:
    """The ids to re-grade: those named, else (with --all) every stored run, newest first
    (a run already graded by this grader is then skipped by regrade_stored)."""
    if run_ids:
        return list(run_ids)
    if not every:
        return []
    return [e["run_id"] for e in store.index() if isinstance(e.get("run_id"), str)]
