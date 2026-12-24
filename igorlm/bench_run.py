"""Tool execution, the run file and resume for an IgorLM bench run (feature_igorlm_bench
Tasks 2.2, 2.4 and 2.5, FR-6, FR-11).

WHY THIS EXISTS. A benchmark needs the real tool code to answer known tasks, one call at a
time, with every answer graded, its ledger row read and the result stored where an
interrupted run can resume. This module is that orchestration, in two halves:

  * The WORKER (`python -m igorlm.bench_run --worker`, launched by SubprocessLauncher with
    the environment bench_stage.stage() built) imports the server, proves its isolation
    (bench_stage.isolation_problems(), else it runs nothing), and for each task: sets up the
    tool once (ServerPort.prepare: clew indexes the corpus repo, vision finds its engine; a
    tool that cannot be set up is "not run", EC-1/EC-2), resolves the task's arguments under
    the staged corpus (prepare_task), calls the in-process tool function and reads the ONE
    ledger row that call appended (the staged ledger has one writer and calls are
    sequential, so "the row appended during this call" is that call's row). It streams JSON
    events on its original stdout; everything the server prints goes to stderr.
  * The RUNNER (Runner.run, in the parent) reads those events with a deadline per phase. A
    task whose answer does not arrive within TIMEOUT_FACTOR x its tool's own budget is a
    timeout (EC-6): the worker is killed (with the processes it started: hostprocs.stop_tree,
    its process group on Linux, its whole tree on Windows; the in-flight call is abandoned)
    and a fresh worker takes the remaining tasks. Each answer is graded by
    bench_grade.grade() and appended to the run file, which RunStore writes atomically after
    every task; --resume never re-runs a finished task (EC-12). A run whose chat stack is
    dead stops (bug_bench_host_ram_and_dead_session FR-1): DEAD_STACK_AFTER stack-death
    errors in a row, or the engine process the sampler's footprint reader watched gone, set
    `aborted` {reason, at_task, not_run} and finish the run; bench_validity then calls it
    invalid.

Vision (Task 2.4): with --target live the worker reuses the daemon's own vision engine and
never starts one on the daemon's port (it is "not run" when that engine is down); with
--target staged it starts its own CPU engine on the stage's ephemeral port, and the stage
stops it at teardown.

--profile (Task 2.5, built in Phase C3): the runner knows nothing of it. bench_cli holds the
daemon's bench session (bench_session_client), which loads the entry, and stages the run
against it (bench_stage.ChatModel); the runner then measures whatever the stage points at.

LM Studio is only ever READ by a worker: server._lms, the one site every lms call goes
through, runs only `ps`, `ls` and `version` there (ServerPort._lms_read_only).

Run files hold no absolute paths: answers are stored with the staged corpus root written as
{corpus} and the stage root as {stage}, with forward slashes after them on every system, so a
run file reads the same wherever it was made (relativize()). A script is given the corpus root
as bash takes a path (hosttools.slashed), and the grader reads an answer's stage paths in that
spelling too. Only the ledger row fields the score reads are kept. Stdlib only (NFR-5); the
worker half imports server.py and needs the venv.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple, Protocol

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import bench_grade  # noqa: E402
from igorlm import bench_stage  # noqa: E402
from igorlm import bench_validity  # noqa: E402
from igorlm import statefile  # noqa: E402
from igorlm import vram_tiers  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402

SCHEMA = 1
# The task format's owner is bench_corpus (Phase 1); these mirror its PATH_ARGS, OUT_ARGS and
# SCRIPT_TOKEN, and tests/test_bench_run.py fails if they drift.
PATH_ARGS = ("paths", "path", "context_paths", "target")
OUT_ARGS = ("out_path",)
SCRIPT_TOKEN = "{corpus}"
STAGE_TOKEN = "{stage}"
# What follows a root in a path: components in either separator, up to a character no file
# name holds on Windows (relativize() respells them; on Linux they are kept as they are).
_DRIVE = re.compile(r"([A-Za-z]):/")
_PATH_TAIL = r'''((?:[\\/][^\\/\s:*?"<>|']+)*)'''
TIMEOUT_FACTOR = 1.5              # a task times out at 1.5 x its tool's own budget (§ Metrics)
STARTUP_TIMEOUT_S = 180.0         # the worker imports the server and proves its isolation
SETUP_TIMEOUT_S = 1800.0          # a tool's one-off setup: a clew index build, a vision start
CLEW_BUILD_WAIT_S = 1200
GUARD_POLL_S = 1.0                # with a memory guard, the runner looks at it this often (NFR-2)
OUTPUT_MAX_BYTES = 400 * 1024     # a draft's output file kept for grading and the judge
ROW_FIELDS = ("tool", "ok", "ms", "source_bytes", "returned_chars",
              "est_claude_tokens_avoided", "prompt_tokens", "completion_tokens", "kind",
              "flags", "ev_ok", "ev_unverified", "hits_cited", "hits_unverified", "call_id",
              # the requested policy and the reasoning tokens the engine reported: a fast call
              # that reasoned is the tier approval's T5 signal (feature_vram_tiers Task 3.3)
              "model", "reasoning_tokens")
# The ledger facts the grader reads when an answer shows no fence (bench_grade's
# UNVERIFIED_SIGNALS, plus the verified counts), kept in the record so a regrade has them.
SIGNAL_FIELDS = ("ev_ok", "ev_unverified", "hits_cited", "hits_unverified")
ERROR_MARK = "IGORLM ERROR"     # answer_signals.ERROR_MARK's text
GIT_TIMEOUT_S = 30
NO_HEAL = "a bench run never heals the stack (no LM Studio start, model load or unit start)"
# The server functions a worker replaces (ServerPort); a rename fails the worker loudly.
PATCHED = ("_lms", "_kick_stack_resolution", "_stack_cv", "_stack_state",
           "_ensure_own_vision", "_own_healthy", "_touch_own", "_resolve_vision",
           "_set_vision_state", "_download_vision")
LMS_READ_ONLY = frozenset({"ps", "ls", "version"})   # the only lms subcommands a worker runs
LMS_REFUSED_RC = 126
LMS_REFUSED = "lms {sub} refused: a bench run never changes LM Studio (it only reads ps/ls)"
_RUN_ID = re.compile(r"^\d{8}T\d{6}Z-[0-9a-f]{6}$")
# a dead run stops and is invalid (bug_bench_host_ram_and_dead_session Phase 1): the rules are
# bench_validity's, pure and importable by every consumer of stored runs
DEAD_STACK_AFTER = bench_validity.DEAD_STACK_AFTER
validity_of = bench_validity.validity_of
_GIT_ENV = {"GIT_AUTHOR_NAME": "igorlm-bench", "GIT_AUTHOR_EMAIL": "bench@localhost",
            "GIT_COMMITTER_NAME": "igorlm-bench", "GIT_COMMITTER_EMAIL": "bench@localhost",
            "GIT_CONFIG_NOSYSTEM": "1"}

Grader = Callable[[Mapping, str, Mapping], Mapping]
Emit = Callable[[dict], None]


class RunError(Exception):
    """The run cannot go on (the worker could not start or refused); the message says why."""


class UnknownRun(RunError):
    """No stored run has this id."""


class CorpusTaskError(Exception):
    """A task the corpus got wrong (EC-23): reported apart from model failures."""


class WorkerExited(Exception):
    """The worker process ended without its `done` event; the message is its stderr tail."""


class Workspace(NamedTuple):
    """Where a worker resolves tasks: the staged corpus copy, its scratch dir, the stage."""
    corpus: str
    work: str
    root: str


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _now_iso() -> str:
    return _utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


# ---- the run file ---------------------------------------------------------------------------
class RunStore:
    """<state>/bench/runs/<run_id>.json (atomic, statefile.save_state) and the dashboard's
    index <state>/bench/index.json. `state` is the REAL state dir (FR-11). `clock` stamps new
    run ids (default: the UTC now); a test passes a fixed one for deterministic ids."""

    def __init__(self, state: str,
                 clock: Callable[[], datetime.datetime] | None = None) -> None:
        self.base = os.path.join(state, "bench")
        self.runs = os.path.join(self.base, "runs")
        self.index_path = os.path.join(self.base, "index.json")
        self._clock = clock or _utcnow

    def new_id(self, now: datetime.datetime | None = None) -> str:
        """A run id `YYYYmmddTHHMMSSZ-xxxxxx` stamped at `now`, else at the store's clock."""
        now = now or self._clock()
        return now.strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)

    def path(self, run_id: str) -> str:
        return os.path.join(self.runs, run_id + ".json")

    def load(self, run_id: str) -> dict:
        """The stored run, or UnknownRun (an id that is not a run id is unknown too)."""
        if not isinstance(run_id, str) or not _RUN_ID.match(run_id):
            raise UnknownRun(f"no bench run {run_id!r} (ids look like 20261122T101500Z-1a2b3c; "
                             f"igorlmctl bench list shows them)")
        try:
            return json.loads(hostfiles.read_replaced(self.path(run_id)).decode("utf-8"))
        except FileNotFoundError:
            raise UnknownRun(f"no bench run {run_id!r} in {self.runs} "
                             f"(igorlmctl bench list shows the runs)") from None

    def save(self, run: Mapping) -> None:
        """Write the run atomically, then its index entry (under the index's lock)."""
        os.makedirs(self.runs, exist_ok=True)
        statefile.save_state(self.path(run["run_id"]), run)
        with statefile.state_lock(self.index_path):
            entries = [e for e in self.index() if e.get("run_id") != run["run_id"]]
            entries.append(_index_entry(run))
            entries.sort(key=lambda e: e["run_id"], reverse=True)
            statefile.save_state(self.index_path, {"schema": SCHEMA, "runs": entries})

    def runs_of_model(self, files: Iterable[str]) -> Iterator[dict]:
        """The stored runs whose model file (the index's `model`, a basename) is one of
        `files`, newest first, each read only when the caller asks for the next one; a run
        whose file is gone or unreadable is skipped (the bench session's room check,
        feature_shared_lmstudio_keeper)."""
        names = set(files)
        for entry in self.index():
            model = entry.get("model")
            if not isinstance(model, str) or model not in names:
                continue
            try:
                yield self.load(entry.get("run_id"))
            except (UnknownRun, OSError, ValueError):
                continue

    def valid_runs(self) -> Iterator[dict]:
        """The stored runs that are valid measurements (validity_of, judged on load; an old
        run is never rewritten), newest first; a run whose file is gone or unreadable is
        skipped. Plan Task 1.4's store-level filter; Phase 2's host_need (FR-10) reads it."""
        for entry in self.index():
            try:
                run = self.load(entry.get("run_id"))
            except (UnknownRun, OSError, ValueError):
                continue
            if validity_of(run)["valid"]:
                yield run

    def index(self) -> list[dict]:
        """The index's entries, newest first; [] when there is none yet."""
        try:
            doc = json.loads(hostfiles.read_replaced(self.index_path).decode("utf-8"))
        except (OSError, ValueError):
            return []
        runs = doc.get("runs") if isinstance(doc, dict) else None
        return [e for e in runs or () if isinstance(e, dict)]


def _index_entry(run: Mapping) -> dict:
    corpus = run.get("corpus") or {}
    return {"run_id": run["run_id"], "started_at": run.get("started_at"),
            "finished_at": run.get("finished_at"), "mode": run.get("mode"),
            "target": run.get("target"), "corpus": corpus.get("version"),
            "split": corpus.get("split"), "tasks_done": len(run.get("tasks") or ()),
            "model": (run.get("model") or {}).get("file"),
            # judged once the run is finished (a running session's restore is not known yet)
            "valid": validity_of(run)["valid"] if run.get("finished_at") else None}


# the corpus facts a run records; content_sha256 is bench_corpus's content identity (FR-C8)
CORPUS_KEYS = ("version", "split", "sha256", "content_sha256", "weights", "reference_mix")
FINGERPRINT_KEYS = (("hardware", "gpus"), ("hardware", "accelerator"),
                    ("hardware", "gpu_class"), ("model", "file"), ("model", "sha256"),
                    ("profile", "id"), ("profile", "settings_sha256"), ("corpus", "sha256"),
                    ("corpus", "split"), ("mode",), ("target",))
TIER_KEY = ("cap", "tier_gb")              # in the fingerprint only when present (NFR-5)


def _pick(run: Mapping, path: tuple[str, ...]) -> Any:
    value: Any = run
    for key in path:
        value = value.get(key) if isinstance(value, Mapping) else None
    return value


def run_tier(run: Mapping) -> int | None:
    """The VRAM tier a run is judged against (its cap block's tier_gb), None without one."""
    return _pick(run, TIER_KEY)


def fingerprint(run: Mapping) -> str:
    """sha256 over the facts a resume must not change (EC-12): hardware, model, profile,
    corpus, mode and target, and the VRAM tier when the run has one (feature_vram_tiers
    FR-2). A run without a tier hashes exactly as before tiers existed (NFR-5)."""
    picked = [_pick(run, p) for p in FINGERPRINT_KEYS]
    if run_tier(run) is not None:
        picked.append(["tier_gb", run_tier(run)])
    blob = json.dumps(picked, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def new_run(store: RunStore, *, mode: str, target: str, corpus: Mapping,
            facts: Mapping, tier: int | None = None) -> dict:
    """A schema-1 run document (plan § Results format) with no task yet. The clew and
    doxygen versions collect() read are recorded beside the grader version (null when
    absent; bug_bench_unverified_citations D2). They are the versions at the run's start:
    they are not in the resume fingerprint, so a run resumed after a clew upgrade keeps
    them, and `bench compare` judges it by them. `tier` (--tier, feature_vram_tiers FR-2)
    gives the run a `cap` block, unmeasured until the run finishes; without it the run has
    none. Raises vram_tiers.TierError for a tier that is not one."""
    run = {"schema": SCHEMA, "run_id": store.new_id(), "mode": mode, "target": target,
           "corpus": {k: corpus.get(k) for k in CORPUS_KEYS},
           "igorlm": facts.get("igorlm"), "hardware": facts.get("hardware"),
           "lmstudio": facts.get("lmstudio"), "model": facts.get("model"),
           "profile": facts.get("profile"), "judge": None, "sampler": None,
           "contention": {"sampled": False, "contended_calls": 0}, "not_run": {},
           "tasks": [], "started_at": _now_iso(), "finished_at": None,
           "grader_version": bench_grade.GRADER_VERSION,
           "clew_version": facts.get("clew_version"),
           "doxygen_version": facts.get("doxygen_version")}
    if tier is not None:
        run["cap"] = vram_tiers.verdict(None, tier)
    run["fingerprint"] = fingerprint(run)
    return run


def resume_problems(saved: Mapping, fresh: Mapping) -> list[str]:
    """Why `saved` cannot be resumed with today's facts `fresh` ([] when it can, EC-12)."""
    problems = []
    if saved.get("finished_at"):
        problems.append(f"run {saved['run_id']} already finished at {saved['finished_at']}")
    old = (saved.get("igorlm") or {}).get("commit")
    new = (fresh.get("igorlm") or {}).get("commit")
    if old != new:
        problems.append(f"the IgorLM commit changed ({old} -> {new}): start a new run")
    if run_tier(saved) != run_tier(fresh):
        problems.append(f"the run is judged against {_tier_words(run_tier(saved))}, not "
                        f"{_tier_words(run_tier(fresh))} (EC-4): resume it with its own tier, "
                        "or start a new run")
        if _untiered(saved) != _untiered(fresh):
            problems.append("the fingerprint changed (hardware, model, profile, corpus, mode "
                            "or target differ from the run's): start a new run")
    elif saved.get("fingerprint") != fresh.get("fingerprint"):
        problems.append("the fingerprint changed (hardware, model, profile, corpus, mode or "
                        "target differ from the run's): start a new run")
    return problems


def _untiered(run: Mapping) -> str:
    """The fingerprint of `run` without its tier (the other facts' part of it)."""
    return fingerprint({k: v for k, v in run.items() if k != "cap"})


def _tier_words(tier: int | None) -> str:
    return "no tier" if tier is None else f"the {tier} GB tier"


# ---- task arguments -------------------------------------------------------------------------
def _under(base: str, rel: Any, where: str) -> str:
    if not isinstance(rel, str) or not rel or os.path.isabs(rel):
        raise CorpusTaskError(f"{where} must be a relative path, got {rel!r}")
    path = os.path.normpath(os.path.join(base, rel))
    if not bench_stage._inside(path, base):
        raise CorpusTaskError(f"{where} {rel!r} escapes {base}")
    return path


def _git(repo: str, *args: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(_GIT_ENV)
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, env=env,
                       timeout=GIT_TIMEOUT_S)
    if r.returncode != 0:
        said = (r.stderr.strip() or r.stdout.strip())[:300]     # git commit speaks on stdout
        raise CorpusTaskError(f"git {args[0]} failed: {said}")


def _commit_repo(task: Mapping, ws: Workspace) -> str:
    """A throwaway repo for a commit_message task: the setup's base committed, its patch
    staged on top (plan § Corpus design, source 5)."""
    setup = task.get("setup") or {}
    repo = os.path.join(ws.work, task["id"], "repo")
    if os.path.isdir(repo):
        bench_stage.remove_tree(repo)
    if setup.get("base"):
        shutil.copytree(_under(ws.corpus, setup["base"], "setup.base"), repo)
    else:
        os.makedirs(repo)
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "base")
    _git(repo, "apply", "--index", _under(ws.corpus, setup.get("patch"), "setup.patch"))
    return repo


CLEW_MARKERS = (".git", ".clew.yaml")      # clew_state.repo_root's repository markers


def ensure_clew_repo(target: str | None, corpus: str | None) -> str | None:
    """Make a clew task's target, the STAGED copy of a corpus repo, a git work tree clew can
    build (bug_bench_search_clew_checks B-1): None when it is ready, else the not-run reason.

    The corpus cannot carry a `.git` (the IgorLM repo would record a gitlink) and clew
    refuses a directory without a repository marker, so the runner commits the staged copy
    as a throwaway repo, with the helper and identity of commit_message's (_commit_repo).
    A target that already holds a marker is left as it is. Only a directory inside the
    staged corpus is ever initialised; anything else is refused. A git that is missing or
    fails is a reason (clew stays optional: the clew tools are "not run", the run goes on),
    and nothing half-made is left behind.
    """
    if not target or not os.path.isdir(target):
        return None                                  # clew_build names the bad target
    if any(os.path.exists(os.path.join(target, m)) for m in CLEW_MARKERS):
        return None
    why = "the corpus repo could not be made a git work tree"
    if not corpus:
        return f"{why}: no staged corpus to confine it to"
    real, root = os.path.realpath(target), os.path.realpath(corpus)
    if real == root or not bench_stage._inside(real, root):
        return f"{why}: {target} is not a directory inside the staged corpus {corpus}"
    try:
        _git(target, "init", "-q")
        _git(target, "add", "-A")
        _git(target, "commit", "-q", "-m", "corpus")
    except (CorpusTaskError, OSError, subprocess.TimeoutExpired) as e:
        bench_stage.remove_tree(os.path.join(target, ".git"))
        missing = isinstance(e, FileNotFoundError)
        return f"{why}: " + ("git is not installed" if missing else str(e))
    return None


def prepare_task(task: Mapping, ws: Workspace) -> dict:
    """The tool's keyword arguments for `task`, resolved under the workspace: PATH_ARGS under
    the staged corpus, SCRIPT_TOKEN replaced, OUT_ARGS under work/<task id>/ (EC-23), and a
    commit_message task's repo built. CorpusTaskError for anything that escapes."""
    kwargs = dict(task.get("args") or {})
    for key in PATH_ARGS:
        if key not in kwargs:
            continue
        value = kwargs[key]
        kwargs[key] = ([_under(ws.corpus, v, key) for v in value] if isinstance(value, list)
                       else _under(ws.corpus, value, key))
    for key in OUT_ARGS:
        if key in kwargs:
            out_dir = os.path.join(ws.work, task["id"])
            kwargs[key] = _under(out_dir, kwargs[key], key)
            os.makedirs(os.path.dirname(kwargs[key]), exist_ok=True)
    for key, value in kwargs.items():
        if isinstance(value, str) and SCRIPT_TOKEN in value:
            # a script is bash's to read: the corpus root with forward slashes on Windows,
            # where bash would take a backslash for an escape
            kwargs[key] = value.replace(SCRIPT_TOKEN, hosttools.slashed(ws.corpus))
    if task["tool"] == "commit_message":
        kwargs.update(repo_path=_commit_repo(task, ws), staged=True)
    return kwargs


def relativize(text: str, ws: Workspace) -> str:
    """`text` with the staged corpus root as {corpus} and the stage root as {stage}, and what
    follows a root written with forward slashes ({corpus}/sources/notes.py), so a run file
    reads the same whichever system made it. A root is found in either spelling: as the
    system writes the path, and as a script was given it (hosttools.slashed)."""
    for path, token in ((ws.corpus, SCRIPT_TOKEN), (ws.root, STAGE_TOKEN)):
        text = _respell(text, path, token)
    return text


def _respell(text: str, root: str, new_root: str) -> str:
    """`text` with every path under `root` (in either spelling) written as `new_root` plus
    its tail with forward slashes."""
    for spelling in _spellings(root):
        text = re.sub(re.escape(spelling) + _PATH_TAIL,
                      lambda m: new_root + hosttools.slashed(m.group(1)), text)
    return text


def _spellings(path: str) -> list[str]:
    """The ways `path` is written in an answer: as the system writes it, as a script was
    given it (hosttools.slashed), and, for a path with a drive letter, as Git for Windows'
    bash prints it (`pwd` says /c/Users/me for C:/Users/me)."""
    slashed = hosttools.slashed(path)
    found = [path, slashed]
    drive = _DRIVE.match(slashed)
    if drive:
        found.append(f"/{drive.group(1).lower()}/{slashed[drive.end():]}")
    return list(dict.fromkeys(found))


def _as_graded(answer: str, ws: Workspace) -> str:
    """The answer as the grader reads it: the stage's paths with forward slashes, the way
    they are stored and regraded. The grader finds a citation's file by its path
    (answer_signals.cited_spans), and that reader keeps only the last component of a path
    written with backslashes. On Linux this is the answer itself."""
    for root in (ws.corpus, ws.root):
        answer = _respell(answer, root, hosttools.slashed(root))
    return answer


# ---- the worker -----------------------------------------------------------------------------
class ToolPort(Protocol):
    """What the worker needs from the tools: ServerPort in a real run."""

    def prepare(self, tool: str, kwargs: Mapping) -> str | None: ...
    def budget_s(self, tool: str, kwargs: Mapping) -> float: ...
    def call(self, tool: str, kwargs: Mapping) -> tuple[str, Mapping | None]: ...


def _read_output(kwargs: Mapping) -> str | None:
    for key in OUT_ARGS:
        try:
            with open(kwargs[key], encoding="utf-8", errors="replace") as f:
                return f.read(OUTPUT_MAX_BYTES)
        except (KeyError, OSError):
            continue
    return None


def _run_one(task: Mapping, kwargs: Mapping, port: ToolPort, emit: Emit) -> None:
    emit({"event": "start", "id": task["id"], "budget_s": port.budget_s(task["tool"], kwargs)})
    t0 = time.monotonic()
    try:
        answer, row = port.call(task["tool"], kwargs)
    except Exception as e:                    # noqa: BLE001 - any tool fault is that task's error
        answer, row = f"{ERROR_MARK}: the tool raised {type(e).__name__}: {e}", None
    result = {"event": "result", "id": task["id"], "answer": answer if isinstance(
        answer, str) else str(answer), "wall_ms": int((time.monotonic() - t0) * 1000),
        "row": {k: row[k] for k in ROW_FIELDS if row and k in row} if row else None}
    if any(k in kwargs for k in OUT_ARGS):
        result["output_text"] = _read_output(kwargs)
    emit(result)


def worker_loop(spec: Mapping, port: ToolPort, emit: Emit) -> None:
    """Run spec["tasks"] in order through `port`, streaming hello / not_run / start / result
    / done events (module docstring). A tool that cannot be set up is reported once and its
    tasks skipped."""
    ws = Workspace(**spec["workspace"])
    emit({"event": "hello", "pid": os.getpid()})
    not_run: set[str] = set()
    for task in spec["tasks"]:
        tool = task["tool"]
        if tool in not_run:
            continue
        try:
            kwargs = prepare_task(task, ws)
        except CorpusTaskError as e:
            emit({"event": "result", "id": task["id"], "corpus_error": str(e)})
            continue
        reason = port.prepare(tool, kwargs)
        if reason:
            not_run.add(tool)
            emit({"event": "not_run", "tool": tool, "reason": reason})
            continue
        _run_one(task, kwargs, port, emit)
    emit({"event": "done"})


class ServerPort:
    """The in-process server tools (server.locate(...) etc.) behind the worker's port."""

    def __init__(self, server: Any, vision_mode: str | None, corpus: str | None = None) -> None:
        """`corpus` is the staged corpus root: the only place a clew target may be made a
        git work tree (ensure_clew_repo); None refuses any such init."""
        missing = [n for n in PATCHED if not hasattr(server, n)]
        if missing:
            raise RuntimeError("the server no longer has " + ", ".join(missing) + ": the bench "
                               "cannot guarantee it never heals the stack or loads a model")
        self.server, self.vision_mode, self.corpus = server, vision_mode, corpus
        self._ready: dict[Any, str | None] = {}
        self._lms_read_only()
        self._never_heal_the_stack()
        if vision_mode == bench_stage.VISION_REUSE:
            self._never_spawn_on_the_daemons_port()
        self._never_load_vision_into_lm_studio()

    def _lms_read_only(self) -> None:
        """Every lms call the server makes goes through server._lms, so in a worker that one
        choke point runs only LMS_READ_ONLY subcommands: no `lms load` / `unload` / `get` /
        `server start` / `daemon up` can reach the user's LM Studio from any path (the
        resolver, the vision placement reconcile, the GPU retry, the stack healer)."""
        server, real = self.server, self.server._lms

        def lms_read_only(*args: str, **kwargs: Any) -> tuple[int, str]:
            sub = args[0] if args else ""
            if sub not in LMS_READ_ONLY:
                return LMS_REFUSED_RC, LMS_REFUSED.format(sub=sub)
            kwargs.pop("wake", None)                  # a read never wakes LM Studio
            kwargs.pop("launching", None)
            return real(*args, **kwargs)
        server._lms = lms_read_only

    def _never_heal_the_stack(self) -> None:
        """A bench measures the stack as it is. The server's self-healing on a stack failure
        (start LM Studio, `lms load` the chat model, reap GPU engines, systemctl-start the
        balancer unit) would act on the user's machine, so in a worker it fails at once
        instead: the call records the failure it met (an IGORLM ERROR), nothing is started."""
        server = self.server

        def no_heal(force_launch: bool = False) -> str:
            with server._stack_cv:
                server._stack_state.update(state="failed", ts=time.time(), cause="bench",
                                           detail=NO_HEAL)
                server._stack_cv.notify_all()
            return "failed"
        server._kick_stack_resolution = no_heal

    def _never_spawn_on_the_daemons_port(self) -> None:
        """--target live: the vision engine on this port is the DAEMON's. Reuse it while it is
        up; never start one in its place (the daemon would find a stranger on its port)."""
        server = self.server

        def reuse_only() -> tuple[bool, str]:
            if server._own_healthy():
                server._touch_own()
                return True, f"the daemon's vision engine on :{server.VISION_OWN_PORT}"
            return False, "the daemon's vision engine is not running (a bench never starts one)"
        server._ensure_own_vision = reuse_only

    def _never_load_vision_into_lm_studio(self) -> None:
        """The server's vision resolver may `lms get` the vision model or `lms load` it onto
        the GPU in the user's LM Studio when no engine answers (describe_image's recovery).
        In a worker it only asks _ensure_own_vision (staged: the bench's own CPU engine on
        the stage's port; live: the daemon's engine, reuse only) and fails otherwise."""
        server = self.server

        def resolve_no_load(load: bool = True) -> str:
            ok, detail = server._ensure_own_vision()
            server._set_vision_state("ready" if ok else "failed",
                                     detail if ok else f"{NO_HEAL}: {detail}")
            return "ready" if ok else "failed"
        server._resolve_vision = resolve_no_load
        server._download_vision = lambda *_a, **_k: False

    def _prepare_vision(self) -> str | None:
        ok, detail = self.server._ensure_own_vision()
        return None if ok else f"no vision engine: {detail}"

    def _prepare_clew(self, target: str | None) -> str | None:
        """None when the clew tools can run on `target`, else why not ("not run", EC-1).
        clew is optional: without it nothing is prepared, not even the git work tree."""
        if not self.server._clew_available():
            return "clew is not installed (no clew-mcp)"
        problem = ensure_clew_repo(target, self.corpus)
        if problem:
            return problem
        answer = self.server.clew_build(target=target, wait_s=CLEW_BUILD_WAIT_S)
        if answer.lstrip().startswith(ERROR_MARK):
            return "the corpus repo could not be indexed: " + answer.strip().splitlines()[0]
        return None

    def prepare(self, tool: str, kwargs: Mapping) -> str | None:
        """None when `tool` can run, else why not; once per tool (clew: once per target)."""
        if tool == "describe_image":
            key: Any = tool
            make: Callable[[], str | None] = self._prepare_vision
        elif tool in ("clew_digest", "clew_explore"):
            key = ("clew", kwargs.get("target"))
            make = lambda: self._prepare_clew(kwargs.get("target"))      # noqa: E731
        else:
            return None
        if key not in self._ready:
            self._ready[key] = make()
        return self._ready[key]

    def budget_s(self, tool: str, kwargs: Mapping) -> float:
        """The tool's own wall-clock budget (the server's knobs and caps)."""
        s = self.server
        if tool == "locate":
            return float(s._locate_budget())
        if tool == "describe_image":
            return float(s._vision_budget_s())
        if tool == "run_and_digest":
            return float(kwargs.get("timeout_s", 120)) + s.TOTAL_DEADLINE
        return float(s.TOTAL_DEADLINE)

    def call(self, tool: str, kwargs: Mapping) -> tuple[str, Mapping | None]:
        """(answer, this call's ledger row): the row appended to the staged ledger during it."""
        ledger = self.server.LEDGER
        before = os.path.getsize(ledger) if os.path.exists(ledger) else 0
        answer = getattr(self.server, tool)(**kwargs)
        rows = []
        if os.path.exists(ledger):
            with open(ledger, "rb") as f:
                f.seek(before)
                rows = [json.loads(line) for line in f.read().splitlines() if line.strip()]
        mine = [r for r in rows if isinstance(r, dict) and r.get("tool") == tool]
        return answer, (mine[-1] if mine else None)


def worker_main() -> int:
    """The worker process: events on the original stdout, everything else on stderr."""
    events = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def emit(ev: dict) -> None:
        events.write(json.dumps(ev) + "\n")
        events.flush()
    spec = json.load(sys.stdin)
    problems = bench_stage.isolation_problems()
    if problems:
        emit({"event": "fatal", "reason": "the bench stage leaks: " + "; ".join(problems)})
        return 3
    from igorlm import server
    try:
        port = ServerPort(server, os.environ.get(bench_stage.VISION_MODE_ENV),
                          corpus=spec["workspace"]["corpus"])
    except RuntimeError as e:
        emit({"event": "fatal", "reason": str(e)})
        return 3
    worker_loop(spec, port, emit)
    return 0


class SubprocessLauncher:
    """Starts workers in the stage's environment, each one a process tree of its own
    (hostprocs.start_tree) that kill() ends whole."""

    def __init__(self, st: bench_stage.Stage, python: str = sys.executable) -> None:
        self.st, self.python, self.launched = st, python, 0

    def launch(self, tasks: Sequence[Mapping]) -> SubprocessWorker:
        self.launched += 1
        log = os.path.join(self.st.root, f"worker-{self.launched}.log")
        spec = {"tasks": list(tasks), "workspace": Workspace(
            self.st.corpus, self.st.work, self.st.root)._asdict()}
        # -P: the work dir (the cwd) is never sys.path[0], so a .py file a corpus script
        # wrote there cannot shadow a module of this worker; PYTHONPATH names the checkout.
        return SubprocessWorker([self.python, "-P", "-m", "igorlm.bench_run", "--worker"],
                                self.st.env, spec, log, self.st.work)


class SubprocessWorker:
    """One worker process; its event lines arrive through a reader thread and a queue."""
    _EOF = object()

    def __init__(self, argv: list[str], env: Mapping[str, str], spec: Mapping, log: str,
                 cwd: str) -> None:
        self.log = log
        with open(log, "w") as err:
            self.proc = hostprocs.start_tree(argv, env=dict(env), cwd=cwd,
                                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=err, text=True)
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        try:
            self.proc.stdin.write(json.dumps(spec))
            self.proc.stdin.close()
        except OSError:
            pass                  # it died first: the reader sees EOF and WorkerExited follows

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if isinstance(ev, dict):
                self.q.put(ev)
        self.q.put(self._EOF)

    def next_event(self, timeout: float) -> dict | None:
        """The next event, None when none arrives within `timeout` s, or WorkerExited."""
        try:
            ev = self.q.get(timeout=timeout)
        except queue.Empty:
            return None
        if ev is self._EOF:
            self.proc.wait()
            with open(self.log, errors="replace") as f:
                tail = f.read()[-1200:].strip()
            raise WorkerExited(f"exit {self.proc.returncode}: {tail}")
        return ev

    def kill(self) -> None:
        """Stop the worker now with what it started (hostprocs.stop_tree: its process group
        on Linux; on Windows every process of its tree)."""
        if self.proc.poll() is None:
            hostprocs.stop_tree(self.proc)
            self.proc.wait()


# ---- the runner -----------------------------------------------------------------------------
_PRESSURE = object()              # Runner._next_event: the memory guard tripped mid-wait


class _Phase(NamedTuple):
    kind: str                    # "hello" | "setup" | "task"
    deadline: float
    task: Mapping | None = None
    started: float = 0.0


class Runner:
    """Runs tasks through workers, grades them and keeps the run file current (module doc)."""

    def __init__(self, store: RunStore, launcher: Any, grade: Grader, ws: Workspace, *,
                 sampler: Any = None, own_inflight: int = 1,
                 progress: Callable[[str], None] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.store, self.launcher, self.grade, self.ws = store, launcher, grade, ws
        self.sampler, self.own, self.clock = sampler, own_inflight, clock
        self.progress = progress or (lambda _line: None)
        self.total = 0
        self._windows: list[tuple[float, float]] = []    # our own calls in flight
        self._orphans, self._orphan_since = 0, 0.0
        self._dead: list[str] = []                       # stack-death errors in a row (ids)
        self._warned = False                             # the guard's warning was printed

    def run(self, doc: dict, tasks: Sequence[Mapping]) -> dict:
        """Run every task of `tasks` not yet in `doc` (resume) and return the finished doc.
        The run stops early (`doc["aborted"]`, the rest not run) when its chat stack went down
        or its engine exited (bug_bench_host_ram_and_dead_session FR-1), or the sampler's
        memory guard tripped (FR-7: within GUARD_POLL_S, also mid-task); a resumed aborted
        run keeps its earlier abort in `earlier_aborts` (EC-3)."""
        self.total = len(tasks)
        doc["finished_at"] = None
        if isinstance(doc.get("aborted"), Mapping):
            doc.setdefault("earlier_aborts", []).append(doc.pop("aborted"))
        self._dead = []
        pending = self._pending(doc, tasks)
        while pending and "aborted" not in doc:
            self._one_worker(doc, pending)
            pending = self._pending(doc, pending)
        if "aborted" in doc:
            doc["aborted"]["not_run"] = [t["id"] for t in pending]
            self.progress(f"run stopped: {doc['aborted']['reason']}; {len(pending)} tasks not "
                          f"run")
        doc["finished_at"] = _now_iso()
        if self.sampler is not None:
            doc["sampler"] = self.sampler.summary()
            doc["contention"] = {"sampled": self.sampler.sampled_inflight,
                                 "contended_calls": sum(1 for t in doc["tasks"]
                                                        if t.get("contended"))}
        self.store.save(doc)
        return doc

    @staticmethod
    def _pending(doc: Mapping, tasks: Sequence[Mapping]) -> list[Mapping]:
        done = {t["id"] for t in doc["tasks"]}
        return [t for t in tasks if t["id"] not in done and t["tool"] not in doc["not_run"]]

    def _one_worker(self, doc: dict, pending: Sequence[Mapping]) -> None:
        """One worker over `pending`, until it is done, times out or exits."""
        worker = self.launcher.launch([_spec(t) for t in pending])
        phase = _Phase("hello", self.clock() + STARTUP_TIMEOUT_S)
        try:
            while phase is not None:
                phase = self._step(doc, pending, worker, phase)
        finally:
            worker.kill()

    def _step(self, doc: dict, pending: Sequence[Mapping], worker: Any,
              phase: _Phase) -> _Phase | None:
        try:
            ev = self._next_event(worker, phase)
        except WorkerExited as e:
            self._exited(doc, pending, phase, str(e))
            return None
        if ev is _PRESSURE:
            task = phase.task or self._next_task(doc, pending)
            self._abort(doc, self._pressure(), task["id"] if task else None)
            return None                      # _one_worker's finally kills the worker
        if ev is None:
            self._expired(doc, pending, phase)
            return None
        return self._handle(doc, pending, phase, ev)

    def _pressure(self) -> str:
        """The sampler's memory guard trip (bug_bench_host_ram_and_dead_session FR-7), or "".
        Every look at the guard also prints its stall warning once, when it first appears
        (bug_bench_guard_stall_without_shortage FR-7, OD-4 (a))."""
        self._warn_once()
        check = getattr(self.sampler, "memory_pressure", None)
        return check() if callable(check) else ""

    def _warn_once(self) -> None:
        """One `warning: ...` progress line for the guard's warning, the first time it is set."""
        if self._warned:
            return
        check = getattr(self.sampler, "memory_warning", None)
        warning = check() if callable(check) else ""
        if warning:
            self._warned = True
            self.progress(f"warning: {warning}")

    def _next_event(self, worker: Any, phase: _Phase) -> Any:
        """The worker's next event, None at the phase's deadline, or _PRESSURE when the memory
        guard tripped while waiting: with a host reader sampled, the wait is cut into
        GUARD_POLL_S slices so a guard stop comes within seconds, not at the task's end
        (NFR-2). Without one the wait is the one call it always was."""
        if getattr(self.sampler, "host", None) is None:
            return worker.next_event(max(0.0, phase.deadline - self.clock()))
        while True:
            left = max(0.0, phase.deadline - self.clock())
            ev = worker.next_event(min(left, GUARD_POLL_S))
            if ev is not None or left <= GUARD_POLL_S:
                return ev
            if self._pressure():
                return _PRESSURE

    def _handle(self, doc: dict, pending: Sequence[Mapping], phase: _Phase,
                ev: Mapping) -> _Phase | None:
        kind = ev.get("event")
        if kind == "fatal":
            raise RunError(ev.get("reason") or "the bench worker refused to run")
        if kind == "done":
            return None
        if kind == "start":
            task = _by_id(pending, ev["id"])
            now = self.clock()
            return _Phase("task", now + TIMEOUT_FACTOR * float(ev["budget_s"]), task, now)
        if kind == "not_run":
            doc["not_run"][ev["tool"]] = ev["reason"]
            self.progress(f"not run: {ev['tool']} ({ev['reason']})")
            self.store.save(doc)
        elif kind == "result":
            self._record(doc, _by_id(pending, ev["id"]), ev, phase)
            if "aborted" in doc:
                return None                  # _one_worker's finally kills the worker
        return _Phase("setup", self.clock() + SETUP_TIMEOUT_S)

    def _next_task(self, doc: Mapping, pending: Sequence[Mapping]) -> Mapping | None:
        rest = self._pending(doc, pending)
        return rest[0] if rest else None

    def _expired(self, doc: dict, pending: Sequence[Mapping], phase: _Phase) -> None:
        if phase.kind == "hello":
            raise RunError(f"the bench worker did not start within {STARTUP_TIMEOUT_S:.0f} s")
        if phase.kind == "task":
            self._record(doc, phase.task, {"timeout": True}, phase)
            return
        task = self._next_task(doc, pending)
        if task is not None:
            self._not_run(doc, task["tool"], f"its setup took over {SETUP_TIMEOUT_S:.0f} s")

    def _exited(self, doc: dict, pending: Sequence[Mapping], phase: _Phase,
                why: str) -> None:
        if phase.kind == "hello":
            raise RunError(f"the bench worker exited before it started: {why}")
        if phase.kind == "task":
            self._record(doc, phase.task, {"answer": f"{ERROR_MARK}: the bench worker "
                                                     f"exited: {why}"}, phase)
            return
        task = self._next_task(doc, pending)
        if task is not None:
            self._not_run(doc, task["tool"], f"the worker exited while setting it up: {why}")

    def _not_run(self, doc: dict, tool: str, reason: str) -> None:
        doc["not_run"][tool] = reason
        self.progress(f"not run: {tool} ({reason})")
        self.store.save(doc)

    def own_in_flight(self) -> int:
        """Our calls in flight at the balancer: one per task call (`own`) plus each call a
        timeout abandoned, until a sample shows it gone (M6: an abandoned call of ours is
        not another client's)."""
        if self._orphans and self.sampler is not None:
            for t, n in self.sampler.samples_since(self._orphan_since):
                mine = self.own if any(s <= t <= e for s, e in self._windows) else 0
                if n <= mine:
                    self._orphans = 0
                    break
        return self.own + self._orphans

    def _contended(self, phase: _Phase, now: float) -> bool:
        if self.sampler is None or phase.kind != "task":
            return False
        self._windows.append((phase.started, now))
        return self.sampler.contended(phase.started, now, self.own_in_flight())

    def _record(self, doc: dict, task: Mapping, ev: Mapping, phase: _Phase) -> None:
        now = self.clock()
        contended = self._contended(phase, now)
        if ev.get("timeout"):
            self._orphans, self._orphan_since = self._orphans + 1, now
        rec = result_record(task, ev, self.grade, self.ws, contended)
        doc["tasks"].append(rec)
        self.store.save(doc)
        self.progress(_progress_line(len(doc["tasks"]), self.total, rec))
        self._watch(doc, rec)

    def _watch(self, doc: dict, rec: Mapping) -> None:
        """The circuit breaker (FR-1): DEAD_STACK_AFTER stack-death errors in a row, the
        engine process the sampler watched gone, or the memory guard tripped (FR-7) abort the
        run after this task."""
        self._dead = self._dead + [rec["id"]] if bench_validity.task_stack_dead(rec) else []
        if len(self._dead) >= DEAD_STACK_AFTER:
            first = self._dead[0]
            self._abort(doc, f"{bench_validity.STACK_DOWN_AT.format(task=first)} "
                             f"({len(self._dead)} stack errors in a row)", first)
        elif self.sampler is not None and self.sampler.engine_gone():
            self._abort(doc, bench_validity.ENGINE_EXITED.format(task=rec["id"]), rec["id"])
        elif pressure := self._pressure():
            self._abort(doc, pressure, rec["id"])

    def _abort(self, doc: dict, reason: str, at_task: str | None) -> None:
        doc["aborted"] = {"reason": reason, "at_task": at_task, "not_run": []}
        self.store.save(doc)


def _spec(task: Mapping) -> dict:
    """The JSON-safe part of a task a worker needs."""
    return {"id": task["id"], "tool": task["tool"], "args": _plain(task.get("args") or {}),
            "setup": _plain(task.get("setup"))}


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _by_id(tasks: Sequence[Mapping], task_id: str) -> Mapping:
    for t in tasks:
        if t["id"] == task_id:
            return t
    raise RunError(f"the worker answered for an unknown task {task_id!r}")


def result_record(task: Mapping, ev: Mapping, grade: Grader, ws: Workspace,
                  contended: bool = False) -> dict:
    """One run-file task entry (plan § Results format) from a worker result event."""
    timeout = bool(ev.get("timeout"))
    row = ev.get("row") or {}
    answer = ev.get("answer") or ""
    base = {"id": task["id"], "tool": task["tool"], "size_class": task.get("size_class"),
            "judged": bool(task.get("rubric"))}     # the judge has a verdict to give
    if ev.get("corpus_error"):
        return {**base, "corpus_error": relativize(ev["corpus_error"], ws), "ok": False,
                "timeout": False, "error": False, "pass": False, "invented": False, "checks": {},
                "answer": "", "answer_sha256": None, "verdict": None, "contended": False}
    error = not timeout and (not row.get("ok") or answer.lstrip().startswith(ERROR_MARK))
    ledger = {k: row[k] for k in SIGNAL_FIELDS if k in row}
    signals = {"timeout": timeout, "error": error, "output_text": ev.get("output_text"),
               **ledger}
    graded = grade(task, _as_graded(answer, ws), signals)
    stored = relativize(answer, ws)
    rec = {**base, "ok": bool(row.get("ok")) and not timeout, "timeout": timeout,
           "error": error, "ms": None if timeout else row.get("ms", ev.get("wall_ms")),
           "source_bytes": row.get("source_bytes"), "returned_chars": row.get("returned_chars"),
           "claim": row.get("est_claude_tokens_avoided"),
           "prompt_tokens": row.get("prompt_tokens"),
           "completion_tokens": row.get("completion_tokens"),
           "checks": dict(graded["checks"]), "pass": bool(graded["pass"]),
           "invented": bool(graded["invented"]),
           "details": {k: relativize(str(v), ws)
                       for k, v in (graded.get("details") or {}).items()},
           "answer": stored, "answer_sha256": hashlib.sha256(stored.encode()).hexdigest(),
           "verdict": None, "contended": contended, "signals": ledger,
           "policy": row.get("model"), "reasoning_tokens": row.get("reasoning_tokens")}
    if "output_text" in ev:
        rec["output"] = None if ev["output_text"] is None else relativize(ev["output_text"], ws)
    return rec


def _progress_line(i: int, n: int, rec: Mapping) -> str:
    if rec.get("corpus_error"):
        verdict = "corpus error"
    elif rec.get("timeout"):
        verdict = "timeout"
    else:
        verdict = "pass" if rec["pass"] else ("error" if rec["error"] else "fail")
    took = f" {rec['ms'] / 1000:.1f} s" if isinstance(rec.get("ms"), (int, float)) else ""
    return f"[{i}/{n}] {rec['tool']} {rec['id']}: {verdict}{took}"


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        sys.exit(worker_main())
    print("usage: python -m igorlm.bench_run --worker (started by igorlmctl bench)",
          file=sys.stderr)
    sys.exit(2)
