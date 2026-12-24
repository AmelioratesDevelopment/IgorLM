"""`igorlmctl bench`: run the IgorLM benchmark, score and report a run, list runs
(feature_igorlm_bench Tasks 2.5 and 2.6, FR-6, FR-10, FR-11).

    igorlmctl bench [run] [--quick | --full] [--target live | staged] [--profile ID]
                      [--tier 4|8|12|16] [--tools LIST] [--judge] [--split public | heldout]
                      [--corpus VERSION] [--resume RUN_ID] [--yes]
    igorlmctl bench score RUN_ID      every aggregate of a stored run, as JSON (offline)
    igorlmctl bench report RUN_ID     the text report of a stored run
    igorlmctl bench list              the stored runs, newest first
    igorlmctl bench compare RUN_A RUN_B [RUN_C ...] [--json] [--deterministic]
                      [--allow LIST] [--tools LIST]
                                        stored runs compared with the first, paired over
                                        their shared tasks (bench_compare, Phase C1)
    igorlmctl bench approval RUN_A RUN_B --tier 4|8|12|16 [--reference RUN] [--json]
                                        does the pair meet the tier's approval bar T1-T6
                                        (tier_approval, feature_vram_tiers FR-9): exit 0
                                        met, 1 not met; it never flips a status
    igorlmctl bench tiers RUN_REF RUN_TIER [...] [--json] [--deterministic] [--allow LIST]
                                        the VRAM tier comparison: each run against the 16 GB
                                        reference, with its cap, window and caveats
                                        (tier_report, feature_vram_tiers FR-10); refused as
                                        bench compare refuses, exit 2
    igorlmctl bench pass-record RUN_A RUN_B --tier GB --tester NAME --host LABEL
                      [--reference RUN] [--override REASON] [--lmstudio TEXT]
                                        the catalog pass record of an approval pair, as JSON
                                        on stdout (cap copied from the run file, R7); refused
                                        unless the bar is met or the user overrides;
                                        --lmstudio gives the LM Studio version only for runs
                                        that recorded none
    igorlmctl bench session status | end
                                        the daemon's benchmark session: show it, or end it
                                        early (the daemon restores; Phase C3, FR-C16)
    igorlmctl bench corpus check [VERSION] [--split public|heldout]
                                        bench_corpus's own verb, passed through (Phase 1)
    igorlmctl bench judge RUN_ID [...] | judge calibrate [...]
                                        bench_judge's own verbs, passed through (Phase 3)

A run loads and verifies the corpus (bench_corpus, Phase 1), reads the facts it records
(bench_probe) from the REAL environment, stages an isolated environment (bench_stage), runs
the tasks through workers (bench_run), grades each answer (bench_grade, Phase 1), writes the
run file to <state>/bench/runs/ after every task, and prints the report. `--quick` is the
default and is indicative only; `--target live` (the default) measures the user's own engines,
so their own IgorLM calls are slower while it runs, and are counted as contention.

A tool marked "not run" (EC-1, EC-2) stays not run when the run is resumed: its rates are
absent, never 0; start a new run once clew or the vision engine is back. Contention is the
live balancer's in-flight count beyond the bench's own calls, for both targets (the user's
calls share the one LM Studio).

`--judge` (Phase 3) runs bench_judge.preflight() before the first task, so a missing SDK or
missing credentials refuse before any GPU time is spent; after the last task it judges the
run's judged tasks through bench_judge.judge_run() (estimate, consent unless --yes, verdicts
stored in the run file and the verdict cache).

`--profile ID` (Phase C3; only with `--target staged`) measures catalog entry X: an approved
profile id (`<entry>/<gpu class>`) or a catalog entry id whose load pins are all set, at its
catalog pins (user overrides never apply, FR-C9). The DAEMON swaps X in through its bench
session (bench_session_client: begin, renew the lease, end; NFR-C5: this CLI never runs `lms`),
and every IgorLM tool call on this machine fails loud until the session ends. Before the
first task the probe must see X loaded, or the run refuses (FR-C17). The staged run is pointed
at X in one place (bench_stage.ChatModel, FR-C18). The run file gets a `session` block with the
restore's {ok, diffs}; a restore that is not exact is the report's first line. A refusal from
the daemon is printed word for word; a daemon without the session route is EC-C14.

Every run records the chat model's GPU footprint (feature_vram_tiers FR-1): bench_probe's
footprint reader samples the model engine's own memory (llama-server, from nvidia-smi's
compute-apps query) beside the device-wide reading, and the run's sampler block gets a
`footprint` record (absolute peak, device peak, graphics baseline, every GPU process seen,
LM Studio's other processes apart, the engine's llama.cpp runtime). `--tier T` (only with
`--profile`) judges the run against the T GB tier (vram_tiers.verdict): the run gets a `cap`
block, the tier joins the resume fingerprint, and the report ends its memory lines with the
verdict. A tier run that could not read the footprint is "unmeasured" and approves nothing.

A run whose chat stack, engine or benchmark session failed is INVALID
(bug_bench_host_ram_and_dead_session Phase 1; bench_validity): the runner stops it after
DEAD_STACK_AFTER stack errors in a row or when its engine process exits, its `validity` block
says why, its cap is "invalid" (no tier verdict), the report prints "INVALID RUN: ..." where the
Tier line was, and the command exits EXIT_INVALID (3) so a campaign script stops. An invalid
run is never compared, approved or used to size the room check; `bench list` marks it, and
`bench report` shows it (old runs are judged on load, never rewritten).

A thin CLI in the shape of catalog_cli.py. Stdlib only (NFR-5); the workers it starts import
server.py, so they run on this checkout's venv interpreter when there is one.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import signal
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import bench_compare  # noqa: E402
from igorlm import bench_host  # noqa: E402
from igorlm import bench_probe  # noqa: E402
from igorlm import bench_run  # noqa: E402
from igorlm import bench_score  # noqa: E402
from igorlm import bench_session  # noqa: E402
from igorlm import bench_session_client as bsc  # noqa: E402
from igorlm import bench_stage  # noqa: E402
from igorlm import bench_validity  # noqa: E402
from igorlm import briefing_log  # noqa: E402
from igorlm import lmstudio_jobs  # noqa: E402
from igorlm import settings_client  # noqa: E402
from igorlm import tier_approval  # noqa: E402
from igorlm import tier_report  # noqa: E402
from igorlm import vram_tiers  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
from igorlm.hostos import terminal as hostterminal  # noqa: E402
from igorlm.release import tree as release_tree  # noqa: E402

VERBS = ("run", "score", "report", "list", "compare", "regrade", "corpus", "judge", "session",
         "approval", "pass-record", "tiers")
PASS_THROUGH = ("corpus", "judge")             # verbs whose module owns its own arguments
PROG = "igorlmctl bench"
EXIT_REFUSED, EXIT_INTERRUPTED = 2, 130
EXIT_INVALID = 3          # the run finished but is invalid (bench_validity): a campaign stops
REPO = bench_stage.REPO_ROOT
LIVE_WARNING = ("--target live measures your own IgorLM engines: your own IgorLM calls are "
                "slower while it runs, and are counted as contention (a contended run cannot "
                "become a record).")
TIER_NEEDS_PROFILE = ("--tier judges the footprint of the model a --profile run swaps in, so it "
                      "runs only with --profile ID (and --target staged)")
HOST_CHECK_NEEDS_PROFILE = ("--host-memory-check off skips the host-memory check of the "
                            "benchmark session's begin, so it runs only with --profile ID")
PROFILE_LIVE = ("--profile swaps this machine's chat model for the run, so it runs only with "
                "--target staged: behind the live balancer the swapped model would also serve "
                "your own IgorLM calls")


class Refused(Exception):
    """A plain refusal: printed as `igorlmctl bench: <reason>`, exit 2."""


# ---- arguments ------------------------------------------------------------------------------
def _tools(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def _run_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=PROG, description="Run the IgorLM benchmark.")
    size = p.add_mutually_exclusive_group()
    size.add_argument("--quick", dest="mode", action="store_const", const="quick",
                      help="the fixed quick subset (default; indicative only)")
    size.add_argument("--full", dest="mode", action="store_const", const="full",
                      help="every task of the split")
    p.add_argument("--target", choices=bench_stage.TARGETS, default="live",
                   help="live: your running engines (default); staged: an own balancer")
    p.add_argument("--profile", metavar="ID",
                   help="with --target staged: measure this approved profile or catalog entry "
                        "(the daemon swaps it in for the run)")
    p.add_argument("--tier", type=int, choices=vram_tiers.TIERS, metavar="GB",
                   help="with --profile: judge the model's GPU footprint against this VRAM "
                        "tier (" + ", ".join(map(str, vram_tiers.TIERS)) + ")")
    p.add_argument("--host-memory-check", choices=("on", "off"), default="on",
                   help="with --profile: off skips begin's host-memory check (the run is "
                        "recorded as unofficial; the mid-run memory guard still applies)")
    p.add_argument("--tools", type=_tools, metavar="LIST", help="comma-separated tool names")
    p.add_argument("--judge", action="store_true",
                   help="judge open-ended answers after the run (paid; asks first)")
    p.add_argument("--batch", action="store_true",
                   help="with --judge: the Batch API (half price, slower)")
    p.add_argument("--split", choices=("public", "heldout"), default="public")
    p.add_argument("--corpus", metavar="VERSION", help="corpus version (default: the newest)")
    p.add_argument("--resume", metavar="RUN_ID", help="continue an interrupted run")
    p.add_argument("--yes", action="store_true", help="do not ask before acting")
    p.set_defaults(mode="quick")
    return p


def _id_parser(verb: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=f"{PROG} {verb}")
    p.add_argument("run_id", metavar="RUN_ID")
    return p


def _compare_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=f"{PROG} compare",
                                description="Compare stored runs with the first (the baseline)"
                                            ", paired over the tasks they share.")
    p.add_argument("run_ids", metavar="RUN_ID", nargs="+", help="the baseline, then the others")
    p.add_argument("--json", action="store_true", help="the schema-1 document")
    p.add_argument("--deterministic", action="store_true",
                   help="ignore judge verdicts: the deterministic checks only")
    p.add_argument("--allow", type=_tools, metavar="LIST", default=[],
                   help="lift these refusals: " + ", ".join(bench_compare.ALLOWABLE))
    p.add_argument("--tools", type=_tools, metavar="LIST", help="compare only these tools")
    return p


def _approval_parser(verb: str) -> argparse.ArgumentParser:
    """`bench approval` and `bench pass-record`: the pair, the tier and the reference; the
    pass record also names who measured where, and takes the user's override."""
    record = verb == "pass-record"
    p = argparse.ArgumentParser(
        prog=f"{PROG} {verb}",
        description=("Print the catalog pass record of an approval pair (JSON on stdout, for a "
                     "reviewed PR; the catalog is never edited)." if record else
                     "Does a pair of tier runs meet the tier's approval bar (memory, "
                     "quality, stability, repeatability, fast mode, a reference run)? Reads "
                     "only; approval stays the user's decision."))
    p.add_argument("run_ids", metavar="RUN_ID", nargs="+", help="the two approval runs")
    p.add_argument("--tier", type=int, choices=vram_tiers.TIERS, metavar="GB", required=True,
                   help="the VRAM tier (" + ", ".join(map(str, vram_tiers.TIERS)) + ")")
    p.add_argument("--reference", metavar="RUN_ID",
                   help="the 16 GB reference run of the same campaign (its relative score "
                        "is shown)")
    if record:
        p.add_argument("--tester", required=True, help="who measured (the record's tester)")
        p.add_argument("--host", required=True,
                       help="a label for the measuring machine (the record's host)")
        p.add_argument("--override", metavar="REASON",
                       help="the user's explicit decision to record an unmet bar; the reason "
                            "is written into the evidence")
        p.add_argument("--lmstudio", metavar="TEXT",
                       help='the LM Studio version text (e.g. "LM Studio 0.4.23") for runs '
                            "that recorded none; refused when a run recorded one, and said "
                            "in the evidence")
    else:
        p.add_argument("--json", action="store_true", help="the verdict document")
    return p


def _tiers_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=f"{PROG} tiers",
                                description="Compare VRAM tier runs with the 16 GB reference "
                                            "(the first run): quality, memory, window, speed "
                                            "and the measured-on caveats. Reads only.")
    p.add_argument("run_ids", metavar="RUN_ID", nargs="+",
                   help="the 16 GB reference, then the tier runs")
    p.add_argument("--json", action="store_true", help="the schema-1 document")
    p.add_argument("--deterministic", action="store_true",
                   help="ignore judge verdicts: the deterministic checks only")
    p.add_argument("--allow", type=_tools, metavar="LIST", default=[],
                   help="lift these refusals: " + ", ".join(bench_compare.ALLOWABLE))
    p.set_defaults(tools=None)
    return p


def _regrade_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=f"{PROG} regrade",
                                description="Re-grade stored runs with today's grader, from "
                                            "their stored answers (no model, no network); "
                                            "each original is backed up first.")
    p.add_argument("run_ids", metavar="RUN_ID", nargs="*", help="the runs to re-grade")
    p.add_argument("--all", action="store_true",
                   help="every stored run not yet graded by this grader")
    p.add_argument("--dry-run", action="store_true", help="show what would change; write nothing")
    return p


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """The verb (run when none is named) and its arguments."""
    argv = list(argv)
    verb = argv.pop(0) if argv and argv[0] in VERBS else "run"
    if verb in PASS_THROUGH:
        return argparse.Namespace(verb=verb, rest=argv)
    simple = {"run": _run_parser, "compare": _compare_parser,
              "approval": lambda: _approval_parser("approval"),
              "pass-record": lambda: _approval_parser("pass-record"), "tiers": _tiers_parser}
    if verb in simple:
        args = simple[verb]().parse_args(argv)
    elif verb == "list":
        args = argparse.ArgumentParser(prog=f"{PROG} list").parse_args(argv)
    elif verb == "regrade":
        parser = _regrade_parser()
        args = parser.parse_args(argv)
        if not args.run_ids and not args.all:
            parser.error("name the runs to re-grade (RUN_ID ...) or pass --all")
        if args.run_ids and args.all:
            parser.error("name the runs (RUN_ID ...) or pass --all, not both")
    elif verb == "session":
        p = argparse.ArgumentParser(prog=f"{PROG} session",
                                    description="The daemon's benchmark session (FR-C16).")
        p.add_argument("action", choices=("status", "end"))
        args = p.parse_args(argv)
    else:
        args = _id_parser(verb).parse_args(argv)
    args.verb = verb
    return args


# ---- the corpus (Phase 1) -------------------------------------------------------------------
def _phase1() -> tuple[Any, Any]:
    try:
        from igorlm import bench_corpus, bench_grade
    except ImportError as e:
        raise Refused(f"the corpus loader and graders (feature_igorlm_bench Phase 1) are not "
                      f"in this build ({e.name})") from None
    return bench_corpus, bench_grade


def _load(bench_corpus: Any, version: str | None, split: str) -> Any:
    try:
        return bench_corpus.load(version, split)          # None: the newest version
    except bench_corpus.CorpusError as e:
        raise Refused(str(e)) from None


def _select(bench_corpus: Any, corpus: Any, mode: str, tools: list[str] | None) -> list:
    unknown = sorted(set(tools or ()) - set(bench_corpus.TOOLS))
    if unknown:
        raise Refused(f"--tools: unknown {', '.join(unknown)} "
                      f"(one of {', '.join(bench_corpus.TOOLS)})")
    tasks = list(corpus.quick_tasks()) if mode == "quick" else list(corpus)
    return [t for t in tasks if not tools or t["tool"] in tools]


def _corpus_info(corpus: Any) -> dict:
    return {"version": corpus.version, "split": corpus.split, "sha256": corpus.sha256,
            "content_sha256": corpus.content_sha256, "weights": dict(corpus.weights) or None,
            "reference_mix": None if corpus.reference_mix is None else dict(
                corpus.reference_mix)}


# ---- run ------------------------------------------------------------------------------------
def _worker_python() -> str:
    """The interpreter the bench worker and the staged daemon run under: this checkout's venv
    (the worker imports the daemon, which needs its packages), found by the release client's
    one rule for where a venv keeps its interpreter (bin/python on Linux,
    Scripts\\python.exe on Windows); this interpreter where there is no venv."""
    venv = release_tree.venv_python(REPO)
    return venv if os.access(venv, os.X_OK) else sys.executable


def _judge_preflight(args: argparse.Namespace) -> Any:
    """--judge: the judge's config after its preflight (SDK and credentials present), or None
    without --judge. Refuses before any task runs (EC-13)."""
    if not args.judge:
        return None
    from igorlm import bench_judge
    try:
        cfg = bench_judge.judge_config()
        bench_judge.preflight(cfg)
    except bench_judge.JudgeError as e:
        raise Refused(f"--judge: {e}") from None
    return cfg


def judge_after_run(store: bench_run.RunStore, doc: dict, corpus: Any, session: Any) -> dict:
    """Judge a finished run (bench_judge.judge_run over the whole corpus) and save the run
    with its verdicts; the run is returned unchanged when the user declines the cost."""
    from igorlm import bench_judge
    new = bench_judge.judge_run(doc, list(corpus), corpus.root, session)
    if new is not doc:
        store.save(new)
    return dict(new)


def _judge(store: bench_run.RunStore, doc: dict, corpus: Any, cfg: Any,
           args: argparse.Namespace) -> dict:
    """--judge after the run; a judge failure leaves the run saved unjudged, with the hint."""
    from igorlm import bench_judge, cost
    bench_judge._warn_uncalibrated(cfg, sys.stdout)       # the judge's own wording
    hint = f"the run is saved unjudged: judge it with {PROG} judge {doc['run_id']}"
    try:
        session = bench_judge.cli_session(cfg, yes=args.yes, batch=args.batch,
                                          run_id=doc["run_id"])
        return judge_after_run(store, doc, corpus, session)
    except (bench_judge.JudgeError, cost.PricingError, OSError, ValueError) as e:
        print(f"{PROG}: the judge stopped: {e}; {hint}", file=sys.stderr)
    except KeyboardInterrupt:
        print(f"\n{PROG}: judging interrupted; {hint}", file=sys.stderr)
    return doc


def _profile_entry(args: argparse.Namespace) -> dict | None:
    """--profile's catalog entry (FR-C9), or None without --profile. Refuses before anything
    is asked of the daemon: the live target, an unknown id, a vision entry, an unpinned
    candidate (EC-C15)."""
    if not args.profile:
        return None
    if args.target != "staged":
        raise Refused(f"--profile {args.profile}: {PROFILE_LIVE}")
    try:
        return bsc.resolve(args.profile)
    except bsc.SessionError as e:
        raise Refused(str(e)) from None


def _the_run(store: bench_run.RunStore, args: argparse.Namespace, corpus: Any,
             facts: Mapping) -> dict:
    """The run document to fill: a new one, or the stored one when it may be resumed."""
    fresh = bench_run.new_run(store, mode=args.mode, target=args.target,
                              corpus=_corpus_info(corpus), facts=facts, tier=args.tier)
    fresh["tools"] = args.tools
    if not args.resume:
        return fresh
    saved = store.load(args.resume)
    problems = bench_run.resume_problems(saved, fresh)
    if problems:
        raise Refused(f"--resume {args.resume}: " + "; ".join(problems))
    return saved


def _keep_saved_tier(args: argparse.Namespace, saved: Mapping) -> None:
    """--resume without --tier keeps the run's own tier; a --tier given stays, so another one
    is refused by the fingerprint (EC-4)."""
    if args.tier is None:
        args.tier = bench_run.run_tier(saved)


def _from_saved(store: bench_run.RunStore, args: argparse.Namespace) -> dict | None:
    """--resume: the run's own mode, target, corpus, tools and --profile entry replace the
    arguments; a profile run resumes in a new session for the same entry (EC-C8). The run's
    tier is kept unless --tier names one; another tier is refused by the fingerprint (EC-4).
    Returns the entry when --profile was given (resolved here), else None."""
    saved = store.load(args.resume)
    if saved.get("judge") and not args.judge:
        raise Refused(f"--resume {args.resume}: the run is judged; resume it with --judge so "
                      f"the tasks still to run are judged too")
    args.mode, args.target, args.tools = saved["mode"], saved["target"], saved.get("tools")
    args.split, args.corpus = saved["corpus"]["split"], saved["corpus"]["version"]
    _keep_saved_tier(args, saved)
    requested = (saved.get("session") or {}).get("requested")
    entry = _profile_entry(args) if args.profile else None
    if entry is not None and entry["id"] != requested:
        raise Refused(f"--resume {args.resume}: the run measured "
                      f"{requested or 'the loaded model (no --profile)'}, not "
                      f"{entry['id']}; resume it without --profile, or start a new run")
    args.profile = requested
    return entry


def _sampler(footprint: bench_probe.FootprintReader) -> bench_probe.Sampler:
    """The run's 1 Hz sampler. The device-wide reader comes before the footprint reader, so
    both read at the same tick (footprint_block's graphics baseline). `ram_mib` is the host
    reader (bug_bench_host_ram_and_dead_session FR-7, FR-9): host memory per run and the
    memory guard, the engine's RSS read for the pids the footprint reader saw (and which
    engines those are: its scope, M5)."""
    live = os.environ.get("IGORLM_BALANCER") or bench_stage.LIVE_BALANCER_DEFAULT
    return bench_probe.Sampler({"vram_mib": bench_probe.vram_used_reader(os.environ),
                                "ram_mib": bench_probe.HostReader(
                                    engine_pids=footprint.engine_pids,
                                    engine_scope=footprint.scope),
                                "inflight": bench_probe.inflight_reader(live),
                                "footprint_mib": footprint})


@contextlib.contextmanager
def _interruptible():
    """The system's stop signals (hostprocs.stop_signals: SIGTERM and SIGHUP, a closed
    terminal, on Linux; SIGTERM and Ctrl-Break on Windows) raise KeyboardInterrupt for the
    block, so the stage's teardown runs and no balancer or vision engine is left behind (M1).
    After the first one, all are ignored until the block ends, so a second signal cannot cut
    the teardown short (N1). A Windows console that is closed sends no signal a program can
    catch: there only the next run's sweep of stale stages cleans up after it."""
    signals = hostprocs.stop_signals()

    def stop(_signum, _frame):
        for sig in signals:
            signal.signal(sig, signal.SIG_IGN)
        raise KeyboardInterrupt
    saved = {sig: signal.signal(sig, stop) for sig in signals}
    try:
        yield
    finally:
        for sig, handler in saved.items():
            signal.signal(sig, handler)


@dataclasses.dataclass
class _Job:
    """One `bench run`: its arguments, store, corpus, tasks and grader, and the run document
    once it exists (None until the facts are read)."""
    args: argparse.Namespace
    store: bench_run.RunStore
    corpus: Any
    tasks: list
    grade: Any
    doc: dict | None = None
    # what stages and runs the tasks (default _stage_and_run): the seam a test hosts its
    # approved tool-port stand-in in
    stage: Callable[[_Job, bench_stage.ChatModel | None, bench_probe.Sampler], None] | None = None
    # the session's model file (session_model_path), or None: the footprint reader then keeps
    # every engine (bug_cli_help_keeper_tick_lows M5)
    model_path: str | None = None

    def saved_text(self) -> str:
        """How much is saved and how to continue."""
        if self.doc is None:
            return "no task ran, so nothing is saved"
        return (f"{len(self.doc['tasks'])} tasks are saved; continue with "
                f"{PROG} --resume {self.doc['run_id']}")


def _announce(job: _Job) -> None:
    doc, corpus, args = job.doc, job.corpus, job.args
    print(f"bench run {doc['run_id']}: {len(job.tasks)} tasks, {args.mode}, target "
          f"{args.target}, corpus {corpus.version} {corpus.split}", flush=True)
    if args.target == "live":
        print(LIVE_WARNING, flush=True)


def _staged_run(job: _Job, chat: bench_stage.ChatModel | None = None) -> None:
    """Stage, run the tasks under the sampler, then record the footprint and the tier verdict
    (settle_footprint) once the run has finished."""
    footprint = bench_probe.footprint_reader(os.environ, job.model_path)
    resumed = bool(job.doc["tasks"])
    sampler = _sampler(footprint)
    (job.stage or _stage_and_run)(job, chat, sampler)
    if job.doc.get("finished_at"):
        settle_footprint(job.doc, footprint, resumed)
        job.store.save(job.doc)


def _stage_and_run(job: _Job, chat: bench_stage.ChatModel | None,
                   sampler: bench_probe.Sampler) -> None:
    args = job.args
    with bench_stage.stage(args.target, corpus_root=job.corpus.root, python=_worker_python(),
                           chat_model=chat) as st:
        if sampler.host is not None:            # the stage's own CPU vision engine (FR-9)
            sampler.host.watch_vision(lambda: bench_stage.own_vision_pid(st))
        sampler.start()
        try:
            bench_run.Runner(job.store, bench_run.SubprocessLauncher(st, _worker_python()),
                             job.grade, bench_run.Workspace(st.corpus, st.work, st.root),
                             sampler=sampler, own_inflight=int(args.target == "live"),
                             progress=_progress).run(job.doc, job.tasks)
        finally:
            sampler.stop()


def _progress(line: str) -> None:
    """A progress line, flushed: stdout to a log file is block-buffered, and the session's
    stderr lines must not overtake it (FR-6's log order)."""
    print(line, flush=True)


def settle_validity(doc: dict) -> dict:
    """The run's `validity` block (bench_validity.validity_of, FR-2), and the `invalid` cap of
    an invalid tier run (FR-3: no tier verdict; the footprint stays in the sampler block).
    Runs after the session block is final (_close_session); returns the block."""
    validity = bench_run.validity_of(doc)
    doc["validity"] = validity
    tier = bench_run.run_tier(doc)
    if not validity["valid"] and tier is not None:
        doc["cap"] = vram_tiers.invalid_cap(tier)
    return validity


def settle_footprint(doc: dict, footprint: bench_probe.FootprintReader, resumed: bool) -> None:
    """A finished run's footprint record into its sampler block, and its cap block judged on
    the footprint peak when the run has a tier (FR-1, FR-2). `resumed`: this segment continued
    a run, so the record covers this segment only (the sampler starts afresh on a resume)."""
    sampler = doc.get("sampler")
    if not isinstance(sampler, dict):
        return
    sampler["footprint"] = dict(bench_probe.footprint_block(sampler, footprint),
                                resumed=resumed)
    tier = bench_run.run_tier(doc)
    if tier is not None:
        # An interrupted segment's peak is never stored (the sampler block is written when a
        # run finishes), so a resumed run's peak is not "over the run" (FR-1): unmeasured.
        peak = None if resumed else sampler["footprint"]["footprint_peak_mib"]
        doc["cap"] = vram_tiers.verdict(peak, tier)


def _guarded(job: _Job, body: Callable[[], None]) -> int | None:
    """body() with SIGTERM/SIGHUP as KeyboardInterrupt: an interrupt prints what is saved
    and returns EXIT_INTERRUPTED; a RunError refuses with the same; None when it finished."""
    try:
        with _interruptible():
            body()
    except KeyboardInterrupt:
        print(f"\ninterrupted: {job.saved_text()}", file=sys.stderr)
        return EXIT_INTERRUPTED
    except bench_run.RunError as e:
        raise Refused(f"{e} ({job.saved_text()})") from None
    return None


def _report(job: _Job, judge_cfg: Any) -> int:
    """Settle the run's validity, judge a valid run when asked, print the report; 0, or
    EXIT_INVALID for an invalid run (FR-5: never 0 for an invalid run)."""
    doc = job.doc
    validity = settle_validity(doc)
    job.store.save(doc)
    if judge_cfg is not None and validity["valid"]:
        doc = _judge(job.store, doc, job.corpus, judge_cfg, job.args)
    elif judge_cfg is not None:
        print(f"{PROG}: the run is invalid, so it is not judged (no judge cost is spent)",
              file=sys.stderr)
    print(flush=True)
    print(report_text(doc), flush=True)
    return 0 if validity["valid"] else EXIT_INVALID


# ---- --profile: the daemon's bench session (Phase C3) ---------------------------------------
def _profile_warning(entry_id: str, mode: str) -> str:
    hours = bench_session.MAX_S[mode] / 3600
    return (f"--profile {entry_id}: the IgorLM daemon swaps this machine's chat model to "
            f"{entry_id} for this run and puts the previous one back afterwards. Until then "
            f"every IgorLM tool call on this machine fails loud (at most {hours:g} h for a "
            f"{mode} run; `{PROG} session end` stops it early).")


def _confirm_swap(args: argparse.Namespace) -> None:
    """--yes, or a yes at the terminal; refuses otherwise (nothing was asked of the daemon)."""
    if args.yes:
        return
    if not hostterminal.interactive(sys.stdin):
        raise Refused(f"--profile swaps the chat model: add --yes to go ahead without a "
                      f"question")
    if input("Go ahead? [y/N] ").strip().lower() not in ("y", "yes"):
        raise Refused("not started: nothing was swapped")


def session_model_path(entry: Mapping | None, model: Mapping) -> str | None:
    """The session's model file (bug_cli_help_keeper_tick_lows M5): the pin path, relative to
    the models folder, of the --profile `entry` whose file name the probe's model block
    records for that entry; None when that is not certain (no --profile, another entry, a file
    the entry does not pin). Pure."""
    if entry is None or not model.get("file") or model.get("entry_id") != entry.get("id"):
        return None
    paths = [pin["path"] for pin in entry.get("files") or ()
             if isinstance(pin, Mapping) and isinstance(pin.get("path"), str)]
    return next((p for p in paths if p.rsplit("/", 1)[-1] == model["file"]), None)


def _in_session(job: _Job, session: bsc.Session, entry: Mapping,
                ps_reader: Callable[[Mapping], list | None] | None = None) -> None:
    """Inside the session: the probe must see X under the session's identifier on this
    machine (FR-C17), then the staged run against X. `ps_reader`: bench_probe.collect's."""
    with session:
        if session.swapped:
            ready = dict(session.ready or {}, entry=session.entry)
            print(f"{lmstudio_jobs.bench_line(bsc.hold_of(ready))}: {session.identifier} is "
                  f"loaded", flush=True)
        else:
            print(f"no swap needed: {session.detail or session.identifier}", flush=True)
        facts = bench_probe.collect(os.environ, briefing_log.state_dir(), REPO,
                                    session_entry=entry["id"], identifier=session.identifier,
                                    ps_reader=ps_reader)
        problem = bsc.identity_problem(facts.get("model") or {}, entry["id"])
        if problem or not session.identifier:
            raise Refused(problem or "the daemon named no identifier for the session's model")
        job.doc = _the_run(job.store, job.args, job.corpus, facts)
        job.model_path = session_model_path(entry, facts.get("model") or {})
        if getattr(job.args, "host_memory_check", "on") == "off":
            job.doc["host_memory_check"] = "off"           # OD-6: kept on a resume
        set_session(job.doc, session.block())
        _announce(job)
        load = entry.get("load") or {}
        _staged_run(job, bench_stage.ChatModel(session.identifier, load.get("context_length"),
                                               load.get("parallel")))


def set_session(doc: dict, block: Mapping) -> None:
    """Put a session block into the run file (FR-C17). A resumed profile run opens a new
    session (EC-C8): the earlier one's block moves to `earlier_sessions`, so its restore is
    never lost."""
    prev = doc.get("session")
    if prev and prev.get("id") is not None and prev.get("id") != block.get("id"):
        doc.setdefault("earlier_sessions", []).append(prev)
    doc["session"] = dict(block)


def _session_outcome(session: bsc.Session) -> str:
    """What became of a swapped session, in one line (only called for a swapped one: a
    session that ended with no restore had something swapped and could not put it back,
    FR-6)."""
    if session.final is None:
        if session.note:
            return session.note
        return ("restore: not known (the end is sent again as this program exits)"
                if session.backstop_pending else
                "restore: not known (the daemon restores once the lease runs out)")
    if session.restore is None:
        why = session.final.get("error") or session.final.get("ended_by") or "no detail"
        return (f"the benchmark session ended, but its restore could not run ({why}): "
                f"{session.identifier or session.entry} may still be loaded; "
                f"`{PROG} session status` shows the state")
    return bsc.restore_line(session.restore)


def _close_session(job: _Job, session: bsc.Session) -> None:
    """After the session: the restore printed (a failed one on stderr, before any refusal),
    the lost lease named, and the run file's session block saved (FR-C17)."""
    if session.lost:
        print(f"{PROG}: the benchmark session ended during the run: {session.lost}",
              file=sys.stderr)
    if session.swapped:
        restore = session.restore
        print(_session_outcome(session),
              file=sys.stdout if restore and restore.get("ok") else sys.stderr, flush=True)
    if job.doc is not None:
        set_session(job.doc, session.block())
        job.store.save(job.doc)


def _session_for(job: _Job, entry_id: str) -> bsc.Session:
    """The benchmark session of a --profile run: begin's notice printed, and the host check
    turned off when --host-memory-check off asks (OD-6)."""
    return bsc.Session(settings_client.Client(), entry_id, job.args.mode,
                       on_notice=lambda text: print(text, flush=True),
                       host_check=getattr(job.args, "host_memory_check", "on") != "off")


def _profile_run(job: _Job, entry: Mapping, judge_cfg: Any) -> int:
    print(_profile_warning(entry["id"], job.args.mode), flush=True)
    _confirm_swap(job.args)
    session = _session_for(job, entry["id"])
    try:
        rc = _guarded(job, lambda: _in_session(job, session, entry))
    except bsc.SessionError as e:
        raise Refused(str(e)) from None
    finally:
        _close_session(job, session)
    if rc is None and session.interrupted:      # Ctrl-C while the daemon restored: no judge
        done = job.doc is not None and job.doc.get("finished_at")
        print("\ninterrupted while the session ended: " + (
            "the run is complete; the daemon is still restoring" if done
            else job.saved_text()), file=sys.stderr)
        return EXIT_INTERRUPTED
    return rc if rc is not None else _report(job, judge_cfg)


def _tier_needs_profile(args: argparse.Namespace, entry: dict | None) -> dict | None:
    """`entry`, or a refusal when --tier has no --profile entry to judge."""
    if args.tier is not None and entry is None:
        raise Refused(TIER_NEEDS_PROFILE)
    return entry


def cmd_run(args: argparse.Namespace) -> int:
    if args.batch and not args.judge:
        raise Refused("--batch is for the judge: use it with --judge")
    judge_cfg = _judge_preflight(args)
    store = bench_run.RunStore(briefing_log.state_dir())
    entry = _from_saved(store, args) if args.resume else None
    entry = _tier_needs_profile(args, entry or _profile_entry(args))
    if args.host_memory_check == "off" and entry is None:
        raise Refused(HOST_CHECK_NEEDS_PROFILE)
    bench_corpus, bench_grade = _phase1()
    corpus = _load(bench_corpus, args.corpus, args.split)
    job = _Job(args, store, corpus, _select(bench_corpus, corpus, args.mode, args.tools),
               bench_grade.grade)
    if entry is not None:
        return _profile_run(job, entry, judge_cfg)
    job.doc = _the_run(store, args, corpus,
                       bench_probe.collect(os.environ, briefing_log.state_dir(), REPO,
                                           identifier=bench_stage.configured_chat_model()))
    _announce(job)
    rc = _guarded(job, lambda: _staged_run(job))
    return rc if rc is not None else _report(job, judge_cfg)


# ---- score, report, list --------------------------------------------------------------------
def _pricing() -> Mapping | None:
    from igorlm import cost
    try:
        return cost.load_pricing()
    except (cost.PricingError, OSError, ValueError):
        return None


def _pct(v: float | None) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def _secs(ms: float | None) -> str:
    return "—" if ms is None else f"{ms / 1000:.1f} s"


def _ci(ci: Sequence[float] | None, scale: float = 100, digits: int = 0) -> str:
    return "—" if not ci else f"{ci[0] * scale:.{digits}f}-{ci[1] * scale:.{digits}f}"


def _model_reasons(model: Mapping) -> list[str]:
    """Why the model fact keeps a run unofficial: unknown, not loaded here, or a file outside
    the catalog are three different reasons (bug_bench_profile_probe_identity D2, EC-2)."""
    if model.get("entry_id"):
        return []
    if model.get("unknown"):
        return [f"model unknown ({model['unknown']})"]
    if not model.get("file"):
        return ["model not loaded on this machine"]
    return ["model not in the catalog"]


def unofficial_reasons(run: Mapping, s: Mapping) -> list[str]:
    """Why this run can never become an official record (EC-3, EC-4, EC-5, EC-10)."""
    reasons = []
    if run.get("mode") != "full":
        reasons.append("quick run")
    if (run.get("igorlm") or {}).get("dirty") is not False:
        reasons.append("dirty or unknown IgorLM tree")
    reasons.extend(_model_reasons(run.get("model") or {}))
    if (run.get("profile") or {}).get("status") != "approved":
        reasons.append(f"profile {(run.get('profile') or {}).get('status') or 'unknown'}")
    if not run.get("judge"):
        reasons.append("not judged")
    if s.get("contended_calls"):
        reasons.append(f"{s['contended_calls']} contended calls")
    reasons.extend(bench_host.unofficial(run))
    return reasons


def _headline(run: Mapping, s: Mapping) -> list[str]:
    basis = s["offset_basis"]
    offset = "—" if s["offset"] is None else f"{s['offset']:.1f}"
    lines = [f"IgorLM bench run {run['run_id']}"
             + ("   (quick: indicative only)" if s["indicative"] else ""),
             f"corpus {s['corpus']} {(run.get('corpus') or {}).get('split')} · target "
             f"{run.get('target')} · {run.get('started_at')} → {run.get('finished_at') or '—'}",
             "",
             f"Offset score: {offset}  (95% CI {_ci(s['offset_ci'], 1, 1)}; weights "
             f"{basis['weights']}, tool mix {basis['mix']})",
             f"Pass rate:    {_pct(s['pass_rate'])}  ({s['passed']}/{s['n']})",
             f"Realised offset: {s['realised_offset_tokens']:,} tokens"]
    if s.get("realised_offset_usd") is not None:
        from igorlm.performance import CLAIM_BASIS     # the one wording of the claim basis
        lines[-1] += f", about ${s['realised_offset_usd']:.2f} (estimate: {CLAIM_BASIS})"
    reasons = unofficial_reasons(run, s)
    if reasons:
        lines.append("unofficial: " + ", ".join(reasons))
    return lines


def _tool_table(s: Mapping) -> list[str]:
    head = (f"{'Tool':<16}{'Pass':>7}{'Rate':>8}{'95% CI':>10}{'p50':>9}{'p90':>9}"
            f"{'Timeouts':>10}{'Errors':>8}{'Invented':>10}")
    rows = [head]
    for tool, t in s["tools"].items():
        rows.append(f"{tool:<16}{t['pass']:>3}/{t['n']:<3}{_pct(t['rate']):>8}"
                    f"{_ci(t['ci']):>10}{_secs(t['p50_ms']):>9}{_secs(t['p90_ms']):>9}"
                    f"{t['timeouts']:>10}{t['errors']:>8}{t['invented']:>10}")
    rows += [f"not run: {tool} ({why})" for tool, why in s["not_run"].items()]
    return rows


def _facts(run: Mapping) -> list[str]:
    hw, model = run.get("hardware") or {}, run.get("model") or {}
    gpus = ", ".join(f"{g['name']} ({g['vram_mib']:,} MiB)" for g in hw.get("gpus") or ())
    runtime = (run.get("lmstudio") or {}).get("runtime") or {}
    tree = run.get("igorlm") or {}
    profile = run.get("profile") or {}
    return [f"Hardware: {hw.get('os')} {hw.get('os_version') or ''} · {gpus or 'no GPU read'}"
            f" · class {hw.get('gpu_class') or '—'} · RAM {hw.get('ram_mib') or '—'} MiB",
            f"LM Studio runtime: {runtime.get('name') or '—'} {runtime.get('version') or ''}",
            f"Model: {model.get('file') or '—'} · catalog entry {model.get('entry_id') or '—'}"
            f" · sha256 {(model.get('sha256') or '—')[:16]}",
            f"Profile: {profile.get('id') or '—'} ({profile.get('status') or 'unknown'})",
            f"IgorLM: {(tree.get('commit') or '—')[:12]}"
            f"{' (dirty)' if tree.get('dirty') else ''}"] + _session_fact(run)


def _footprint_notes(fp: Mapping) -> str:
    """The footprint line's qualifiers: several engines summed, a resumed segment."""
    notes = ""
    if (fp.get("engine_processes") or 0) > 1:
        notes += f" ({fp['engine_processes']} engine processes summed)"
    if fp.get("resumed"):
        notes += " (this resumed segment only: a tier verdict needs one whole run)"
    return notes


def _footprint_lines(run: Mapping) -> list[str]:
    """The GPU footprint line (runs that recorded one) and the tier verdict (--tier runs);
    nothing for a run from before feature_vram_tiers. A finished invalid run gets FR-3's
    INVALID RUN line where the tier verdict was (judged now: an old run's stored cap is not
    trusted)."""
    fp = (run.get("sampler") or {}).get("footprint")
    lines = []
    if isinstance(fp, Mapping):
        def mib(key: str) -> str:
            return "—" if fp.get(key) is None else f"{fp[key]:,} MiB"
        lines.append(f"GPU footprint: {mib('footprint_peak_mib')} (model engine, runtime "
                     f"{fp.get('engine_runtime') or '—'}) · device peak "
                     f"{mib('device_used_peak_mib')} · graphics baseline "
                     f"{mib('graphics_baseline_mib')} · LM Studio's other GPU processes "
                     f"{mib('lmstudio_other_peak_mib')} · other GPU processes "
                     f"{mib('foreign_peak_mib')}{_footprint_notes(fp)}")
    validity = bench_run.validity_of(run)
    if run.get("finished_at") and not validity["valid"]:      # a running session: not yet
        lines.append(bench_validity.invalid_line(validity))
    elif isinstance(run.get("cap"), Mapping):
        lines.append(vram_tiers.verdict_line(run["cap"]))
    return lines


def _session_fact(run: Mapping) -> list[str]:
    session = run.get("session")
    if not session:
        return []
    how = (f"swapped in by session {session.get('id')}" if session.get("swapped")
           else "already loaded, no swap")
    return [f"Benchmark session: {session.get('requested')} as {session.get('identifier')} "
            f"({how})"]


def _restore_head(run: Mapping) -> list[str]:
    """FR-C17: each benchmark session's restore that was not exact (this run's, and those of
    the sessions before a resume), as the report's first lines."""
    sessions = [*(run.get("earlier_sessions") or ()), run.get("session") or {}]
    return [bsc.restore_line(s["restore"]) for s in sessions
            if s.get("restore") and not s["restore"].get("ok")]


def report_text(run: Mapping, pricing: Mapping | None = None) -> str:
    """The text report of a run: a restore that was not exact first (FR-C17), then the
    headline, per-tool table, latency, memory, failures, facts."""
    s = bench_score.score(run, pricing=pricing if pricing is not None else _pricing())
    vram = "—" if s["vram_peak_mib"] is None else f"+{s['vram_peak_mib']:,} MiB"
    ram = "—" if s["ram_peak_mib"] is None else f"+{s['ram_peak_mib']:,} MiB"
    lines = _restore_head(run) + _headline(run, s) + [""] + _tool_table(s) + [
        "",
        f"Latency: p50 {_secs(s['p50_ms'])}, p90 {_secs(s['p90_ms'])} (ok calls only) · "
        f"{s['tok_s_out_p50'] or '—'} output tok per call-second · "
        f"{s['src_kb_s_p50'] or '—'} source KB/s · "
        f"{s['tasks_per_hour'] or '—'} tasks/h",
        f"Memory: VRAM peak {vram} · RAM peak {ram} (above the pre-run baseline)",
        *_footprint_lines(run),
        *bench_host.report_lines(run),
        f"Failures: Errors {_pct(s['fail_rate'])} · Timeouts {_pct(s['timeout_rate'])} · "
        f"Invented {_pct(s['invented_rate'])} · corpus errors {s['corpus_errors']} · "
        f"contended calls {s['contended_calls']}",
        f"Judge: {s['judge'] or 'not judged'}"
        + (f" · {s['judge_excluded']} tasks left out (refused or unjudged)" if s["judge"]
           else ""),
        ""] + _facts(run)
    return "\n".join(lines)


def cmd_score(args: argparse.Namespace) -> int:
    run = bench_run.RunStore(briefing_log.state_dir()).load(args.run_id)
    print(json.dumps(bench_score.score(run), indent=1, sort_keys=True))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    print(report_text(bench_run.RunStore(briefing_log.state_dir()).load(args.run_id)))
    return 0


def _listed_valid(store: bench_run.RunStore, entry: Mapping) -> bool:
    """False only for a finished run judged invalid: the index entry's flag (None while the
    run is unfinished), or, for an entry written before the flag existed, the run file judged
    now (a file that cannot be read is listed as it was)."""
    if "valid" in entry:
        return entry["valid"] is not False
    if not entry.get("finished_at"):
        return True
    try:
        return bench_run.validity_of(store.load(entry.get("run_id")))["valid"]
    except (bench_run.UnknownRun, OSError, ValueError):
        return True


def cmd_list(_args: argparse.Namespace) -> int:
    store = bench_run.RunStore(briefing_log.state_dir())
    entries = store.index()
    if not entries:
        print(f"no bench runs yet ({PROG} --quick runs one)")
        return 0
    for e in entries:
        state = "finished" if e.get("finished_at") else "incomplete"
        if not _listed_valid(store, e):
            state += "  INVALID"
        print(f"{e['run_id']}  {e.get('mode') or '?':<5}  {e.get('target') or '?':<6}  corpus "
              f"{e.get('corpus')} {e.get('split')}  {e.get('tasks_done')} tasks  {state}  "
              f"{e.get('model') or ''}".rstrip())
    return 0


def _compare_inputs(args: argparse.Namespace) -> tuple[list[dict], set[str], list[dict]]:
    """(the runs, the accepted judge versions, the installed corpus identities); Refused on a
    bad argument. Reads only."""
    unknown = sorted(set(args.allow) - set(bench_compare.ALLOWABLE))
    if unknown:
        raise Refused(f"--allow: {', '.join(unknown)} cannot be allowed (only "
                      f"{', '.join(bench_compare.ALLOWABLE)}; a different corpus or split is "
                      "never compared, and a judge difference only with --deterministic)")
    if len(args.run_ids) < 2:
        raise Refused("compare needs at least two runs: the baseline, then the others "
                      f"({PROG} list shows them)")
    bench_corpus, _ = _phase1()
    unknown = sorted(set(args.tools or ()) - set(bench_corpus.TOOLS))
    if unknown:
        raise Refused(f"--tools: unknown {', '.join(unknown)} "
                      f"(one of {', '.join(bench_corpus.TOOLS)})")
    from igorlm import bench_judge
    try:
        accepted = bench_judge.accepted_versions()
    except bench_judge.JudgeError as e:
        raise Refused(str(e)) from None
    store = bench_run.RunStore(briefing_log.state_dir())
    return ([store.load(i) for i in args.run_ids], accepted,
            bench_corpus.installed_identities())


def _options(args: argparse.Namespace, installed: Iterable[Mapping]) -> bench_compare.Options:
    """bench_compare.Options from the shared compare/tiers flags (`tools` is None for tiers,
    which has no --tools) and the installed corpus identities."""
    return bench_compare.Options(deterministic=args.deterministic, allow=tuple(args.allow),
                                 tools=tuple(args.tools) if args.tools else None,
                                 installed=tuple(installed))


def _emit(doc: Mapping, text: Callable[[Mapping], str], verb: str, as_json: bool) -> int:
    """Print a compare/tiers document (sorted --json, or `text(doc)`), one
    `{PROG} {verb}: <message>` line on stderr per refusal; EXIT_REFUSED when any, else 0."""
    print(json.dumps(doc, indent=1, sort_keys=True) if as_json else text(doc))
    for refusal in doc["refusals"]:
        print(f"{PROG} {verb}: {refusal['message']}", file=sys.stderr)
    return EXIT_REFUSED if doc["refusals"] else 0


def cmd_compare(args: argparse.Namespace) -> int:
    """`bench compare`: bench_compare.compare() of stored runs, as a table or --json; exit 2
    with every reason when the runs measured different things (FR-C1, FR-C7)."""
    runs, accepted, installed = _compare_inputs(args)
    doc = bench_compare.compare(runs, accepted, _options(args, installed))
    return _emit(doc, bench_compare.text, "compare", args.json)


def cmd_tiers(args: argparse.Namespace) -> int:
    """`bench tiers`: tier_report over stored runs (the reference first), as text or --json;
    exit 2 with every reason when bench compare refuses them (FR-10)."""
    if len(args.run_ids) < 2:
        raise Refused("tiers needs at least two runs: the 16 GB reference, then the tier runs "
                      f"({PROG} list shows them)")
    runs, accepted, installed = _compare_inputs(args)
    doc = tier_report.report(runs, accepted, _options(args, installed))
    return _emit(doc, tier_report.text, "tiers", args.json)


def cmd_regrade(args: argparse.Namespace) -> int:
    """`bench regrade`: bench_regrade.regrade_stored() of each run, its changes printed; exit 2
    when any run was refused (the others are still re-graded)."""
    bench_corpus, _ = _phase1()
    from igorlm import bench_regrade as rg

    def load(version: str, split: str) -> Any:
        try:
            return bench_corpus.load(version, split)
        except bench_corpus.CorpusError as e:
            raise rg.RegradeError(f"its corpus {version} ({split}) does not load: {e}") from None
    store = bench_run.RunStore(briefing_log.state_dir())
    run_ids = rg.run_ids_for(store, args.run_ids, args.all)
    if not run_ids:
        print(f"no bench runs to re-grade ({PROG} list shows the runs)")
        return 0
    refused = 0
    for run_id in run_ids:
        try:
            result = rg.regrade_stored(store, run_id, load, dry_run=args.dry_run)
        except (rg.RegradeError, bench_run.UnknownRun) as e:
            refused += 1
            print(f"{PROG} regrade: {run_id}: {e}", file=sys.stderr)
            continue
        print("\n".join(rg.report_lines(run_id, result, args.dry_run)))
    return EXIT_REFUSED if refused else 0


def _approval_inputs(args: argparse.Namespace) -> tuple[list[dict], dict]:
    """(the two runs, their approval verdict); Refused on a bad argument. Reads only."""
    if len(args.run_ids) != 2:
        raise Refused(f"{args.verb} needs exactly two runs, the approval pair "
                      f"({PROG} list shows them)")
    bench_corpus, _ = _phase1()
    store = bench_run.RunStore(briefing_log.state_dir())
    runs = [store.load(i) for i in args.run_ids]
    reference = store.load(args.reference) if args.reference else None
    verdict = vram_tiers.approval(runs, args.tier, reference=reference,
                                  installed=bench_corpus.installed_identities())
    return runs, verdict


def cmd_approval(args: argparse.Namespace) -> int:
    """`bench approval`: tier_approval's verdict, as text or --json; exit 0 when the bar is
    met, 1 when it is not (FR-9). Never flips a status."""
    _, verdict = _approval_inputs(args)
    print(json.dumps(verdict, indent=1, sort_keys=True) if args.json
          else tier_approval.text(verdict))
    return 0 if verdict["met"] else 1


def cmd_pass_record(args: argparse.Namespace) -> int:
    """`bench pass-record`: the pass record JSON on stdout for the maintainer to paste into the
    catalog in a reviewed PR (R7); refused, with every unmet item, unless the bar is met or
    --override gives the user's reason. Never edits the catalog."""
    runs, verdict = _approval_inputs(args)
    try:
        record = tier_approval.pass_record(
            runs, args.tier, verdict, tier_approval.Measurer(args.tester, args.host),
            override=args.override, lmstudio=args.lmstudio)
    except tier_approval.ApprovalError as e:
        raise Refused(str(e)) from None
    print(json.dumps(record, indent=1, ensure_ascii=False))
    print(f"{PROG} pass-record: the tested record of catalog entry {verdict['entry_id']}; "
          "paste it into that entry's `tested` list in a reviewed PR (the catalog validator "
          "checks it again)", file=sys.stderr)
    return 0


def cmd_session(args: argparse.Namespace) -> int:
    """`bench session status | end` (FR-C16): the daemon's session, through its route."""
    client = settings_client.Client()
    if args.action == "status":
        print(bsc.status_text(client))
        return 0
    ok, text = bsc.end_current(client)
    print(text)
    return 0 if ok else 1


def cmd_corpus(args: argparse.Namespace) -> int:
    """`bench corpus ...`: bench_corpus.cli(), the corpus check's one owner (Phase 1)."""
    bench_corpus, _ = _phase1()
    return bench_corpus.cli(args.rest)


def cmd_judge(args: argparse.Namespace) -> int:
    """`bench judge ...`: bench_judge.judge_main(), the judge's one CLI owner (Phase 3)."""
    from igorlm import bench_judge
    return bench_judge.judge_main(args.rest)


COMMANDS = {"run": cmd_run, "score": cmd_score, "report": cmd_report, "list": cmd_list,
            "compare": cmd_compare, "regrade": cmd_regrade, "corpus": cmd_corpus,
            "judge": cmd_judge, "session": cmd_session, "approval": cmd_approval,
            "pass-record": cmd_pass_record, "tiers": cmd_tiers}


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return COMMANDS[args.verb](args)
    except (Refused, bench_run.RunError, bench_stage.StageError, bsc.SessionError) as e:
        print(f"{PROG}: {e}", file=sys.stderr)
        return EXIT_REFUSED


def _utf8_when_redirected() -> None:
    """A report holds characters a legacy code page lacks (an arrow, a comparison sign), and
    Python encodes a redirected stdout in the system's code page on Windows, where printing
    one of them raises. So output that goes to a file or a pipe is UTF-8 on every system; a
    terminal is left alone (Python writes to it in Unicode), and so is a stream that is
    UTF-8 already (every Linux locale IgorLM is run in)."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if hasattr(stream, "reconfigure") and not stream.isatty() and encoding != "utf8":
            stream.reconfigure(encoding="utf-8", errors="replace")


if __name__ == "__main__":
    _utf8_when_redirected()
    sys.exit(main())
