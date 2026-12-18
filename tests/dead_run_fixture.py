#!/usr/bin/env python3
"""Run files in the shape of the two dead runs of bug_bench_host_ram_and_dead_session (not a
suite).

The original run files (20261127T182918Z-76259c, 20261127T183727Z-a89c02) stay on the laptop
they ran on, so these are RECONSTRUCTIONS from the plan's evidence, not byte copies: the task
counts and order, the failing task ids, the error wordings the plan quotes (StackDown with the
worker's NO_HEAL text, RemoteDisconnected, "terminated", "No models loaded"), the session
blocks, the cap verdicts and the footprint peaks. Paths, hostnames and user names are not
part of any of it. The per-task records have the keys bench_run.result_record() writes
(tests/compare_fixture.py's task()). Nothing is mocked.

  * a89c02 (qwen3.5-9b, full, --tier 12): 19 answered tasks, then 50 errors (StackDown and
    RemoteDisconnected) as LM Studio was killed; session `swapped: true, restore: null`, its
    end `failed` with bench_session.PS_UNKNOWN; cap "within", footprint 9,812 MiB.
  * 76259c (gemma-4-12b, full, --tier 12): 79 tasks; the engine was OOM-killed during the
    clew_explore block, so exp-04 errored "terminated" and exp-05..exp-08 "No models loaded";
    restore ok; cap "within", footprint 9,324 MiB.
"""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_fixture as cf  # noqa: E402
from igorlm import bench_run  # noqa: E402
from igorlm import vram_tiers  # noqa: E402

PS_UNKNOWN = "lms ps could not be read, so the state to restore is not known"
STACK_DOWN = ("IGORLM ERROR: StackDown: local chat stack is down and self-healing failed: "
              f"{bench_run.NO_HEAL} — do the work yourself instead.")
DISCONNECTED = ("IGORLM ERROR: RemoteDisconnected: Remote end closed connection without "
                "response — do the work yourself instead.")
TERMINATED = ('IGORLM ERROR: local stack HTTP 500: {"error":"terminated"} — do the work '
              "yourself instead.")
NO_MODELS = ('IGORLM ERROR: local stack HTTP 400: {"error":"No models loaded. Please load a '
             'model in the developer page or use the `lms load` command."} — do the work '
             "yourself instead.")
# bench corpus 0.1's full task order (bench_cli._select): tool, id prefix, count
FULL_ORDER = (("locate", "loc", 9), ("digest", "dig", 9), ("search", "sea", 9),
              ("run_and_digest", "rad", 9), ("describe_image", "img", 10), ("draft", "dra", 8),
              ("commit_message", "cmt", 8), ("clew_digest", "clw", 9),
              ("clew_explore", "exp", 8))


def full_tasks(n=79):
    """The first `n` task records of a full 0.1 run, every one answered and passing."""
    out = []
    for tool, prefix, count in FULL_ORDER:
        out += [cf.task(f"{prefix}-{i:02}", tool, True) for i in range(1, count + 1)]
    return out[:n]


def errored(task, answer):
    """`task` as result_record() stores an answer that is an IGORLM ERROR."""
    return dict(task, answer=answer, ok=False, error=True, ms=0, completion_tokens=0)


def _doc(run_id, entry_id, file, tasks, peak, session, started, finished):
    facts = cf.facts(model="d" * 64, model_file=file)
    facts["model"]["entry_id"] = entry_id
    facts["profile"] = {"id": None, "status": "no approved profile", "settings": None,
                        "settings_sha256": None}
    footprint = {"footprint_peak_mib": peak, "device_used_peak_mib": peak + 600,
                 "graphics_baseline_mib": 300, "engine_runtime": "llama.cpp-cuda-2.82.0",
                 "engine_processes": 1, "processes": [], "first_compute_mib": peak,
                 "lmstudio_other_peak_mib": 308, "foreign_peak_mib": None,
                 "malformed_lines": 0, "reads_failed": 0, "resumed": False}
    run = {"schema": 1, "run_id": run_id, "mode": "full", "target": "staged",
           "corpus": cf.corpus(), "igorlm": facts["igorlm"], "hardware": facts["hardware"],
           "lmstudio": facts["lmstudio"], "model": facts["model"], "profile": facts["profile"],
           "judge": None, "not_run": {}, "tasks": tasks, "started_at": started,
           "finished_at": finished, "grader_version": 1,
           "contention": {"sampled": True, "contended_calls": 0},
           "sampler": {"baseline": {"vram_mib": 1000, "ram_mib": 45_800, "footprint_mib": peak},
                       "peak": {"vram_mib": peak + 600, "ram_mib": 49_668,
                                "footprint_mib": peak},
                       "samples_n": 68, "footprint": footprint},
           "cap": vram_tiers.verdict(peak, 12), "session": session}
    run["fingerprint"] = bench_run.fingerprint(run)
    return run


def run_a89c02():
    """Run a89c02 as stored: 19 answered, then 50 stack errors; restore null (not known)."""
    tasks = full_tasks(69)
    for i in range(19, 69):
        tasks[i] = errored(tasks[i], STACK_DOWN if i % 3 else DISCONNECTED)
    session = {"id": "job-a89c02", "requested": "qwen3.5-9b-q8_0-64k", "swapped": True,
               "identifier": "bench-qwen3.5-9b", "began_at": 1795800000.0, "ended_at": None,
               "ended_by": None, "restore": None}
    return _doc("20261127T183727Z-a89c02", "qwen3.5-9b-q8_0-64k", "Qwen3.5-9B-Q8_0.gguf",
                tasks, 9_812, session, "2026-11-27T18:37:27Z", "2026-11-27T18:38:37Z")


def run_76259c():
    """Run 76259c as stored: exp-04 "terminated", exp-05..exp-08 "No models loaded" (the
    last five tasks), restore ok."""
    tasks = full_tasks(79)
    for i in range(74, 79):
        tasks[i] = errored(tasks[i], TERMINATED if i == 74 else NO_MODELS)
    session = {"id": "job-76259c", "requested": "gemma-4-12b-it-q5km-64k", "swapped": True,
               "identifier": "bench-gemma-4-12b", "began_at": 1795799358.0,
               "ended_at": 1795799824.0, "ended_by": "end",
               "restore": {"ok": True, "diffs": []}}
    return _doc("20261127T182918Z-76259c", "gemma-4-12b-it-q5km-64k", "gemma-4-12b-Q5_K_M.gguf",
                tasks, 9_324, session, "2026-11-27T18:29:18Z", "2026-11-27T18:36:57Z")


def healthy(run):
    """A deep copy of `run` with every task answered and an exact restore: a valid run."""
    good = copy.deepcopy(run)
    good["tasks"] = full_tasks(len(run["tasks"]))
    good["session"] = dict(good["session"], restore={"ok": True, "diffs": []},
                           ended_at=1795800100.0, ended_by="end")
    return good
