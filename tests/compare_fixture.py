#!/usr/bin/env python3
"""Run files for the `bench compare` suites (feature_igorlm_bench Phase C1; not a suite).

No bench run has been recorded on this host, so the fixture runs are synthetic but go through
the real writer: bench_run.new_run() builds the document from facts and corpus information of
the shapes bench_probe.collect() and bench_cli._corpus_info() give, the per-task records have
the keys bench_run.result_record() writes, and RunStore.save() / RunStore.load() store and
read them back in a throwaway state directory. Nothing is mocked.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from igorlm import bench_run  # noqa: E402

CONTENT = "c" * 64
SHA = "1" * 64
MODEL_A = "a" * 64
MODEL_B = "b" * 64


def task(tid, tool, passed, ms=1000, size="S", ok=True, invented=False, completion=100,
         verdict=None, judged=False, corpus_error=None):
    """One per-task record with the keys bench_run.result_record() writes."""
    rec = {"id": tid, "tool": tool, "size_class": size, "judged": judged, "ok": ok,
           "timeout": False, "error": not ok, "ms": ms, "source_bytes": 4096,
           "returned_chars": 100, "claim": 500, "prompt_tokens": 1000,
           "completion_tokens": completion, "checks": {}, "pass": passed,
           "invented": invented, "details": {}, "answer": "", "answer_sha256": "0" * 64,
           "verdict": verdict, "contended": False}
    if corpus_error:
        rec.update({"corpus_error": corpus_error, "ok": False, "error": False, "pass": False})
    return rec


def facts(gpu="GPU X", gpu_class="cuda-16gb", driver="580.1", commit="e" * 40, dirty=False,
          runtime=("llama.cpp-linux-x86_64-nvidia-cuda12-avx2", "1.50.0"), model=MODEL_A,
          model_file="a.gguf"):
    """Facts in bench_probe.collect()'s shape."""
    return {"hardware": {"os": "linux", "os_version": "24.04", "kernel": "6.8", "cpu": "CPU",
                         "ram_mib": 64000, "gpus": [{"name": gpu, "vram_mib": 16380}],
                         "gpu_count": 1, "driver": driver, "accelerator": "cuda",
                         "gpu_class": gpu_class},
            "lmstudio": {"version": "0.3.30",
                         "runtime": {"name": runtime[0], "version": runtime[1]}},
            "model": {"entry_id": None, "file": model_file, "size": 1, "sha256": model},
            "profile": {"id": None, "status": "no approved profile", "settings": None,
                        "settings_sha256": None},
            "igorlm": {"commit": commit, "dirty": dirty}}


def corpus(version="0.1", split="public", sha=SHA, content=CONTENT, weights=None, mix=None):
    """Corpus information in bench_cli._corpus_info()'s shape (content=None: an older run)."""
    info = {"version": version, "split": split, "sha256": sha, "weights": weights,
            "reference_mix": mix}
    if content is not None:
        info["content_sha256"] = content
    return info


def passes(tool, vector, prefix=None, ms=1000, **kw):
    """Tasks <prefix><i> of `tool`, passing as `vector` says (a list of bools)."""
    prefix = prefix or tool[:1].upper()
    return [task(f"{prefix}{i}", tool, bool(p), ms=ms, **kw) for i, p in enumerate(vector)]


class Store:
    """A RunStore in a throwaway state directory; save() round-trips through the writer."""

    def __init__(self, state=None):
        self.state = state or tempfile.mkdtemp(prefix="bench-compare-")
        self.store = bench_run.RunStore(self.state)

    def save(self, tasks, *, mode="full", target="staged", run_facts=None, run_corpus=None,
             judge=None, finished=True, sampler=None, contended=0, not_run=None):
        """Build a run with bench_run.new_run(), give it `tasks`, store it, read it back."""
        run = bench_run.new_run(self.store, mode=mode, target=target,
                                corpus=run_corpus or corpus(), facts=run_facts or facts())
        run.update(tasks=tasks, judge=judge, not_run=dict(not_run or {}),
                   sampler=sampler or {"baseline": {"vram_mib": 1000, "ram_mib": 4000},
                                       "peak": {"vram_mib": 9000, "ram_mib": 6000},
                                       "samples_n": 10},
                   contention={"sampled": True, "contended_calls": contended},
                   started_at="2026-11-24T10:00:00Z",
                   finished_at="2026-11-24T11:00:00Z" if finished else None)
        for t in tasks[:contended]:
            t["contended"] = True
        self.store.save(run)
        return self.store.load(run["run_id"])

    def cleanup(self):
        fx.rmtree(self.state)


def standard_pair(store, b_vector=None, a_kw=None, b_kw=None):
    """A (baseline) and B over 12 locate + 12 digest tasks (24 shared); B runs model B."""
    a_tasks = passes("locate", [1] * 8 + [0] * 4) + passes("digest", [1] * 6 + [0] * 6)
    b_tasks = (passes("locate", b_vector or [1] * 8 + [0] * 4)
               + passes("digest", [1] * 6 + [0] * 6))
    b_kw = {"run_facts": facts(model=MODEL_B, model_file="b.gguf"), **(b_kw or {})}
    return store.save(a_tasks, **(a_kw or {})), store.save(b_tasks, **b_kw)
