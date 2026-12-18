"""Shared fixtures of the model profile suites (feature_model_profiles): machines, a pass
record shape, and the shipped catalog entries to resolve (the vision entry is approved since
Phase 1)."""
import copy

from igorlm import catalog

LAPTOP = {"kind": "cuda", "vram_mib": 16303, "unified_mib": None, "gpu": "laptop GPU"}
SERVER = {"kind": "cuda", "vram_mib": 16311, "unified_mib": None, "gpu": "server GPU"}
BIG = {"kind": "cuda", "vram_mib": 24564, "unified_mib": None, "gpu": "24 GB"}
SMALL = {"kind": "cuda", "vram_mib": 12288, "unified_mib": None, "gpu": "12 GB"}
METAL = {"kind": "metal", "vram_mib": None, "unified_mib": 32768, "gpu": "M-series"}
UNKNOWN = {"kind": "unknown", "vram_mib": None, "unified_mib": None, "gpu": None}


def shipped():
    """The shipped catalog's entries (it must be valid)."""
    entries, problems = catalog.load()
    assert not problems, problems
    return entries


def chat():
    """The shipped approved chat entry."""
    return copy.deepcopy(next(e for e in shipped() if e["role"] == "chat"))


def record(**over):
    """A pass record shaped like § Evidence's laptop row, with `over` applied."""
    rec = {"date": "2026-11-20", "tester": "Blake Azuela", "host": "maintainer-laptop",
           "os": "linux", "accelerator": "cuda", "gpu": "a 16 GB card", "vram_mib": 16303,
           "lmstudio": "LM Studio 0.4.28",
           "runtime": "llama.cpp-linux-x86_64-nvidia-cuda12-avx2 2.79.0", "igorlm": "3e53356",
           "result": "pass", "evidence": "doctor: vision READY, own llama-server (CPU)"}
    rec.update(over)
    return rec


def approved_vision():
    """The shipped vision entry, approved since feature_model_profiles Phase 1 (aa4e13b)."""
    v = copy.deepcopy(next(e for e in shipped() if e["role"] == "vision"))
    assert v["status"] == "approved", v["status"]
    return v
