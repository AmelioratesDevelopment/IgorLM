#!/usr/bin/env python3
"""Tests for igorlm/lmstudio_runtimes.py, the runtime inventory read from LM Studio's
<home>/extensions/backends (plan feature_lmstudio_management, Phase 1 Task 1.1: T-1, T-2, T-3,
T-35, T-36, EC-1, EC-2, EC-3).

The inventory comes from the directory, never from `lms runtime ls` (the plan's design
decision: `runtime ls` has no JSON form and its text was never captured, Phase 0 V-1).

HERMETIC: the 24 runtime directory names of a synthetic backends directory plus `vendor`
(tests/fixtures/lmstudio_backends.json) are created as empty directories under a temp home;
the selection is the backend-preferences-v1.json of tests/fixtures/lmstudio_mgmt/
app_facts.json (synthetic, in LM Studio 0.4's shape). Process lists, the vision picker's answer and the
rollback record are plain values passed in. No test double, no `lms`, no /proc. Stdlib only.

Run: python3 tests/test_lmstudio_runtimes.py (from the repo root)
"""
import ast
import json
import os
import sys
import tempfile
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
from igorlm import lmstudio  # noqa: E402
try:
    from igorlm import lmstudio_runtimes as lr    # noqa: E402
except ImportError as _exc:                       # the red phase: every test fails on its own
    print(f"lmstudio_runtimes not importable: {_exc}")
    lr = None

CUDA12 = "llama.cpp-linux-x86_64-nvidia-cuda12-avx2"
CUDA13 = "llama.cpp-linux-x86_64-nvidia-cuda13-avx2"
VULKAN = "llama.cpp-linux-x86_64-vulkan-avx2"


def _listing():
    with open(os.path.join(FIXTURES, "lmstudio_backends.json")) as f:
        return json.load(f)["listing"]


def _laptop():
    with open(os.path.join(FIXTURES, "lmstudio_mgmt", "app_facts.json")) as f:
        return json.load(f)


def _home(d, names=None, prefs=True):
    """A temp LM Studio home with `names` (default: the laptop's listing) as directories under
    extensions/backends, and the laptop's backend-preferences-v1.json when `prefs`."""
    home = os.path.join(d, "lmhome")
    backends = os.path.join(home, "extensions", "backends")
    os.makedirs(backends)
    for n in _listing() if names is None else names:
        os.makedirs(os.path.join(backends, n))
    if prefs:
        os.makedirs(os.path.join(home, ".internal"))
        with open(os.path.join(home, ".internal", "backend-preferences-v1.json"), "w") as f:
            json.dump(_laptop()["backend_preferences"], f)
    return home, backends


def _row(inv, name, version):
    return next(r for r in inv.rows if r.runtime.name == name and r.runtime.version == version)


def t1_the_laptop_listing_is_24_runtimes_in_5_variants_with_the_selected_marked():
    """T-1 (FR-1): 24 runtimes, 5 variants, `vendor` skipped, cuda12-avx2 2.73.0 selected."""
    with tempfile.TemporaryDirectory() as d:
        home, _backends = _home(d)
        inv = lr.inventory(home, lmstudio.runtime_selected(home))
        assert inv.problem is None, inv.problem
        assert len(inv.rows) == 24, len(inv.rows)
        assert "vendor" not in {r.runtime.dirname for r in inv.rows}
        assert len(inv.variants()) == 5, inv.variants()
        selected = [r for r in inv.rows if r.selected]
        assert [(r.runtime.name, r.runtime.version) for r in selected] == [(CUDA12, "2.73.0")]
        assert inv.selected == (CUDA12, "2.73.0") and inv.selected_installed is True
        r = selected[0].runtime
        assert (r.engine, r.variant) == ("llama.cpp", "nvidia-cuda12-avx2"), r
        assert r.path == os.path.join(home, "extensions", "backends", CUDA12 + "-2.73.0")
        # newest first within a variant, so the tab and the CLI list the same order
        cuda12 = [x.runtime.version for x in inv.rows if x.runtime.name == CUDA12]
        assert cuda12 == ["2.73.0", "2.72.0", "2.71.0", "2.70.0", "2.69.0"], cuda12


def t2_marks_land_on_the_right_row_only():
    """T-2 (FR-1): in use from a fixed process list (an exe under a runtime dir, a replaced one
    too), the own vision engine's pick from the picker's answer, rollback from a record."""
    with tempfile.TemporaryDirectory() as d:
        home, backends = _home(d)
        exes = [os.path.join(backends, CUDA12 + "-2.73.0", "llama-server") + " (deleted)",
                "/usr/bin/bash", os.path.join(d, "elsewhere", "llama-server")]
        pick = os.path.join(backends, VULKAN + "-2.73.0", "llama-server")
        inv = lr.inventory(home, lmstudio.runtime_selected(home), engine_exes=exes,
                           own_pick=pick, rollback=(CUDA12, "2.72.0"))
        marks = {(r.runtime.name, r.runtime.version): (r.in_use, r.own_pick, r.rollback)
                 for r in inv.rows}
        assert marks.pop((CUDA12, "2.73.0")) == (True, False, False)
        assert marks.pop((VULKAN, "2.73.0")) == (False, True, False)
        assert marks.pop((CUDA12, "2.72.0")) == (False, False, True)
        assert all(m == (False, False, False) for m in marks.values()), marks


def t3_names_that_do_not_parse_are_skipped_never_raised():
    """T-3 (FR-1): no numeric tail, a file not a directory, a symlink out of the tree."""
    with tempfile.TemporaryDirectory() as d:
        home, backends = _home(d, names=[CUDA12 + "-2.73.0", "vendor", "llama.cpp-nightly",
                                          "half-2.", "-1.0"])
        with open(os.path.join(backends, CUDA13 + "-2.73.0"), "w") as f:
            f.write("a file, not a runtime")
        outside = os.path.join(d, "outside", VULKAN + "-9.9.9")
        os.makedirs(outside)
        os.symlink(outside, os.path.join(backends, VULKAN + "-9.9.9"))
        inside = os.path.join(backends, CUDA12 + "-2.73.0")
        os.symlink(inside, os.path.join(backends, CUDA12 + "-2.74.0"))
        inv = lr.inventory(home, None)
        got = sorted(r.runtime.dirname for r in inv.rows)
        assert got == [CUDA12 + "-2.73.0", CUDA12 + "-2.74.0"], got
        for bad in ("vendor", "llama.cpp-nightly", "half-2.", "-1.0", "", None, 7):
            assert lr.parse_name(bad) is None, bad


def ec1_no_or_corrupt_preferences_leave_the_selection_unknown():
    """EC-1: backend-preferences-v1.json missing or corrupt: selected unknown, every runtime
    still listed (the select actions are offered from the inventory)."""
    with tempfile.TemporaryDirectory() as d:
        home, _backends = _home(d, prefs=False)
        inv = lr.inventory(home, lmstudio.runtime_selected(home))
        assert inv.selected is None and inv.selected_installed is None
        assert len(inv.rows) == 24 and not any(r.selected for r in inv.rows)
        os.makedirs(os.path.join(home, ".internal"))
        with open(os.path.join(home, ".internal", "backend-preferences-v1.json"), "w") as f:
            f.write("{not json")
        assert lr.inventory(home, lmstudio.runtime_selected(home)).selected is None


def ec2_a_selected_runtime_whose_directory_is_gone_is_selected_not_installed():
    """EC-2: removed outside IgorLM: the summary says so (S12 fails on it)."""
    with tempfile.TemporaryDirectory() as d:
        home, _backends = _home(d, names=[n for n in _listing() if n != CUDA12 + "-2.73.0"])
        inv = lr.inventory(home, lmstudio.runtime_selected(home))
        assert inv.selected == (CUDA12, "2.73.0") and inv.selected_installed is False
        assert not any(r.selected for r in inv.rows)
        s = inv.summary()
        assert s["selected"] == {"name": CUDA12, "version": "2.73.0"}, s
        assert s["selected_installed"] is False and s["count"] == 23, s
    with tempfile.TemporaryDirectory() as d:            # no backends folder: not known, not "gone"
        home = os.path.join(d, "lmhome")
        inv = lr.inventory(home, (CUDA12, "2.73.0"))
        assert inv.rows == () and inv.selected_installed is None and inv.problem, inv


def ec3_two_variants_at_one_version_are_both_listed_by_full_name():
    """EC-3: cuda12 and cuda13 at 2.73.0 are two rows; only the full name is selected."""
    with tempfile.TemporaryDirectory() as d:
        home, _backends = _home(d, names=[CUDA12 + "-2.73.0", CUDA13 + "-2.73.0"])
        inv = lr.inventory(home, (CUDA13, "2.73.0"))
        assert [(r.runtime.name, r.selected) for r in inv.rows] == \
            [(CUDA12, False), (CUDA13, True)], inv.rows


def t36_the_request_path_never_walks_and_sizes_come_from_the_cache():
    """T-36 (NFR-2): inventory() is a listdir; the sizes come from SizeCache, whose walk runs
    once per change of the backends directory's mtime, in the background."""
    with tempfile.TemporaryDirectory() as d:
        home, backends = _home(d, names=[CUDA12 + "-2.73.0", VULKAN + "-2.73.0"])
        with open(os.path.join(backends, CUDA12 + "-2.73.0", "lib.so"), "wb") as f:
            f.write(b"x" * 1000)
        walks, done = [], threading.Event()

        def walk(path):
            walks.append(path)
            return lr.tree_size(path)

        cache = lr.SizeCache(walk=walk, on_done=done.set)
        assert cache.sizes(backends) is None, "the first ask starts the walk, answers nothing"
        assert done.wait(5)
        sizes = cache.sizes(backends)
        assert sizes == {CUDA12 + "-2.73.0": 1000, VULKAN + "-2.73.0": 0}, sizes
        n = len(walks)
        assert cache.sizes(backends) == sizes and len(walks) == n, "cached until mtime moves"
        inv = lr.inventory(home, None, sizes=sizes)
        assert {r.runtime.dirname: r.size for r in inv.rows} == sizes
        assert lr.inventory(home, None).rows[0].size is None, "no cache: size not known yet"
        assert len(walks) == n, "inventory() itself never walks"
        os.makedirs(os.path.join(backends, CUDA13 + "-2.73.0"))
        os.utime(backends, (1, 1))                     # a change the coarse mtime still shows
        done.clear()
        assert cache.sizes(backends) == sizes, "a stale answer is kept while the walk runs"
        assert done.wait(5) and len(cache.sizes(backends)) == 3


def t35_the_module_makes_no_network_call():
    """T-35 (NFR-1): no outbound-network import."""
    with open(os.path.join(ROOT, "igorlm", "lmstudio_runtimes.py")) as f:
        tree = ast.parse(f.read())
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
            for a in n.names}
    mods |= {(n.module or "").split(".")[0] for n in ast.walk(tree)
             if isinstance(n, ast.ImportFrom)}
    assert not mods & {"urllib", "http", "socket", "requests", "subprocess"}, mods


TESTS = [t1_the_laptop_listing_is_24_runtimes_in_5_variants_with_the_selected_marked,
         t2_marks_land_on_the_right_row_only,
         t3_names_that_do_not_parse_are_skipped_never_raised,
         ec1_no_or_corrupt_preferences_leave_the_selection_unknown,
         ec2_a_selected_runtime_whose_directory_is_gone_is_selected_not_installed,
         ec3_two_variants_at_one_version_are_both_listed_by_full_name,
         t36_the_request_path_never_walks_and_sizes_come_from_the_cache,
         t35_the_module_makes_no_network_call]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
