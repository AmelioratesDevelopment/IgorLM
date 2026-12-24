#!/usr/bin/env python3
"""Tests for igorlm/bench_probe.py: the facts a bench run records and the 1 Hz sampler
(feature_igorlm_bench Task 2.3, FR-8, FR-9; T-7, T-8, EC-3, EC-8, EC-9).

  * T-7: snapshot_from() over fixed nvidia-smi text (parsed through lmstudio_locate's own
    parse_nvidia_smi), a fixed /proc/meminfo, fixed /etc/os-release and cpuinfo texts and
    fixed LM Studio facts gives every FR-8 hardware field; the GPU class is
    model_profiles.gpu_class() (cuda-16gb for 16380 MiB);
    two GPUs are both recorded, classed by the larger (EC-9); no nvidia-smi is "unknown" with
    a null class (EC-8);
  * T-8: model_identity() maps a fixed instance path to its catalog entry through a fixture
    catalog (IGORLM_CATALOG_FILE, loaded by the real catalog.load) and a fixture hash cache;
    a stale cache row is re-hashed with catalog_jobs' own hasher; an unknown path gives
    entry_id null (EC-3); the profile facts come from model_profiles.resolve() over the
    state's overrides: approved, custom after an override (its settings hash moves, EC-10),
    and "no approved profile" outside the catalog or on an unknown GPU;
    the sampler over a fixed reader sequence gives the right baseline and peak, and an absent
    nvidia-smi gives null, not 0; contention counts only calls that overlapped a busy sample;
  * bug_bench_profile_probe_identity (replaces T-8's synthetic-`path` case): RT-1 the loaded
    instance's path comes from the CAPTURED `lms ps --json` rows and maps to the packaged
    catalog's entry (prefer: OD-C4 (a)); RT-2 a peer row never counts, an identifier only a
    peer holds is absent, an unread `ps` is UNKNOWN; EC-5 the single-local-LLM rule; RT-3 the
    CAPTURED /api/v1/models carries no path, and the model block is UNKNOWN without `ps`;
    RTM-1 (APPROVED 2026-11-24) `lms ps` runs only when the LM Studio API answers (FR-A3);
  * git_state() reads a real throwaway repository: commit and dirty flag.
  * feature_vram_tiers Task 1.1 (FR-1): T-1 the compute-apps parser (the engine's sum, the
    node utility apart, [N/A], empty, malformed lines counted, the runtime from the engine's
    path); T-2 the Sampler keeps the footprint's ABSOLUTE peak and footprint_block() records the
    device peak, the graphics baseline and every process seen; EC-1 no nvidia-smi reads null;
    EC-3 a foreign CUDA process is listed apart (T-2 and EC-3 reuse TM-1's in-test nvidia-smi
    runner for their readouts); several engines are counted (gate finding M1); TM-1
    (APPROVED by the user 2026-11-25, OD-12) the reader's nvidia-smi call is an in-test run
    function (CSV, a non-zero rc, a timeout).

  * bug_bench_host_ram_and_dead_session Phase 2: RT-13 the sampler records host memory
    (FR-9) from temp meminfo, PSI and /proc/<pid>/status fixtures, nulls for what it cannot
    read; FR-7 the guard trips on the sampler's ticks; the engine processes and pids come
    from a /proc-shaped fixture tree (FR-8's freed memory).
  * bug_bench_guard_stall_without_shortage: RT-G10 PSI full avg10 over 5 with memory not
    short does not trip the guard; sampler.host records `pressure_warning` and
    `psi_over_samples` (fixture files, no stand-in).
  * bug_bench_lmstudio_version_null: RT-V1 the desktop app's version comes from the existing
    reader (lmstudio_manage.kind_facts) over a real temp LM Studio tree; RT-V2 snapshot_from()
    records it with the install kind; RT-V3 a desktop tree without its version file and an
    unsupported OS stay null; RT-L3 an llmster tree gives its install folder's version. The
    run's lmstudio block carries no path (NFR-2). read_facts() over the same temp trees (no
    nvidia-smi on their PATH) is the contract test between the producer and the snapshot.

  * The default source, this machine (bp.HOST, read through igorlm.hostos): a real child
    process started under the name llama-server is listed by engine_processes() with its
    --model path and the memory its exit frees, counts as an engine pid of the footprint
    reader while it lives and as gone once it has exited; the host reader samples this
    machine's memory (and its pressure where the system has one, null where it has none);
    read_facts() gives the snapshot this machine's RAM, system name and processor. The same
    assertions on Linux and on Windows.

Nothing is mocked except RTM-1's in-test `lms` runner and TM-1's in-test nvidia-smi runner: the
readers are fixed data sources, the hasher and catalog are real.

Run: python3 tests/test_bench_probe.py
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from clew_install import installed_clew  # noqa: E402
from igorlm import bench_probe as bp  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import lmstudio  # noqa: E402
from igorlm import lmstudio_locate  # noqa: E402

NVIDIA_TWO = ("NVIDIA GeForce RTX 4060 Ti, 16380, 580.95.05\n"
              "NVIDIA GeForce GTX 1650, 4096, 580.95.05\n")
MEMINFO = ("MemTotal:       65536000 kB\nMemFree:         1000000 kB\n"
           "MemAvailable:   49152000 kB\nBuffers:          100000 kB\n")
OS_RELEASE = 'NAME="Ubuntu"\nVERSION_ID="26.04"\nPRETTY_NAME="Ubuntu 26.04 LTS"\n'
CPUINFO = "processor\t: 0\nmodel name\t: AMD Ryzen 9 7950X 16-Core Processor\n"
LM = {"supported": True, "version": "0.4.23+1", "kind": "desktop-app",
      "runtime": {"name": "llama.cpp-linux-x86_64-nvidia-cuda12-avx2", "version": "2.31.2"}}


def _facts(**over):
    base = {"system": "Linux", "kernel": "7.0.0-38-generic", "nvidia": NVIDIA_TWO,
            "meminfo": MEMINFO, "os_release": OS_RELEASE, "cpuinfo": CPUINFO, "lmstudio": LM}
    base.update(over)
    return bp.Facts(**base)


# ---- T-7 ------------------------------------------------------------------------------------

def t7_snapshot_gives_every_fr8_hardware_field():
    snap = bp.snapshot_from(_facts())
    hw, lm = snap["hardware"], snap["lmstudio"]
    assert (hw["os"], hw["os_version"], hw["kernel"]) == ("linux", "Ubuntu 26.04 LTS",
                                                          "7.0.0-38-generic"), hw
    assert hw["cpu"] == "AMD Ryzen 9 7950X 16-Core Processor", hw["cpu"]
    assert hw["ram_mib"] == 64000, hw["ram_mib"]
    assert hw["gpus"] == [{"name": "NVIDIA GeForce RTX 4060 Ti", "vram_mib": 16380},
                          {"name": "NVIDIA GeForce GTX 1650", "vram_mib": 4096}], hw["gpus"]
    assert (hw["gpu_count"], hw["driver"], hw["accelerator"]) == (2, "580.95.05", "cuda"), hw
    assert lm == {"version": "0.4.23+1", "kind": "desktop-app", "runtime": LM["runtime"]}, lm
    assert hw["gpu_class"] == "cuda-16gb", "model_profiles.gpu_class, by the larger card (EC-9)"
    assert "/" not in json.dumps(hw).replace("x86_64", ""), "no paths in hardware facts"


def t7_no_nvidia_smi_is_unknown_with_a_null_class():
    hw = bp.snapshot_from(_facts(nvidia=None, lmstudio={"supported": True,
                                                        "runtime": None}))["hardware"]
    assert hw["accelerator"] == "unknown" and hw["gpus"] == [] and hw["gpu_class"] is None, hw
    assert hw["driver"] is None and hw["gpu_count"] == 0, hw
    lm = bp.snapshot_from(_facts(lmstudio={"supported": False}))["lmstudio"]
    assert lm == {"version": None, "kind": None, "runtime": None}, lm


def t7_unreadable_proc_files_give_nulls():
    hw = bp.snapshot_from(_facts(meminfo=None, os_release=None, cpuinfo=None))["hardware"]
    assert hw["ram_mib"] is None and hw["os_version"] is None and hw["cpu"] is None, hw


# ---- bug_bench_lmstudio_version_null: the LM Studio version a run records ------------------
LLMSTER_VERSION = "0.0.20-1"
RUNTIME = {"name": "llama.cpp-linux-x86_64-nvidia-cuda12-avx2", "version": "2.31.2"}


def _lm_tree(base, kind="desktop-app", version="0.4.23+1"):
    """A real temp LM Studio tree (as tests/test_catalog.py's _lmstudio_tree): a user home whose
    ~/.lmstudio holds a location file naming an existing program (never run) and the runtime
    prefs. The desktop app lives in a folder the test user owns (desktop-other), with
    resources/app/package.json beside it when `version` is given; llmster lives at
    <lms_home>/llmster/0.0.20-1/llmster, as on the maintainer server."""
    user = os.path.join(base, "home")
    lms_home = os.path.join(user, ".lmstudio")
    if kind == "llmster":
        app = os.path.join(lms_home, "llmster", LLMSTER_VERSION, "llmster")
        name = "llmster-install-location.json"
    else:
        app = os.path.join(base, "opt", "LM-Studio", "lm-studio")
        name = "app-install-location.json"
        if version is not None:
            _write(os.path.join(os.path.dirname(app), "resources", "app", "package.json"),
                   json.dumps({"name": "lm-studio", "version": version}))
    _write(app, "")
    _write(os.path.join(lms_home, ".internal", name),
           json.dumps({"path": app, "argv": [app], "cwd": os.path.dirname(app)}))
    _write(os.path.join(lms_home, ".internal", "backend-preferences-v1.json"),
           json.dumps([{"model_format": "gguf", **RUNTIME}]))
    empty_bin = os.path.join(base, "emptybin")
    os.makedirs(empty_bin)
    return {"user": user, "app": app, "env": {"HOME": user, "PATH": empty_bin}}


def _tree_facts(tree):
    return catalog.lmstudio_facts(lmstudio_locate, lmstudio.runtime_selected, env=tree["env"],
                                  system="Linux", home=tree["user"])


def _no_path(block):
    assert "/" not in json.dumps(block), f"no path in the run's lmstudio block (NFR-2): {block}"


def rt_v1_the_desktop_version_comes_from_the_existing_reader():
    with tempfile.TemporaryDirectory() as d:
        lm = _tree_facts(_lm_tree(d))
        assert lm["kind"] == "desktop-app" and "version" not in lm, "NFR-1: facts unchanged"
        assert bp._app_version(lm, "linux") == "0.4.23+1"
        snap = bp.snapshot_from(_facts(lmstudio={**lm, "version": bp._app_version(lm, "linux")}))
        assert snap["lmstudio"]["version"] == "0.4.23+1", snap["lmstudio"]
        _no_path(snap["lmstudio"])


def rt_v2_the_snapshot_records_the_version_and_the_kind():
    lm = {**LM, "version": "0.4.23+1", "kind": "desktop-app"}
    got = bp.snapshot_from(_facts(lmstudio=lm))["lmstudio"]
    assert got == {"version": "0.4.23+1", "kind": "desktop-app", "runtime": LM["runtime"]}, got


def rt_v3_without_a_version_file_or_on_an_unsupported_os_the_version_is_null():
    with tempfile.TemporaryDirectory() as d:
        lm = _tree_facts(_lm_tree(d, version=None))
        assert lm["kind"] == "desktop-app", lm
        assert bp._app_version(lm, "linux") is None, "no package.json: not known"
    assert bp._app_version({"supported": False}, "linux") is None
    got = bp.snapshot_from(_facts(lmstudio={"supported": False}))["lmstudio"]
    assert got == {"version": None, "kind": None, "runtime": None}, got


def rt_l3_an_llmster_install_records_its_folders_version():
    with tempfile.TemporaryDirectory() as d:
        lm = _tree_facts(_lm_tree(d, kind="llmster"))
        assert lm["kind"] == "llmster", lm
        assert bp._app_version(lm, "linux") == LLMSTER_VERSION
        snap = bp.snapshot_from(_facts(lmstudio={**lm, "version": bp._app_version(lm, "linux")}))
        assert snap["lmstudio"] == {"version": LLMSTER_VERSION, "kind": "llmster",
                                    "runtime": RUNTIME}, snap["lmstudio"]
        _no_path(snap["lmstudio"])


def rt_v_read_facts_records_the_version_the_snapshot_needs():
    """The contract between the producer and snapshot_from() (the plan's Related Issues):
    read_facts() itself over the temp trees (their HOME is the temp home, their PATH holds no
    nvidia-smi and no lms)."""
    for kind, want in (("desktop-app", "0.4.23+1"), ("llmster", LLMSTER_VERSION)):
        with tempfile.TemporaryDirectory() as d:
            snap = bp.snapshot_from(bp.read_facts(_lm_tree(d, kind=kind)["env"]))["lmstudio"]
            assert snap == {"version": want, "kind": kind, "runtime": RUNTIME}, snap
            _no_path(snap)


# ---- T-8 ------------------------------------------------------------------------------------

def _catalog_fixture(tmp, rel, size, sha):
    """A one-entry catalog whose single file pin is `rel` (size, sha): the shipped chat entry
    with its file pin replaced, written where IGORLM_CATALOG_FILE points."""
    with open(catalog.CATALOG_FILE, encoding="utf-8") as f:
        doc = json.load(f)
    entry = copy.deepcopy(next(e for e in doc["entries"] if e["role"] == "chat"))
    entry["files"] = [{"path": rel, "size": size, "sha256": sha}]
    path = os.path.join(tmp, "catalog.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"schema": doc["schema"], "entries": [entry]}, f)
    return path, entry["id"]


def t8_model_identity_maps_the_instance_path_through_the_catalog():
    with tempfile.TemporaryDirectory() as tmp:
        models = os.path.join(tmp, "models")
        rel = "pub/Model-GGUF/model-q4.gguf"
        weights = os.path.join(models, *rel.split("/"))
        os.makedirs(os.path.dirname(weights))
        with open(weights, "wb") as f:
            f.write(b"GGUF" + b"\0" * 60)
        real_sha = hashlib.sha256(open(weights, "rb").read()).hexdigest()
        path, entry_id = _catalog_fixture(tmp, rel, 64, real_sha)
        os.environ[catalog.CATALOG_ENV] = path
        try:
            entries, problems = catalog.load()
        finally:
            del os.environ[catalog.CATALOG_ENV]
        assert not problems, problems
        st = os.stat(weights)
        cached = {weights: {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                            "sha256": "c" * 64}}
        got = bp.model_identity(rel, models, entries, cached)
        assert got == {"entry_id": entry_id, "file": "model-q4.gguf", "size": 64,
                       "sha256": "c" * 64}, f"a trusted cache row is used as is: {got}"
        stale = {weights: dict(cached[weights], mtime_ns=1)}
        got = bp.model_identity(weights, models, entries, stale)
        assert got["sha256"] == real_sha and got["entry_id"] == entry_id, got
        assert bp.model_identity(weights, models, entries, stale, hash_missing=False)[
            "sha256"] is None, "hashing a 13 GB file is opt-in"
        other = bp.model_identity("pub/Other/x.gguf", models, entries, {})
        assert other == {"entry_id": None, "file": "x.gguf", "size": None, "sha256": None}, other
        assert bp.model_identity(None, models, entries, {}) == {
            "entry_id": None, "file": None, "size": None, "sha256": None}


# ---- bug_bench_profile_probe_identity: the model under test comes from `lms ps` -------------
# Both fixtures are captured payloads (tests/fixtures), never hand-written shapes (the RCA's
# Prevention 1): the `ps` rows carry `path`, the /api/v1/models records do not.
FIXTURES = os.path.join(fx.ROOT, "tests", "fixtures")
SRV = "srv-qwen3.6-35b-a3b"                        # the captured local instance's identifier
CHAT_FILE = "unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
ENTRY_172K, ENTRY_64K = "qwen3.6-35b-a3b-ud-iq3xxs-172k", "qwen3.6-35b-a3b-ud-iq3xxs-64k"


def _fixture(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as f:
        return json.load(f)


def _ps_rows():
    return copy.deepcopy(_fixture("lmstudio_ps_ls_server.json")["ps"])


def _peer_copy(row, ident="peerbox-qwen3.6-35b-a3b"):
    """An LM Link peer's row of the same file (another machine's instance)."""
    return dict(row, identifier=ident, deviceIdentifier="peer-device-1", deviceName="peer")


def _shipped_entries():
    os.environ[catalog.CATALOG_ENV] = catalog.CATALOG_FILE
    try:
        entries, problems = catalog.load()
    finally:
        del os.environ[catalog.CATALOG_ENV]
    assert not problems, problems
    return entries


def rt1_the_instance_path_comes_from_the_real_ps_rows():
    """RT-1 (H1): the path is read from the captured `lms ps --json` rows and names the
    packaged catalog's entry; `prefer` picks the 64k entry of the same file (OD-C4 (a))."""
    path = bp.instance_path(_ps_rows(), SRV)
    assert path == CHAT_FILE, path
    entries = _shipped_entries()
    pin = next(e for e in entries if e["id"] == ENTRY_172K)["files"][0]
    with tempfile.TemporaryDirectory() as models:
        weights = catalog.pinned_path(models, pin)
        os.makedirs(os.path.dirname(weights))
        with open(weights, "wb") as f:
            f.write(b"GGUF" + b"\0" * 28)
        st = os.stat(weights)
        cache = {weights: {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                           "sha256": pin["sha256"]}}
        got = bp.model_identity(path, models, entries, cache)
        assert got == {"entry_id": ENTRY_172K, "file": "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf",
                       "size": 32, "sha256": pin["sha256"]}, got
        preferred = bp.model_identity(path, models, entries, cache, prefer=ENTRY_64K)
        assert preferred["entry_id"] == ENTRY_64K, preferred


def rt2_a_peer_row_is_never_the_model_under_test():
    """RT-2 (D3, EC-1): a peer copy of the same file listed FIRST never wins; an identifier
    only a peer holds is absent here; an unread `ps` is UNKNOWN, never "nothing loaded"."""
    rows = _ps_rows()
    rows.insert(0, _peer_copy(rows[0]))
    rows.insert(0, _peer_copy(rows[1], ident=SRV))   # a peer even under the same identifier
    assert bp.instance_path(rows, SRV) == CHAT_FILE, "this machine's row"
    assert bp.instance_path(rows, "peerbox-qwen3.6-35b-a3b") is None, "absent here, not the peer's"
    assert bp.instance_path(None, SRV) is bp.UNKNOWN
    # EC-6: an exact compare, no case folding.
    assert bp.instance_path(rows, SRV.upper()) is None


def rt2_without_an_identifier_only_a_single_local_llm_counts():
    """EC-5: with no identifier the single local LLM row is the model; two local LLMs are
    UNKNOWN; an embedding or a peer row never counts; no local LLM is absent."""
    rows = _ps_rows()
    assert bp.instance_path(rows, None) == CHAT_FILE
    embed = dict(rows[0], identifier="srv-embed", type="embedding", path="nomic/embed.gguf")
    assert bp.instance_path(rows + [embed, _peer_copy(rows[0])], None) == CHAT_FILE
    vision = dict(rows[0], identifier="srv-vision", modelKey="qwen3-vl-4b-instruct",
                  path="lmstudio-community/Qwen3-VL-4B-Instruct-GGUF/q4.gguf")
    assert bp.instance_path(rows + [vision], None) is bp.UNKNOWN
    assert bp.instance_path(rows + [vision], SRV) == CHAT_FILE, "the identifier decides"
    assert bp.instance_path([_peer_copy(rows[0])], None) is None
    assert bp.instance_path([], None) is None


def rt3_the_real_v1_payload_gives_unknown_never_no_model():
    """RT-3 (D5): the captured /api/v1/models has a loaded LLM but no `path` on any record,
    so it can never name the file. Without `ps` rows the model is UNKNOWN, not "no model";
    no reader takes a path from a v1 record any more."""
    v1 = _fixture("lmstudio_v1_models_server.json")["models"]
    assert any(m.get("type") == "llm" and m.get("loaded_instances") for m in v1)
    assert not any("path" in m for m in v1), "shape guard: v1 records carry no path"
    assert all(r.get("path") for r in _ps_rows()), "shape guard: every ps row carries a path"
    assert not hasattr(bp, "loaded_model_path"), "the v1 path reader is gone"
    entries = _shipped_entries()
    got = bp.probe_model(None, SRV, "/nonexistent", entries, {})
    assert got["unknown"] and got["entry_id"] is None and got["file"] is None, got
    assert bp.UNKNOWN_MODEL["unknown"] and bp.UNKNOWN_MODEL["file"] is None


def rt3_the_model_block_names_the_instance_and_its_outcome():
    """The composed model block: a found row names its identifier and file; an identifier
    with no local row is absent (no `unknown`); a row without a path is UNKNOWN naming the
    missing field (EC-4); two local LLMs with no identifier are UNKNOWN (EC-5)."""
    entries, rows = _shipped_entries(), _ps_rows()
    found = bp.probe_model(rows, SRV, "/nonexistent", entries, {}, prefer=ENTRY_172K)
    assert (found["entry_id"], found["identifier"]) == (ENTRY_172K, SRV), found
    assert not found.get("unknown"), found
    absent = bp.probe_model(rows, "box-other", "/nonexistent", entries, {})
    assert absent["file"] is None and absent["identifier"] == "box-other", absent
    assert not absent.get("unknown"), "absent is a fact, not an unknown"
    no_path = [{k: v for k, v in rows[0].items() if k != "path"}]
    unknown = bp.probe_model(no_path, SRV, "/nonexistent", entries, {})
    assert unknown["unknown"] and "path" in unknown["unknown"], unknown
    vision = dict(rows[0], identifier="srv-vision", path="v/v.gguf")
    two = bp.probe_model(rows + [vision], None, "/nonexistent", entries, {})
    assert two["unknown"], two


class _Runner:
    """RTM-1 (APPROVED 2026-11-24): the in-test `lms` runner, `(*args, timeout) -> (rc, out)`,
    the pattern TM-C1 approved for the Runner's lms port. It records every call."""

    def __init__(self, rc=0, out=None):
        self.calls, self.rc = [], rc
        self.out = json.dumps(_ps_rows()) if out is None else out

    def __call__(self, *args, timeout):
        self.calls.append((args, timeout))
        return self.rc, self.out


def rtm1_lms_ps_runs_only_when_the_lmstudio_api_answers():
    """RTM-1 (FR-A3): with the API down the runner is never called (lms would start LM
    Studio); with it up, `lms ps --json` runs once, bounded, and its JSON is parsed. A failed
    or non-JSON answer is None (EC-3: UNKNOWN, never "nothing loaded")."""
    lm = {"supported": True, "lms": "/nonexistent/lms"}
    down = _Runner()
    assert bp.read_ps(lm, False, runner=down) is None and down.calls == []
    up = _Runner()
    assert bp.read_ps(lm, True, runner=up) == _ps_rows()
    assert [c[0] for c in up.calls] == [("ps", "--json")], up.calls
    assert 0 < up.calls[0][1] <= 30, "a bounded read"
    assert bp.read_ps(lm, True, runner=_Runner(rc=1, out="error")) is None
    assert bp.read_ps(lm, True, runner=_Runner(out="no json here")) is None
    assert bp.read_ps({"supported": True, "lms": None}, True) is None, "no lms: unknown"


def rtm1_collects_default_reader_never_runs_lms_on_a_closed_api():
    """The gate as collect() uses it (gate finding M1): the API at a closed port, or no API
    at all, answers False, and the default reader then never calls the runner."""
    closed = fx.closed_url("/v1")
    assert bp.api_answers(None) is False and bp.api_answers(closed) is False
    rec = _Runner()
    assert bp._read_ps_gated({"supported": True, "api": closed, "lms": "/x/lms"},
                             runner=rec) is None
    assert bp._read_ps_gated({"supported": True, "lms": "/x/lms"}, runner=rec) is None
    assert rec.calls == [], rec.calls


def t8_the_sampler_keeps_a_baseline_and_a_peak():
    vram, ram = iter([1000, 3000, 2000]), iter([4000, 4500, 4200])
    s = bp.Sampler({"vram_mib": lambda: next(vram), "ram_mib": lambda: next(ram)})
    for _ in range(3):
        s.sample_once()
    assert s.summary() == {"baseline": {"vram_mib": 1000, "ram_mib": 4000},
                           "peak": {"vram_mib": 3000, "ram_mib": 4500},
                           "samples_n": 3}, s.summary()


def t8_an_absent_reader_gives_null_not_zero():
    ram = iter([4000, 4100])
    s = bp.Sampler({"vram_mib": lambda: None, "ram_mib": lambda: next(ram)})
    s.sample_once()
    s.sample_once()
    summary = s.summary()
    assert summary["baseline"]["vram_mib"] is None and summary["peak"]["vram_mib"] is None
    assert summary["peak"]["ram_mib"] == 4100
    empty = bp.Sampler({"vram_mib": lambda: None}).summary()
    assert empty == {"baseline": {"vram_mib": None}, "peak": {"vram_mib": None},
                     "samples_n": 0}, empty


def t8_contention_counts_calls_that_overlap_a_busy_sample():
    clock = iter([10.0, 11.0, 12.0, 13.0])
    inflight = iter([1, 2, 1, 0])
    s = bp.Sampler({"inflight": lambda: next(inflight)}, clock=lambda: next(clock))
    for _ in range(4):
        s.sample_once()
    assert s.contended(10.5, 11.5, own=1), "2 in flight with one of them ours"
    assert not s.contended(11.5, 12.5, own=1), "only our own call"
    assert not s.contended(12.5, 13.5, own=0)
    assert s.contended(9.0, 14.0, own=0), "any busy sample in the window"
    assert bp.Sampler({}).contended(0, 1, own=1) is False


def t8_the_meminfo_reader_reports_used_memory():
    assert bp.ram_used_mib(MEMINFO) == 16000, bp.ram_used_mib(MEMINFO)
    assert bp.ram_used_mib("garbage") is None and bp.ram_used_mib(None) is None


def t8_the_sampler_thread_starts_with_a_baseline_and_stops():
    s = bp.Sampler({"ram_mib": lambda: 1}, interval=0.01)
    s.start()
    assert s.summary()["samples_n"] >= 1, "the baseline is taken before start() returns"
    s.stop()
    n = s.summary()["samples_n"]
    s.stop()
    assert s.summary()["samples_n"] == n, "stop is idempotent and final"


# ---- feature_vram_tiers Task 1.1: the footprint reader (FR-1) ---------------------------------
ENGINE = ("/home/user/.lmstudio/extensions/backends/"
          "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.31.2/llama-server")
NODE = "/home/user/.lmstudio/.internal/utils/node"
# `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits`
# in the shape spike S1 read (synthetic paths and pids)
APPS = f"4077377, {ENGINE}, 14806\n4084811, {NODE}, 308\n"


def tv1_the_compute_apps_parser():
    """T-1: rows parse to (pid, name, MiB); the footprint is the engine processes' sum (two
    engines sum); LM Studio's node utility is not the engine; an engine [N/A] gives None; no
    process gives None; a malformed line is skipped and counted."""
    apps = bp.parse_compute_apps(APPS)
    assert apps.processes == (bp.GpuProcess(4077377, ENGINE, 14806),
                              bp.GpuProcess(4084811, NODE, 308)), apps
    assert apps.malformed == 0
    assert bp.engine_mib(apps) == 14806, "the node utility is reported, never added"
    assert bp.compute_mib(apps) == 15114
    assert [bp.process_role(p.name) for p in apps.processes] == ["engine", "lmstudio"]
    assert bp.process_role("/usr/bin/python3") == "other"
    assert bp.process_role(r"C:\Program Files\LM Studio\llama-server.exe") == "engine"
    two = bp.parse_compute_apps(f"1, {ENGINE}, 9000\n2, {ENGINE}, 1500 MiB\n")
    assert bp.engine_mib(two) == 10500, "two engine processes sum"
    na = bp.parse_compute_apps(f"1, {ENGINE}, [N/A]\n2, {NODE}, 308\n")
    assert na.processes[0].mib is None and bp.engine_mib(na) is None
    assert bp.compute_mib(na) is None
    for empty in ("", "\n", None):
        got = bp.parse_compute_apps(empty)
        assert got.processes == () and bp.engine_mib(got) is None, got
    assert bp.engine_mib(bp.parse_compute_apps(f"2, {NODE}, 308\n")) is None, "no engine"
    bad = bp.parse_compute_apps(f"pid, process_name, used_gpu_memory [MiB]\nxx, {ENGINE}, 5\n"
                                f"1, {ENGINE}, lots\n7, {ENGINE}, 9000\n")
    assert bad.malformed == 3 and bp.engine_mib(bad) == 9000, bad
    assert bp.engine_runtime(ENGINE) == "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.31.2"
    assert bp.engine_runtime("/usr/local/bin/llama-server") is None
    assert bp.engine_runtime(NODE) is None


def _scripted_run(outputs, calls=None):
    """A run(argv, timeout) over scripted (rc, output) pairs, the last one repeated."""
    seq = list(outputs)

    def run(argv, timeout):
        if calls is not None:
            calls.append((tuple(argv), timeout))
        return seq.pop(0) if len(seq) > 1 else seq[0]
    return run


def tv2_the_sampler_keeps_the_absolute_footprint_peak_and_the_probe_block():
    """T-2: a Sampler fed plain readers (the device reader a scripted sequence, the footprint
    reader over scripted compute-apps text) keeps the ABSOLUTE footprint peak (never relative
    to the baseline); footprint_block() stores the footprint peak, the device used peak, the
    graphics baseline (device used - compute sum at the first sample), the processes seen with
    their roles and peaks, the LM Studio other processes apart, and the engine's runtime."""
    texts = [APPS, f"4077377, {ENGINE}, 14900\n4084811, {NODE}, 310\n",
             f"4077377, {ENGINE}, 14850\n4084811, {NODE}, 300\n"]
    reader = bp.FootprintReader("/fake/nvidia-smi", run=_scripted_run([(0, t) for t in texts]))
    device = iter([15129, 15230, 15180])
    s = bp.Sampler({"vram_mib": lambda: next(device), "footprint_mib": reader})
    for _ in range(3):
        s.sample_once()
    summary = s.summary()
    assert summary["baseline"]["footprint_mib"] == 14806
    assert summary["peak"]["footprint_mib"] == 14900, "absolute, not +94 above the baseline"
    block = bp.footprint_block(summary, reader)
    assert block["footprint_peak_mib"] == 14900 and block["device_used_peak_mib"] == 15230
    assert block["graphics_baseline_mib"] == 15129 - 15114 == 15, block
    assert block["engine_runtime"] == "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.31.2"
    assert block["engine_processes"] == 1
    assert block["lmstudio_other_peak_mib"] == 310 and block["foreign_peak_mib"] is None, block
    assert block["processes"] == [
        {"pid": 4077377, "name": ENGINE, "role": "engine", "peak_mib": 14900},
        {"pid": 4084811, "name": NODE, "role": "lmstudio", "peak_mib": 310}], block
    assert block["malformed_lines"] == 0 and block["reads_failed"] == 0


def tv3_an_na_row_takes_its_memory_from_the_host_reading():
    """Windows nvidia-smi lists the engine with [N/A] memory; the footprint is then the
    system's own number for that pid and the run records where it came from. The host reading
    is a function the test passes (the real counter has no engine of this fake pid), and the
    smi output is scripted text, as in every reader test here."""
    na = f"4077377, {ENGINE}, [N/A]\n4084811, {NODE}, [N/A]\n"
    asked = []

    def host():
        asked.append(1)
        return {4077377: 14700, 999: 5}
    reader = bp.FootprintReader("/fake/nvidia-smi", run=_scripted_run([(0, na)]), host_mib=host)
    assert reader() == 14700 and len(asked) == 1, "one host call per sample"
    assert reader.details()["memory_source"] == "system counter"
    peaks = {p["pid"]: p["peak_mib"] for p in reader.details()["processes"]}
    assert peaks == {4077377: 14700, 4084811: None}, peaks
    # a numeric row: nothing changes and the host is never asked
    asked.clear()
    plain = bp.FootprintReader("/fake/nvidia-smi", run=_scripted_run([(0, APPS)]), host_mib=host)
    assert plain() == 14806 and not asked
    assert plain.details()["memory_source"] == "nvidia-smi"
    # [N/A] and no host reading: None, as before
    for none in ({}, {1: 2}):
        r = bp.FootprintReader("/fake/nvidia-smi", run=_scripted_run([(0, na)]),
                               host_mib=lambda none=none: none)
        assert r() is None and r.details()["memory_source"] is None
    boom = bp.FootprintReader("/fake/nvidia-smi", run=_scripted_run([(0, na)]),
                              host_mib=lambda: 1 / 0)
    assert boom() is None
    # it reaches the run's footprint block
    s = bp.Sampler({"vram_mib": lambda: 15000, "footprint_mib": reader})
    s.sample_once()
    block = bp.footprint_block(s.summary(), reader)
    assert block["footprint_peak_mib"] == 14700 and block["memory_source"] == "system counter"


def tv3_the_real_host_reading_is_the_default():
    reader = bp.FootprintReader("/fake/nvidia-smi", run=_scripted_run([(0, "1, x, [N/A]\n")]))
    assert reader() is None, "no process of that pid holds GPU memory here"


def tv2_a_foreign_cuda_process_is_listed_apart():
    """EC-3: a foreign CUDA process is listed with its role so a reviewer can tell; it never
    lowers or raises the engine footprint."""
    text = f"1, {ENGINE}, 9000\n55, /usr/bin/python3, 2000\n"
    reader = bp.FootprintReader("/fake/nvidia-smi", run=_scripted_run([(0, text)]))
    s = bp.Sampler({"vram_mib": lambda: 11500, "footprint_mib": reader})
    s.sample_once()
    block = bp.footprint_block(s.summary(), reader)
    assert block["footprint_peak_mib"] == 9000 and block["foreign_peak_mib"] == 2000, block
    assert block["graphics_baseline_mib"] == 500
    assert {p["role"] for p in block["processes"]} == {"engine", "other"}
    assert block["engine_processes"] == 1


def tv2_several_engines_are_counted_and_the_largest_names_the_runtime():
    """Gate finding M1: every llama-server is summed (over-states, never fakes a fit), the
    record counts them, and the runtime is the largest engine's (the likeliest chat model)."""
    small = "/home/user/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-cpu-2.30.0/" \
            "llama-server"
    text = f"1, {small}, 200\n2, {ENGINE}, 9000\n"
    reader = bp.FootprintReader("/fake/nvidia-smi", run=_scripted_run([(0, text)]))
    assert reader() == 9200
    details = reader.details()
    assert details["engine_processes"] == 2, details
    assert details["engine_runtime"] == "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.31.2"


def ec1_no_nvidia_smi_gives_a_null_footprint_never_zero():
    """EC-1: no nvidia-smi on the host: the reader reads None and the block is all nulls."""
    reader = bp.footprint_reader({"PATH": "/nonexistent", "IGORLM_NVIDIA_SMI": "nvidia-smi"})
    assert reader() is None
    s = bp.Sampler({"vram_mib": lambda: None, "footprint_mib": reader})
    s.sample_once()
    block = bp.footprint_block(s.summary(), reader)
    assert block["footprint_peak_mib"] is None and block["graphics_baseline_mib"] is None
    assert block["processes"] == [] and block["engine_runtime"] is None, block


def tm1_the_reader_wired_to_nvidia_smi():
    """TM-1 (APPROVED by the user 2026-11-25, OD-12): the footprint reader's nvidia-smi call is
    an in-test run function returning captured-shape CSV, a non-zero rc and a timeout (rc 124,
    lmstudio.run_cmd's own timeout answer). Only the hardware readout is faked: the reader, its
    parser and its bookkeeping are real. The query is the compute-apps one, bounded by
    lmstudio_power.VRAM_TIMEOUT_S (NFR-3: one call per sample)."""
    from igorlm import lmstudio_power
    calls = []
    run = _scripted_run([(0, APPS), (6, "NVIDIA-SMI has failed"), (124, "timed out after 5s"),
                         (0, APPS)], calls)
    reader = bp.FootprintReader("/fake/nvidia-smi", run=run)
    assert [reader() for _ in range(4)] == [14806, None, None, 14806]
    assert calls[0] == (("/fake/nvidia-smi", *bp.COMPUTE_APPS_QUERY),
                        lmstudio_power.VRAM_TIMEOUT_S), calls[0]
    assert len(calls) == 4, "one nvidia-smi call per read"
    details = reader.details()
    assert details["reads_failed"] == 2 and details["first_compute_mib"] == 15114, details


def t8_the_profile_facts_come_from_model_profiles_resolve():
    from igorlm import model_profiles
    entries, problems = catalog.load()
    assert not problems, problems
    acc = {"kind": "cuda", "vram_mib": 16380, "unified_mib": None, "gpu": "GPU"}
    assert bp.profile_snapshot(None, acc, "/nonexistent") == {
        "id": None, "status": "no approved profile", "settings": None,
        "settings_sha256": None}, "EC-3: a model outside the catalog"
    vision = next(e for e in entries if e["role"] == "vision" and e["status"] == "approved")
    with tempfile.TemporaryDirectory() as state:
        snap = bp.profile_snapshot(vision, acc, state)
        want = model_profiles.approved_profile_for(vision, acc)
        assert snap["status"] == "approved" and snap["id"] == want["id"], (snap, want)
        assert snap["settings"] and len(snap["settings_sha256"]) == 64, snap
        model_profiles.set_override(vision, "vision_placement", "gpu", state=state)
        custom = bp.profile_snapshot(vision, acc, state)
    assert custom["status"] == "custom", custom
    assert custom["settings_sha256"] != snap["settings_sha256"], "EC-10: the settings hash moves"
    unknown = {"kind": "unknown", "vram_mib": None, "unified_mib": None, "gpu": None}
    assert bp.profile_snapshot(vision, unknown, "/nonexistent")["status"] == "no approved profile"


# ---- git ------------------------------------------------------------------------------------

def t_git_state_reads_the_commit_and_the_dirty_flag():
    with tempfile.TemporaryDirectory() as repo:
        env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        git = ["git", "-C", repo, "-c", "user.name=bench", "-c", "user.email=bench@localhost"]
        subprocess.run(["git", "init", "-q", repo], check=True, env=env)
        with open(os.path.join(repo, "a.txt"), "w") as f:
            f.write("a\n")
        subprocess.run(git + ["add", "a.txt"], check=True, env=env)
        subprocess.run(git + ["commit", "-qm", "init"], check=True, env=env)
        head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True,
                              env=env).stdout.strip()
        assert bp.git_state(repo) == {"commit": head, "dirty": False}, bp.git_state(repo)
        with open(os.path.join(repo, "a.txt"), "a") as f:
            f.write("b\n")
        assert bp.git_state(repo) == {"commit": head, "dirty": True}
    with tempfile.TemporaryDirectory() as not_repo:
        assert bp.git_state(not_repo) == {"commit": None, "dirty": None}


def buc_d2_the_clew_and_doxygen_versions_are_run_facts():
    """bug_bench_unverified_citations D2: tool_versions() reads the clew-trace version of the
    clew-mcp the daemon would find and `doxygen --version`; an absent tool is null, never an
    error, and collect() records both."""
    with tempfile.TemporaryDirectory() as d:
        home, empty = os.path.join(d, "home"), os.path.join(d, "empty")
        os.makedirs(home)
        os.makedirs(empty)
        exe = installed_clew(d, "1.3.0")
        got = bp.tool_versions({"HOME": home, "PATH": empty, "IGORLM_CLEW_MCP": exe})
        assert got == {"clew_version": "1.3.0", "doxygen_version": None}, got
        none = bp.tool_versions({"HOME": home, "PATH": empty})
        assert none == {"clew_version": None, "doxygen_version": None}, none
    import inspect
    assert "tool_versions(" in inspect.getsource(bp.collect), "collect records them"


# ---- bug_bench_host_ram_and_dead_session Phase 2: host memory per run (FR-7, FR-9) --------------
# The readers take fixture files and a /proc-shaped fixture tree (no monkeypatching).
HOST_ENGINE = ("/home/u/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-cuda-2.31.2/"
               "llama-server")


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def _meminfo(total, avail, swap_free, swap_total=8192):
    return (f"MemTotal: {total * 1024} kB\nMemAvailable: {avail * 1024} kB\n"
            f"SwapTotal: {swap_total * 1024} kB\nSwapFree: {swap_free * 1024} kB\n")


def _psi(full10):
    return (f"some avg10={full10:.2f} avg60=0.00 avg300=0.00 total=1\n"
            f"full avg10={full10:.2f} avg60=0.00 avg300=0.00 total=1\n")


def _status(rss, hwm=None):
    return f"Name:\tx\nVmHWM:\t{(hwm or rss) * 1024} kB\nVmRSS:\t{rss * 1024} kB\n"


def _tick(tmp, avail, swap_free, full10, engine, vision):
    """One tick's fixture state: meminfo, PSI and the two processes' status files (None: the
    process is gone, its directory removed)."""
    _write(os.path.join(tmp, "meminfo"), _meminfo(62430, avail, swap_free))
    _write(os.path.join(tmp, "pressure"), _psi(full10))
    for pid, rss in ((4186707, engine), (5000, vision)):
        path = os.path.join(tmp, "proc", str(pid), "status")
        if rss is None:
            if os.path.exists(path):
                os.remove(path)
        else:
            _write(path, _status(*rss) if isinstance(rss, tuple) else _status(rss))


def _host_reader(tmp, **kw):
    return bp.HostReader(meminfo=os.path.join(tmp, "meminfo"),
                         pressure=os.path.join(tmp, "pressure"),
                         proc_root=os.path.join(tmp, "proc"), **kw)


def rt13_the_sampler_records_host_memory():
    """RT-13 (FR-9): a sampler with temp meminfo, PSI and /proc/<pid>/status fixtures records
    sampler.host with the scripted peaks: the engine's RSS (VmHWM counts: a peak between two
    ticks), its VmRSS at the first read (never an older high-water mark), the stage's vision
    engine (it starts mid-run), the system's RAM delta at its peak, the lowest SwapFree and the
    highest PSI full avg10. The reader is the CLI's ram_mib reader, so the summary's RAM peak
    is unchanged."""
    with tempfile.TemporaryDirectory() as tmp:
        host = _host_reader(tmp, engine_pids=lambda: [4186707])
        host.watch_vision(lambda: 5000)
        s = bp.Sampler({"ram_mib": host})
        for tick in ((42430, 8000, 0.5, (6100, 7000), None), (30000, 2000, 3.2, 10612, 4100),
                     (40000, 5000, 1.0, (9000, 10900), 3900)):
            _tick(tmp, *tick)
            s.sample_once()
        summary = s.summary()
    assert summary["baseline"]["ram_mib"] == 20000 and summary["peak"]["ram_mib"] == 32430
    got = summary["host"]
    want = {"engine_rss_peak_mib": 10900, "engine_rss_at_start_mib": 6100,
            "vision_rss_peak_mib": 4100, "system_ram_peak_delta_mib": 12430,
            "swap_free_min_mib": 2000, "psi_full_avg10_max": 3.2}
    assert {k: got.get(k) for k in want} == want, got
    assert got["mem_available_min_mib"] == 30000 and got["ram_total_mib"] == 62430, got
    assert s.memory_pressure() == "", "no trip"
    assert "host" not in bp.Sampler({"ram_mib": lambda: 1}).summary(), "no host reader"


def rt13_unread_sources_are_null_never_zero():
    """EC-5 and a host without the engine read: every value it could not read is null."""
    with tempfile.TemporaryDirectory() as tmp:
        host = _host_reader(tmp)
        s = bp.Sampler({"ram_mib": host})
        s.sample_once()
        got = s.summary()["host"]
    assert got["engine_rss_peak_mib"] is None and got["psi_full_avg10_max"] is None, got
    assert got["swap_free_min_mib"] is None and got["system_ram_peak_delta_mib"] is None, got
    assert s.summary()["peak"]["ram_mib"] is None


def fr7_the_sampler_trips_the_memory_guard():
    """FR-7: the guard rides the sampler's ticks (no extra thread): three ticks under the
    floor trip it and Sampler.memory_pressure() names the reason."""
    with tempfile.TemporaryDirectory() as tmp:
        s = bp.Sampler({"ram_mib": _host_reader(tmp)})
        for avail in (30000, 900, 900):
            _tick(tmp, avail, 8000, 0.0, None, None)
            s.sample_once()
        assert s.memory_pressure() == "", "two low ticks"
        _tick(tmp, 900, 8000, 0.0, None, None)
        s.sample_once()
        why = s.memory_pressure()
    assert why.startswith("host memory pressure: MemAvailable 900 MiB"), why
    assert bp.Sampler({"ram_mib": lambda: 1}).memory_pressure() == ""


def rt_g10_a_stall_without_shortage_is_recorded_not_stopped():
    """RT-G10 (bug_bench_guard_stall_without_shortage FR-4, NFR-1): four ticks of laptop run
    8924bc's numbers (21,308 MiB available, 3,702 of 8,192 MiB swap free, PSI full avg10 7.06)
    over the fixture files do not trip the guard; the run's sampler.host records the warning
    and counts every tick over 5. A calm run records a null warning and 0."""
    with tempfile.TemporaryDirectory() as tmp:
        s = bp.Sampler({"ram_mib": _host_reader(tmp)})
        for _ in range(4):
            _tick(tmp, 21308, 3702, 7.06, None, None)
            s.sample_once()
        assert s.memory_pressure() == "", "PSI alone never stops the run"
        host, warning = s.summary()["host"], s.memory_warning()
    assert host["pressure_warning"].startswith("PSI full avg10 7.06 was over 5"), host
    assert host["psi_over_samples"] == 4 and warning == host["pressure_warning"], host
    with tempfile.TemporaryDirectory() as tmp:
        s = bp.Sampler({"ram_mib": _host_reader(tmp)})
        for _ in range(3):
            _tick(tmp, 21308, 3702, 0.5, None, None)
            s.sample_once()
        calm = s.summary()["host"]
    assert calm["pressure_warning"] is None and calm["psi_over_samples"] == 0, calm
    assert bp.Sampler({"ram_mib": lambda: 1}).memory_warning() == "", "no host reader"


def t_engine_processes_and_pids_come_from_proc():
    """FR-8's freed memory: the llama-server processes in a /proc-shaped tree, each with its
    --model path and what its exit frees (RssAnon + RssShmem: its file pages are page cache,
    already available; VmRSS without that split); other processes and unreadable ones are
    left out. The footprint reader hands the host reader the engine pids it saw alive."""
    with tempfile.TemporaryDirectory() as tmp:
        proc = os.path.join(tmp, "proc")
        model = "/home/u/.lmstudio/models/u/Q.gguf"
        _write(os.path.join(proc, "4186707", "cmdline"), f"{HOST_ENGINE}\0--model\0{model}\0")
        _write(os.path.join(proc, "4186707", "status"), _status(6000, 6500))
        _write(os.path.join(proc, "4243", "cmdline"), f"{HOST_ENGINE}\0-m\0/m/mapped.gguf\0")
        _write(os.path.join(proc, "4243", "status"),
               "VmRSS:\t9216000 kB\nRssAnon:\t2048000 kB\nRssFile:\t7065600 kB\n"
               "RssShmem:\t102400 kB\n")
        _write(os.path.join(proc, "4242", "cmdline"), "/usr/bin/python3\0-c\0x\0")
        _write(os.path.join(proc, "4242", "status"), _status(100))
        os.makedirs(os.path.join(proc, "77"))                    # gone mid-scan
        _write(os.path.join(proc, "self", "cmdline"), "x")
        got = bp.engine_processes(proc)
        assert got == {4186707: (model, 6000), 4243: ("/m/mapped.gguf", 2000 + 100)}, got
        assert bp.engine_processes(os.path.join(tmp, "none")) == {}
        reader = bp.FootprintReader(None, proc_root=proc)
        reader.observe(bp.parse_compute_apps(f"4186707, {HOST_ENGINE}, 9812\n"))
        assert reader.engine_pids() == [4186707]
        os.remove(os.path.join(proc, "4186707", "cmdline"))
        os.remove(os.path.join(proc, "4186707", "status"))
        os.rmdir(os.path.join(proc, "4186707"))
        assert reader.engine_pids() == [], "an engine that exited is not read"


MODEL_A = "/home/u/.lmstudio/models/pub/a/A-Q4.gguf"
MODEL_B = "/home/u/.lmstudio/models/pub/b/B-Q8.gguf"
TWO_ENGINES = f"10, {HOST_ENGINE}, 9000\n11, {HOST_ENGINE}, 3000\n"


def _two_engine_proc(tmp):
    """pids 10 (model A, VmRSS 6000) and 11 (model B, VmRSS 2000) in a /proc-shaped tree."""
    proc = os.path.join(tmp, "proc")
    for pid, model, rss in ((10, MODEL_A, 6000), (11, MODEL_B, 2000)):
        _write(os.path.join(proc, str(pid), "cmdline"), f"{HOST_ENGINE}\0--model\0{model}\0")
        _write(os.path.join(proc, str(pid), "status"), _status(rss))
    return proc


def rt_h5_the_engine_pids_are_the_sessions_model_when_it_is_known():
    """RT-H5 (bug_cli_help_keeper_tick_lows M5, FR-17): with the session's model file known
    (absolute, or relative to the models folder as a catalog pin spells it), only the engines
    whose --model is that file are the run's engines (engine RSS, engine_gone), and the reader
    says engine_scope "model"; without it every engine, "all". The VRAM footprint still sums
    every engine (over-state, never fake a fit). The host reader records the scope."""
    with tempfile.TemporaryDirectory() as tmp:
        proc = _two_engine_proc(tmp)
        for model_path in (MODEL_A, "pub/a/A-Q4.gguf"):
            narrow = bp.FootprintReader(None, proc_root=proc, model_path=model_path)
            assert narrow.observe(bp.parse_compute_apps(TWO_ENGINES)) == 12000, "VRAM: both"
            assert narrow.engine_pids() == [10], (model_path, narrow.engine_pids())
            assert narrow.details()["engine_scope"] == "model"
            assert narrow.details()["engine_processes"] == 2, "both still listed"
            assert narrow.details()["engine_pids"] == [10], "the engines it kept"
        lost = bp.FootprintReader(None, proc_root=proc, model_path="/elsewhere/A-Q4.gguf")
        lost.observe(bp.parse_compute_apps(TWO_ENGINES))
        assert lost.details()["engine_pids"] == [] and lost.details()["engine_scope"] == \
            "model", "a known file no engine runs is visible in the record (gate M1)"
        wide = bp.FootprintReader(None, proc_root=proc)
        wide.observe(bp.parse_compute_apps(TWO_ENGINES))
        assert wide.engine_pids() == [10, 11] and wide.details()["engine_scope"] == "all"
        host = _host_reader(tmp, engine_pids=narrow.engine_pids, engine_scope=narrow.scope)
        _write(os.path.join(tmp, "meminfo"), _meminfo(62430, 40000, 8000))
        host()
        got = host.details()
        assert got["engine_rss_peak_mib"] == 6000 and got["engine_scope"] == "model", got
        assert _host_reader(tmp).details()["engine_scope"] == "all", "the default: every engine"


def rt_h6_engine_gone_waits_only_for_the_sessions_engine():
    """RT-H6 (M5): the session's engine (pid 10, model A) exits while another model's engine
    (pid 11) lives: engine_gone() is True for the narrowed reader, and stays False for the
    every-engine reader (it waits for all)."""
    with tempfile.TemporaryDirectory() as tmp:
        proc = _two_engine_proc(tmp)
        narrow = bp.FootprintReader(None, proc_root=proc, model_path=MODEL_A)
        wide = bp.FootprintReader(None, proc_root=proc)
        for reader in (narrow, wide):
            reader.observe(bp.parse_compute_apps(TWO_ENGINES))
        assert not narrow.engine_gone() and not wide.engine_gone()
        shutil.rmtree(os.path.join(proc, "10"))
        assert narrow.engine_gone(), "the session's engine exited"
        assert not wide.engine_gone(), "every engine: pid 11 still lives"


def ec13_two_engines_on_the_sessions_file_both_count():
    """EC-13 (M5): a second engine on the session's model file (another instance of it) is
    kept too, the same rule as for one file; a pid whose cmdline was not readable yet is read
    again on the next sample, not remembered as another model's."""
    with tempfile.TemporaryDirectory() as tmp:
        proc = _two_engine_proc(tmp)
        _write(os.path.join(proc, "12", "status"), _status(1000))       # cmdline not yet there
        reader = bp.FootprintReader(None, proc_root=proc, model_path=MODEL_A)
        three = TWO_ENGINES + f"12, {HOST_ENGINE}, 500\n"
        reader.observe(bp.parse_compute_apps(three))
        assert reader.engine_pids() == [10], reader.engine_pids()
        _write(os.path.join(proc, "12", "cmdline"), f"{HOST_ENGINE}\0--model\0{MODEL_A}\0")
        reader.observe(bp.parse_compute_apps(three))
        assert reader.engine_pids() == [10, 12] and reader.details()["engine_scope"] == "model"


# ---- the default source: this machine, through the host layer -------------------------------
def _engine_child(model):
    """A real process whose command line starts with a llama-server path and names `model`:
    this interpreter, started under that name (argv[0] is the caller's to choose on both
    systems), holding 64 MiB and waiting. Returns the Popen once it holds the memory."""
    code = ("import sys, time; block = bytearray(64 * 2**20); "
            "block[::4096] = b'x' * len(block[::4096]); print('ready', flush=True); "
            "time.sleep(120)")
    name = os.path.join(tempfile.gettempdir(), "backends", "llama.cpp-test", "llama-server")
    child = subprocess.Popen([name, "-c", code, "--model", model], executable=sys.executable,
                             stdout=subprocess.PIPE)
    assert child.stdout.readline().strip() == b"ready"
    return child


def _stop(child):
    child.kill()
    child.wait(timeout=30)
    child.stdout.close()


def host_the_engines_are_this_machines_llama_server_processes():
    model = os.path.join(os.sep, "models", "pub", "host-test-Q4.gguf")
    child = _engine_child(model)
    try:
        engines = bp.engine_processes()                  # HOST: this machine
        assert child.pid in engines, sorted(engines)
        path, freeable = engines[child.pid]
        assert path == model and freeable is not None and freeable >= 48, engines[child.pid]
        assert os.getpid() not in engines, "this suite is no engine"
        now, peak = bp._rss_sums(bp.HOST, [child.pid])
        assert now >= 48 and peak >= now, (now, peak)
    finally:
        _stop(child)
    assert child.pid not in bp.engine_processes(), "an engine that exited is still listed"


def host_the_footprint_reader_follows_a_real_engine_until_it_exits():
    model = os.path.join(os.sep, "models", "pub", "host-test-Q4.gguf")
    child = _engine_child(model)
    try:
        apps = bp.ComputeApps((bp.GpuProcess(child.pid, HOST_ENGINE, 900),), 0)
        ours = bp.FootprintReader(None, model_path=model)
        other = bp.FootprintReader(None, model_path="/elsewhere/other.gguf")
        for reader in (ours, other):
            reader.observe(apps)
        assert ours.engine_pids() == [child.pid] and not ours.engine_gone()
        assert other.engine_pids() == [], "an engine of another model file is not the run's"
    finally:
        _stop(child)
    assert ours.engine_pids() == [] and ours.engine_gone(), "the engine exited"


def host_the_host_reader_samples_this_machines_memory():
    reader = bp.HostReader(engine_pids=lambda: [os.getpid()])
    used = reader()
    d = reader.details()
    assert isinstance(used, int) and used > 0, used
    assert d["ram_total_mib"] > 256 and 0 < d["mem_available_min_mib"] <= d["ram_total_mib"], d
    assert d["swap_free_min_mib"] is None or d["swap_free_min_mib"] >= 0, d
    assert d["engine_rss_peak_mib"] >= 4, f"this process's own memory: {d}"
    from igorlm.hostos import procs
    if procs.memory_pressure() is None:                  # no such figure here: not known
        assert d["psi_full_avg10_max"] is None, d
    again = bp.ram_used_reader()()
    assert abs(again - used) < d["ram_total_mib"] // 4, (again, used)
    assert bp.ram_used_mib(bp.meminfo_text()) is not None, bp.meminfo_text()
    assert bp.pressure_text() is None or "avg10" in bp.pressure_text()


def host_read_facts_gives_the_snapshot_this_machine():
    with tempfile.TemporaryDirectory() as d:
        env = {"HOME": d, "PATH": os.path.join(d, "no-tools"),
               "IGORLM_NVIDIA_SMI": os.path.join(d, "no-nvidia-smi")}
        hw = bp.snapshot_from(bp.read_facts(env))["hardware"]
    assert hw["ram_mib"] > 256 and hw["os"] and hw["kernel"], hw
    assert hw["os_version"] and hw["cpu"], f"the system and the processor are named: {hw}"
    assert hw["gpus"] == [] and hw["accelerator"] == "unknown", hw


if __name__ == "__main__":
    fx.run([host_the_engines_are_this_machines_llama_server_processes,
            host_the_footprint_reader_follows_a_real_engine_until_it_exits,
            host_the_host_reader_samples_this_machines_memory,
            host_read_facts_gives_the_snapshot_this_machine,
            t7_snapshot_gives_every_fr8_hardware_field,
            t7_no_nvidia_smi_is_unknown_with_a_null_class, t7_unreadable_proc_files_give_nulls,
            rt_v1_the_desktop_version_comes_from_the_existing_reader,
            rt_v2_the_snapshot_records_the_version_and_the_kind,
            rt_v3_without_a_version_file_or_on_an_unsupported_os_the_version_is_null,
            rt_l3_an_llmster_install_records_its_folders_version,
            rt_v_read_facts_records_the_version_the_snapshot_needs,
            t8_model_identity_maps_the_instance_path_through_the_catalog,
            rt1_the_instance_path_comes_from_the_real_ps_rows,
            rt2_a_peer_row_is_never_the_model_under_test,
            rt2_without_an_identifier_only_a_single_local_llm_counts,
            rt3_the_real_v1_payload_gives_unknown_never_no_model,
            rt3_the_model_block_names_the_instance_and_its_outcome,
            rtm1_lms_ps_runs_only_when_the_lmstudio_api_answers,
            rtm1_collects_default_reader_never_runs_lms_on_a_closed_api,
            t8_the_sampler_keeps_a_baseline_and_a_peak, t8_an_absent_reader_gives_null_not_zero,
            t8_contention_counts_calls_that_overlap_a_busy_sample,
            t8_the_meminfo_reader_reports_used_memory,
            t8_the_sampler_thread_starts_with_a_baseline_and_stops,
            t8_the_profile_facts_come_from_model_profiles_resolve,
            t_git_state_reads_the_commit_and_the_dirty_flag,
            buc_d2_the_clew_and_doxygen_versions_are_run_facts,
            tv1_the_compute_apps_parser,
            tv2_the_sampler_keeps_the_absolute_footprint_peak_and_the_probe_block,
            tv2_a_foreign_cuda_process_is_listed_apart,
            tv3_an_na_row_takes_its_memory_from_the_host_reading,
            tv3_the_real_host_reading_is_the_default,
            tv2_several_engines_are_counted_and_the_largest_names_the_runtime,
            ec1_no_nvidia_smi_gives_a_null_footprint_never_zero,
            tm1_the_reader_wired_to_nvidia_smi,
            rt13_the_sampler_records_host_memory,
            rt13_unread_sources_are_null_never_zero,
            fr7_the_sampler_trips_the_memory_guard,
            rt_g10_a_stall_without_shortage_is_recorded_not_stopped,
            t_engine_processes_and_pids_come_from_proc,
            rt_h5_the_engine_pids_are_the_sessions_model_when_it_is_known,
            rt_h6_engine_gone_waits_only_for_the_sessions_engine,
            ec13_two_engines_on_the_sessions_file_both_count])
