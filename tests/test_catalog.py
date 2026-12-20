#!/usr/bin/env python3
"""Tests for igorlm/catalog.py and igorlm/approved_models.json (feature_lmstudio_model_catalog,
Phase 1: T-01..T-09, T-18, T-19, T-28, EC-09, and Task 1.4's Linux guidance).

The catalog is the one source of the trusted configuration: the shipped file must validate
(T-01), every bad shape is refused with the field named and the whole catalog fails closed
(T-02, T-03), load_plan() is the only builder of pinned `lms load` arguments (T-04),
identifiers are host-unique slugs (T-05), fit()/state_of()/matches() are pure verdicts over
facts (T-06, T-07, EC-09), the fast method agrees with model_select's rule (T-08), and the
installer can read the pins on system python3 (T-09, T-28). T-18 composes the locator
(igorlm/lmstudio_locate.py: Linux' rules and Windows' rules, each on either system; macOS is
refused) and lmstudio.runtime_selected() (T-19) into the LM Studio facts payload over a temp
LM Studio home. Task 1.4's guidance is pinned for Linux and for Windows.

feature_model_profiles Phase 1 (T-1..T-5): the vision entry is approved with its two recorded
passes (the laptop and the server, both held to the CPU, D-7), its pins describe IgorLM's own
CPU engine, requires.min_vram_mib accepts 0 (D-8), and the catalog ships no candidate any more;
_vision_candidate() rebuilds the old candidate shape where a test needs one.

Fixtures: tests/fixtures/lmstudio_v1_models_server.json is the home server's /api/v1/models,
captured with one read-only GET on 2026-11-14 (the plan's Test Environment; the plan names it
lmstudio_v1_models_<host>.json, renamed with its instance ids under the de-branding rule,
tools/release/scrub.py);
tests/fixtures/lmstudio_ps_ls_server.json is built from the multi_engine lms fixtures (each
file's "_source" says how).
Model files are sparse temp files of the pinned size (tests/sparse_file.py, which stores none
of their bytes on Linux or on Windows); nothing is hashed here (the hash cache is
data). Real temp directories and files, an injected env/system/home; nothing is mocked, no
live service, `lms`, download or real LM Studio home is touched.

Phase 3, slice 3b (Tasks 3.3, 3.4, 3.6; "Catalog identity and instance view"): T-04 changed
(the target is this machine's `lms ls` row, P3-1; `--local`, D-C20; only the two K/V fields),
T-07 changed (the identifier as given and RAW `lms ps --json` rows), T-33 (state_of() over the
synthetic `lms ps --json` row, tests/fixtures/lms_ps_row_vision.json), T-35 (counts_as_local), T-38 and
EC-09/EC-16 (load_refusal), T-43 (instance_view), T-47 (merging the K/V pins into LM Studio's
per-model defaults file in a temp LM Studio home), T-48 (projector_files, D-C19), EC-25's pure
decision (load_now_refusal), P3-1's load_target, and D-C22's "loaded from the verified file".

bug_mmproj_beside_chat_entry Phase 1: RT-01 (the truthful projector refusal), RT-02's state
half (the install state "verified, projector beside"), RT-07's pure half (a projector still
downloading) and RT-08 (nothing in the models folder moves). No mocking.

Run: python3 tests/test_catalog.py
"""
import copy
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import catalog  # noqa: E402
from igorlm import lmstudio  # noqa: E402
from igorlm import lmstudio_locate  # noqa: E402
from igorlm import model_select  # noqa: E402
import catalog_candidate  # noqa: E402
import sparse_file  # noqa: E402
from catalog_fakes import tree as _tree  # noqa: E402  RT-08's snapshot (not a stand-in)

# Nothing here saves a selection, but any model_select call must never reach the user's
# balancer (T-39's rule): a closed port.
os.environ["IGORLM_BALANCER"] = "http://127.0.0.1:9/v1"
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
SHIPPED = os.path.join(ROOT, "igorlm", "approved_models.json")
CHAT_ID = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
CTX_ID = "qwen3.6-35b-a3b-ud-iq3xxs-64k"      # the 64K candidate (OD-C4 (a))
# feature_vram_tiers Tasks 3.1, 4.1 and 4.2: the campaigns' entries 12A, 12B, 12C, 8A, 8B, 4A
# and 4B, in file order (tests/test_tier_candidates.py pins what they hold). Task 3.3: 12B is
# the 12 GB tier's approved chat entry; the others stay candidates.
TIER_12_ID = "qwen3.5-9b-q8_0-64k"
TIER_ENTRIES = ("gemma-4-12b-it-q5km-64k", TIER_12_ID,
                "qwen3.6-35b-a3b-ud-iq3xxs-64k-partial", "qwen3.5-9b-q4km-64k",
                "gemma-4-e4b-it-q4km-64k", "qwen3.5-4b-ud-q3kxl-32k", "qwen3.5-2b-q8_0-64k")
# The shipped status of each campaign entry: approved for 12B (Task 3.3), else candidate.
TIER_STATUS = {eid: "approved" if eid == TIER_12_ID else "candidate" for eid in TIER_ENTRIES}
CHAT_KEY = "qwen3.6-35b-a3b"
CHAT_FILE = "unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
CHAT_SIZE = 13211155424
CHAT_SHA = "9c964e657212fea1f24905dd7b0a89b82fd807d19fab0b41da14251b07b88fbe"
VISION_KEY = "qwen3-vl-4b-instruct"
VISION_FILES = [
    ("lmstudio-community/Qwen3-VL-4B-Instruct-GGUF/Qwen3-VL-4B-Instruct-Q4_K_M.gguf", 2497281568,
     "aa18af1fdda59081005319536eebff9406d556ce8a753d9a3aa81cf635eadde7"),
    ("lmstudio-community/Qwen3-VL-4B-Instruct-GGUF/mmproj-Qwen3-VL-4B-Instruct-F16.gguf", 836180160,
     "1b70e983d69dd424eb16e0ed2104d0b2a58bf01d866657f4de5da6c963620f19"),
]
VISION_ID = "qwen3-vl-4b-instruct-q4km-8k"
# feature_model_profiles T-1 (Phase 1, D-7..D-9): the approved vision pins describe IgorLM's
# own CPU engine (server.py's _own_engine_args) and are never passed to LM Studio.
VISION_LOAD = {"context_length": 8192, "parallel": 1, "gpu": "off", "flash_attention": False,
               "kv_cache": {"k": "f16", "v": "f16"}, "offload_kv_cache_to_gpu": False,
               "vision_projector": True}
VISION_REQUIRES = {"accelerator": "none", "min_vram_mib": 0, "min_free_disk_mib": 3500}
# The two passes of § Evidence, field by field except the evidence text (checked by its facts)
# and the free-text fields naming the test machine (VISION_FREE_TEXT: present, non-empty; this
# test never spells a tester's host or GPU, the catalog record carries them).
VISION_PASSES = [
    {"date": "2026-11-20", "os": "linux", "accelerator": "cuda", "vram_mib": 16303,
     "lmstudio": "LM Studio 0.4.28",
     "runtime": "llama.cpp-linux-x86_64-nvidia-cuda12-avx2 2.79.0", "igorlm": "3e53356",
     "result": "pass"},
    {"date": "2026-11-20", "os": "linux", "accelerator": "cuda", "vram_mib": 16311,
     "lmstudio": "llmster 0.0.20-1",
     "runtime": "llama.cpp-linux-x86_64-nvidia-cuda12-avx2 2.31.2", "igorlm": "7ca62b4",
     "result": "pass"},
]
VISION_FREE_TEXT = ("tester", "host", "gpu")
VISION_EVIDENCE = [("held to the CPU", "fresh start", "1.3 s", "98 s"),
                   ("held to the CPU", "fresh start", "2.2 s", "595.99.02")]
FR1_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")       # backends.name_problem's FR-1 regex
# The home server's per-model default config (LM Studio's GUI file, read 2026-11-14): D-C1 (b).
SERVER_DEFAULT_CONFIG = {
    "preset": "",
    "operation": {"fields": []},
    "load": {"fields": [
        {"key": "llm.load.contextLength", "value": 172032},
        {"key": "llm.load.llama.acceleration.offloadRatio", "value": 1},
        {"key": "llm.load.numParallelSessions", "value": 1},
        {"key": "llm.load.llama.vCacheQuantizationType",
         "value": {"checked": True, "value": "q8_0"}},
        {"key": "llm.load.llama.kCacheQuantizationType",
         "value": {"checked": True, "value": "q8_0"}},
    ]},
}
# G1 answered (spike Step 3): the catalog writes ONLY the two K/V fields, in the shape and the
# order LM Studio's GUI wrote them; context, parallel and offload stay on the argv, and flash
# attention and K/V offload are LM Studio's defaults (state_of checks them after the load).
KV_FIELDS = SERVER_DEFAULT_CONFIG["load"]["fields"][3:]
KV_CONFIG = {"path": catalog.MODEL_DEFAULT_CONFIG_DIR + "/" +
             "unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf.json",
             "fields": KV_FIELDS}
BACKEND_PREFS = [{"model_format": "gguf", "name": "llama.cpp-linux-x86_64-nvidia-cuda12-avx2",
                  "version": "2.31.2"}]


def _fixture(name):
    with open(os.path.join(FIXTURES, name)) as f:
        return json.load(f)


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(data if isinstance(data, str) else json.dumps(data))
    return path


def _shipped():
    entries, problems = catalog.load(SHIPPED)
    assert problems == [], problems
    return {e["id"]: e for e in entries}


def _chat():
    return _shipped()[CHAT_ID]


def _vision():
    return next(e for e in _shipped().values() if e["role"] == "vision")


def _vision_candidate():
    """The vision entry as the candidate it was before feature_model_profiles Phase 1: every pin
    no pass record backs is null (a valid candidate; the shipped catalog no longer has one)."""
    v = catalog_candidate.demote(_vision())
    assert catalog.validate_doc({"schema": catalog.SCHEMA, "entries": [v]}) == []
    return v


def _server_rows():
    ps_ls = _fixture("lmstudio_ps_ls_server.json")
    found = model_select.merge_discovery("http://172.17.0.1:1234", True,
                                         (ps_ls["ps"], ps_ls["ls"], None, None))
    return found["rows"]


def _server_v1():
    return _fixture("lmstudio_v1_models_server.json")["models"]


# The server's own (device-unique) instance of the chat model, as its lms ps lists it.
LOCAL_IDENT = _fixture("lmstudio_ps_ls_server.json")["ps"][0]["identifier"]


def _sparse(models_dir, rel, size):
    path = os.path.join(models_dir, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return sparse_file.make(path, size)


def _cache_for(path, sha):
    st = os.stat(path)
    return {path: {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha,
                   "verified_at": "2026-11-14T22:00:00Z"}}


def _machine(vram=16303, os_name="linux", kind="cuda", version="2.31.2", unified=None):
    return {"os": os_name,
            "accelerator": {"kind": kind, "vram_mib": vram, "unified_mib": unified,
                            "gpu": "NVIDIA test GPU"},
            "runtime": {"name": "llama.cpp-linux-x86_64-nvidia-cuda12-avx2", "version": version}}


# ---- T-01..T-03: the catalog and its validator ---------------------------------------------
def t_01_shipped_catalog_validates_with_the_overview_values():
    entries, problems = catalog.load(SHIPPED)
    assert problems == [], problems
    # feature_igorlm_bench OD-C4 (a): the 64K candidate of the same file
    # (tests/test_catalog_ctx_variant.py pins it); feature_vram_tiers Task 3.1: the 12 GB
    # campaign's entries (tests/test_tier_candidates.py pins them; Task 3.3 approved 12B).
    assert [e["id"] for e in entries] == [CHAT_ID, CTX_ID, *TIER_ENTRIES, VISION_ID]
    approved_chat = [e for e in entries if e["status"] == "approved" and e["role"] == "chat"]
    assert [e["id"] for e in approved_chat] == [CHAT_ID, TIER_12_ID]
    e = approved_chat[0]
    assert (e["model_key"], e["publisher"], e["format"], e["arch"]) == \
        (CHAT_KEY, "unsloth", "gguf", "qwen35moe")
    assert e["source"] == {"url": "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF",
                           "quantization": "IQ3_XXS"}
    assert e["files"] == [{"path": CHAT_FILE, "size": CHAT_SIZE, "sha256": CHAT_SHA}]
    assert e["load"] == {"context_length": 172032, "parallel": 1, "gpu": "max",
                         "flash_attention": True, "kv_cache": {"k": "q8_0", "v": "q8_0"},
                         "offload_kv_cache_to_gpu": True, "vision_projector": False}
    assert e["fast_method"] == {"local": "reasoning-effort", "lm_link": "assistant-prefill"}
    assert (e["runtime"]["engine"], e["runtime"]["min_version"]) == ("llama.cpp", "2.31.2")
    assert e["requires"] == {"accelerator": "cuda", "min_vram_mib": 16000,
                             "min_free_disk_mib": 15000}
    rec = e["tested"][0]
    assert (rec["date"], rec["os"], rec["accelerator"], rec["result"]) == \
        ("2026-08-31", "linux", "cuda", "pass")
    assert rec["host"] == "maintainer-server"     # neutral label (the de-branding rule)
    assert rec["runtime"] == "llama.cpp-linux-x86_64-nvidia-cuda12-avx2 2.31.2"
    assert rec["vram_mib"] is None and rec["igorlm"] is None      # D-C16: unknown, as proposed
    v = _vision()
    assert v["model_key"] == VISION_KEY and v["load"]["context_length"] == 8192
    assert v["load"]["vision_projector"] is True
    assert v["source"] == {
        "url": "https://huggingface.co/lmstudio-community/Qwen3-VL-4B-Instruct-GGUF",
        "quantization": "Q4_K_M"}
    assert [(f["path"], f["size"], f["sha256"]) for f in v["files"]] == VISION_FILES
    # feature_model_profiles T-1: approved with the two recorded passes (laptop, server).
    assert v["id"] == VISION_ID and v["status"] == "approved", (v["id"], v["status"])
    assert v["load"] == VISION_LOAD, v["load"]
    assert v["requires"] == VISION_REQUIRES, v["requires"]
    assert (v["runtime"]["engine"], v["runtime"]["min_version"]) == ("llama.cpp", "2.31.2")
    assert v["fast_method"] == {"local": "reasoning-effort", "lm_link": "assistant-prefill"}
    assert len(v["tested"]) == len(VISION_PASSES), v["tested"]
    for rec, want, facts in zip(v["tested"], VISION_PASSES, VISION_EVIDENCE):
        assert {k: rec[k] for k in want} == want, rec
        assert set(rec) == set(want) | {"evidence", *VISION_FREE_TEXT}, rec
        for key in VISION_FREE_TEXT:
            assert isinstance(rec[key], str) and rec[key].strip(), (key, rec)
        for fact in facts:
            assert fact in rec["evidence"], (fact, rec["evidence"])
    # The notes say the pins describe the own engine, not an LM Studio load (register 1.3).
    assert "never passed to LM Studio" in v["notes"], v["notes"]


def _apply(doc, case):
    doc = copy.deepcopy(doc)
    if "append_copy" in case:
        doc["entries"].append(copy.deepcopy(doc["entries"][case["append_copy"]]))
        return doc
    path, value = case["set"]
    node = doc
    for step in path[:-1]:
        node = node[step]
    node[path[-1]] = value
    return doc


def t_02_each_bad_catalog_is_refused_naming_the_field():
    with open(SHIPPED) as f:
        good = json.load(f)
    cases = _fixture(os.path.join("catalog", "bad_cases.json"))["cases"]
    assert len(cases) >= 8
    with tempfile.TemporaryDirectory() as d:
        for case in cases:
            path = _write(os.path.join(d, "bad.json"), _apply(good, case))
            entries, problems = catalog.load(path)
            assert entries == [], (case["case"], entries)
            assert any(case["expect"] in p for p in problems), (case["case"], problems)
            assert catalog.validate_doc(_apply(good, case)), case["case"]
        assert catalog.validate_doc(good) == []


def t_03_corrupt_or_unreadable_catalog_fails_closed():
    with tempfile.TemporaryDirectory() as d:
        corrupt = _write(os.path.join(d, "corrupt.json"), "{ not json")
        missing = os.path.join(d, "absent.json")
        not_a_doc = _write(os.path.join(d, "list.json"), "[1, 2]")
        for path in (corrupt, missing, not_a_doc):
            entries, problems = catalog.load(path)
            assert entries == [] and len(problems) == 1, (path, problems)
            assert path in problems[0], problems
        # IGORLM_CATALOG_FILE points load() at a test catalog (tests only).
        saved = os.environ.get("IGORLM_CATALOG_FILE")
        os.environ["IGORLM_CATALOG_FILE"] = corrupt
        try:
            entries, problems = catalog.load()
            assert entries == [] and corrupt in problems[0]
            assert catalog.entry(CHAT_ID) is None
        finally:
            if saved is None:
                os.environ.pop("IGORLM_CATALOG_FILE", None)
            else:
                os.environ["IGORLM_CATALOG_FILE"] = saved


def t_03b_entry_and_visible():
    entries = list(_shipped().values())
    assert catalog.entry(CHAT_ID, entries)["model_key"] == CHAT_KEY
    assert catalog.entry("nope", entries) is None
    # feature_model_profiles T-3: the approved vision entry shows without the candidates Setting.
    assert [e["id"] for e in catalog.visible(entries, False)] == \
        [CHAT_ID, TIER_12_ID, VISION_ID]
    assert [e["id"] for e in catalog.visible(entries, True)] == \
        [CHAT_ID, CTX_ID, *TIER_ENTRIES, VISION_ID]
    candidate = _vision_candidate()
    approved = [e for e in entries if e["status"] == "approved"]
    assert catalog.visible(entries + [candidate], False) == approved, "candidates stay hidden"
    assert catalog.visible(entries + [candidate], True)[-1] is candidate


# ---- T-04, T-05: the load plan and the identifier -----------------------------------------
def t_04_load_plan_is_built_only_from_the_entry():
    """T-04 (changed, spike 2026-11-20 and P3-1): the target is the `lms ls` row's modelKey the
    caller passes (the bare key with one variant on disk, `key@quant` with several), `--local`
    comes from LMS_CAPS (D-C20), and the config spec carries exactly the two K/V fields."""
    e = _chat()
    ident = "box-" + CHAT_KEY
    tail = ["--identifier", ident, "--context-length", "172032", "--parallel", "1", "--gpu",
            "max", "--yes", "--local"]
    plan = catalog.load_plan(e, ident, catalog.LMS_CAPS, CHAT_KEY + "@iq3_xxs")
    assert plan.argv == ["load", "qwen3.6-35b-a3b@iq3_xxs"] + tail, plan.argv
    assert plan.config == KV_CONFIG, plan.config
    assert catalog.load_plan(e, ident, catalog.LMS_CAPS, CHAT_KEY).argv == \
        ["load", CHAT_KEY] + tail                                         # one variant on disk
    assert catalog.LMS_CAPS == {"local_flag": True, "exact_flag": False,
                                "engine_config_file": False}
    for flag in ("--exact", "--engine-config-file"):
        assert flag not in plan.argv, plan.argv
    fields = {f["key"] for f in plan.config["fields"]}
    assert fields == {"llm.load.llama.kCacheQuantizationType",
                      "llm.load.llama.vCacheQuantizationType"}, fields
    assert catalog.load_plan(e, ident, {}).argv == ["load", CHAT_KEY] + tail[:-1]   # no caps
    assert all(isinstance(a, str) for a in plan.argv)
    for bad in ("", "-x", "--yes", "a b", "x;rm", 7, None, "../x"):
        try:
            catalog.load_plan(e, bad, {})
        except ValueError:
            continue
        raise AssertionError(f"identifier {bad!r} accepted")
    for bad in ("-x", "a b", "x;rm", 7):
        try:
            catalog.load_plan(e, ident, catalog.LMS_CAPS, bad)
        except ValueError:
            continue
        raise AssertionError(f"target {bad!r} accepted")


def t_04b_an_unpinned_candidate_field_emits_no_flag():
    v = _vision_candidate()
    plan = catalog.load_plan(v, "box-" + VISION_KEY, {})
    assert plan.argv == ["load", VISION_KEY, "--identifier", "box-" + VISION_KEY,
                         "--context-length", "8192", "--yes"], plan.argv
    assert plan.config is None
    # Flash attention is never written (G1 iii): with no K/V pin there is still no document.
    v["load"]["flash_attention"] = True
    assert catalog.load_plan(v, "box-" + VISION_KEY, {}).config is None


def t_05_identifier_for_sanitises_the_hostname():
    e = _chat()
    assert catalog.identifier_for(e, "WorkBox7") == "workbox7-" + CHAT_KEY
    for host in ("Alex's MacBook Pro", "Ünïcødé Bøx", "box.example.com", "  ", "", "!!!",
                 "日本語のホスト", "x" * 300, "-leading-dash-", "UPPER_case"):
        ident = catalog.identifier_for(e, host)
        assert ident == catalog.identifier_for(e, host), host          # deterministic
        assert ident.endswith("-" + CHAT_KEY), (host, ident)
        slug = ident[:-len("-" + CHAT_KEY)]
        assert slug and len(slug) <= catalog.HOST_SLUG_MAX, (host, slug)
        assert FR1_NAME.fullmatch(slug) and re.fullmatch(r"[a-z0-9-]+", slug), (host, slug)
        assert model_select.backends.name_problem(model_select.slugify(ident)) == ""
        catalog.load_plan(e, ident, {})                                  # a valid identifier


# ---- T-06, T-07, EC-09: verdicts over facts ------------------------------------------------
def t_06_fit_verdicts():
    e = _chat()
    assert catalog.fit(e, _machine())[0] == "fits"
    assert catalog.fit(e, _machine(vram=12288))[0] == "too little VRAM"
    mac = _machine(vram=None, os_name="darwin", kind="metal", unified=32768)
    assert catalog.fit(e, mac)[0] == "untested here"
    assert catalog.fit(e, _machine(os_name="windows"))[0] == "untested here"
    assert catalog.fit(e, _machine(version="2.25.2"))[0] == "runtime too old"
    for nothing in (None, {}):
        assert catalog.fit(e, nothing)[0] == "unknown"
    assert catalog.fit(e, _machine(vram=None))[0] == "unknown"
    assert catalog.fit(e, _machine(kind="unknown"))[0] == "unknown"
    no_runtime = _machine()
    no_runtime["runtime"] = None
    assert catalog.fit(e, no_runtime)[0] == "unknown"
    assert catalog.fit(e, _machine(version="2.31.10"))[0] == "fits"     # numeric, not text
    # Every refusal names its reason and the fix (NFR-6).
    verdict, reason = catalog.fit(e, _machine(version="2.25.2"))
    assert "2.25.2" in reason and "2.31.2" in reason, reason
    verdict, reason = catalog.fit(e, _machine(vram=12288))
    assert "12288" in reason and "16000" in reason, reason
    # A candidate with no pass record is untested everywhere.
    assert catalog.fit(_vision_candidate(), _machine())[0] == "untested here"
    # feature_model_profiles T-3/T-4: the approved vision entry fits both machines that passed
    # (D-7: their accelerator kind, cuda), whatever their GPU memory (D-8: it needs none).
    v = _vision()
    laptop = _machine(vram=16303, version="2.79.0")
    assert catalog.fit(v, laptop) == ("fits", ""), catalog.fit(v, laptop)
    assert catalog.fit(v, _machine(vram=16311))[0] == "fits"
    assert catalog.fit(v, _machine(vram=2048))[0] == "fits"
    assert catalog.fit(v, _machine(vram=None))[0] == "fits"
    assert catalog.fit(v, _machine(version="2.25.2"))[0] == "runtime too old"
    assert catalog.fit(v, _machine(vram=None, os_name="darwin", kind="metal",
                                   unified=32768))[0] == "untested here"


def t_t4_min_vram_zero_is_valid_and_needs_no_gpu_memory():
    """feature_model_profiles T-4 (FR-3, D-8): requires.min_vram_mib accepts 0 (a CPU-placed
    entry); negative and non-integer values are still refused; null stays candidate-only."""
    with open(SHIPPED) as f:
        good = json.load(f)
    for value, ok in ((0, True), (1, True), (-1, False), (1.5, False), (True, False),
                      ("0", False)):
        doc = copy.deepcopy(good)
        doc["entries"][0]["requires"]["min_vram_mib"] = value
        problems = catalog.validate_doc(doc)
        assert (problems == []) is ok, (value, problems)
        if not ok:
            assert any("requires.min_vram_mib" in p for p in problems), (value, problems)
    doc = copy.deepcopy(good)
    doc["entries"][0]["requires"]["min_vram_mib"] = None           # an approved entry: refused
    assert any("requires.min_vram_mib" in p for p in catalog.validate_doc(doc))
    # fit() with need 0 is FITS on a machine whose GPU memory is unknown (never read).
    e = copy.deepcopy(_chat())
    e["requires"]["min_vram_mib"] = 0
    assert catalog.fit(e, _machine(vram=None)) == ("fits", "")
    e["requires"]["min_vram_mib"] = 16000
    assert catalog.fit(e, _machine(vram=None))[0] == "unknown"     # unchanged for a real need


def _server_ps():
    """The home server's RAW `lms ps --json` rows (its own srv- instance of the chat model)."""
    return copy.deepcopy(_fixture("lmstudio_ps_ls_server.json")["ps"])


def _ids(ident, entry_id=CHAT_ID):
    """state_of()'s identity fact: the identifier `_catalog_identity()` would give."""
    return {entry_id: ident}


def t_07_state_of_and_matches_over_the_server_fixtures():
    """T-07 (changed, identity centralization): the identifier is given (as _catalog_identity()
    names it) and residency comes from RAW `lms ps --json` rows; matches() keeps discovery rows
    for the FR-14 badge."""
    e, rows, v1, ps = _chat(), _server_rows(), _server_v1(), _server_ps()
    by_model = {r["model"]: r for r in rows}
    assert catalog.matches(e, by_model[LOCAL_IDENT])
    bare = by_model[CHAT_KEY]
    assert bare["location"] == "unknown" and not catalog.matches(e, bare)   # not ours
    with tempfile.TemporaryDirectory() as models:
        facts = {"ps_rows": ps, "identifiers": _ids(LOCAL_IDENT), "v1_models": v1,
                 "models_dir": models, "hash_cache": {}}
        assert catalog.state_of(e, facts)["state"] == "not downloaded"
        path = _sparse(models, CHAT_FILE, CHAT_SIZE)
        assert catalog.state_of(e, facts)["state"] == "downloaded, not verified"
        facts["hash_cache"] = _cache_for(path, CHAT_SHA)
        got = catalog.state_of(e, facts)
        assert got["state"] == "loaded as pinned", got
        assert got["identifier"] == LOCAL_IDENT and got["diff"] == {}, got
        assert got["kv_note"] == catalog.KV_NOTE, got
        assert catalog.state_of(e, dict(facts, listed=[LOCAL_IDENT]))["state"] == "in your list"
        # Another slug's identifier: the srv- instance is someone else's, never "in your list".
        other = dict(facts, identifiers=_ids("workbox7-" + CHAT_KEY), listed=[LOCAL_IDENT])
        got = catalog.state_of(e, other)
        assert got["state"] == "verified", got
        assert got["other_instance"]["identifier"] == LOCAL_IDENT, got
        # A local bare-key row: verified + other_instance naming the bare key (not ours).
        bare_row = dict(ps[0], identifier=CHAT_KEY)
        got = catalog.state_of(e, dict(facts, ps_rows=[bare_row]))
        assert got["state"] == "verified" and got["other_instance"]["identifier"] == CHAT_KEY
        # lms ps failed: the file state stands, residency unknown, no loaded verdict.
        got = catalog.state_of(e, dict(facts, ps_rows=None))
        assert got["state"] == "verified" and got["residency"] == "unknown", got
        assert got["other_instance"] is None, got
        # /api/v1 reports parallel 2 for our instance: loaded differently, field by field.
        changed = copy.deepcopy(v1)
        for m in changed:
            for inst in m.get("loaded_instances") or ():
                if inst["id"] == LOCAL_IDENT:
                    inst["config"]["parallel"] = 2
        got = catalog.state_of(e, dict(facts, v1_models=changed))
        assert got["state"] == "loaded differently", got
        assert got["diff"] == {"parallel": {"pinned": 1, "loaded": 2}}, got
        # /api/v1 does not list our instance: nothing proves the config.
        got = catalog.state_of(e, dict(facts, v1_models=[]))
        assert got["state"] == "loaded differently" and "config" in got["diff"], got
        # A stale cache row (the file changed since) is not trusted.
        os.utime(path, ns=(1, 1))
        assert catalog.state_of(e, facts)["state"] == "downloaded, not verified"
        # A cache row without a hash is not trusted either (never a false "mismatch").
        facts["hash_cache"] = {path: {k: v for k, v in _cache_for(path, CHAT_SHA)[path].items()
                                      if k != "sha256"}}
        assert catalog.state_of(e, facts)["state"] == "downloaded, not verified"
        # A cached hash that differs from the pin.
        facts["hash_cache"] = _cache_for(path, "0" * 64)
        got = catalog.state_of(e, facts)
        assert got["state"] == "hash mismatch" and path in got["files"][0]["path"], got
        # A file of a different size is `wrong size` without hashing (D-C21, spike G6: LM
        # Studio renames a finished download, so a wrong-size final file is interference).
        sparse_file.make(path, CHAT_SIZE - 1)
        facts["hash_cache"] = {}
        got = catalog.state_of(e, facts)
        assert got["state"] == catalog.WRONG_SIZE == "wrong size", got
        assert got["files"][0]["size"] == CHAT_SIZE - 1, got["files"]
        assert got["files"][0]["pinned"] == CHAT_SIZE, got["files"]
        assert os.path.exists(path)                                    # nothing deleted
        # (spike G6) a downloading_<name>.part with no final file: not downloaded + the note.
        os.unlink(path)
        part = catalog.partial_path(models, e["files"][0])
        assert part == os.path.join(os.path.dirname(path),
                                    "downloading_" + os.path.basename(path) + ".part")
        with open(part, "wb") as f:
            f.truncate(4096)
        got = catalog.state_of(e, facts)
        assert got["state"] == catalog.NOT_DOWNLOADED and got["files"][0]["partial"] == 4096, got
    # The vision entry on the server's fixtures: no file here, not loaded.
    with tempfile.TemporaryDirectory() as models:
        facts = {"ps_rows": ps, "v1_models": v1, "models_dir": models, "hash_cache": {}}
        assert catalog.state_of(_vision(), facts)["state"] == "not downloaded"


# ---- T-08, T-09, T-28: drift and the installer's view --------------------------------------
def t_08_fast_method_matches_model_selects_rule():
    for e in _shipped().values():
        assert e["fast_method"]["local"] == \
            model_select.default_fast_method(e["model_key"], "local"), e["id"]
        assert e["fast_method"]["lm_link"] == \
            model_select.default_fast_method(e["model_key"], "link:x"), e["id"]


def _system_python(args, **kw):
    env = {"PATH": "/usr/bin:/bin", "HOME": kw.pop("home"), "LC_ALL": "C.UTF-8"}
    return subprocess.run(["/usr/bin/python3", *args], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=30, **kw)


def t_09_installer_pins_on_system_python():
    with tempfile.TemporaryDirectory() as home:
        r = _system_python(["-m", "igorlm.catalog", "installer-pins"], home=home)
    assert r.returncode == 0, r.stderr
    pins = dict(line.split("=", 1) for line in r.stdout.splitlines())
    assert pins["CHAT_MODEL"] == CHAT_KEY
    assert pins["CHAT_GET"] == "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF@iq3_xxs"
    assert pins["CHAT_CTX"] == "172032" and pins["CHAT_PARALLEL"] == "1"
    assert (pins["CHAT_FILE_1"], pins["CHAT_SIZE_1"], pins["CHAT_SHA256_1"]) == \
        (CHAT_FILE, str(CHAT_SIZE), CHAT_SHA)
    assert pins["VISION_MODEL"] == VISION_KEY
    assert pins["VISION_GET"] == \
        "https://huggingface.co/lmstudio-community/Qwen3-VL-4B-Instruct-GGUF@q4_k_m"
    assert pins["VISION_CTX"] == "8192"
    # feature_model_profiles T-5: the approved entry pins parallel 1, so VISION_PARALLEL appears.
    assert pins["VISION_PARALLEL"] == "1"
    for i, (path, size, sha) in enumerate(VISION_FILES, 1):
        assert (pins[f"VISION_FILE_{i}"], pins[f"VISION_SIZE_{i}"], pins[f"VISION_SHA256_{i}"]) \
            == (path, str(size), sha)
    vision_keys = {k for k in pins if k.startswith("VISION_")}
    assert vision_keys == {"VISION_MODEL", "VISION_GET", "VISION_CTX", "VISION_PARALLEL"} | {
        f"VISION_{kind}_{i}" for kind in ("FILE", "SIZE", "SHA256")
        for i in range(1, len(VISION_FILES) + 1)}, vision_keys
    # The same values the installer keeps as its no-card defaults (feature_vram_tiers FR-15:
    # the pick for a read card comes from installer-pins --card): what it holds before it
    # reads any card, with none of the variables that override them set.
    from igorlm import installer
    names = ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_GET", "IGORLM_VISION_GET", "IGORLM_VISION_MODEL")
    saved = {name: os.environ.pop(name, None) for name in names}
    try:
        defaults = installer.Installer(ROOT)
    finally:
        os.environ.update({name: value for name, value in saved.items() if value is not None})
    assert defaults.chat_get == pins["CHAT_GET"], defaults.chat_get
    assert defaults.chat_model == pins["CHAT_MODEL"], defaults.chat_model
    assert defaults.vision_get == pins["VISION_GET"], defaults.vision_get
    assert defaults.vision_model == pins["VISION_MODEL"], defaults.vision_model


def t_09b_cli_check_list_and_a_bad_catalog():
    with tempfile.TemporaryDirectory() as home:
        r = _system_python(["-m", "igorlm.catalog", "check"], home=home)
        assert r.returncode == 0 and "0 problems" in r.stdout, (r.stdout, r.stderr)
        r = _system_python(["-m", "igorlm.catalog", "list"], home=home)
        # feature_model_profiles T-3: both models are approved. The candidates listed are the
        # 64K entry of the approved chat file (feature_igorlm_bench OD-C4 (a)) and the tier
        # campaigns' (feature_vram_tiers Tasks 3.1, 4.1, 4.2), of which 12B is approved (3.3).
        assert r.returncode == 0 and CHAT_ID in r.stdout and VISION_ID in r.stdout, r.stdout
        assert [line.split()[:2] for line in r.stdout.splitlines()] == \
            [[CHAT_ID, "approved"], [CTX_ID, "candidate"],
             *([c, TIER_STATUS[c]] for c in TIER_ENTRIES), [VISION_ID, "approved"]], r.stdout
        bad = _write(os.path.join(home, "bad.json"), "{")
        env = {"PATH": "/usr/bin:/bin", "HOME": home, "IGORLM_CATALOG_FILE": bad}
        for cmd in ("check", "installer-pins"):
            r = subprocess.run(["/usr/bin/python3", "-m", "igorlm.catalog", cmd], cwd=ROOT,
                               env=env, capture_output=True, text=True, timeout=30)
            assert r.returncode != 0 and bad in r.stderr and r.stdout == "", (cmd, r)
        r = _system_python(["-m", "igorlm.catalog", "nonsense"], home=home)
        assert r.returncode == 2, r


def t_28_stdlib_import_on_system_python():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "import igorlm.catalog, igorlm.lmstudio_locate, igorlm.lmstudio; "
            "bad = [m for m in ('starlette', 'anyio', 'mcp', 'uvicorn', 'httpx') "
            "if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)")
    with tempfile.TemporaryDirectory() as home:
        r = _system_python(["-I", "-c", code, ROOT], home=home)
    assert r.returncode == 0, (r.stdout, r.stderr)


# ---- T-18, T-19, Task 1.4: LM Studio facts --------------------------------------------------
def _lmstudio_tree(base, cli=True, kind="llmster", system="Linux"):
    """A temp user home with an LM Studio home: bin/lms (never run; `system`'s name for it,
    lms.exe on Windows), a location file naming an existing program (never run), a
    downloadsFolder with a space, and the runtime prefs."""
    user = os.path.join(base, "home")
    lms_home = os.path.join(user, ".lmstudio")
    if cli:
        lms = _write(os.path.join(lms_home, "bin", lmstudio_locate.RULES[system].cli), "")
        os.chmod(lms, 0o755)
    app = _write(os.path.join(base, "opt", "LM Studio", "program"), "")
    name = "llmster-install-location.json" if kind == "llmster" else "app-install-location.json"
    _write(os.path.join(lms_home, ".internal", name), {"path": app, "argv": [app]})
    downloads = os.path.join(base, "My Models")
    os.makedirs(downloads)
    _write(os.path.join(lms_home, "settings.json"), {"downloadsFolder": downloads})
    _write(os.path.join(lms_home, ".internal", "backend-preferences-v1.json"), BACKEND_PREFS)
    empty_bin = os.path.join(base, "emptybin")
    os.makedirs(empty_bin)
    return {"user": user, "lms_home": lms_home, "app": app, "downloads": downloads,
            "env": {"HOME": user, "PATH": empty_bin}}


def t_18_lmstudio_facts_compose_the_locator_contract():
    with tempfile.TemporaryDirectory() as d:
        tree = _lmstudio_tree(d)
        env, user = tree["env"], tree["user"]
        facts = catalog.lmstudio_facts(lmstudio_locate, lmstudio.runtime_selected, env=env,
                                       system="Linux", home=user)
        where = lmstudio_locate.locate_lmstudio(env=env, system="Linux", home=user)
        installs = lmstudio_locate.lmstudio_installs(where["home"], system="Linux")
        assert facts["supported"] is True
        assert (facts["lms"], facts["home"], facts["api"]) == \
            (where["lms"], where["home"], where["api"])
        assert facts["lms"] == os.path.join(tree["lms_home"], "bin", "lms")
        assert facts["home"] == tree["lms_home"]
        assert facts["api"] == "http://127.0.0.1:1234/v1"
        assert (facts["kind"], facts["app"]) == (installs[0]["kind"], installs[0]["path"])
        assert (facts["kind"], facts["app"]) == ("llmster", tree["app"])
        assert facts["models_dir"] == lmstudio_locate.models_dir(where["home"]) \
            == tree["downloads"]
        assert facts["running"] is False                  # the temp program is not running
        assert facts["runtime"] == {"name": "llama.cpp-linux-x86_64-nvidia-cuda12-avx2",
                                    "version": "2.31.2"}
        assert facts["guidance"] is None
    with tempfile.TemporaryDirectory() as d:          # GUI-only: a home, no CLI yet
        tree = _lmstudio_tree(d, cli=False, kind="desktop-app")
        facts = catalog.lmstudio_facts(lmstudio_locate, lmstudio.runtime_selected,
                                       env=tree["env"], system="Linux", home=tree["user"])
        assert facts["lms"] is None and facts["home"] == tree["lms_home"]
        assert (facts["kind"], facts["app"]) == ("desktop-app", tree["app"])
        assert facts["guidance"] == catalog.install_guidance("Linux")
    with tempfile.TemporaryDirectory() as d:          # nothing installed at all
        user = os.path.join(d, "home")
        os.makedirs(user)
        env = {"HOME": user, "PATH": d}
        facts = catalog.lmstudio_facts(lmstudio_locate, lmstudio.runtime_selected, env=env,
                                       system="Linux", home=user)
        assert facts["lms"] is None and facts["kind"] is None and facts["app"] is None
        assert facts["runtime"] is None and facts["guidance"]
        for system in ("Darwin", "FreeBSD"):          # not covered yet: a clear refusal
            facts = catalog.lmstudio_facts(lmstudio_locate, lmstudio.runtime_selected, env=env,
                                           system=system, home=user)
            assert facts["supported"] is False, facts
            assert system in facts["reason"] and "not supported" in facts["reason"], facts
            assert facts["guidance"] == catalog.install_guidance(system), facts
        # Windows with nothing installed: supported, nothing found, Windows' own guidance.
        facts = catalog.lmstudio_facts(lmstudio_locate, lmstudio.runtime_selected, env=env,
                                       system="Windows", home=user)
        assert facts["supported"] is True and facts["lms"] is None, facts
        assert facts["installs"] == [] and facts["running"] is False, facts
        assert facts["guidance"] == catalog.install_guidance("Windows"), facts
    with tempfile.TemporaryDirectory() as d:          # Windows' rules: the CLI is lms.exe
        tree = _lmstudio_tree(d, kind="desktop-app", system="Windows")
        facts = catalog.lmstudio_facts(lmstudio_locate, lmstudio.runtime_selected,
                                       env=tree["env"], system="Windows", home=tree["user"])
        assert facts["supported"] is True and facts["guidance"] is None, facts
        assert facts["lms"] == os.path.join(tree["lms_home"], "bin", "lms.exe"), facts
        assert (facts["home"], facts["models_dir"]) == (tree["lms_home"], tree["downloads"])
        assert (facts["kind"], facts["app"]) == ("desktop-app", tree["app"]), facts
        assert facts["running"] is False and facts["runtime"]["version"] == "2.31.2", facts
        # The same tree read by Linux' rules has no CLI: lms.exe is not Linux's lms.
        linux = catalog.lmstudio_facts(lmstudio_locate, lmstudio.runtime_selected,
                                       env=tree["env"], system="Linux", home=tree["user"])
        assert linux["lms"] is None and linux["home"] == tree["lms_home"], linux


def t_19_runtime_selected_reads_lmstudios_preferences():
    with tempfile.TemporaryDirectory() as home:
        assert lmstudio.runtime_selected(home) is None                   # no file
        prefs = os.path.join(home, ".internal", "backend-preferences-v1.json")
        _write(prefs, BACKEND_PREFS)
        assert lmstudio.runtime_selected(home) == \
            ("llama.cpp-linux-x86_64-nvidia-cuda12-avx2", "2.31.2")
        _write(prefs, [{"model_format": "safetensors", "name": "mlx-llm", "version": "0.1"}]
               + BACKEND_PREFS)
        assert lmstudio.runtime_selected(home)[1] == "2.31.2"
        assert lmstudio.runtime_selected(home, "safetensors") == ("mlx-llm", "0.1")
        for corrupt in ("[", "{}", "[1]", '[{"model_format": "gguf", "name": 3}]', "null"):
            _write(prefs, corrupt)
            assert lmstudio.runtime_selected(home) is None, corrupt


def t_task14_linux_guidance_is_text_never_run():
    g = catalog.install_guidance("Linux")
    assert g["supported"] is True
    text = json.dumps(g)
    assert "https://lmstudio.ai" in text
    assert "curl -fsSL https://lmstudio.ai/install.sh | bash" in text
    assert "~/.lmstudio/bin/lms bootstrap" in text
    assert "at least once" in text
    for system in ("Darwin", "FreeBSD"):
        other = catalog.install_guidance(system)
        assert other["supported"] is False and system in other["text"], other
        assert "Linux and Windows" in other["text"], other


def t_task14_windows_guidance_is_text_never_run():
    """Windows' own lines (checked on a Windows machine, see catalog._WINDOWS_GUIDANCE): the
    same keys as Linux's, so every reader of the guidance is the same on both, and no Linux
    command in it."""
    g = catalog.install_guidance("Windows")
    linux = catalog.install_guidance("Linux")
    assert g["supported"] is True and g["system"] == "Windows" and set(g) == set(linux), g
    assert g["bootstrap"] == "cmd /c %USERPROFILE%/.lmstudio/bin/lms.exe bootstrap", g
    assert g["headless"] == "irm https://lmstudio.ai/install.ps1 | iex", g
    for line in (g["download_page"], g["headless"], g["bootstrap"], g["note"]):
        assert line in g["text"], (line, g["text"])
    assert "https://lmstudio.ai" in g["text"] and "at least once" in g["text"], g
    assert "curl" not in g["text"] and "~/" not in g["text"] and "bash" not in g["text"], g


# ---- T-S21 (feature_lmstudio_setup_assistant Task 1.1): the shared view-only reason ----------
VIEW_ONLY_TEXT = ("LM Studio is managed outside IgorLM on this host: no engine IgorLM uses is "
                  "on this machine's loopback address, so the catalog is view-only here; install "
                  "and load models in LM Studio itself")


def t_s21_view_only_reason_is_the_gates_first_clause():
    assert catalog.view_only_reason(True) is None
    assert catalog.view_only_reason(False) == VIEW_ONLY_TEXT
    api = "http://172.17.0.1:1234"
    assert catalog.catalog_actions_allowed(False, True, api) == (False, VIEW_ONLY_TEXT)
    assert catalog.catalog_actions_allowed(False, False, api) == (False, VIEW_ONLY_TEXT)
    assert catalog.catalog_actions_allowed(False, False) == (False, VIEW_ONLY_TEXT)
    assert catalog.catalog_actions_allowed(True, True, api) == (True, "")
    assert catalog.catalog_actions_allowed(True, False, api) == (
        False, "LM Studio's API is not answering at http://172.17.0.1:1234: start LM Studio, "
               "then reload this page")
    assert catalog.catalog_actions_allowed(True, False) == (
        False, "LM Studio's API is not answering: start LM Studio, then reload this page")


def t_s21_approved_chat_is_the_installers_chat_entry():
    entries, problems = catalog.load()
    assert problems == []
    assert catalog.approved_chat(entries)["id"] == CHAT_ID
    assert catalog.approved_chat([e for e in entries if e["status"] != "approved"]) is None
    assert catalog.approved_chat([]) is None


# ---- bug_vision_two_variants (2026-11-18): an entry's key with several local variants -------
TV_Q4 = f"{VISION_KEY}@q4_k_m"
TV_Q8 = f"{VISION_KEY}@q8_0"


def _two_variant_rows():
    """Discovery over two local variants' `lms ls` rows and a JIT-loaded variant's `lms ps`
    instance (each fixture's "_source" describes it; both are synthetic)."""
    ls = _fixture("lms_ls_vision_two_variants.json")["rows"]
    ps = _fixture("lms_ps_vision_jit_variant.json")["rows"]
    return model_select.merge_discovery("http://127.0.0.1:1234", True,
                                        (ps, ls, None, None))["rows"]


def t_rt11_variant_rows_match_the_pinned_variant_only():
    """RT-11 (blast radius #13, #14, FR-8): the pinned Q4_K_M variant is the entry's; the
    Q8_0 variant of the same key is a catalog model, not verified; the peer's bare-key row is
    never this host's."""
    e, rows = _vision(), _two_variant_rows()
    by_model = {r["model"]: r for r in rows}
    q4, q8, peer = by_model[TV_Q4], by_model[TV_Q8], by_model[VISION_KEY]
    assert q4["location"] == "local" and q4["loaded"], q4
    assert catalog.matches(e, q4) and not catalog.matches(e, q8)
    assert not catalog.matches(e, peer), peer
    index = [(e, True)]
    assert catalog.badge(q4, None, index) == {"badge": catalog.BADGE_APPROVED, "entry": e["id"]}
    assert catalog.badge(q8, None, index) == {"badge": catalog.BADGE_UNVERIFIED,
                                              "entry": e["id"]}
    assert catalog.badge(peer, None, index)["badge"] == catalog.BADGE_UNVERIFIED
    assert catalog.badge({"model_key": "qwen3-vl-4b-instruct-abliterated@q4_k_m",
                          "location": "local"}, None, index)["badge"] == catalog.BADGE_NONE
    # The residency of the entry's model is instance_view()'s, over the RAW `lms ps` rows: the
    # pinned variant's JIT instance is a local instance of the entry's model under another
    # identifier, never the catalog identifier itself.
    ps = _fixture("lms_ps_vision_jit_variant.json")["rows"]
    view = catalog.instance_view(e, "box-" + VISION_KEY, ps)
    assert view["status"] == "absent" and view["other_local"] == [TV_Q4], view
    with tempfile.TemporaryDirectory() as models:
        got = catalog.state_of(e, {"ps_rows": ps, "identifiers": _ids("box-" + VISION_KEY,
                                                                      e["id"]),
                                   "v1_models": [], "models_dir": models, "hash_cache": {}})
    assert got["identifier"] == "box-" + VISION_KEY, got


def t_rt12_v1_records_follow_the_pinned_variant():
    """RT-12 (blast radius #15, EC-14): over the RECORDED /api/v1/models, a `key@quant`
    record is the entry's only at the pinned quant; a hub key resolves through its
    selected_variant / variants; a bare record without variants is the key's, as before."""
    v1 = _server_v1()
    keys = [m["key"] for m in catalog._v1_records(
        {"model_key": "qwen3.8-27b", "source": {"quantization": "IQ3_XXS"}}, v1)]
    assert keys == ["qwen3.8-27b@iq3_xxs"], keys
    keys = [m["key"] for m in catalog._v1_records(
        {"model_key": "qwen/qwen3.8-27b", "source": {"quantization": "Q4_K_M"}}, v1)]
    assert keys == ["qwen/qwen3.8-27b"], keys
    assert catalog._v1_records(
        {"model_key": "qwen/qwen3.8-27b", "source": {"quantization": "Q8_0"}}, v1) == []
    keys = [m["key"] for m in catalog._v1_records(_chat(), v1)]
    assert keys == [CHAT_KEY, CHAT_KEY], keys                         # unchanged
    keys = [m["key"] for m in catalog._v1_records(
        {"model_key": "gemma-4-26b-a4b-it-qat", "source": {"quantization": "Q4_K_XL"}}, v1)]
    assert keys == ["gemma-4-26b-a4b-it-qat@q4_k_xl"], keys          # EC-11
    # The instance config is found under a `key@quant` record (no false "loaded differently").
    rec = copy.deepcopy(next(m for m in v1 if m["key"] == "qwen3.8-27b@iq3_xxs"))
    rec["loaded_instances"] = [{"id": "qwen3.8-27b@iq3_xxs", "config": {"parallel": 1}}]
    entry = {"model_key": "qwen3.8-27b", "source": {"quantization": "IQ3_XXS"}}
    assert catalog._v1_config(entry, "qwen3.8-27b@iq3_xxs", [rec]) == {"parallel": 1}


# ---- slice 3b: the instance view, the verdicts, the refusals (Tasks 3.3, 3.4, 3.6) ----------
LAPTOP_ROW = _fixture("lms_ps_row_vision.json")["row"]
PEER = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
OTHER_FILE = "unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q8_0.gguf"
MINE = "workbox7-" + CHAT_KEY                     # this host's catalog identifier in these tests


def ps(identifier, model_key=CHAT_KEY, path=CHAT_FILE, device=None, status="idle"):
    """The `lms ps --json` row of tests/fixtures/lms_ps_row_vision.json with only identifier,
    modelKey, path and deviceIdentifier (and status) edited (T-33's rule)."""
    row = copy.deepcopy(LAPTOP_ROW)
    row.update(identifier=identifier, modelKey=model_key, deviceIdentifier=device,
               status=status, path=(f"{PEER}:{path}" if device and path else path))
    return row


def ls_row(model_key=CHAT_KEY, path=CHAT_FILE, device=None):
    row = {k: v for k, v in copy.deepcopy(LAPTOP_ROW).items()
           if k not in ("identifier", "status", "contextLength", "parallel", "queued", "ttlMs")}
    row.update(modelKey=model_key, path=path, deviceIdentifier=device)
    return row


def _v1_for(ident, **config):
    """An /api/v1/models record listing `ident` with the chat pins (overridden by `config`)."""
    pins = {"context_length": 172032, "parallel": 1, "flash_attention": True,
            "offload_kv_cache_to_gpu": True}
    pins.update(config)
    return [{"key": CHAT_KEY, "loaded_instances": [{"id": ident, "config": pins}]}]


def _verified(models):
    path = _sparse(models, CHAT_FILE, CHAT_SIZE)
    return _cache_for(path, CHAT_SHA)


def _facts(models, rows, ident=MINE, **over):
    facts = {"ps_rows": rows, "identifiers": _ids(ident), "v1_models": _v1_for(ident),
             "models_dir": models, "hash_cache": _verified(models)}
    facts.update(over)
    return facts


def t_rt5_one_local_row_rule_for_the_catalog_and_the_bench_probe():
    """bug_bench_profile_probe_identity RT-5: catalog.instance_view() and
    bench_probe.instance_path() agree on this machine's row for every identifier of the
    captured `ps` rows, a peer copy listed first included: both go through
    catalog.local_row()."""
    from igorlm import bench_probe
    e = _chat()
    rows = _server_ps()
    peer_same = dict(rows[0], deviceIdentifier=PEER, path=f"{PEER}:{rows[0]['path']}")
    rows = [peer_same, ps("peerbox-" + CHAT_KEY, device=PEER)] + rows
    idents = {r["identifier"] for r in rows} | {MINE}
    for ident in sorted(idents):
        row = catalog.local_row(rows, ident)
        view = catalog.instance_view(e, ident, rows)
        assert (view["row"] if view["status"] == "local" else None) is row, (ident, view)
        assert bench_probe.instance_path(rows, ident) == (row or {}).get("path"), ident
        assert row is None or not row.get("deviceIdentifier"), (ident, row)
    assert catalog.local_row(rows, LOCAL_IDENT)["path"] == CHAT_FILE
    assert catalog.local_row(rows, "peerbox-" + CHAT_KEY) is None, "a peer row is never local"
    assert catalog.local_row([], MINE) is None and catalog.local_row(["junk"], MINE) is None


def t_43_instance_view_truth_table():
    e = _chat()
    v = catalog.instance_view(e, MINE, None)
    assert v["status"] == "unknown" and v["key_on_peer"] is None and v["row"] is None, v
    v = catalog.instance_view(e, MINE, [])
    assert v == {"status": "absent", "row": None, "other_local": [], "key_on_peer": False}, v
    mine = ps(MINE)
    v = catalog.instance_view(e, MINE, [mine])
    assert v["status"] == "local" and v["row"] is mine, v
    v = catalog.instance_view(e, MINE, [ps(MINE, device=PEER)])
    assert v["status"] == f"peer:{PEER}" and v["key_on_peer"] is True, v
    v = catalog.instance_view(e, MINE, [ps(MINE, device=PEER), mine])
    assert v["status"] == "local" and v["row"] is mine, v                 # local wins
    for status in ("idle", "loading"):
        v = catalog.instance_view(e, MINE, [ps(CHAT_KEY, status=status)])
        assert v["status"] == "absent" and v["other_local"] == [CHAT_KEY], v
    v = catalog.instance_view(e, MINE, [ps("peer-own-" + CHAT_KEY, device=PEER)])
    assert v["status"] == "absent" and v["key_on_peer"] is True and v["other_local"] == [], v
    discovery_shaped = {"model": MINE, "model_key": CHAT_KEY, "location": "local",
                        "loaded": True}
    assert catalog.instance_view(e, MINE, [discovery_shaped])["status"] == "absent"
    # Two variants on disk: LM Studio names the row key@quant (V-1); only the pinned quant.
    v = catalog.instance_view(e, MINE, [ps("x1", model_key=CHAT_KEY + "@iq3_xxs"),
                                        ps("x2", model_key=CHAT_KEY + "@q8_0")])
    assert v["other_local"] == ["x1"], v


def t_33_state_of_over_the_captured_laptop_row():
    e = _chat()
    with tempfile.TemporaryDirectory() as models:
        got = catalog.state_of(e, _facts(models, [ps(MINE)]))
        assert got["state"] == "loaded as pinned" and got["kv_note"] == catalog.KV_NOTE, got
        got = catalog.state_of(e, _facts(models, [ps(MINE)], listed=[MINE]))
        assert got["state"] == "in your list" and got["kv_note"] == catalog.KV_NOTE, got
        assert got["file_instances"] == [MINE], got
        # EC-20: another file loaded under our identifier.
        got = catalog.state_of(e, _facts(models, [ps(MINE, path=OTHER_FILE)], listed=[MINE]))
        assert got["state"] == "loaded differently", got
        assert got["diff"]["file"] == {"pinned": CHAT_FILE, "loaded": OTHER_FILE}, got
        assert got["file_instances"] == [], got
        got = catalog.state_of(e, _facts(models, [ps(MINE, path=None)]))
        assert got["state"] == "loaded differently" and got["diff"]["file"]["loaded"] is None
        # EC-08: our identifier on an LM Link device and not here.
        got = catalog.state_of(e, _facts(models, [ps(MINE, device=PEER)]))
        assert got["state"] == "loaded differently", got
        assert got["diff"]["device"] == {"pinned": "this machine", "loaded": PEER}, got
        # A peer's own instance of the key, under its own identifier: ignored.
        got = catalog.state_of(e, _facts(models, [ps("peer-" + CHAT_KEY, device=PEER)]))
        assert got["state"] == "verified" and got["other_instance"] is None, got
        # The bare key loaded and listed via the migrated `local` entry: never in your list.
        got = catalog.state_of(e, _facts(models, [ps(CHAT_KEY)], listed=[CHAT_KEY]))
        assert got["state"] == "verified" and got["listed"] is False, got
        assert got["other_instance"]["identifier"] == CHAT_KEY, got
        # D-C22: the bare key loaded from the verified file is a file instance.
        assert got["file_instances"] == [CHAT_KEY], got
        assert got["other_instance"]["same_file"] is True, got
        got = catalog.state_of(e, _facts(models, [ps(CHAT_KEY, path=OTHER_FILE)]))
        assert got["file_instances"] == [] and got["other_instance"]["same_file"] is False
        # Both loaded: judged on the catalog identifier, whatever the hostname's sort order.
        for host_ident in ("aaa-" + CHAT_KEY, "zzz-" + CHAT_KEY):
            rows = [ps(CHAT_KEY, path=OTHER_FILE), ps(host_ident)]
            got = catalog.state_of(e, _facts(models, rows, ident=host_ident,
                                             listed=[host_ident]))
            assert got["state"] == "in your list" and got["identifier"] == host_ident, got
        # Listed, not loaded.
        got = catalog.state_of(e, _facts(models, [], listed=[MINE]))
        assert got["state"] == "verified" and got["listed"] is True, got
        assert got["residency"] == "absent", got
        # lms ps failed: verified with residency unknown, no loaded verdict.
        got = catalog.state_of(e, _facts(models, None, listed=[MINE]))
        assert got["state"] == "verified" and got["residency"] == "unknown", got
        assert got["file_instances"] == [], got
        # Local and on a peer: judged on the local row.
        got = catalog.state_of(e, _facts(models, [ps(MINE, device=PEER), ps(MINE)]))
        assert got["state"] == "loaded as pinned", got
        # A two-variant row is the entry's; another quant is not.
        got = catalog.state_of(e, _facts(models, [ps(MINE, model_key=CHAT_KEY + "@iq3_xxs")]))
        assert got["state"] == "loaded as pinned", got
        got = catalog.state_of(e, _facts(models, [ps("q8", model_key=CHAT_KEY + "@q8_0",
                                                     path=OTHER_FILE)]))
        assert got["state"] == "verified" and got["other_instance"] is None, got
        # A row still loading is not judged on its pins yet, nor counted as loaded (gate L1).
        got = catalog.state_of(e, _facts(models, [ps(MINE, status="loading")], listed=[MINE]))
        assert got["state"] == "verified" and got["residency"] == "local", got
        got = catalog.state_of(e, _facts(models, [ps(CHAT_KEY, status="loading")]))
        assert got["file_instances"] == [], got
        # Without an identity fact (no port wired), nothing is judged loaded.
        got = catalog.state_of(e, dict(_facts(models, [ps(MINE)]), identifiers={}))
        assert got["state"] == "verified" and got["identifier"] is None, got
    # Whole-phase review MEDIUM-2: a failed /api/v1/models read (None) never reads as a
    # loaded-differently verdict: the local instance's settings are unknown.
    with tempfile.TemporaryDirectory() as models:
        got = catalog.state_of(e, _facts(models, [ps(MINE)], listed=[MINE], v1_models=None))
        assert got["state"] == "verified" and got["config_unknown"] is True, got
        assert got["residency"] == "local" and got["diff"] == {}, got
        got = catalog.state_of(e, _facts(models, [ps(MINE)], v1_models=[]))
        assert got["state"] == "loaded differently", "listed nowhere: still a diff"
    # An LM Link row's devicehash: prefix is stripped before the file comparison.
    assert catalog._variants.weights_relpath(ps(MINE, device=PEER)) == CHAT_FILE


def t_48_projector_files_look_only_beside_the_pinned_gguf():
    e = _chat()
    with tempfile.TemporaryDirectory() as models, tempfile.TemporaryDirectory() as away:
        _sparse(models, CHAT_FILE, 16)
        assert catalog.projector_files(e, models) == []
        proj = _sparse(models, os.path.dirname(CHAT_FILE) + "/mmproj-Qwen3.6-35B-A3B-F16.gguf", 8)
        assert catalog.projector_files(e, models) == [proj]
        refusal = catalog.projector_refusal(e, proj)
        assert "mmproj-Qwen3.6-35B-A3B-F16.gguf" in refusal and "does not fit" not in refusal
        assert "Load now" in refusal and len(refusal) < 300, refusal
        os.unlink(proj)
        _sparse(models, "other/Folder/mmproj-model-f16.gguf", 8)
        assert catalog.projector_files(e, models) == []
        # A symlinked GGUF whose target folder holds a projector: only the models folder counts.
        target = _sparse(away, "real/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf", 16)
        _sparse(away, "real/mmproj-x.gguf", 8)
        link = os.path.join(models, *CHAT_FILE.split("/"))
        os.unlink(link)
        os.symlink(target, link)
        assert catalog.projector_files(e, models) == []
        with tempfile.TemporaryDirectory() as m2:
            _sparse(m2, CHAT_FILE, 16)
            facts = {"ps_rows": [], "identifiers": {}, "models_dir": m2, "hash_cache": {}}
            assert catalog.state_of(e, facts)["projector"] is None
            p2 = _sparse(m2, os.path.dirname(CHAT_FILE) + "/mmproj-a.gguf", 8)
            assert catalog.state_of(e, facts)["projector"] == p2
    # The vision entry lists its own projector: that is not a stray one.
    v = _vision()
    with tempfile.TemporaryDirectory() as models:
        for rel, size, _sha in VISION_FILES:
            _sparse(models, rel, 8)
        assert catalog.projector_files(v, models) == []


# ---- bug_mmproj_beside_chat_entry Phase 1: truthful, early projector reporting ---------------
GEMMA_ID = "gemma-4-12b-it-q5km-64k"
GEMMA_PROJ = 209522240                  # mmproj-F32.gguf as LM Studio placed it (laptop, HF listing)
CHAT_PROJ = 1786305248                  # the 172K entry's repo's mmproj-F32.gguf (HF listing)


def _beside(models, entry, name, size):
    """A sparse file `name` of `size` bytes in the folder of `entry`'s pinned GGUF."""
    return _sparse(models, os.path.dirname(entry["files"][0]["path"]) + "/" + name, size)


def rt_01_the_projector_refusal_states_only_what_igorlm_established():
    """RT-01 (FR-2, NFR-1): no fixed "does not fit"; the file, its size and "measured without
    it", with the rule that IgorLM never moves files in LM Studio's folder, under 300 chars."""
    gemma = _shipped()[GEMMA_ID]
    with tempfile.TemporaryDirectory() as models:
        proj = _beside(models, gemma, "mmproj-F32.gguf", GEMMA_PROJ)
        text = catalog.projector_refusal(gemma, proj)
        assert "does not fit" not in text and "65536" not in text, text
        assert "mmproj-F32.gguf" in text and "0.21 GB" in text, text
        assert "unsloth/gemma-4-12b-it-GGUF" in text, text
        assert "measured without it" in text, text
        assert "IgorLM never moves files in LM Studio's folder" in text, text
        assert len(text) < 300, len(text)
        chat_proj = _beside(models, _chat(), "mmproj-F32.gguf", CHAT_PROJ)
        text = catalog.projector_refusal(_chat(), chat_proj)
        assert "1.79 GB" in text and "172032" not in text and len(text) < 300, text
    # A long folder and file name still fit the recovery's 300-char cut.
    v = _vision()
    with tempfile.TemporaryDirectory() as models:
        long = _beside(models, v, "mmproj-Qwen3-VL-4B-Instruct-BF16-extra-long.gguf", 8)
        assert len(catalog.projector_refusal(v, long)) < 300
        part = _beside(models, v, "downloading_mmproj-Qwen3-VL-4B-Instruct-BF16-extra-long.gguf"
                                  ".part", 8)
        assert len(catalog.projector_refusal(v, part)) < 300
        huge = _beside(models, v, "mmproj-" + "x" * 200 + ".gguf", 8)
        assert len(catalog.projector_refusal(v, huge)) < 300, "NFR-1 holds for any name"
        huge = _beside(models, v, "downloading_mmproj-" + "x" * 200 + ".gguf.part", 8)
        assert len(catalog.projector_refusal(v, huge)) < 300, "and for any .part name"


def rt_07_a_projector_still_downloading_is_seen_and_named():
    """RT-07's pure half (EC-1): LM Studio's downloading_mmproj-*.gguf.part beside the pinned
    GGUF is a projector too; the text names the final file, says it is still downloading and
    gives the bytes so far. A declared projector's own .part is not a stray one."""
    gemma = _shipped()[GEMMA_ID]
    with tempfile.TemporaryDirectory() as models:
        _sparse(models, gemma["files"][0]["path"], 16)
        part = _beside(models, gemma, "downloading_mmproj-F32.gguf.part", 100000000)
        assert catalog.projector_files(gemma, models) == [part]
        text = catalog.projector_refusal(gemma, part)
        assert "mmproj-F32.gguf" in text and "downloading_" not in text, text
        assert "still downloading" in text and "0.10 GB so far" in text, text
        assert "measured without it" in text and len(text) < 300, text
        done = _beside(models, gemma, "mmproj-F16.gguf", 8)
        assert catalog.projector_files(gemma, models) == [done, part], "complete files first"
    v = _vision()
    with tempfile.TemporaryDirectory() as models:
        _sparse(models, v["files"][0]["path"], 8)
        _beside(models, v, "downloading_mmproj-Qwen3-VL-4B-Instruct-F16.gguf.part", 8)
        assert catalog.projector_files(v, models) == [], "its own pin's .part: not stray"


def rt_02_state_of_says_verified_projector_beside():
    """RT-02's state half (OD-3): verified files with an undeclared projector beside them are
    the install state "verified, projector beside", carrying the projector and the reason;
    install-wise it counts as done (VERIFIED_STATES). A loaded verdict still wins (it is a
    fact about the instance). Without a projector the states are as before."""
    e = _chat()
    assert catalog.PROJECTOR_BESIDE == "verified, projector beside"
    assert catalog.PROJECTOR_BESIDE in catalog.VERIFIED_STATES
    with tempfile.TemporaryDirectory() as models:
        facts = _facts(models, [])
        got = catalog.state_of(e, facts)
        assert got["state"] == catalog.VERIFIED and got["projector"] is None, got
        assert got["projector_reason"] is None, got
        proj = _beside(models, e, "mmproj-F32.gguf", CHAT_PROJ)
        got = catalog.state_of(e, facts)
        assert got["state"] == catalog.PROJECTOR_BESIDE and got["projector"] == proj, got
        assert got["projector_reason"] == catalog.projector_refusal(e, proj), got
        assert catalog.projector_reason(e, models) == got["projector_reason"]
        got = catalog.state_of(e, dict(facts, identifiers={}))
        assert got["state"] == catalog.PROJECTOR_BESIDE, "no identity: still the state"
        got = catalog.state_of(e, _facts(models, [ps(MINE)]))
        assert got["state"] == catalog.LOADED_AS_PINNED, got
        os.unlink(proj)
        assert catalog.projector_reason(e, models) == ""


def t_disk_note_only_for_a_chat_entry_without_its_own_projector():
    """bug_mmproj_beside_chat_entry Phase 1: the disk rule counts pinned files only, so its
    texts note an uncounted projector for a chat entry that declares none; an entry that pins
    its own mmproj*.gguf (the vision entry) gets no note."""
    assert catalog.disk_note(_chat()) == "; " + catalog.PROJECTOR_DISK_NOTE
    assert catalog.disk_note(_vision()) == ""
    declared = copy.deepcopy(_chat())
    declared["files"].append(dict(declared["files"][0], path=os.path.dirname(
        declared["files"][0]["path"]) + "/mmproj-F32.gguf"))
    assert catalog.disk_note(declared) == ""


def rt_08_nothing_in_the_models_folder_moves():
    """RT-08 (FR-5, D-C6): the projector rules only read the models folder."""
    e = _chat()
    with tempfile.TemporaryDirectory() as models:
        facts = _facts(models, [])
        proj = _beside(models, e, "mmproj-F32.gguf", CHAT_PROJ)
        _beside(models, e, "downloading_mmproj-F16.gguf.part", 4096)
        before = _tree(models)
        catalog.projector_files(e, models)
        catalog.projector_refusal(e, proj)
        catalog.projector_reason(e, models)
        catalog.state_of(e, facts)
        catalog.disk_need_bytes(e, models)
        assert _tree(models) == before


def t_38_load_refusal_over_raw_rows():
    e = _chat()
    view = lambda rows: catalog.instance_view(e, MINE, rows)       # noqa: E731
    assert catalog.load_refusal(e, view([]), catalog.LMS_CAPS) == ""
    assert catalog.load_refusal(e, view([ps(MINE)]), catalog.LMS_CAPS) == ""   # a reload
    for status in ("idle", "loading"):
        why = catalog.load_refusal(e, view([ps(CHAT_KEY, status=status)]), catalog.LMS_CAPS)
        assert why == (f"{CHAT_KEY} is already loaded as {CHAT_KEY}; unload it in LM Studio, "
                       "then press Load now in Settings → Model catalog (or IgorLM loads it "
                       "on the next chat call)"), why
    # EC-09: this identifier served by another device (a RAW row, never discovery-shaped).
    why = catalog.load_refusal(e, view([ps(MINE, device=PEER)]), catalog.LMS_CAPS)
    assert MINE in why and PEER in why and "refus" in why.lower(), why
    # D-C20: no refusal while a peer shares the key (the --local load lands here).
    peer_key = [ps("peer-" + CHAT_KEY, device=PEER)]
    assert catalog.load_refusal(e, view(peer_key), catalog.LMS_CAPS) == ""
    assert catalog.load_refusal(e, view(peer_key), {}) == ""
    why = catalog.load_refusal(e, view(None), catalog.LMS_CAPS)
    assert why == (f"lms ps failed, so whether {CHAT_KEY} is already loaded here is unknown; "
                   "no catalog load is attempted"), why


def t_35_counts_as_local_truth_table():
    e = _chat()
    ident = (e, MINE)
    empty = catalog.instance_view(e, MINE, [])
    ok, why = catalog.counts_as_local(ident, True, catalog.LMS_CAPS, empty)
    assert ok is True and why, why
    for view in (catalog.instance_view(e, MINE, [ps("p", device=PEER)]),
                 catalog.instance_view(e, MINE, None)):
        assert catalog.counts_as_local(ident, True, catalog.LMS_CAPS, view)[0] is True  # (a)
    ok, why = catalog.counts_as_local(ident, True, {"local_flag": False}, empty)
    assert ok is False and "--local" in why, why
    ok, why = catalog.counts_as_local(None, True, catalog.LMS_CAPS, empty)
    assert ok is False and "catalog" in why, why
    ok, why = catalog.counts_as_local(ident, False, catalog.LMS_CAPS, empty)
    assert ok is False and "verified" in why, why


def t_files_verified_and_its_refusal():
    e = _chat()
    with tempfile.TemporaryDirectory() as models:
        assert catalog.files_verified(e, models, {}) is False
        cache = _verified(models)
        assert catalog.files_verified(e, models, cache) is True
        assert catalog.files_verified(e, None, cache) is False
        os.utime(os.path.join(models, *CHAT_FILE.split("/")), ns=(1, 1))
        assert catalog.files_verified(e, models, cache) is False            # touched: EC-24
        why = catalog.files_refusal(e, models, cache)
        assert CHAT_FILE in why and "Install it again in Settings → Model catalog to verify" \
            in why and len(why) < 300, why


def t_p3_1_load_target_is_this_machines_ls_row():
    """P3-1 (2026-11-20): key@quant is refused with one variant on disk, so the target is the
    modelKey of this machine's `lms ls` row for the verified file."""
    e = _chat()
    assert catalog.load_target(e, [ls_row()]) == (CHAT_KEY, "")
    rows = [ls_row(CHAT_KEY + "@q8_0", OTHER_FILE), ls_row(CHAT_KEY + "@iq3_xxs")]
    assert catalog.load_target(e, rows) == (CHAT_KEY + "@iq3_xxs", "")
    target, why = catalog.load_target(e, [ls_row(device=PEER)])
    assert target is None and CHAT_FILE in why, why
    target, why = catalog.load_target(e, [ls_row(path=OTHER_FILE)])
    assert target is None and CHAT_FILE in why, why
    target, why = catalog.load_target(e, None)
    assert target is None and "lms ls failed" in why, why
    target, why = catalog.load_target(e, [ls_row("-x")])
    assert target is None, (target, why)                       # never an lms flag


def t_ec25_load_now_refusal_is_one_pure_decision():
    e = _chat()
    ident = (e, MINE)
    open_gate, shut = (True, ""), (False, "LM Studio's API is not answering")
    absent = catalog.instance_view(e, MINE, [])
    assert catalog.load_now_refusal(open_gate, ident, absent) == (202, "")
    peer = catalog.instance_view(e, MINE, [ps(MINE, device=PEER)])
    assert catalog.load_now_refusal(open_gate, ident, peer) == (202, "")     # the healer decides
    status, why = catalog.load_now_refusal(open_gate, ident, catalog.instance_view(e, MINE,
                                                                                   [ps(MINE)]))
    assert status == 409 and "already loaded" in why and MINE in why, why
    status, why = catalog.load_now_refusal(open_gate, ident, catalog.instance_view(e, MINE, None))
    assert (status, why) == (409, f"cannot tell whether {MINE} is loaded (lms ps failed); try "
                                  "again shortly"), why
    assert catalog.load_now_refusal(shut, ident, absent) == (409, shut[1])
    status, why = catalog.load_now_refusal(open_gate, None, None)
    assert status == 409 and "catalog" in why, why


def t_entry_for_identifier_and_the_ec28_slug():
    entries = list(_shipped().values())
    e = _chat()
    ident = catalog.identifier_for(e, "Server1")
    assert ident == "server1-" + CHAT_KEY                              # EC-28's pure half
    assert catalog.entry_for_identifier(ident, "Server1", entries, False) == e
    assert catalog.entry_for_identifier("srv-" + CHAT_KEY, "Server1", entries, False) is None
    assert catalog.entry_for_identifier(CHAT_KEY, "Server1", entries, False) is None
    vision_ident = catalog.identifier_for(_vision(), "Server1")
    for on in (False, True):                                 # a vision entry is never a chat one
        assert catalog.entry_for_identifier(vision_ident, "Server1", entries, on) is None
    candidate = dict(copy.deepcopy(e), id="cand", status="candidate", model_key="cand-key")
    cand_ident = catalog.identifier_for(candidate, "Server1")
    assert catalog.entry_for_identifier(cand_ident, "Server1", entries + [candidate],
                                        False) is None
    assert catalog.entry_for_identifier(cand_ident, "Server1", entries + [candidate],
                                        True) == candidate
    for bad in (None, 7, ""):
        assert catalog.entry_for_identifier(bad, "Server1", entries, True) is None


def t_47_merging_the_kv_pins():
    fields = KV_FIELDS
    doc, changed = catalog.merge_pin_fields(None, fields)
    assert changed and doc == {"preset": "", "operation": {"fields": []},
                               "load": {"fields": fields}}, doc
    doc, changed = catalog.merge_pin_fields(copy.deepcopy(SERVER_DEFAULT_CONFIG), fields)
    assert changed is False and doc == SERVER_DEFAULT_CONFIG
    user = {"key": "llm.load.llama.someOther", "value": 3}
    q4 = copy.deepcopy(SERVER_DEFAULT_CONFIG)
    for f in q4["load"]["fields"][3:]:
        f["value"]["value"] = "q4_0"
    q4["load"]["fields"].append(user)
    doc, changed = catalog.merge_pin_fields(copy.deepcopy(q4), fields)
    assert changed and doc["load"]["fields"][3:5] == fields and user in doc["load"]["fields"]
    assert len(doc["load"]["fields"]) == len(q4["load"]["fields"]), doc
    for bad in ("text", [], {"load": "x"}, {"load": {"fields": "x"}}):
        try:
            catalog.merge_pin_fields(bad, fields)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} merged")
    plan = catalog.load_plan(_chat(), MINE, catalog.LMS_CAPS, CHAT_KEY)
    with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as state:
        target = os.path.join(home, *plan.config["path"].split("/"))
        backup = os.path.join(state, "lmstudio-config-backup", CHAT_FILE + ".json")
        # No file: the GUI shape with the two K/V fields; the backup is an "absent" marker.
        assert catalog.apply_pin_fields(home, plan.config, state) is True
        with open(target) as f:
            assert json.load(f)["load"]["fields"] == fields
        with open(backup) as f:
            assert json.load(f) == {"absent": True}
        assert not [n for n in os.listdir(os.path.dirname(target)) if n.startswith(".")]
        # Unchanged: nothing written (the mtime stays).
        before = os.stat(target).st_mtime_ns
        assert catalog.apply_pin_fields(home, plan.config, state) is False
        assert os.stat(target).st_mtime_ns == before
        # The user's own file at q4_0 plus a field of theirs: K/V replaced, theirs kept, and
        # the earlier backup is never overwritten.
        _write(target, q4)
        assert catalog.apply_pin_fields(home, plan.config, state) is True
        with open(target) as f:
            got = json.load(f)["load"]["fields"]
        assert user in got and fields[0] in got and fields[1] in got, got
        with open(backup) as f:
            assert json.load(f) == {"absent": True}
        # A fresh state dir takes one backup of the original, once.
        with tempfile.TemporaryDirectory() as state2:
            _write(target, q4)
            catalog.apply_pin_fields(home, plan.config, state2)
            b2 = os.path.join(state2, "lmstudio-config-backup", CHAT_FILE + ".json")
            with open(b2) as f:
                assert json.load(f) == q4
            _write(target, q4)
            catalog.apply_pin_fields(home, plan.config, state2)
            with open(b2) as f:
                assert json.load(f) == q4                                   # not retaken
        # Unparsable JSON: an error the caller turns into a refusal, the file untouched.
        _write(target, "{not json")
        try:
            catalog.apply_pin_fields(home, plan.config, state)
            raise AssertionError("unparsable JSON merged")
        except ValueError:
            pass
        with open(target) as f:
            assert f.read() == "{not json"
        # An unwritable directory: an error (refusal).
        os.unlink(target)
        os.chmod(os.path.dirname(target), 0o500)
        try:
            if os.access(os.path.dirname(target), os.W_OK):
                return                                           # running as root: no check
            catalog.apply_pin_fields(home, plan.config, state)
            raise AssertionError("wrote into an unwritable folder")
        except OSError:
            pass
        finally:
            os.chmod(os.path.dirname(target), 0o700)


TESTS = [t_01_shipped_catalog_validates_with_the_overview_values,
         t_02_each_bad_catalog_is_refused_naming_the_field,
         t_03_corrupt_or_unreadable_catalog_fails_closed, t_03b_entry_and_visible,
         t_04_load_plan_is_built_only_from_the_entry,
         t_04b_an_unpinned_candidate_field_emits_no_flag,
         t_05_identifier_for_sanitises_the_hostname, t_06_fit_verdicts,
         t_t4_min_vram_zero_is_valid_and_needs_no_gpu_memory,
         t_07_state_of_and_matches_over_the_server_fixtures,
         t_08_fast_method_matches_model_selects_rule, t_09_installer_pins_on_system_python,
         t_09b_cli_check_list_and_a_bad_catalog, t_28_stdlib_import_on_system_python,
         t_18_lmstudio_facts_compose_the_locator_contract,
         t_19_runtime_selected_reads_lmstudios_preferences,
         t_task14_linux_guidance_is_text_never_run,
         t_task14_windows_guidance_is_text_never_run,
         t_s21_view_only_reason_is_the_gates_first_clause,
         t_s21_approved_chat_is_the_installers_chat_entry,
         t_rt11_variant_rows_match_the_pinned_variant_only,
         t_rt12_v1_records_follow_the_pinned_variant,
         t_rt5_one_local_row_rule_for_the_catalog_and_the_bench_probe,
         t_43_instance_view_truth_table, t_33_state_of_over_the_captured_laptop_row,
         t_48_projector_files_look_only_beside_the_pinned_gguf,
         rt_01_the_projector_refusal_states_only_what_igorlm_established,
         rt_07_a_projector_still_downloading_is_seen_and_named,
         rt_02_state_of_says_verified_projector_beside,
         rt_08_nothing_in_the_models_folder_moves,
         t_disk_note_only_for_a_chat_entry_without_its_own_projector,
         t_38_load_refusal_over_raw_rows, t_35_counts_as_local_truth_table,
         t_files_verified_and_its_refusal, t_p3_1_load_target_is_this_machines_ls_row,
         t_ec25_load_now_refusal_is_one_pure_decision,
         t_entry_for_identifier_and_the_ec28_slug, t_47_merging_the_kv_pins]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
