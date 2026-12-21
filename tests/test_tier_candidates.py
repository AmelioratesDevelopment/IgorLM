#!/usr/bin/env python3
"""feature_vram_tiers Tasks 3.1, 4.1 and 4.2: the tier campaigns' candidate entries, and Task
3.3's approval of 12B for the 12 GB tier (no model loads).

Pinned here:

  * C1   the shipped catalog is valid and holds the campaigns' entries: 12A
         (gemma-4-12b-it Q5_K_M), 12B (Qwen3.5-9B Q8_0), 12C (the approved Qwen3.6 file at a
         partial-GPU ratio, measurement only) and 16S (the 64K candidate); for 8 GB, 8A
         (Qwen3.5-9B Q4_K_M) and 8B (gemma-4-E4B-it Q4_K_M); for 4 GB, 4A (Qwen3.5-4B
         UD-Q3_K_XL) and 4B (Qwen3.5-2B Q8_0). 16R is the approved 172K entry, unchanged. 8C
         and 4C are conditional on 8A's and 4A's screens (plan § Q2) and are not entries yet.
  * C2   each downloaded candidate's file identity is the Hugging Face metadata's (repo, path,
         byte size, LFS oid as sha256), and the source, quantization, model key and context in
         the display name agree with the path and the pins.
  * C3   every entry of the campaigns has every pin set (gpu, flash attention, K/V q8_0,
         parallel 1, the plan's context, at least context_fit.min_chat_context()), so a bench
         session can load it (bench_session.unpinned() is empty, EC-C15); requires names cuda
         and the tier floor (vram_tiers.floor_mib) as min_vram_mib; the disk need covers the
         download plus the install job's margin. Each is a candidate with no record, except
         12B (Task 3.3: approved for 12 GB with one capped pass record, C13).
  * C4   every downloaded candidate puts the whole model on the GPU; 12C pins a ratio in 0..1
         that `lms load` receives as --gpu, at 65,536.
  * C5   12C pins exactly the approved 172K entry's file and model key (nothing downloads) and
         is marked and named measurement only.
  * C6   the validator refuses an approved measurement-only entry, even one whose capped
         record would otherwise pass every tier rule (OD-13 (a): never approvable in v1); a
         non-boolean flag is refused too. (12B steps back to a candidate there, so 12C is the
         only approved 12 GB entry and the one-per-class rule does not mask the flag's.)
  * C7   the approved entries are exactly the pinned ones: the 172K's and the vision entry's
         canonical JSON digests are the ones of integration/pilot f8f5ff6, and 12B's is the
         one of its Task 3.3 approval, each re-pinned once on 2026-12-17 for the product
         rename (a pass-record key and notes text; no setting, file pin or pass record
         changed).
  * C8   the candidates stay behind the catalog-candidates Setting (visible()) and have no
         approved profile; 12B shows without it, with its one cuda-12gb profile.
  * C9   no card read, a 16 GB card or larger, no GPU and Metal keep the 172K: the installer
         pins (the CLI on system python3, and installer_pins()) are byte-identical to
         f8f5ff6's. Since 12B's approval every recognised CUDA card below the 16 GB class gets
         12B (its class, or the smallest approved entry for a smaller card, user decision
         2026-11-25 (2)) in chat_for_machine(), installer_pins() and the setup input. The
         172K's shared identifier still names the 172K.
  * C10  a 16 GB bench host has the memory each candidate requires (vram_verdict fits), as
         does a card at its tier's floor; one MiB under the floor is too little.
  * C11  each candidate's catalog card (catalog_panel.entry_card) names its tier in its text
         ("A test candidate for N GB cards") and carries the tier floor as its GPU memory
         need; with no capped pass record it has no tier line yet. 12B's card is approved and
         carries the 12 GB tier line and the measured-on caveat.
  * C12  8A shares 12B's model key (qwen3.5-9b) and so its LM Studio identifier: with both
         candidates the first in catalog order wins (12B in the shipped order), and with 12B
         approved for 12 GB (the shipped catalog since Task 3.3) it wins on every card while
         8A is screened; never the approved 172K entry. F4 (one approved entry per model key
         per GPU class) still lets 8A be approved for 8 GB and 12B for 12 GB together, and
         then the machine's class picks between them.
  * C13  12B is the 12 GB tier's approved chat entry (Task 3.3, user decision 2026-11-29/30):
         the shipped catalog validates; its one pass record carries a measured 12 GB cap
         within the budget, copied from two bench runs, on a 16 GB CUDA card (FR-4); FR-5's
         floor, accelerator and context hold; it is the only approved chat entry of class
         cuda-12gb and what a 12 GB card selects; 12A stays an unrecorded candidate.

Real catalog documents and real functions; nothing is mocked, nothing touches a live service,
LM Studio, nvidia-smi or the user's state (HOME is a temp dir).

Run: python3 tests/test_tier_candidates.py
"""
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
_SANDBOX = tempfile.mkdtemp(prefix="igorlm-tier-candidates-")
_HOME = os.path.join(_SANDBOX, "home")
os.makedirs(_HOME)
os.environ["IGORLM_BALANCER"] = "http://127.0.0.1:9/v1"     # never the user's balancer
for _knob in ("IGORLM_VISION_PLACEMENT", "IGORLM_VISION_CTX", "IGORLM_CATALOG_FILE"):
    os.environ.pop(_knob, None)
import system_python  # noqa: E402  the system's own Python, in a throwaway home
os.environ.update(system_python.home_vars(_HOME))   # HOME, and USERPROFILE where `~` reads it
import profile_fixtures as pf  # noqa: E402
from igorlm import bench_session  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import catalog_panel as cp  # noqa: E402
from igorlm import context_fit  # noqa: E402
from igorlm import model_profiles as mp  # noqa: E402
from igorlm import vram_tiers  # noqa: E402

CHAT_ID = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
CTX_ID = "qwen3.6-35b-a3b-ud-iq3xxs-64k"
VISION_ID = "qwen3-vl-4b-instruct-q4km-8k"
ID_12A = "gemma-4-12b-it-q5km-64k"
ID_12B = "qwen3.5-9b-q8_0-64k"
ID_12C = "qwen3.6-35b-a3b-ud-iq3xxs-64k-partial"
ID_8A = "qwen3.5-9b-q4km-64k"
ID_8B = "gemma-4-e4b-it-q4km-64k"
ID_4A = "qwen3.5-4b-ud-q3kxl-32k"
ID_4B = "qwen3.5-2b-q8_0-64k"
# The tier each campaign entry is screened at (`bench --tier`), so its requires.min_vram_mib.
TIER_OF = {ID_12A: 12, ID_12B: 12, ID_12C: 12, CTX_ID: 16,
           ID_8A: 8, ID_8B: 8, ID_4A: 4, ID_4B: 4}
CAMPAIGN = tuple(TIER_OF)
APPROVED_12 = ID_12B                             # Task 3.3: the 12 GB tier's approved entry
CANDIDATES = tuple(eid for eid in CAMPAIGN if eid != APPROVED_12)
SMALL = (ID_8A, ID_8B, ID_4A, ID_4B)             # Tasks 4.1 and 4.2
# The plan's context target (§ Q2); every other campaign entry is at 65,536.
CONTEXT_OF = {ID_4A: 32768}
# Hugging Face metadata (api/models/<repo>/tree/main; 12A/12B read 2026-11-26, the 8 and 4 GB
# files 2026-11-27, each also confirmed by the resolve HEAD's x-linked-size and x-linked-etag;
# nothing downloaded): the byte size and the LFS oid, which is the file's sha256.
HF_FILES = {
    ID_12A: ("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q5_K_M.gguf", 8413576000,
             "32c554c7d1338a23837ae39b3db482213a4a642f96df3b2619f516a2375d16cd",
             "Q5_K_M", "gemma-4-12b-it", "gemma4"),
    ID_12B: ("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q8_0.gguf", 9527502048,
             "809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4",
             "Q8_0", "qwen3.5-9b", "qwen35"),
    ID_8A: ("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", 5680522464,
            "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
            "Q4_K_M", "qwen3.5-9b", "qwen35"),
    ID_8B: ("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf", 4977171584,
            "85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87",
            "Q4_K_M", "gemma-4-e4b-it", "gemma4"),
    ID_4A: ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-UD-Q3_K_XL.gguf", 2436420768,
            "1874727e4bb6ac23fd0cd134ac6562d2759fe44f37fa68c55197b36526da4e37",
            "Q3_K_XL", "qwen3.5-4b", "qwen35"),
    ID_4B: ("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q8_0.gguf", 2012012800,
            "1b04acba824817554f4ce23639bc8495ff70453b8fcb047900c731521021f2c1",
            "Q8_0", "qwen3.5-2b", "qwen35"),
}
DOWNLOADED = tuple(HF_FILES)                    # every campaign entry with a file of its own
# Canonical-JSON sha256 of each approved entry: the 172K and vision entries at integration/pilot
# f8f5ff6, 12B at its Task 3.3 approval (a reviewed catalog edit updates its digest here).
# Re-pinned 2026-12-17 for the product rename (feature_rename_project Task 3.1, D-17), the one
# deliberate change: each entry's pass-record key that holds the product name, and its notes
# text, were renamed. No setting, file pin or pass record changed: the rename's name map
# applied to the earlier file gives this one. Before, in the order below: fad0b950...11f4,
# c4e811a4...a0a5, 80c7efa4...59e1.
APPROVED_DIGESTS = {
    CHAT_ID: "07f7effd847c7760d26ce4fa9cd5785ac7141bc4abc1403c18739e1f29ac8d20",
    VISION_ID: "50cc44877d3a0bf9a444b3f1c45d35186c7e6f277d85e9921cb4ce0250dc5e83",
    APPROVED_12: "5286a74c3f905fa9832e06fc97500051f693b9a7c5fdfbea0648e2e518006c41",
}
# 12B's pass record (igorlmctl bench pass-record, 0.9.15): the two approval runs and the cap.
RUNS_12B = ["20261129T205856Z-bf1519", "20261129T211502Z-162562"]
CAP_12B = {"tier_gb": 12, "floor_mib": 11673, "allowance_mib": 1024, "budget_mib": 10649,
           "footprint_peak_mib": 9810, "headroom_mib": 839, "verdict": "within",
           "method": "measured", "runs": RUNS_12B}
# `python3 -m igorlm.catalog installer-pins` at integration/pilot f8f5ff6, byte for byte.
GOLDEN_PINS = """\
CHAT_MODEL=qwen3.6-35b-a3b
CHAT_GET=https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF@iq3_xxs
CHAT_CTX=172032
CHAT_PARALLEL=1
CHAT_FILE_1=unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf
CHAT_SIZE_1=13211155424
CHAT_SHA256_1=9c964e657212fea1f24905dd7b0a89b82fd807d19fab0b41da14251b07b88fbe
VISION_MODEL=qwen3-vl-4b-instruct
VISION_GET=https://huggingface.co/lmstudio-community/Qwen3-VL-4B-Instruct-GGUF@q4_k_m
VISION_CTX=8192
VISION_PARALLEL=1
VISION_FILE_1=lmstudio-community/Qwen3-VL-4B-Instruct-GGUF/Qwen3-VL-4B-Instruct-Q4_K_M.gguf
VISION_SIZE_1=2497281568
VISION_SHA256_1=aa18af1fdda59081005319536eebff9406d556ce8a753d9a3aa81cf635eadde7
VISION_FILE_2=lmstudio-community/Qwen3-VL-4B-Instruct-GGUF/mmproj-Qwen3-VL-4B-Instruct-F16.gguf
VISION_SIZE_2=836180160
VISION_SHA256_2=1b70e983d69dd424eb16e0ed2104d0b2a58bf01d866657f4de5da6c963620f19
"""
ALL_SIZES = (None, 2048, 3900, 6144, 8192, 11264, 12282, 12288, 16303, 16311, 24576)
HOST = "bench-host"
MIB = 1024 * 1024


def acc(mib, kind="cuda"):
    """A machine's accelerator dict (catalog.fit()'s machine["accelerator"])."""
    return {"kind": kind, "vram_mib": mib, "unified_mib": None, "gpu": "test GPU"}


def by_id(entries=None):
    return {e["id"]: e for e in (entries if entries is not None else pf.shipped())}


def digest(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def cap(tier: int, headroom: int = 500) -> dict:
    """A within-budget cap block of the tier as a pass record carries it (FR-4, R7)."""
    budget = vram_tiers.budget_mib(tier)
    return {"tier_gb": tier, "floor_mib": vram_tiers.floor_mib(tier),
            "allowance_mib": vram_tiers.ALLOWANCE_MIB, "budget_mib": budget,
            "footprint_peak_mib": budget - headroom, "headroom_mib": headroom,
            "verdict": vram_tiers.WITHIN, "method": vram_tiers.METHOD,
            "runs": ["run-a", "run-b"]}


def approve(entry: dict, tier: int) -> None:
    """Make `entry` (a copy) an approved tier entry with a capped pass record of `tier`."""
    entry["status"] = "approved"
    entry["tested"] = [pf.record(cap=cap(tier), evidence="bench run-a, run-b")]


def validate(entries):
    return catalog.validate_doc({"schema": catalog.SCHEMA, "entries": entries})


# ---- C1 ---------------------------------------------------------------------------------------
def c1_the_shipped_catalog_holds_the_campaign():
    entries, problems = catalog.load()
    assert problems == [], problems
    ids = [e["id"] for e in entries]
    for eid in (CHAT_ID, VISION_ID) + CAMPAIGN:
        assert ids.count(eid) == 1, (eid, ids)
    assert by_id(entries)[CHAT_ID]["status"] == "approved", "16R is the approved 172K entry"


# ---- C2 ---------------------------------------------------------------------------------------
def c2_file_identity_is_the_hugging_face_metadata():
    got = by_id()
    for eid, (repo, name, size, sha, quant, key, arch) in HF_FILES.items():
        e = got[eid]
        assert e["files"] == [{"path": f"{repo}/{name}", "size": size, "sha256": sha}], eid
        assert e["source"] == {"url": f"https://huggingface.co/{repo}", "quantization": quant}
        assert e["model_key"] == key and e["arch"] == arch, eid
        assert e["publisher"] == repo.split("/")[0] and e["format"] == "gguf", eid
        ctx_k = f"{CONTEXT_OF.get(eid, 65536) // 1024}K context"
        assert quant in e["display_name"] and ctx_k in e["display_name"], eid
        assert "LFS oid" in e["notes"] and "after download" in e["notes"], eid
        assert "Apache-2.0" in e["notes"], eid


# ---- C3 ---------------------------------------------------------------------------------------
def _unset_pins(e):
    """Every unset (null) pin of the entry: a candidate may leave pins null, these do not. The
    fast method is not a pin: a null lm_link means smart work only over LM Link (test_catalog
    t_08 holds it to model_select.default_fast_method)."""
    return [f"{group}.{k}" for group in ("load", "runtime", "requires")
            for k, v in e[group].items() if v is None]


def c3_every_campaign_candidate_has_every_pin_set():
    got = by_id()
    least = context_fit.min_chat_context()
    for eid in CAMPAIGN:
        e = got[eid]
        assert e["role"] == "chat", eid
        if eid == APPROVED_12:          # its record and cap: C13
            assert e["status"] == "approved" and len(e["tested"]) == 1, eid
        else:
            assert e["status"] == "candidate", eid
            assert e["tested"] == [], f"{eid}: never measured, so no pass record"
        assert bench_session.unpinned(e) == [], eid
        assert _unset_pins(e) == [], (eid, _unset_pins(e))
        load = e["load"]
        assert load["flash_attention"] is True and load["offload_kv_cache_to_gpu"] is True
        assert load["kv_cache"] == {"k": "q8_0", "v": "q8_0"}, eid
        assert load["parallel"] == 1 and load["vision_projector"] is False, eid
        assert load["context_length"] == CONTEXT_OF.get(eid, 65536) >= least, eid
        req = e["requires"]
        assert req["accelerator"] == "cuda", eid
        assert req["min_vram_mib"] == vram_tiers.floor_mib(TIER_OF[eid]), eid
        need = sum(f["size"] for f in e["files"]) + catalog.DISK_MARGIN_BYTES
        if eid in SMALL:        # file + margin, rounded up to the next 500 MiB, as 12A/12B
            assert need <= req["min_free_disk_mib"] * MIB < need + 500 * MIB, eid
        assert req["min_free_disk_mib"] * MIB >= need, eid


# ---- C4 ---------------------------------------------------------------------------------------
def c4_the_gpu_placement_of_each_candidate():
    got = by_id()
    for eid in DOWNLOADED:
        assert got[eid]["load"]["gpu"] == "max", eid
    ratio = got[ID_12C]["load"]["gpu"]
    assert isinstance(ratio, float) and 0 < ratio < 1, ratio
    plan = catalog.load_plan(got[ID_12C], catalog.identifier_for(got[ID_12C], HOST), None)
    argv = plan.argv
    assert argv[argv.index("--gpu") + 1] == f"{ratio:g}", argv
    assert argv[argv.index("--context-length") + 1] == "65536", argv


# ---- C5 ---------------------------------------------------------------------------------------
def c5_12c_is_the_approved_file_and_measurement_only():
    got = by_id()
    c, ref = got[ID_12C], got[CHAT_ID]
    assert c["files"] == ref["files"] and c["source"] == ref["source"], "nothing downloads"
    assert c["model_key"] == ref["model_key"] and c["arch"] == ref["arch"]
    assert c["measurement_only"] is True
    assert "measurement only" in c["display_name"].lower()
    for eid in DOWNLOADED + (CTX_ID, CHAT_ID, VISION_ID):
        assert got[eid].get("measurement_only") in (None, False), eid


# ---- C6 ---------------------------------------------------------------------------------------
def c6_a_measurement_only_entry_is_never_approved():
    entries = copy.deepcopy(pf.shipped())
    # 12B is the shipped 12 GB entry; set it back to a candidate so the one-approved-entry-
    # per-class rule (FR-5) does not refuse 12C too and only the flag's refusal is left.
    by_id(entries)[APPROVED_12]["status"] = "candidate"
    c = by_id(entries)[ID_12C]
    approve(c, 12)
    problems = validate(entries)
    named = [p for p in problems if ID_12C in p and "measurement only" in p]
    assert len(named) == 1, problems
    assert "approved" in named[0], named
    del c["measurement_only"]
    assert validate(entries) == [], "the flag alone refuses it: every tier rule passes"
    c["measurement_only"] = "yes"
    c["status"] = "candidate"
    assert any(ID_12C in p and "measurement_only" in p and "true or false" in p
               for p in validate(entries)), validate(entries)
    c["measurement_only"] = False
    c["status"] = "approved"
    assert validate(entries) == [], "false is the same as absent"


# ---- C7 ---------------------------------------------------------------------------------------
def c7_no_approved_entry_changed():
    approved = {e["id"]: e for e in pf.shipped() if e["status"] == "approved"}
    assert sorted(approved) == sorted(APPROVED_DIGESTS), sorted(approved)
    for eid, want in APPROVED_DIGESTS.items():
        assert digest(approved[eid]) == want, eid


# ---- C8 ---------------------------------------------------------------------------------------
def c8_candidates_stay_behind_the_setting():
    entries = pf.shipped()
    shown_off = [e["id"] for e in catalog.visible(entries, False)]
    assert sorted(shown_off) == sorted(APPROVED_DIGESTS), shown_off
    shown_on = [e["id"] for e in catalog.visible(entries, True)]
    assert all(eid in shown_on for eid in CAMPAIGN), shown_on
    for eid in CANDIDATES:
        assert mp.profiles(by_id(entries)[eid]) == [], f"{eid}: no pass record, no profile"
    assert [p["id"] for p in mp.profiles(by_id(entries)[APPROVED_12])] == \
        [f"{APPROVED_12}/cuda-12gb"], "its capped record classes its profile by the tier (FR-4)"


# ---- C9 ---------------------------------------------------------------------------------------
def _system_python_pins():
    """`installer-pins` on the system's own Python (tests/system_python.py), in this suite's
    home."""
    r = system_python.run(["-m", "igorlm.catalog", "installer-pins"], _HOME)
    assert r.returncode == 0, r.stderr
    return r.stdout


def _pick_for(mib: int | None) -> str:
    """The chat entry a CUDA card of `mib` selects since 12B's approval: below the 16 GB class
    floor, 12B (its own class, or the smallest approved entry for a smaller card); with no
    card read or a 16 GB card or larger, the 172K."""
    return APPROVED_12 if mib and mib < vram_tiers.floor_mib(16) else CHAT_ID


def c9_selection_and_installer_pins_are_byte_identical():
    assert _system_python_pins() == GOLDEN_PINS
    golden = [tuple(line.split("=", 1)) for line in GOLDEN_PINS.splitlines()]
    vision = [p for p in golden if p[0].startswith("VISION_")]
    entries = pf.shipped()
    b12 = by_id(entries)[APPROVED_12]
    for order in (entries, list(reversed(entries))):
        assert catalog.installer_pins(order) == golden
        assert catalog.approved_chat(order)["id"] == CHAT_ID
        for mib in ALL_SIZES:
            accel = acc(mib) if mib else None
            want = _pick_for(mib)
            pins = catalog.installer_pins(order, accel)
            if want == CHAT_ID:
                assert pins == golden, mib
            else:
                got = dict(pins)
                assert (got["CHAT_MODEL"], got["CHAT_CTX"], got["CHAT_FILE_1"]) == \
                    (b12["model_key"], "65536", b12["files"][0]["path"]), (mib, got)
                assert [p for p in pins if p[0].startswith("VISION_")] == vision, mib
            assert catalog.chat_for_machine(order, accel)["id"] == want, mib
            mach = {"os": "linux", "accelerator": accel, "runtime": None} if mib else None
            assert cp.setup_input({"machine": mach}, order)["approved_chat"]["id"] == want
        for odd in (acc(None, kind="none"), {"kind": "metal", "vram_mib": None,
                                             "unified_mib": 32768, "gpu": "M"}):
            assert catalog.chat_for_machine(order, odd)["id"] == CHAT_ID, odd


def c9_the_shared_identifier_still_names_the_approved_entry():
    entries = pf.shipped()
    ref = by_id(entries)[CHAT_ID]
    ident = catalog.identifier_for(ref, HOST)
    for order in (entries, list(reversed(entries))):
        for on in (False, True):
            for mib in ALL_SIZES:
                def thunk(m=mib):
                    return acc(m) if m else None
                found = catalog.entry_for_identifier(ident, HOST, order, on, thunk)
                assert found["id"] == CHAT_ID, (on, mib)
    for eid in (ID_12A, ID_12B, ID_8B, ID_4A, ID_4B):      # 8A shares 12B's key: C12
        own = catalog.identifier_for(by_id(entries)[eid], HOST)
        assert own != ident, eid
        # Without the Setting only an approved entry is found: 12B, never a candidate.
        setting_off = eid if eid == APPROVED_12 else None
        found = catalog.entry_for_identifier(own, HOST, entries, False)
        assert (found and found["id"]) == setting_off, eid
        assert catalog.entry_for_identifier(own, HOST, entries, True)["id"] == eid


# ---- C10 --------------------------------------------------------------------------------------
def c10_the_bench_hosts_have_the_memory_each_candidate_requires():
    got = by_id()
    for eid in CAMPAIGN:
        for host_mib in (16303, 16311):
            assert catalog.vram_verdict(got[eid], acc(host_mib))[0] == catalog.FITS, eid
    for eid in (ID_12A, ID_12B, ID_12C):
        assert catalog.vram_verdict(got[eid], acc(12282))[0] == catalog.FITS, eid
        assert catalog.vram_verdict(got[eid], acc(11264))[0] == catalog.TOO_LITTLE_VRAM, eid
    for eid in SMALL:
        floor = vram_tiers.floor_mib(TIER_OF[eid])
        real = TIER_OF[eid] * 1024                  # a card of the tier's nominal size
        for mib in (floor, real):
            assert catalog.vram_verdict(got[eid], acc(mib))[0] == catalog.FITS, (eid, mib)
        assert catalog.vram_verdict(got[eid], acc(floor - 1))[0] == catalog.TOO_LITTLE_VRAM, eid


# ---- C11 --------------------------------------------------------------------------------------
# The plan's § Q2 label of each downloaded campaign entry, as its notes name it.
LABEL_OF = {ID_12A: "12A", ID_12B: "12B", ID_8A: "8A", ID_8B: "8B", ID_4A: "4A", ID_4B: "4B"}


def _card(entry: dict, entries: list[dict], mach: dict) -> dict:
    """catalog_panel.entry_card() with the facts a card needs and no live service."""
    facts = {"machine": mach, "rows": [], "v1_models": [], "models_dir": None,
             "hash_cache": {}, "listed": (), "actions": {"ok": False, "reason": "test"},
             "job": None, "chat_pick": cp.machine_chat(entries, mach)}
    return cp.entry_card(entry, facts)


def c11_each_candidate_card_names_its_tier():
    entries = pf.shipped()
    got = by_id(entries)
    for eid in DOWNLOADED:
        tier = TIER_OF[eid]
        mach = {"os": "linux", "accelerator": acc(vram_tiers.floor_mib(tier)), "runtime": None}
        card = _card(got[eid], entries, mach)
        assert f"candidate {LABEL_OF[eid]}" in card["notes"], eid
        assert card["requires"]["min_vram_mib"] == vram_tiers.floor_mib(tier), eid
        assert card["size"] == HF_FILES[eid][2], eid
        if eid == APPROVED_12:          # approved: the tier line and the measured-on caveat
            assert card["notes"].startswith("The approved chat entry of the 12 GB tier"), eid
            assert card["status"] == "approved", eid
            assert card["tier"]["label"] == vram_tiers.tier_label(12), card.get("tier")
            assert card["tier"]["caveat"] == vram_tiers.caveat(12, "cuda-16gb"), card["tier"]
            continue
        assert card["notes"].startswith(f"A test candidate for {tier} GB cards"), eid
        assert card["status"] == "candidate" and "tier" not in card, eid
        # It fits the card's memory; only the missing pass record stops an install.
        assert card["fit"]["verdict"] == catalog.UNTESTED, (eid, card["fit"])


# ---- C12 --------------------------------------------------------------------------------------
def c12_8a_and_12b_share_a_key_in_two_classes():
    entries = copy.deepcopy(pf.shipped())
    got = by_id(entries)
    a8, b12 = got[ID_8A], got[ID_12B]
    assert a8["model_key"] == b12["model_key"] == "qwen3.5-9b"
    ident = catalog.identifier_for(a8, HOST)
    assert ident == catalog.identifier_for(b12, HOST)
    # Before Task 3.3 (12B a candidate too): two candidates of one key, the first visible one
    # in catalog order wins (OD-C4 (a)), so the identity names 12B in the shipped order even
    # while a bench session has 8A loaded; the bench run record says which was measured.
    before = copy.deepcopy(entries)
    by_id(before)[ID_12B].update(status="candidate", tested=[])
    assert catalog.entry_for_identifier(ident, HOST, before, False) is None
    assert catalog.entry_for_identifier(ident, HOST, before, True)["id"] == ID_12B
    assert catalog.entry_for_identifier(ident, HOST, list(reversed(before)), True)["id"] == ID_8A
    # The shipped catalog: 12B approved for 12 GB (Task 3.3) while 8A is screened. The
    # approved entry wins in any order and on any card, so the healer never loads 8A's pins.
    assert b12["status"] == "approved", "Task 3.3"
    reversed_order = list(reversed(entries))
    for mib in (vram_tiers.floor_mib(8), 8192, vram_tiers.floor_mib(12), 16303, None):
        def card(m: int | None = mib) -> dict | None:
            return acc(m) if m else None
        for order in (entries, reversed_order):
            for on in (False, True):
                found = catalog.entry_for_identifier(ident, HOST, order, on, card)
                assert found["id"] == ID_12B, (mib, on, found["id"])
    approve(a8, 8)
    assert validate(entries) == [], "one approved entry per model key per GPU class (F4)"
    for mib, want in ((vram_tiers.floor_mib(8), ID_8A), (8192, ID_8A),
                      (vram_tiers.floor_mib(12), ID_12B), (12282, ID_12B)):
        def thunk(m=mib):
            return acc(m)
        for order in (entries, list(reversed(entries))):
            found = catalog.entry_for_identifier(ident, HOST, order, False, thunk)
            assert found["id"] == want, (mib, found["id"])
    twin = copy.deepcopy(a8)
    twin["id"] = "twin-8gb"
    assert any("model_key 'qwen3.5-9b' in class cuda-8gb" in p
               for p in validate(entries + [twin])), "one key twice in one class is refused"


# ---- C13 --------------------------------------------------------------------------------------
def c13_12b_is_the_approved_12gb_tier_entry():
    with open(catalog.catalog_path(), encoding="utf-8") as f:
        assert catalog.validate_doc(json.load(f)) == [], "the shipped catalog validates"
    entries = pf.shipped()
    got = by_id(entries)
    e = got[APPROVED_12]
    assert (e["status"], e["role"]) == ("approved", "chat")
    (rec,) = e["tested"]
    assert catalog.tested_record_problems(rec) == [], catalog.tested_record_problems(rec)
    assert (rec["result"], rec["accelerator"], rec["host"]) == ("pass", "cuda",
                                                                "maintainer-laptop")
    assert rec["cap"] == CAP_12B, rec["cap"]
    assert all(run in rec["evidence"] for run in RUNS_12B), rec["evidence"]
    measured_on = catalog.gpu_class({"accelerator": "cuda", "vram_mib": rec["vram_mib"]})
    assert measured_on == "cuda-16gb", "measured on a 16 GB card held to the 12 GB budget"
    # FR-5: the tier floor, cuda, a context IgorLM's input floor fits, every cap within.
    assert e["requires"]["min_vram_mib"] == vram_tiers.floor_mib(12)
    assert e["requires"]["accelerator"] == "cuda"
    assert e["load"]["context_length"] >= context_fit.min_chat_context()
    # The runtime floor is the pass record's runtime (user decision 2026-11-30), the 172K's
    # rule: the oldest runtime with a recorded pass.
    assert e["runtime"]["min_version"] == "2.83.0"
    assert catalog.parse_tested_runtime(rec["runtime"])[1] == e["runtime"]["min_version"]
    assert catalog.entry_class(e) == "cuda-12gb"
    twelve = [x["id"] for x in entries if x["status"] == "approved" and x["role"] == "chat"
              and catalog.entry_class(x) == "cuda-12gb"]
    assert twelve == [APPROVED_12], twelve
    assert catalog.tier_facts(e)["label"] == vram_tiers.tier_label(12)
    for mib in (vram_tiers.floor_mib(12), 12282, 12288):
        assert catalog.chat_for_machine(entries, acc(mib))["id"] == APPROVED_12, mib
    # The user dropped 12A (2026-11-29/30): it stays a candidate, unrecorded.
    assert (got[ID_12A]["status"], got[ID_12A]["tested"]) == ("candidate", [])


TESTS = [c1_the_shipped_catalog_holds_the_campaign,
         c2_file_identity_is_the_hugging_face_metadata,
         c3_every_campaign_candidate_has_every_pin_set,
         c4_the_gpu_placement_of_each_candidate,
         c5_12c_is_the_approved_file_and_measurement_only,
         c6_a_measurement_only_entry_is_never_approved,
         c7_no_approved_entry_changed,
         c8_candidates_stay_behind_the_setting,
         c9_selection_and_installer_pins_are_byte_identical,
         c9_the_shared_identifier_still_names_the_approved_entry,
         c10_the_bench_hosts_have_the_memory_each_candidate_requires,
         c11_each_candidate_card_names_its_tier,
         c12_8a_and_12b_share_a_key_in_two_classes,
         c13_12b_is_the_approved_12gb_tier_entry]


def main():
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:                                   # report and go on
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        shutil.rmtree(_SANDBOX, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
