#!/usr/bin/env python3
"""The 64K candidate entry: the approved chat model at a smaller context, sharing its file
(feature_igorlm_bench OD-C4 (a), decided 2026-11-24; OD-C2: a candidate with every load pin
set may be benchmarked).

Two catalog entries now pin one file and one model key, so both get the same catalog
identifier (`<host>-<model_key>`, D-C15). These tests pin what that must never confuse:

  * T-CV1: the shipped 64K entry is the approved 172K entry with only its id, status,
    display name, context length, test records and notes changed, and its
    requires.min_vram_mib the 16 GB tier floor (feature_vram_tiers Task 3.1, candidate
    16S); it is a candidate with no pass record, and every load pin is set
    (bench_session.unpinned() is empty);
  * T-CV2: every approved-only surface still names the 172K entry, whatever the order of the
    entries: approved_chat() (setup's S13-S15), installer_pins(), model_profiles.role_entry(),
    and the candidate has no approved profile (resolve() says "none", so S16 skips it); the
    catalog-candidates Setting off hides it (visible());
  * T-CV3: the shared identifier resolves to the APPROVED entry in any catalog order, with
    candidates on or off (the healer's identity: entry_for_identifier());
  * T-CV4 and T-CV5: the validator refuses two approved entries sharing a model key (the
    identifier would name two pin sets), and two entries pinning one path with a different
    size or sha256 (the hash cache is keyed by path);
  * T-CV6: one verified file serves both entries: state_of() is "verified" for both,
    disk_need_bytes() is 0 and the card's Install has nothing to download (Verify when the
    file is on disk but not yet hashed);
  * T-CV7: the candidate's card offers neither "Add to my list" nor "Load now": the identity
    port names the approved entry for that identifier, so the healer would load the approved
    settings; the reason says so and names the bench. The same holds for the measurement-only
    12C candidate of the same file (feature_vram_tiers Task 3.1);
  * T-CV8: `bench --profile <64K id>` resolves the entry, and its load plan asks for 65536;
  * T-CV9: the bench probe names the shared file as the session's entry when one is given,
    else as the approved entry, in any order;
  * T-CV10: state_of() over one loaded instance of the shared identifier: the entry whose
    pins match reads "loaded as pinned", the other "loaded differently" naming the context.

Nothing is mocked. The identity port given to catalog_panel.LocationRule is the same
composition as server._catalog_identity (catalog.entry_for_identifier and visible() over the
catalog), as plain data; model files are sparse temp files of the pinned size and the hash
cache is data (nothing is hashed). No live service, `lms` or real LM Studio home is touched.

Run: python3 tests/test_catalog_ctx_variant.py
"""
import copy
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import sparse_file  # noqa: E402

os.environ["IGORLM_BALANCER"] = "http://127.0.0.1:9/v1"     # never the user's balancer
os.environ.pop("IGORLM_CATALOG_FILE", None)
from igorlm import bench_probe  # noqa: E402
from igorlm import bench_session  # noqa: E402
from igorlm import bench_session_client  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import catalog_panel as cp  # noqa: E402
from igorlm import model_profiles  # noqa: E402
from igorlm import vram_tiers  # noqa: E402

SHIPPED = os.path.join(ROOT, "igorlm", "approved_models.json")
CHAT_ID = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
CTX_ID = "qwen3.6-35b-a3b-ud-iq3xxs-64k"
# feature_vram_tiers Task 3.1, candidate 12C: the same file at a partial-GPU ratio, measurement
# only; its card must offer neither Add to my list nor Load now either (T-CV7).
PARTIAL_ID = "qwen3.6-35b-a3b-ud-iq3xxs-64k-partial"
CHAT_KEY = "qwen3.6-35b-a3b"
HOST = "test-laptop"
# The only fields the 64K entry may differ in from the approved one (T-CV1).
OWN_FIELDS = {"id", "status", "display_name", "load", "requires", "tested", "notes"}
MACHINE = {"kind": "cuda", "vram_mib": 16303, "unified_mib": None, "gpu": "NVIDIA test GPU"}


def _shipped() -> list[dict]:
    entries, problems = catalog.load(SHIPPED)
    assert problems == [], problems
    return entries


def _by_id(entries: list[dict]) -> dict[str, dict]:
    return {e["id"]: e for e in entries}


def _doc() -> dict:
    with open(SHIPPED, encoding="utf-8") as f:
        return json.load(f)


def _identity(entries: list[dict], candidates_on: bool = True):
    """server._catalog_identity's composition over `entries` on HOST, as a port."""
    def identity(identifier=None, *, entry_id=None):
        if entry_id is not None:
            found = next((e for e in catalog.visible(entries, candidates_on)
                          if e["id"] == entry_id), None)
            return (found, catalog.identifier_for(found, HOST)) if found else None
        found = catalog.entry_for_identifier(identifier, HOST, entries, candidates_on)
        return (found, identifier) if found else None
    return identity


def _sparse(models_dir: str, pin: dict) -> str:
    path = catalog.pinned_path(models_dir, pin)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sparse_file.make(path, pin["size"])
    return path


def _cache_for(path: str, sha256: str) -> dict:
    return {path: catalog.cache_row(os.stat(path), sha256, "2026-11-24T00:00:00Z")}


# ---- T-CV1 ------------------------------------------------------------------------------------
def t_cv1_the_64k_entry_is_the_approved_entry_at_65536_as_an_untested_candidate():
    by_id = _by_id(_shipped())
    approved, ctx = by_id[CHAT_ID], by_id[CTX_ID]
    assert ctx["status"] == "candidate" and ctx["tested"] == [], "never tested: a candidate"
    assert ctx["role"] == "chat"
    assert ctx["load"]["context_length"] == 65536
    assert {k: v for k, v in ctx["load"].items() if k != "context_length"} == \
        {k: v for k, v in approved["load"].items() if k != "context_length"}
    assert ctx["load"]["kv_cache"] == {"k": "q8_0", "v": "q8_0"}
    assert bench_session.unpinned(ctx) == [], "OD-C2: every load pin set"
    for key in set(approved) - OWN_FIELDS:
        assert ctx[key] == approved[key], key
    # feature_vram_tiers Task 3.1 (16S): its min_vram_mib is the 16 GB tier floor; the rest of
    # requires is the approved entry's.
    assert ctx["requires"] == dict(approved["requires"], min_vram_mib=vram_tiers.floor_mib(16))
    assert set(ctx) == set(approved), set(ctx) ^ set(approved)
    assert "64K" in ctx["display_name"] and ctx["notes"]


# ---- T-CV2 ------------------------------------------------------------------------------------
def t_cv2_approved_only_surfaces_still_name_the_172k_entry_in_any_order():
    entries = _shipped()
    ctx = _by_id(entries)[CTX_ID]
    for order in (entries, list(reversed(entries))):
        assert catalog.approved_chat(order)["id"] == CHAT_ID
        pins = dict(catalog.installer_pins(order))
        assert pins["CHAT_CTX"] == "172032" and pins["CHAT_MODEL"] == CHAT_KEY
        assert model_profiles.role_entry(order, "chat", CHAT_KEY)["id"] == CHAT_ID
    assert CTX_ID not in [e["id"] for e in catalog.visible(entries, False)]
    assert CTX_ID in [e["id"] for e in catalog.visible(entries, True)]
    assert model_profiles.profiles(ctx) == []
    with tempfile.TemporaryDirectory() as state:
        assert model_profiles.resolve(ctx, MACHINE, state=state)["status"] == model_profiles.NONE
    assert catalog.fit(ctx, {"os": "linux", "accelerator": MACHINE,
                             "runtime": None})[0] == catalog.UNTESTED


# ---- T-CV3 ------------------------------------------------------------------------------------
def t_cv3_the_shared_identifier_resolves_to_the_approved_entry_in_any_order():
    entries = _shipped()
    by_id = _by_id(entries)
    ident = catalog.identifier_for(by_id[CHAT_ID], HOST)
    assert catalog.identifier_for(by_id[CTX_ID], HOST) == ident, "one identifier, D-C15"
    for order in (entries, list(reversed(entries))):
        for candidates_on in (False, True):
            found = catalog.entry_for_identifier(ident, HOST, order, candidates_on)
            assert found["id"] == CHAT_ID, (candidates_on, [e["id"] for e in order])


# ---- T-CV4, T-CV5 -----------------------------------------------------------------------------
def t_cv4_the_validator_refuses_two_approved_entries_sharing_a_model_key():
    doc = _doc()
    assert catalog.validate_doc(doc) == []
    approved = next(e for e in doc["entries"] if e["id"] == CHAT_ID)
    ctx = next(e for e in doc["entries"] if e["id"] == CTX_ID)
    ctx.update(status="approved", tested=copy.deepcopy(approved["tested"]))
    problems = catalog.validate_doc(doc)
    assert any("model_key" in p and CHAT_ID in p and CTX_ID in p for p in problems), problems
    # feature_vram_tiers FR-5: both are also approved chat entries of class cuda-16gb, which
    # the one-approved-chat-entry-per-class rule names too; nothing else is wrong.
    assert any("cuda-16gb" in p and CHAT_ID in p and CTX_ID in p for p in problems), problems
    assert len(problems) == 2, problems
    ctx["model_key"] = "another-key"           # a different key: no shared identifier
    assert not any("model_key" in p for p in catalog.validate_doc(doc))


def t_cv5_the_validator_refuses_one_path_pinned_with_two_hashes_or_sizes():
    for field, value in (("sha256", "0" * 64), ("size", 1)):
        doc = _doc()
        ctx = next(e for e in doc["entries"] if e["id"] == CTX_ID)
        ctx["files"][0][field] = value
        problems = catalog.validate_doc(doc)
        path = ctx["files"][0]["path"]
        assert any(path in p and CHAT_ID in p and CTX_ID in p for p in problems), \
            (field, problems)


def t_cv11_the_cross_entry_rules_cover_repeats_and_report_once():
    """The quality gate's M1, L1 and L2: a path pinned twice inside one entry with another hash
    is refused, also when a second entry agrees with its first pin; two approved entries that
    share an id are reported once (the duplicate id); the shared-identifier text names the
    owner as approved only when it is."""
    doc = _doc()
    ctx = next(e for e in doc["entries"] if e["id"] == CTX_ID)
    path = ctx["files"][0]["path"]
    ctx["files"].append(dict(ctx["files"][0], sha256="0" * 64))
    problems = catalog.validate_doc(doc)
    assert any(path in p and CTX_ID in p and "twice" in p for p in problems), problems
    doc = _doc()
    approved = next(e for e in doc["entries"] if e["id"] == CHAT_ID)
    approved["files"].append(dict(approved["files"][0], sha256="0" * 64))
    problems = catalog.validate_doc(doc)
    assert any(path in p and CHAT_ID in p and "twice" in p for p in problems), problems
    assert not any("different size or sha256" in p and CTX_ID in p for p in problems), problems
    doc = _doc()
    twin = copy.deepcopy(next(e for e in doc["entries"] if e["id"] == CHAT_ID))
    doc["entries"].append(twin)
    problems = catalog.validate_doc(doc)
    assert [p for p in problems if "duplicate id" in p] and \
        not [p for p in problems if "both approved" in p], problems
    by_id = _by_id(_shipped())
    owner = dict(by_id[CHAT_ID], status="candidate")
    text = catalog.shared_identifier_text(by_id[CTX_ID], owner, "h-" + CHAT_KEY)
    assert "approved" not in text and CHAT_ID in text, text
    text = catalog.shared_identifier_text(by_id[CTX_ID], by_id[CHAT_ID], "h-" + CHAT_KEY)
    assert "approved entry " + CHAT_ID in text, text


# ---- T-CV6 ------------------------------------------------------------------------------------
def t_cv6_one_verified_file_serves_both_entries_with_nothing_to_download():
    by_id = _by_id(_shipped())
    approved, ctx = by_id[CHAT_ID], by_id[CTX_ID]
    pin = approved["files"][0]
    with tempfile.TemporaryDirectory() as models_dir:
        path = _sparse(models_dir, pin)
        unhashed = {"models_dir": models_dir, "hash_cache": {}}
        st = catalog.state_of(ctx, unhashed)
        assert st["state"] == catalog.UNVERIFIED, st
        card = cp.install_state(ctx, (catalog.FITS, ""), {"ok": True}, st)
        assert (card["label"], card["download_bytes"]) == ("Verify", 0), card
        assert catalog.disk_need_bytes(ctx, models_dir) == 0
        facts = {"models_dir": models_dir, "hash_cache": _cache_for(path, pin["sha256"])}
        for e in (approved, ctx):
            st = catalog.state_of(e, facts)
            assert st["state"] == catalog.VERIFIED, (e["id"], st)
            assert catalog.files_verified(e, models_dir, facts["hash_cache"])
        card = cp.install_state(ctx, (catalog.FITS, ""), {"ok": True},
                                catalog.state_of(ctx, facts))
        assert not card["enabled"] and card["reason"] == cp.VERIFIED_NOTE, card
        assert card["download_bytes"] == 0


# ---- T-CV7 ------------------------------------------------------------------------------------
def _card_facts(entries: list[dict], models_dir: str, cache: dict, listed: bool) -> dict:
    ident = catalog.identifier_for(entries[0], HOST)
    return {"models_dir": models_dir, "hash_cache": cache, "ps_rows": [],
            "v1_models": [], "identifiers": {e["id"]: ident for e in entries
                                             if e["role"] == "chat"},
            "listed": [ident] if listed else [], "actions": {"ok": True, "reason": ""},
            "location_rule": cp.LocationRule(_identity(entries), models_dir, cache, []),
            "selection": {"entries": []}, "engine_list": [], "discovery_url": "",
            "autoload": ident if listed else None, "stack": None}


def t_cv7_the_candidate_card_offers_no_add_and_no_load_now():
    for cid in (CTX_ID, PARTIAL_ID):
        _t_cv7_for(cid)


def _t_cv7_for(cid: str) -> None:
    entries = list(reversed(_shipped()))          # the candidate before the approved entry
    by_id = _by_id(entries)
    approved, ctx = by_id[CHAT_ID], by_id[cid]
    pin = approved["files"][0]
    with tempfile.TemporaryDirectory() as models_dir:
        cache = _cache_for(_sparse(models_dir, pin), pin["sha256"])
        facts = _card_facts([approved, ctx], models_dir, cache, listed=False)
        add = cp.add_state(ctx, catalog.state_of(ctx, facts), facts)
        assert add["shown"] and not add["enabled"] and add["plan"] is None, add
        assert CHAT_ID in add["reason"] and f"bench --profile {cid}" in add["reason"], add
        own = cp.add_state(approved, catalog.state_of(approved, facts), facts)
        assert own["shown"] and own["enabled"] and own["plan"], own
        facts = _card_facts([approved, ctx], models_dir, cache, listed=True)
        now = cp.load_now_state(ctx, catalog.state_of(ctx, facts), facts)
        assert now["shown"] and not now["enabled"], now
        assert CHAT_ID in now["reason"] and f"bench --profile {cid}" in now["reason"], now
        own = cp.load_now_state(approved, catalog.state_of(approved, facts), facts)
        assert own["shown"] and own["enabled"], own


# ---- T-CV8 ------------------------------------------------------------------------------------
def t_cv8_bench_profile_resolves_the_64k_candidate_and_loads_65536():
    entries = _shipped()
    ctx = bench_session_client.resolve(CTX_ID, entries)
    assert ctx["id"] == CTX_ID
    assert bench_session_client.resolve(CTX_ID)["id"] == CTX_ID, "the shipped catalog"
    ident = catalog.identifier_for(ctx, HOST)
    plan = catalog.load_plan(ctx, ident, catalog.LMS_CAPS)
    i = plan.argv.index("--context-length")
    assert plan.argv[i + 1] == "65536", plan.argv
    approved = _by_id(entries)[CHAT_ID]
    assert plan.config == catalog.load_plan(approved, ident, catalog.LMS_CAPS).config, \
        "the same K/V pins: one per-model defaults file, one content"


# ---- T-CV9 ------------------------------------------------------------------------------------
def t_cv9_the_probe_names_the_shared_file_by_session_else_approved():
    entries = _shipped()
    pin = _by_id(entries)[CHAT_ID]["files"][0]
    with tempfile.TemporaryDirectory() as models_dir:
        path = catalog.pinned_path(models_dir, pin)
        for order in (entries, list(reversed(entries))):
            assert bench_probe._entry_for(path, models_dir, order) == CHAT_ID
            assert bench_probe._entry_for(path, models_dir, order, CTX_ID) == CTX_ID
            assert bench_probe._entry_for(path, models_dir, order, CHAT_ID) == CHAT_ID


# ---- T-CV10 -----------------------------------------------------------------------------------
def _loaded_facts(entries, models_dir, cache, ident, context):
    row = {"identifier": ident, "modelKey": CHAT_KEY, "path": entries[0]["files"][0]["path"],
           "status": "idle"}
    v1 = [{"key": CHAT_KEY, "loaded_instances": [
        {"id": ident, "config": {"context_length": context, "parallel": 1,
                                 "flash_attention": True, "offload_kv_cache_to_gpu": True}}]}]
    return {"models_dir": models_dir, "hash_cache": cache, "ps_rows": [row], "v1_models": v1,
            "identifiers": {e["id"]: ident for e in entries}, "listed": [ident]}


def t_cv10_one_loaded_instance_reads_as_pinned_for_one_entry_and_differently_for_the_other():
    entries = [e for e in _shipped() if e["role"] == "chat"]
    by_id = _by_id(entries)
    approved, ctx = by_id[CHAT_ID], by_id[CTX_ID]
    pin = approved["files"][0]
    ident = catalog.identifier_for(approved, HOST)
    with tempfile.TemporaryDirectory() as models_dir:
        cache = _cache_for(_sparse(models_dir, pin), pin["sha256"])
        for context, pinned, other in ((172032, approved, ctx), (65536, ctx, approved)):
            facts = _loaded_facts(entries, models_dir, cache, ident, context)
            assert catalog.state_of(pinned, facts)["state"] == catalog.IN_LIST, context
            st = catalog.state_of(other, facts)
            assert st["state"] == catalog.LOADED_DIFFERENTLY, (context, st)
            assert st["diff"] == {"context_length": {
                "pinned": other["load"]["context_length"], "loaded": context}}, st["diff"]


TESTS = [
    t_cv1_the_64k_entry_is_the_approved_entry_at_65536_as_an_untested_candidate,
    t_cv2_approved_only_surfaces_still_name_the_172k_entry_in_any_order,
    t_cv3_the_shared_identifier_resolves_to_the_approved_entry_in_any_order,
    t_cv4_the_validator_refuses_two_approved_entries_sharing_a_model_key,
    t_cv5_the_validator_refuses_one_path_pinned_with_two_hashes_or_sizes,
    t_cv6_one_verified_file_serves_both_entries_with_nothing_to_download,
    t_cv7_the_candidate_card_offers_no_add_and_no_load_now,
    t_cv8_bench_profile_resolves_the_64k_candidate_and_loads_65536,
    t_cv9_the_probe_names_the_shared_file_by_session_else_approved,
    t_cv10_one_loaded_instance_reads_as_pinned_for_one_entry_and_differently_for_the_other,
    t_cv11_the_cross_entry_rules_cover_repeats_and_report_once,
]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001 - the runner reports every failure by name
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
