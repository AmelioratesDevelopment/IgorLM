#!/usr/bin/env python3
"""feature_vram_tiers Phase 2: tier-aware catalog, profiles and selection (no model loads).

Pinned here (the plan's Test Plan IDs):

  * T-7   gpu_class() of a pass record with cap.tier_gb 12 and vram_mib 16303 is cuda-12gb;
          without cap it is cuda-16gb (the card it was measured on).
  * T-8   profiles() of an approved entry with a capped pass record is one profile
          `<id>/cuda-12gb`; approved_profile_for() on a 16,303 MiB machine returns it when no
          16 GB profile exists (D-2: the largest class below).
  * T-9   validate_doc(): an approved capped chat entry with min_vram_mib other than the tier
          floor, an accelerator other than cuda, a context below 32,768, or a cap `over` /
          `unmeasured` is each a named problem; a cap that disagrees with itself (floor,
          budget, allowance, headroom, verdict) is refused too (R7).
  * T-10  two approved chat entries both classed cuda-12gb are a problem; one 12 GB and one
          16 GB entry are valid.
  * T-11  chat_for_machine() over approved 4/8/12/16 entries: 3,900 -> 4, 6,144 -> 4,
          8,192 -> 8, 11,264 -> 8, 12,282 -> 12, 12,288 -> 12, 16,303 -> 16, 24,576 -> 16.
  * T-12  no machine, kind none, Metal or unknown -> the largest-class approved entry (today's
          answer); a recognised 2,048 MiB card -> the smallest (decision 2); the order of the
          entries never changes a result.
  * T-13  installer_pins(entries, machine) names the 12 GB entry's CHAT_* for a 12,288 MiB
          machine; the setup checklist's approved_chat fact is that entry.
  * T-14  the catalog card, the profiles block and the TUI card of a capped approved entry carry
          the tier line and the measured-on caveat from vram_tiers.caveat(); an uncapped
          entry carries neither (no "tier" key at all); both pages render it.
  * NFR-4 a candidate whose cap is over budget or unmeasured gets no tier line and no caveat.
  * class floor: a card with exactly a tier's floor (its entry's requires.min_vram_mib) is of
          that class (gpu_class compares in whole MiB, catalog.class_floor_mib, the floor
          vram_tiers.floor_mib reads).
  * merge  catalog holds no copy of vram_tiers' or context_fit's numbers: a pass record's cap
          is vram_tiers.CAP_KEYS plus `runs`, the tiers, allowance and verdicts are vram_tiers',
          the context minimum is context_fit.min_chat_context().
  * RT-1  with the shipped catalog no card read, no GPU and every card of 16 GB or more get
          the approved 172K entry, from approved_chat, chat_for_machine, installer_pins and the
          setup input alike (the no-card pins byte-identical); since Task 3.3 a smaller CUDA
          card gets 12B, the 12 GB tier's approved entry. A capped 16 GB candidate never
          displaces the 172K; approving one beside it is refused; only the explicit catalog
          edit (approve the capped entry AND demote the 172K) moves the 16 GB pick.
  * RT-2  the shipped uncapped pass records derive the same profile ids and classes; 12B's
          capped record adds `<id>/cuda-12gb`, the only shipped tier line.
  * EC-5  CPU-only or Metal (no entry of its kind): no tier, today's answer; a cuda card below
          every approved entry (3,000 or 6,144 MiB beside 8 and 16 GB entries) gets the
          SMALLEST approved entry (user decision 2026-11-25 (2)), and setup's S11 warns that it
          does not fit while doctor's profile line says "No approved profile".
  * EC-6  a Windows 12 GB machine whose tier entry has only Linux records gets the 12 GB entry
          (class only, never fit()); fit() still says untested here.
  * EC-7  two approved entries with one model_key in different GPU classes are accepted (user
          decision 2026-11-25 (1): one approved entry per model key PER GPU CLASS); in one class,
          or with a vision or unclassifiable entry, they are still refused.
  * D1    the future catalog (the 64K approved with a capped 16 GB pass record, the 172K
          re-classed to 24 GB+ by requires.min_vram_mib 23,347): valid; 16 GB cards get the
          64K (smaller cards the shipped 12B), 24 GB and up the 172K, in the selection, the
          installer pins and the one identity (entry_for_identifier, which reads the machine
          only when two approved entries share the identifier). The shipped catalog keeps the
          172K for 16 GB (RT-1).
  * EC-8  a cap with tier_gb 6 or 10 is a validator problem naming 4, 8, 12, 16.

Real catalog documents and real functions; nothing is mocked, nothing touches a live service,
LM Studio, nvidia-smi or the user's state (HOME is a temp dir).

Run: python3 tests/test_tier_select.py
"""
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
_SANDBOX = tempfile.mkdtemp(prefix="igorlm-tiers-")
os.environ["HOME"] = os.path.join(_SANDBOX, "home")
os.makedirs(os.environ["HOME"])
for _knob in ("IGORLM_VISION_PLACEMENT", "IGORLM_VISION_CTX", "IGORLM_CATALOG_FILE"):
    os.environ.pop(_knob, None)
import profile_fixtures as pf  # noqa: E402
from igorlm import catalog  # noqa: E402
from igorlm import catalog_panel as cp  # noqa: E402
from igorlm import model_profiles as mp  # noqa: E402
from igorlm import profiles_api  # noqa: E402
from igorlm import tui_view as tv  # noqa: E402
from igorlm import context_fit  # noqa: E402
from igorlm import vram_tiers  # noqa: E402
from igorlm import setup_check as sc  # noqa: E402

CHAT_ID = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
CTX_ID = "qwen3.6-35b-a3b-ud-iq3xxs-64k"
TIER_12_ID = "qwen3.5-9b-q8_0-64k"      # 12B, the 12 GB tier's approved entry (Task 3.3)
# The plan's § Tier budgets table, literally (floor = 0.95 x tier GiB; budget = floor - 1,024).
FLOORS = {4: 3891, 8: 7782, 12: 11673, 16: 15564}
BUDGETS = {4: 2867, 8: 6758, 12: 10649, 16: 14540}
ALL_SIZES = (None, 2048, 3900, 6144, 8192, 11264, 12282, 12288, 16303, 24576)


def acc(mib, kind="cuda"):
    """A machine's accelerator dict (catalog.fit()'s machine["accelerator"])."""
    return {"kind": kind, "vram_mib": mib, "unified_mib": None, "gpu": "test GPU"}


def machine(mib, os_name="linux"):
    """catalog.fit()'s machine facts."""
    return {"os": os_name, "accelerator": acc(mib),
            "runtime": {"name": "llama.cpp-linux-x86_64-nvidia-cuda12-avx2", "version": "2.31.2"}}


def cap(tier, peak=None, **over):
    """A run's cap block (FR-2) plus the run ids a pass record carries (R7)."""
    budget = BUDGETS[tier]
    peak = budget - 500 if peak is None else peak
    block = {"tier_gb": tier, "floor_mib": FLOORS[tier], "allowance_mib": 1024,
             "budget_mib": budget, "footprint_peak_mib": peak, "headroom_mib": budget - peak,
             "verdict": "within" if peak <= budget else "over", "method": "measured",
             "runs": ["run-a", "run-b"]}
    block.update(over)
    return block


def tier_entry(tier, status="approved", ctx=65536, **cap_over):
    """An approved chat entry measured on a 16,303 MiB card held to `tier`."""
    e = pf.chat()
    e.update(id=f"tier-{tier}gb-test", model_key=f"tier-model-{tier}", status=status,
             display_name=f"Tier {tier} test model")
    e["load"]["context_length"] = ctx
    e["requires"]["min_vram_mib"] = FLOORS[tier]
    e["tested"] = [pf.record(cap=cap(tier, **cap_over), evidence="bench run-a, run-b")]
    return e


def doc(entries):
    return {"schema": catalog.SCHEMA, "entries": entries}


def tiers():
    """A valid catalog with approved 4/8/12/16 chat entries and the shipped vision entry."""
    entries = [tier_entry(t) for t in (4, 8, 12, 16)] + [pf.approved_vision()]
    assert catalog.validate_doc(doc(entries)) == [], catalog.validate_doc(doc(entries))
    return entries


def problems_of(entries):
    return catalog.validate_doc(doc(entries))


# ---- T-7, T-8, RT-2: the class of a capped record -------------------------------------------
def t7_a_capped_record_is_classed_by_its_tier():
    rec = pf.record(vram_mib=16303, cap=cap(12))
    assert catalog.gpu_class(rec) == "cuda-12gb"
    assert mp.gpu_class(rec) == "cuda-12gb", "model_profiles keeps the one spelling"
    assert catalog.gpu_class(pf.record(vram_mib=16303)) == "cuda-16gb", "no cap: the card"
    assert catalog.gpu_class(acc(16303)) == "cuda-16gb", "a machine dict never has a cap"


def t8_profiles_of_a_capped_entry_and_d2_selection():
    e = tier_entry(12)
    got = mp.profiles(e)
    assert [p["id"] for p in got] == ["tier-12gb-test/cuda-12gb"], got
    assert got[0]["gpu_class"] == "cuda-12gb"
    picked = mp.approved_profile_for(e, acc(16303))
    assert picked and picked["id"] == "tier-12gb-test/cuda-12gb", picked
    assert mp.approved_profile_for(e, acc(8192)) is None, "a smaller card has no profile here"


def rt2_shipped_records_derive_the_same_profiles():
    ids = sorted(p["id"] for e in pf.shipped() for p in mp.profiles(e))
    assert ids == sorted([f"{CHAT_ID}/cuda-16gb", "qwen3-vl-4b-instruct-q4km-8k/cuda-16gb",
                          f"{TIER_12_ID}/cuda-12gb"]), ids
    capped = [e["id"] for e in pf.shipped() if catalog.tier_facts(e) is not None]
    assert capped == [TIER_12_ID], "only 12B's record is capped (Task 3.3)"


# ---- T-9, T-10, EC-7, EC-8: the validator's tier rules ---------------------------------------
def _has(problems, *words):
    return any(all(w in p for w in words) for p in problems)


def t9_each_broken_tier_rule_is_a_named_problem():
    e = tier_entry(12)
    e["requires"]["min_vram_mib"] = 12000
    got = problems_of([e])
    assert _has(got, "tier-12gb-test", "requires.min_vram_mib", "11673"), got
    e = tier_entry(12)
    e["requires"]["accelerator"] = "metal"
    assert _has(problems_of([e]), "tier-12gb-test", "requires.accelerator", "cuda")
    e = tier_entry(12, ctx=16384)
    assert _has(problems_of([e]), "tier-12gb-test", "context_length", "32768")
    over = tier_entry(12, peak=BUDGETS[12] + 1)
    assert _has(problems_of([over]), "tier-12gb-test", "verdict", "within"), problems_of([over])
    unmeasured = tier_entry(12, footprint_peak_mib=None, headroom_mib=None, verdict="unmeasured")
    assert _has(problems_of([unmeasured]), "tier-12gb-test", "verdict", "within")
    assert problems_of([tier_entry(12, ctx=32768)]) == [], "32,768 is the minimum, allowed"
    assert problems_of([tier_entry(12, peak=BUDGETS[12])]) == [], "EC-10: equal is within"


def t9_a_cap_that_disagrees_with_itself_is_refused():
    bad = {"floor_mib": 12000, "allowance_mib": 0, "budget_mib": 9999, "headroom_mib": 7,
           "verdict": "over", "method": "estimated", "runs": []}
    for key, value in bad.items():
        got = problems_of([tier_entry(12, **{key: value})])
        assert _has(got, "tier-12gb-test", f"cap.{key}"), (key, got)
    rec_only = tier_entry(12)
    rec_only["tested"][0]["accelerator"] = "none"
    assert _has(problems_of([rec_only]), "tested[0].cap", "cuda"), problems_of([rec_only])
    two = tier_entry(12)
    two["tested"].append(pf.record(cap=cap(8)))
    assert _has(problems_of([two]), "tier-12gb-test", "one tier"), problems_of([two])
    extra = tier_entry(12)
    extra["tested"][0]["cap"]["guess"] = 1
    assert _has(problems_of([extra]), "cap.guess", "unknown key")
    nulled = tier_entry(12)
    nulled["tested"][0]["cap"] = None
    assert _has(problems_of([nulled]), "tested[0].cap", "must be set")


def t9_a_candidate_may_carry_an_over_cap():
    """A screened-out candidate's evidence is still evidence; only approval needs `within`."""
    cand = tier_entry(12, status="candidate", peak=BUDGETS[12] + 300)
    assert problems_of([cand]) == [], problems_of([cand])


def t10_one_approved_chat_entry_per_class():
    a, b = tier_entry(12), tier_entry(12)
    b.update(id="tier-12gb-other", model_key="tier-model-12-other")
    got = problems_of([a, b])
    assert _has(got, "tier-12gb-test", "tier-12gb-other", "cuda-12gb"), got
    assert problems_of([tier_entry(12), tier_entry(16)]) == []
    shipped_plus_16 = pf.shipped() + [tier_entry(16)]
    assert _has(problems_of(shipped_plus_16), CHAT_ID, "tier-16gb-test", "cuda-16gb"), \
        "a capped 16 GB entry cannot be approved beside the 172K entry"


def ec7_one_model_key_in_two_classes_is_accepted_in_one_class_refused():
    a, b = tier_entry(8), tier_entry(12)
    b["model_key"] = a["model_key"]
    assert problems_of([a, b]) == [], problems_of([a, b])
    c = tier_entry(12)
    c.update(id="tier-12gb-other", model_key=a["model_key"])
    got = problems_of([a, b, c])
    assert _has(got, "tier-12gb-test", "tier-12gb-other", "model_key", "cuda-12gb",
                "at most one approved entry per model key per GPU class"), got
    assert not _has(got, "tier-8gb-test", "model_key"), got


def ec7_a_vision_or_unclassifiable_entry_still_owns_its_key():
    vision, other = pf.approved_vision(), pf.approved_vision()
    other.update(id="vision-other")
    other["files"] = [dict(f, path="other/" + f["path"]) for f in other["files"]]
    assert _has(problems_of([vision, other]), "vision-other", "model_key"), \
        problems_of([vision, other])
    sixteen, loose = tier_entry(16), pf.chat()
    loose.update(id="loose-chat", model_key=sixteen["model_key"])
    loose["requires"]["min_vram_mib"] = 0
    loose["tested"] = [pf.record(vram_mib=None)]
    assert catalog.entry_class(loose) is None
    assert _has(problems_of([sixteen, loose]), "loose-chat", "model_key"), \
        problems_of([sixteen, loose])


def ec8_a_cap_tier_outside_the_plan_tiers_is_refused():
    for tier in (6, 10):
        e = tier_entry(12, tier_gb=tier)
        assert _has(problems_of([e]), "cap.tier_gb", "4, 8, 12, 16"), (tier, problems_of([e]))


# ---- T-11, T-12, EC-5, EC-6: the one selection site -------------------------------------------
def _picked(entries, accel):
    got = catalog.chat_for_machine(entries, accel)
    return got and got["id"]


def t11_each_card_gets_the_largest_tier_at_or_below_its_class():
    entries = tiers()
    want = {3900: 4, 6144: 4, 8192: 8, 11264: 8, 12282: 12, 12288: 12, 16303: 16, 24576: 16}
    for mib, tier in want.items():
        got = _picked(entries, acc(mib))
        assert got == f"tier-{tier}gb-test", (mib, got)


def t12_no_class_gives_the_largest_and_order_never_matters():
    entries = tiers()
    for accel in (None, {}, acc(None, kind="none"), acc(None), acc(None, kind="unknown"),
                  {"kind": "metal", "vram_mib": None, "unified_mib": 32768, "gpu": "M"}):
        assert _picked(entries, accel) == "tier-16gb-test", accel
    assert _picked(entries, acc(2048)) == "tier-4gb-test", "decision 2: the smallest"
    assert catalog.approved_chat(entries)["id"] == "tier-16gb-test"
    for order in (list(reversed(entries)), entries[2:] + entries[:2], entries[1::2] + entries[::2]):
        for mib in ALL_SIZES:
            accel = acc(mib) if mib else None
            assert _picked(order, accel) == _picked(entries, accel), (mib, [e["id"] for e in order])


def t12_candidates_and_vision_are_never_picked():
    entries = [tier_entry(12, status="candidate"), pf.approved_vision()]
    assert catalog.chat_for_machine(entries, acc(12288)) is None
    assert catalog.approved_chat(entries) is None


def ec5_cpu_and_metal_machines_get_todays_answer():
    entries = [tier_entry(8), tier_entry(16)]
    for accel in (acc(None, kind="none"),
                  {"kind": "metal", "vram_mib": None, "unified_mib": 16384, "gpu": "M"}):
        assert _picked(entries, accel) == "tier-16gb-test", accel


def d2_a_card_below_every_entry_gets_the_smallest():
    """User decision 2026-11-25 (2): a recognised card smaller than every approved entry gets
    the SMALLEST approved entry of its kind, never the largest."""
    entries = [tier_entry(8), tier_entry(16)]
    for mib in (2048, 3000, 3900, 6144, FLOORS[8] - 1):
        assert _picked(entries, acc(mib)) == "tier-8gb-test", mib
        assert _picked(list(reversed(entries)), acc(mib)) == "tier-8gb-test", mib
    assert _picked(entries, acc(FLOORS[8])) == "tier-8gb-test"
    assert _picked(entries, acc(12288)) == "tier-8gb-test"
    assert _picked(entries, acc(16303)) == "tier-16gb-test"
    assert _picked(entries, acc(None)) == "tier-16gb-test", "memory not known: not recognised"


def d2_a_card_too_small_for_its_pick_is_still_warned():
    """setup's S11 warns that the pick does not fit a card below its requires.min_vram_mib,
    and doctor's profile line says "No approved profile" there; a 16 GB card stays OK."""
    tiny = catalog.chat_for_machine(pf.shipped(), acc(4096))
    assert tiny["id"] == TIER_12_ID, "the shipped catalog's smallest approved entry (12B)"
    small = sc._s11({"approved_chat": tiny, "machine": machine(4096)})
    assert small.status == sc.WARN and "4096" in small.detail and "11673" in small.detail, small
    assert "not fit" in small.detail, small
    chat = catalog.chat_for_machine(pf.shipped(), acc(16303))
    assert chat["id"] == CHAT_ID, "a 16 GB card keeps the 172K"
    big = sc._s11({"approved_chat": chat, "machine": machine(16303)})
    assert big.status == sc.OK, big
    edge = sc._s11({"approved_chat": chat, "machine": machine(15800)})
    assert catalog.gpu_class(acc(15800)) == "cuda-16gb" and edge.status == sc.WARN, \
        "a 16 GB-class card below the entry's own 16,000 MiB need is warned too (fit() agrees)"
    state = os.path.join(_SANDBOX, "state-d2")
    os.makedirs(state, exist_ok=True)
    assert mp.resolve(tiny, acc(4096), state=state)["status"] == mp.NONE
    assert mp.resolve(chat, acc(4096), state=state)["status"] == mp.NONE
    assert mp.resolve(chat, acc(16303), state=state)["status"] == mp.APPROVED


def ec6_selection_is_by_class_never_by_fit():
    entries = tiers()
    win = machine(12282, os_name="windows")
    got = cp.machine_chat(entries, win)
    assert got["id"] == "tier-12gb-test", got["id"]
    verdict, _why = catalog.fit(got, win)
    assert verdict == catalog.UNTESTED, "its card still says untested here (D-C3)"


# ---- T-13: the installer and the setup checklist go through it --------------------------------
def _pins(pins):
    return dict(pins)


def t13_installer_pins_and_the_setup_input_follow_the_machine():
    entries = tiers()
    small = _pins(catalog.installer_pins(entries, acc(12288)))
    assert small["CHAT_MODEL"] == "tier-model-12" and small["CHAT_CTX"] == "65536", small
    assert _pins(catalog.installer_pins(entries))["CHAT_MODEL"] == "tier-model-16"
    assert small["VISION_MODEL"] == pf.approved_vision()["model_key"]
    facts = cp.setup_input({"machine": machine(12288), "x": 1}, entries)
    assert facts["approved_chat"]["id"] == "tier-12gb-test" and facts["x"] == 1
    assert cp.setup_input({"machine": None}, entries)["approved_chat"]["id"] == "tier-16gb-test"
    assert cp.setup_input({}, entries)["approved_chat"]["id"] == "tier-16gb-test"


def _below_16(mib, small_id, big_id):
    """The pick a CUDA card of `mib` gets when `small_id` is the only approved entry below the
    16 GB class: a recognised card below the 16 GB floor gets it (its class, or decision (2)'s
    smallest entry); no card read and 16 GB or larger get `big_id`."""
    return small_id if mib and mib < FLOORS[16] else big_id


# ---- RT-1: the shipped catalog keeps the 172K wherever 12B's approval does not apply ----------
def rt1_the_shipped_catalog_picks_the_172k_entry_for_every_machine():
    """No card read, no GPU, and every card of 16 GB or more keep the 172K and the installer's
    byte-identical pins; since Task 3.3 a smaller CUDA card gets 12B."""
    entries = pf.shipped()
    baseline = catalog.installer_pins(entries)
    assert _pins(baseline)["CHAT_MODEL"] == "qwen3.6-35b-a3b"
    assert _pins(baseline)["CHAT_CTX"] == "172032"
    assert catalog.approved_chat(entries)["id"] == CHAT_ID
    for mib in ALL_SIZES:
        accel = acc(mib) if mib else None
        want = _below_16(mib, TIER_12_ID, CHAT_ID)
        assert _picked(entries, accel) == want, mib
        pins = catalog.installer_pins(entries, accel)
        if want == CHAT_ID:
            assert pins == baseline, mib
        else:
            assert (_pins(pins)["CHAT_MODEL"], _pins(pins)["CHAT_CTX"]) == \
                ("qwen3.5-9b", "65536"), mib
        mach = machine(mib) if mib else None
        assert cp.setup_input({"machine": mach}, entries)["approved_chat"]["id"] == want
    assert _picked(entries, acc(None, kind="none")) == CHAT_ID


def rt1_a_capped_16gb_candidate_never_displaces_the_approved_172k():
    """The 16 GB switch the plan's OD-8 describes is a catalog edit, never a code default: a
    measured 64K candidate stays unpicked; approving it beside the 172K is refused (one model
    key, one class); only approving it AND demoting the 172K, in one reviewed edit, moves the
    pick, and then for every machine alike."""
    entries = pf.shipped()
    by_id = {e["id"]: e for e in entries}
    ctx = by_id[CTX_ID]
    ctx["tested"] = [pf.record(cap=cap(16, peak=13900), evidence="bench run-a, run-b")]
    ctx["requires"]["min_vram_mib"] = FLOORS[16]
    assert problems_of(entries) == [], problems_of(entries)
    assert _picked(entries, acc(16303)) == CHAT_ID, "a candidate is never selected"
    assert catalog.approved_chat(entries)["id"] == CHAT_ID
    ctx["status"] = "approved"
    got = problems_of(entries)
    assert _has(got, CHAT_ID, CTX_ID, "model key") and _has(got, CHAT_ID, CTX_ID, "cuda-16gb"), got
    by_id[CHAT_ID]["status"] = "candidate"
    assert problems_of(entries) == [], problems_of(entries)
    for mib in ALL_SIZES:       # below the 16 GB class 12B stays the pick (Task 3.3)
        want = _below_16(mib, TIER_12_ID, CTX_ID)
        assert _picked(entries, acc(mib) if mib else None) == want, mib


# ---- D1: the future catalog (user decision 2026-11-25 (1)) -----------------------------------
FLOOR_24 = 23347                    # class_floor_mib(24): the 24 GB class's floor


def future_catalog(filled_vram=False):
    """The shipped catalog after the reviewed edit the plan describes: the 64K entry approved
    with a capped 16 GB pass record (its runs passed), the 172K entry re-classed to 24 GB+ by
    requires.min_vram_mib (its record keeps the card it ran on when `filled_vram`)."""
    entries = pf.shipped()
    by_id = {e["id"]: e for e in entries}
    ctx = by_id[CTX_ID]
    ctx.update(status="approved")
    ctx["tested"] = [pf.record(cap=cap(16, peak=13900), evidence="bench run-a, run-b")]
    ctx["requires"]["min_vram_mib"] = FLOORS[16]
    big = by_id[CHAT_ID]
    big["requires"]["min_vram_mib"] = FLOOR_24
    if filled_vram:
        big["tested"][0]["vram_mib"] = 16311
    return entries


def d1_the_future_catalog_is_valid_and_classes_each_entry():
    for filled in (False, True):
        entries = future_catalog(filled)
        assert problems_of(entries) == [], (filled, problems_of(entries))
        by_id = {e["id"]: e for e in entries}
        assert catalog.entry_class(by_id[CTX_ID]) == "cuda-16gb"
        assert catalog.entry_class(by_id[CHAT_ID]) == "cuda-24gb", filled
        assert [p["id"] for p in mp.profiles(by_id[CHAT_ID])] == [f"{CHAT_ID}/cuda-24gb"]
    assert catalog.class_floor_mib(24) == FLOOR_24


def d1_16gb_cards_get_the_64k_and_24gb_cards_the_172k():
    entries = future_catalog()
    # Below the 16 GB class the shipped 12 GB entry (12B, Task 3.3) is the pick.
    want = {2048: TIER_12_ID, 4096: TIER_12_ID, 6144: TIER_12_ID, 8192: TIER_12_ID,
            12288: TIER_12_ID, 16303: CTX_ID, 16311: CTX_ID, FLOOR_24 - 1: CTX_ID,
            FLOOR_24: CHAT_ID, 24576: CHAT_ID, 49152: CHAT_ID}
    for mib, eid in want.items():
        assert _picked(entries, acc(mib)) == eid, (mib, _picked(entries, acc(mib)))
        assert _picked(list(reversed(entries)), acc(mib)) == eid, mib
    assert catalog.approved_chat(entries)["id"] == CHAT_ID, "no card read: the largest class"
    # With no card read the installer would still pin the 172K: the reviewed catalog edit
    # waits for Task 4.4 (the installer reads the card and calls installer-pins with it).
    assert _pins(catalog.installer_pins(entries))["CHAT_CTX"] == "172032"
    assert _pins(catalog.installer_pins(entries, acc(16303)))["CHAT_CTX"] == "65536"
    assert _pins(catalog.installer_pins(entries, acc(24576)))["CHAT_CTX"] == "172032"
    assert cp.setup_input({"machine": machine(16311)}, entries)["approved_chat"]["id"] == CTX_ID


def d1_two_approved_entries_of_one_model_in_one_class_are_refused():
    entries = future_catalog()
    {e["id"]: e for e in entries}[CHAT_ID]["requires"]["min_vram_mib"] = 16000
    got = problems_of(entries)
    assert _has(got, CHAT_ID, CTX_ID, "model_key", "cuda-16gb", "per GPU class"), got


def d1_the_one_identity_names_the_machines_entry():
    host = "box"
    entries = future_catalog()
    ident = catalog.identifier_for(entries[0], host)
    pick = lambda mib: catalog.entry_for_identifier(  # noqa: E731
        ident, host, entries, False, machine=lambda: acc(mib))["id"]
    assert pick(16303) == CTX_ID and pick(24576) == CHAT_ID and pick(4096) == CTX_ID
    assert catalog.entry_for_identifier(ident, host, entries, False)["id"] == CHAT_ID

    def never():
        raise AssertionError("the machine is read only when two approved entries share it")
    shipped = pf.shipped()
    got = catalog.entry_for_identifier(ident, host, shipped, True, machine=never)
    assert got["id"] == CHAT_ID, got["id"]


# ---- T-14: the tier line and the caveat on every surface --------------------------------------
# vram_tiers.caveat()'s wording (feature_vram_tiers Phase 1), the one helper every surface uses.
CAVEAT_12 = ("Measured on a 16 GB card held to a 12 GB budget. Quality and memory carry to any "
             "12 GB card; speed is a best case \u2014 a real 12 GB card is usually slower.")


def t14_one_wording_helper():
    assert vram_tiers.caveat(12, "cuda-16gb") == CAVEAT_12
    assert vram_tiers.caveat(8, None).startswith("Measured on a larger card held to an 8 GB")
    assert vram_tiers.caveat(12, "cuda-12gb") is None, "a real card of the tier: no caveat"
    assert vram_tiers.caveat(12, "cuda-10gb") is None
    assert not hasattr(catalog, "tier_caveat"), "one wording helper: vram_tiers.caveat"
    facts = catalog.tier_facts(tier_entry(12))
    assert facts == {"tier_gb": 12, "label": "12 GB tier", "caveat": CAVEAT_12}, facts
    assert catalog.tier_facts(pf.chat()) is None
    own = tier_entry(12)
    own["tested"][0]["vram_mib"] = 12288
    assert catalog.tier_facts(own) == {"tier_gb": 12, "label": "12 GB tier", "caveat": None}


def nfr4_an_over_or_unmeasured_cap_claims_no_tier():
    """A screened-out or unmeasured candidate is shown with no tier line and no "carry to any"
    claim on any surface (NFR-4, EC-1)."""
    over = tier_entry(12, status="candidate", peak=BUDGETS[12] + 300)
    unmeasured = tier_entry(12, status="candidate", footprint_peak_mib=None, headroom_mib=None,
                            verdict="unmeasured")
    mixed = tier_entry(12, status="candidate")
    mixed["tested"].append(pf.record(cap=cap(12, peak=BUDGETS[12] + 300)))
    for cand in (over, unmeasured, mixed):
        assert problems_of([cand]) == [], problems_of([cand])
        assert catalog.tier_facts(cand) is None, cand["tested"][0]["cap"]
        card = _card(cand, [cand], machine(16303))
        assert "tier" not in card, card.get("tier")


def m1_the_class_floor_is_the_tier_floor_to_the_mib():
    """A card with exactly a tier's floor (requires.min_vram_mib of its tier entry) is of that
    class, so fit() and the selection agree; one MiB less is the class below."""
    for tier, floor in FLOORS.items():
        assert catalog.class_floor_mib(tier) == floor == vram_tiers.floor_mib(tier)
        assert vram_tiers.budget_mib(tier) == BUDGETS[tier]
        assert catalog.gpu_class(acc(floor)) == f"cuda-{tier}gb", (tier, floor)
    assert catalog.gpu_class(acc(FLOORS[12] - 1)) == "cuda-10gb"
    assert catalog.gpu_class(acc(FLOORS[4] - 1)) is None
    assert _picked(tiers(), acc(FLOORS[12])) == "tier-12gb-test"


def merge_one_set_of_tier_numbers():
    assert set(catalog._CAP) == set(vram_tiers.CAP_KEYS) | {"runs"}, sorted(catalog._CAP)
    for name in ("CAP_TIERS_GB", "CAP_ALLOWANCE_MIB", "MIN_CHAT_CONTEXT", "CAP_WITHIN",
                 "CAP_METHOD"):
        assert not hasattr(catalog, name), name
    least = context_fit.min_chat_context()
    assert problems_of([tier_entry(12, ctx=least)]) == []
    assert _has(problems_of([tier_entry(12, ctx=least - 1)]), "context_length", str(least))
    run_cap = dict(vram_tiers.verdict(BUDGETS[12] - 10, 12), runs=["run-a"])
    assert problems_of([tier_entry(12, **run_cap)]) == [], "a run's cap block plus runs is valid"


def _card(entry, entries, mach):
    facts = {"machine": mach, "rows": [], "v1_models": [], "models_dir": None,
             "hash_cache": {}, "listed": (), "actions": {"ok": False, "reason": "test"},
             "job": None, "chat_pick": cp.machine_chat(entries, mach)}
    return cp.entry_card(entry, facts)


def t14_the_catalog_card_carries_the_tier_and_the_pick():
    entries = tiers()
    twelve, sixteen = entries[2], entries[3]
    card = _card(twelve, entries, machine(12288))
    assert card["tier"] == {"tier_gb": 12, "label": "12 GB tier", "caveat": CAVEAT_12,
                            "pick": True}, card["tier"]
    assert _card(sixteen, entries, machine(12288))["tier"]["pick"] is False
    assert _card(twelve, entries, None)["tier"]["pick"] is False, "no facts: the 16 GB pick"
    plain = _card(pf.chat(), pf.shipped(), machine(16303))
    assert "tier" not in plain, "an uncapped entry carries no tier key (RT-1)"


def t14_the_profiles_block_carries_the_tier():
    entries = tiers()
    state = os.path.join(_SANDBOX, "state")
    os.makedirs(state, exist_ok=True)
    ports = profiles_api.Ports(machine=lambda: acc(12288), applies=lambda: False,
                               placement=lambda: None, in_use=lambda: {},
                               changed=lambda _e: None, state_dir=lambda: state,
                               entries=lambda: entries)
    rows = {r["entry"]: r for r in profiles_api.block(ports)["models"]}
    assert rows["tier-12gb-test"]["tier"]["caveat"] == CAVEAT_12
    assert rows["tier-12gb-test"]["tier"]["label"] == "12 GB tier"
    vision = pf.approved_vision()["id"]
    assert "tier" not in rows[vision], "an uncapped entry carries no tier key"
    ports = ports._replace(entries=pf.shipped)
    shipped = {r["entry"]: r for r in profiles_api.block(ports)["models"]}
    assert [eid for eid, r in shipped.items() if "tier" in r] == [TIER_12_ID], \
        "of the shipped entries only 12B (Task 3.3) is capped"
    assert shipped[TIER_12_ID]["tier"]["caveat"] == CAVEAT_12


def t14_the_tui_card_shows_the_tier_line_and_caveat():
    card = {"display_name": "Tier 12", "notes": None,
            "tier": {"tier_gb": 12, "label": "12 GB tier", "caveat": CAVEAT_12, "pick": True}}
    out = " ".join(" ".join(tv._card_details(card, 200)).split())
    assert "Tier: 12 GB tier (this machine's pick)" in out, out
    assert CAVEAT_12 in out, out
    card["tier"].update(caveat=None, pick=False)
    lines = [ln.strip() for ln in tv._card_details(card, 200)]
    assert "Tier: 12 GB tier" in lines and not any("Measured on" in ln for ln in lines), lines
    plain = " ".join(tv._card_details({"display_name": "x", "notes": None}, 200))
    assert "Tier:" not in plain


def _page(name):
    with open(os.path.join(ROOT, "igorlm", "settings_panels", name), encoding="utf-8") as f:
        return f.read()


def t14_the_pages_render_the_tier():
    page = _page("catalog.html")
    assert "c.tier" in page and "tierRow(" in page and "this machine's pick" in page
    models = _page("models.html")
    assert "row.tier" in models and "row.tier.caveat" in models


TESTS = [t7_a_capped_record_is_classed_by_its_tier,
         t8_profiles_of_a_capped_entry_and_d2_selection,
         rt2_shipped_records_derive_the_same_profiles,
         t9_each_broken_tier_rule_is_a_named_problem,
         t9_a_cap_that_disagrees_with_itself_is_refused,
         t9_a_candidate_may_carry_an_over_cap,
         t10_one_approved_chat_entry_per_class,
         ec7_one_model_key_in_two_classes_is_accepted_in_one_class_refused,
         ec7_a_vision_or_unclassifiable_entry_still_owns_its_key,
         ec8_a_cap_tier_outside_the_plan_tiers_is_refused,
         t11_each_card_gets_the_largest_tier_at_or_below_its_class,
         t12_no_class_gives_the_largest_and_order_never_matters,
         t12_candidates_and_vision_are_never_picked,
         ec5_cpu_and_metal_machines_get_todays_answer,
         d2_a_card_below_every_entry_gets_the_smallest,
         d2_a_card_too_small_for_its_pick_is_still_warned,
         ec6_selection_is_by_class_never_by_fit,
         t13_installer_pins_and_the_setup_input_follow_the_machine,
         rt1_the_shipped_catalog_picks_the_172k_entry_for_every_machine,
         rt1_a_capped_16gb_candidate_never_displaces_the_approved_172k,
         d1_the_future_catalog_is_valid_and_classes_each_entry,
         d1_16gb_cards_get_the_64k_and_24gb_cards_the_172k,
         d1_two_approved_entries_of_one_model_in_one_class_are_refused,
         d1_the_one_identity_names_the_machines_entry,
         t14_one_wording_helper,
         nfr4_an_over_or_unmeasured_cap_claims_no_tier,
         m1_the_class_floor_is_the_tier_floor_to_the_mib,
         merge_one_set_of_tier_numbers,
         t14_the_catalog_card_carries_the_tier_and_the_pick,
         t14_the_profiles_block_carries_the_tier,
         t14_the_tui_card_shows_the_tier_line_and_caveat,
         t14_the_pages_render_the_tier]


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
