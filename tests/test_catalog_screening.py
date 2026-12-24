#!/usr/bin/env python3
"""feature_vram_tiers, user decision 2026-11-26: screening downloads,
`igorlmctl catalog install ID --screening`.

The catalog's install gate (D-C7) refuses a candidate with no passing test record for this OS
and accelerator, so a new candidate could never earn its first record. A screening install
skips ONLY that test-record clause, for a candidate entry while the catalog-candidates
Setting is on; everything else stays. Pinned here:

  * RT-S1  fit(screening=True) skips the test-record clause only: 12A on a 16 GB cuda card
           fits for screening, while the normal fit keeps D-C7's refusal word for word.
  * RT-S2  the screening fit keeps the runtime verdict, the VRAM verdict (a 16 GB or a 12 GB
           card fits the 12 GB entry; an 8 GB card does not) and the machine-known rule, and
           adds the accelerator the entry requires (the clause the pass record carried).
  * RT-S3  screening_refusal(): only a candidate, never a measurement-only one (its file is
           another entry's) or an approved one (the 172K, and 12B since its 12 GB approval),
           and only with the catalog-candidates Setting on.
  * RT-S4  install_decision(screening=True): whether the entry may be screened at all is
           answered first, then the FR-10 gate and an LM Studio management job still refuse;
           a hidden candidate gets the Setting's reason; a normal decision is unchanged
           (D-C7).
  * RT-S5  a screening job verifies the pinned sha256 like any install, records the mode and
           marks the entry in catalog-screening.json; bench's "proven by sha256" predicate
           (catalog.files_verified) sees the copy as verified; the job writes nothing outside
           the state directory's catalog-* files (no model list, no autoload, no load).
  * RT-S6  the mark is written when the job starts (before any byte is verified), so a copy
           is never verified without it.
  * RT-S7  a normal install that reaches verified clears that entry's mark only.
  * RT-S8  a resumed screening job keeps the mode and (re)writes the mark at verified.
  * RT-S9  the disk-space check still applies to a screening download.
  * RT-S10 the card of a screening copy says "downloaded for screening" and offers no Add to
           my list and no Load now (listed by hand or not); without the mark the card is as
           before.
  * RT-S11 once the entry has a passing record for this machine, the mark no longer applies:
           the copy is an ordinary verified copy (the sha256 was the same pin).
  * RT-S12 read_screening() treats an absent, corrupt or other-schema file as no marks.
  * RT-S13 the CLI: --screening adds "screening": true to the install body (a normal body is
           unchanged), the job line names the mode and `catalog list` flags a screening copy.
  * RT-S15 the mark records the pinned files, and the screening rule covers every entry that
           pins the same files (the hash cache proves files by path): screening the 64K
           candidate on a machine where the approved 172K entry has no pass record leaves no
           Add on the 172K card either; where it passes, its copy is ordinary.
  * RT-S16 setup's Verify now (a verify-only job, which never applied D-C7) leaves a mark in
           place.
  (RT-S14, the route and the CLI on the real daemon, is in test_catalog_api.py.)

bug_mmproj_beside_chat_entry Phase 1 (user decisions 2026-11-27):
  * RT-02  the job half: a projector LM Studio placed beside the verified GGUF is recorded by
           the job (the same projector_reason() the one catalog load refuses with), the CLI
           says "verified, projector beside" and the card shows that install state with
           Install done and Add / Load now disabled with the reason.
  * RT-07  the job half: a projector still downloading (downloading_mmproj-*.gguf.part) is
           never a clean `verified`.
  * RT-08  the install, state_of, the card and the refusal move nothing in the models folder.

Real catalog documents, real Runners over temp state and models folders (the files are real
temp files, hashed by the real catalog_jobs.sha256_file). The FR-10 gate port is the real
catalog_actions_allowed() over fixed facts and the LM Studio base URL is a closed loopback
port, as test_catalog_jobs.py's T-* tests do. MOCKING: none. Nothing touches a live service,
LM Studio, nvidia-smi or the user's state (HOME is a temp dir).

Run: python3 tests/test_catalog_screening.py
"""
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
_SANDBOX = tempfile.mkdtemp(prefix="igorlm-catalog-screening-")
os.environ["HOME"] = os.path.join(_SANDBOX, "home")
os.makedirs(os.environ["HOME"])
_NOWHERE = os.path.join(_SANDBOX, "no-such-dir")
os.environ.update({
    "IGORLM_BALANCER": "http://127.0.0.1:9/v1",          # never the user's balancer
    "IGORLM_LMSTUDIO": "http://127.0.0.1:9/v1",
    "IGORLM_LMS": os.path.join(_NOWHERE, "lms"),
    "IGORLM_NVIDIA_SMI": os.path.join(_NOWHERE, "nvidia-smi"),
    "IGORLM_LMSTUDIO_HOME": os.path.join(_SANDBOX, "lms-home"),
})
for _knob in ("IGORLM_CATALOG_FILE", "IGORLM_CATALOG_CANDIDATES"):
    os.environ.pop(_knob, None)
from igorlm import catalog  # noqa: E402
from igorlm import catalog_cli  # noqa: E402
from igorlm import catalog_jobs as cj  # noqa: E402
from igorlm import catalog_panel as cp  # noqa: E402
from catalog_fakes import tree as _tree  # noqa: E402  RT-08's snapshot (not a stand-in)

CHAT_ID = "qwen3.6-35b-a3b-ud-iq3xxs-172k"
CTX_ID = "qwen3.6-35b-a3b-ud-iq3xxs-64k"
GEMMA_ID = "gemma-4-12b-it-q5km-64k"
QWEN9_ID = "qwen3.5-9b-q8_0-64k"
PARTIAL_ID = "qwen3.6-35b-a3b-ud-iq3xxs-64k-partial"
HOST = "test-laptop"
CLOSED = "http://127.0.0.1:9"
RUNTIME = {"name": "llama.cpp-linux-x86_64-nvidia-cuda-avx2", "version": "2.31.2"}
CONTENT = b"IgorLM screening test model file\n" * 1500
POLL = 0.005


def _machine(kind="cuda", vram=16303, runtime=RUNTIME, os_name="linux"):
    return {"os": os_name, "accelerator": {"kind": kind, "vram_mib": vram, "unified_mib": None,
                                           "gpu": "NVIDIA test GPU"},
            "runtime": runtime}


def _shipped() -> dict:
    entries, problems = catalog.load(catalog.CATALOG_FILE)
    assert problems == [], problems
    return {e["id"]: e for e in entries}


# ---- RT-S1 / RT-S2: the screening fit -----------------------------------------------------------
def rt_s1_screening_skips_only_the_test_record_clause():
    gemma = _shipped()[GEMMA_ID]
    assert gemma["status"] == "candidate" and gemma["tested"] == []
    verdict, reason = catalog.fit(gemma, _machine())
    assert verdict == catalog.UNTESTED, (verdict, reason)
    assert reason == ("no passing test record for linux with cuda; a tester must record one "
                      "before this entry can be installed here"), "D-C7's text is unchanged"
    assert catalog.fit(gemma, _machine(), screening=True) == (catalog.FITS, "")
    # 12B, approved with runtime floor 2.83.0 (its pass record's runtime, user decision
    # 2026-11-30): the screening fit keeps the runtime verdict, so the fixture's 2.31.2 is too
    # old and its own tested runtime fits.
    qwen9 = _shipped()[QWEN9_ID]
    old = catalog.fit(qwen9, _machine(), screening=True)
    assert old[0] == catalog.RUNTIME_TOO_OLD and "2.83.0" in old[1], old
    tested = dict(RUNTIME, version="2.83.0")
    assert catalog.fit(qwen9, _machine(runtime=tested), screening=True) == (catalog.FITS, "")


def rt_s2_screening_keeps_runtime_vram_machine_and_accelerator():
    gemma = _shipped()[GEMMA_ID]
    need = gemma["requires"]["min_vram_mib"]
    assert catalog.fit(gemma, _machine(vram=12288), screening=True)[0] == catalog.FITS, \
        "a 12 GB card holds the 12 GB entry"
    verdict, reason = catalog.fit(gemma, _machine(vram=8192), screening=True)
    assert verdict == catalog.TOO_LITTLE_VRAM and str(need) in reason, (verdict, reason)
    old = dict(RUNTIME, version="2.0.0")
    assert catalog.fit(gemma, _machine(runtime=old), screening=True)[0] == \
        catalog.RUNTIME_TOO_OLD
    assert catalog.fit(gemma, _machine(runtime=None), screening=True)[0] == catalog.UNKNOWN
    assert catalog.fit(gemma, None, screening=True)[0] == catalog.UNKNOWN
    assert catalog.fit(gemma, _machine(kind="unknown"), screening=True)[0] == catalog.UNKNOWN
    verdict, reason = catalog.fit(gemma, _machine(kind="metal"), screening=True)
    assert verdict == catalog.OTHER_ACCELERATOR, (verdict, reason)
    assert "cuda" in reason and "metal" in reason, reason
    no_req = copy.deepcopy(gemma)
    no_req["requires"]["accelerator"] = None
    assert catalog.fit(no_req, _machine(kind="metal", vram=None), screening=True)[0] == \
        catalog.UNKNOWN, "a metal machine with no known memory: the VRAM verdict is unknown"


# ---- RT-S3: who may be screened -----------------------------------------------------------------
def rt_s3_screening_refusal_candidates_only_and_the_setting_on():
    by_id = _shipped()
    assert catalog.screening_refusal(by_id[GEMMA_ID], candidates_on=True) is None
    assert catalog.screening_refusal(by_id[CTX_ID], candidates_on=True) is None
    off = catalog.screening_refusal(by_id[GEMMA_ID], candidates_on=False)
    assert off and "catalog-candidates" in off, off
    # 12B is the 12 GB tier's approved entry (feature_vram_tiers Task 3.3), so it is refused
    # like the 172K: an approved entry installs normally, never as a screening download.
    for eid in (CHAT_ID, QWEN9_ID):
        approved = catalog.screening_refusal(by_id[eid], candidates_on=True)
        assert approved and "approved" in approved and "only a candidate" in approved, approved
    partial = catalog.screening_refusal(by_id[PARTIAL_ID], candidates_on=True)
    assert partial and "measurement" in partial, partial
    assert CHAT_ID in partial, "it names the entry that installs its file"


def rt_s3b_an_approved_entry_is_screened_where_it_has_no_test_record_yet():
    """The owner's decision, 2026-12-23: an approved entry may be verified for `bench
    --profile` on a machine whose OS and accelerator it has no passing test record for,
    with the catalog-candidates Setting on. Without that a new system could never get its
    first record (found on Windows: Verify refused "no passing test record for windows with
    cuda", and screening refused "only a candidate"). Where the entry has passed, where the
    machine is not known, and with the Setting off, it is refused as before."""
    by_id = _shipped()
    chat = by_id[CHAT_ID]
    assert any(t["os"] == "linux" and t["result"] == "pass" for t in chat["tested"])
    assert not any(t["os"] == "windows" for t in chat["tested"]), \
        "this case needs an approved entry with no Windows record: pick another system"
    windows, linux = _machine(os_name="windows"), _machine(os_name="linux")
    assert catalog.untested_here(chat, windows) and not catalog.untested_here(chat, linux)
    assert not catalog.untested_here(chat, None)
    assert not catalog.untested_here(chat, _machine(kind="unknown", os_name="windows"))
    assert catalog.screening_refusal(chat, True, machine=windows) is None
    off = catalog.screening_refusal(chat, False, machine=windows)
    assert off and "catalog-candidates" in off, off
    passed = catalog.screening_refusal(chat, True, machine=linux)
    assert passed and "only a candidate" in passed, passed
    unknown = catalog.screening_refusal(chat, True, machine=None)
    assert unknown and "only a candidate" in unknown, unknown
    with tempfile.TemporaryDirectory() as models:
        shown = set(by_id)
        on = _decision_facts(models, machine=windows, candidates_on=True)
        assert cp.install_decision(chat, on, shown, screening=True) is None
        normal = cp.install_decision(chat, on, shown)
        assert normal and normal.startswith("no passing test record for windows with cuda")
        for facts in (_decision_facts(models, machine=windows, candidates_on=False),
                      _decision_facts(models, machine=windows)):
            why = cp.install_decision(chat, facts, shown, screening=True)
            assert why and "catalog-candidates" in why, \
                "an approved entry is always shown: the Setting itself decides"
        too_small = _decision_facts(models, machine=_machine(os_name="windows", vram=8192),
                                    candidates_on=True)
        why = cp.install_decision(chat, too_small, shown, screening=True)
        assert why and "MiB" in why, "screening skips only the test-record clause"


def rt_s3c_a_verify_of_files_already_here_needs_no_test_record():
    """The owner's decision, 2026-12-24: where every file of an approved entry is already on
    disk, Verify (a sha256 read: no download, no load) is not refused for want of a test
    record on this system. On Windows, which had none, Verify was refused and Setup's "the
    approved chat model is downloaded and verified" could never be met. A download there is
    still refused, and so is a Verify for any other reason (a card too small, a view-only
    host)."""
    chat = _shipped()[CHAT_ID]
    allowed = {"ok": True, "reason": ""}
    untested = catalog.fit(chat, _machine(os_name="windows"))
    assert untested[0] == catalog.UNTESTED, untested
    assert cp.install_refusal(chat, untested, allowed, None, files_present=True) is None
    download = cp.install_refusal(chat, untested, allowed, None, files_present=False)
    assert download and download.startswith("no passing test record for windows with cuda")
    small = catalog.fit(chat, _machine(vram=8192))
    assert small[0] == catalog.TOO_LITTLE_VRAM, small
    assert cp.install_refusal(chat, small, allowed, None, files_present=True) == small[1]
    view_only = {"ok": False, "reason": "view only here"}
    assert cp.install_refusal(chat, untested, view_only, None,
                              files_present=True) == "view only here"


# ---- RT-S4: the install route's decision --------------------------------------------------------
def _decision_facts(models_dir, **over):
    facts = {"actions": {"ok": True, "reason": ""}, "maintenance": None,
             "machine": _machine(), "models_dir": models_dir, "hash_cache": {},
             "identifiers": {}, "ps_rows": [], "v1_models": []}
    facts.update(over)
    return facts


def rt_s4_install_decision_with_screening():
    by_id = _shipped()
    gemma = by_id[GEMMA_ID]
    shown = set(by_id)
    with tempfile.TemporaryDirectory() as models:
        facts = _decision_facts(models)
        assert cp.install_decision(gemma, facts, shown, screening=True) is None
        normal = cp.install_decision(gemma, facts, shown)
        assert normal and normal.startswith("no passing test record for linux with cuda"), normal
        closed = _decision_facts(models, actions={"ok": False, "reason": "view only here"})
        assert cp.install_decision(gemma, closed, shown, screening=True) == "view only here"
        first = cp.install_decision(by_id[CHAT_ID], closed, shown, screening=True)
        assert first and "only a candidate" in first, "what may be screened is said first"
        held = _decision_facts(models, maintenance={"state": "holding"})
        why = cp.install_decision(gemma, held, shown, screening=True)
        assert why and why == cp.maintenance_refusal(held), why
        hidden = cp.install_decision(gemma, facts, {CHAT_ID}, screening=True)
        assert hidden and "catalog-candidates" in hidden, hidden
        approved = cp.install_decision(by_id[CHAT_ID], facts, shown, screening=True)
        assert approved and "approved" in approved, approved
        small = _decision_facts(models, machine=_machine(vram=8192))
        why = cp.install_decision(gemma, small, shown, screening=True)
        assert why and "MiB" in why, why


# ---- the Runner ---------------------------------------------------------------------------------
class Stage:
    """A temp catalog holding one candidate (12A pinned to CONTENT) and the approved entry,
    a models folder and a state directory."""

    def __init__(self, entry_id=GEMMA_ID, min_free_mib=1):
        self.root = tempfile.mkdtemp(prefix="stage-", dir=_SANDBOX)
        self.models = os.path.join(self.root, "models")
        self.state = os.path.join(self.root, "state")
        by_id = _shipped()
        entry = copy.deepcopy(by_id[entry_id])
        pin = entry["files"][0]
        entry["files"] = [dict(pin, size=len(CONTENT),
                               sha256=hashlib.sha256(CONTENT).hexdigest())]
        entry["requires"]["min_free_disk_mib"] = min_free_mib
        self.entry = entry
        self.catalog = os.path.join(self.root, "catalog.json")
        others = [e for i, e in by_id.items() if i != entry_id and e["status"] == "approved"]
        with open(self.catalog, "w") as f:
            json.dump({"schema": 1, "entries": [entry, *others]}, f)

    @property
    def path(self):
        return catalog.pinned_path(self.models, self.entry["files"][0])

    def write(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "wb") as f:
            f.write(CONTENT)

    def runner(self, **kw):
        ports = dict(statedir=lambda: self.state, models_dir=lambda: self.models,
                     entries=lambda: catalog.load(self.catalog), base_url=lambda: CLOSED,
                     gate=lambda url: catalog.catalog_actions_allowed(True, True, url),
                     poll_s=POLL, enabled=True)
        ports.update(kw)
        return cj.Runner(**ports)

    def marks(self):
        return catalog.read_screening(self.state)


def finished(runner, timeout=20.0):
    assert runner.wait(timeout), "the worker did not finish"
    return runner.job()


def until(pred, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def rt_s5_a_screening_job_verifies_marks_and_bench_sees_it_verified():
    s = Stage()
    s.write()
    home_before = sorted(os.listdir(os.environ["HOME"]))
    r = s.runner()
    started = r.start(GEMMA_ID, screening=True)
    assert started["screening"] is True, started
    job = finished(r)
    assert job["state"] == cj.VERIFIED and job["screening"] is True, job
    assert job["verify"] == {s.entry["files"][0]["path"]: "ok"}, job
    assert set(s.marks()) == {GEMMA_ID}, s.marks()
    assert s.marks()[GEMMA_ID]["files"] == catalog.pinned_files(s.entry), s.marks()
    cache = catalog.read_hash_cache(s.state)
    assert cache[s.path]["sha256"] == s.entry["files"][0]["sha256"], cache
    assert catalog.files_verified(s.entry, s.models, cache), "bench's proven-by-sha256 check"
    assert all(n.startswith("catalog-") for n in os.listdir(s.state)), os.listdir(s.state)
    assert sorted(os.listdir(os.environ["HOME"])) == home_before, "no model list was written"
    assert not os.path.exists(os.path.join(os.environ["HOME"], ".config", "igorlm",
                                           "models.json"))
    with open(os.path.join(s.state, cj.JOB_FILE)) as f:
        assert json.load(f)["schema"] == cj.JOB_SCHEMA, "a screening job is a plain install"


def rt_s6_the_mark_is_written_before_any_byte_is_verified():
    s = Stage()
    s.write()
    gate = threading.Event()

    def gated(path, on_chunk=None):
        gate.wait(30)
        return cj.sha256_file(path, on_chunk)
    r = s.runner(hasher=gated)
    try:
        r.start(GEMMA_ID, screening=True)
        assert until(lambda: (r.job() or {}).get("state") == cj.VERIFYING), r.job()
        # The job reads "verifying" a moment before _verify() writes the mark (the mark is its
        # first act, before any hashing), so the mark is waited for; the gate still holds the
        # hasher, which is what "before any byte is verified" means. Seen on a slow Windows
        # machine, where the mark's atomic write takes longer than the test's next line.
        assert until(lambda: set(s.marks()) == {GEMMA_ID}), \
            "marked while the file is still being checked"
        assert catalog.read_hash_cache(s.state) == {}, "nothing is verified yet"
    finally:
        gate.set()
    assert finished(r)["state"] == cj.VERIFIED


def rt_s7_a_normal_verified_install_clears_only_that_entrys_mark():
    s = Stage()
    s.write()
    os.makedirs(s.state)
    with open(os.path.join(s.state, catalog.SCREENING_FILE), "w") as f:
        json.dump({"schema": catalog.SCREENING_SCHEMA,
                   "entries": {GEMMA_ID: {"job": "old", "marked_at": 1.0},
                               QWEN9_ID: {"job": "other", "marked_at": 1.0}}}, f)
    r = s.runner()
    r.start(GEMMA_ID)
    job = finished(r)
    assert job["state"] == cj.VERIFIED and not job.get("screening"), job
    assert set(s.marks()) == {QWEN9_ID}, s.marks()


def rt_s8_a_resumed_screening_job_keeps_the_mode_and_marks_at_verified():
    s = Stage()
    s.write()
    os.makedirs(s.state)
    doc = {"id": "persisted1", "entry": GEMMA_ID, "state": cj.CHECKING, "step_detail": "",
           "lmstudio_job_id": None, "lmstudio_url": CLOSED, "lm_status": None,
           "bytes_done": 0, "bytes_total": len(CONTENT), "bytes_hashed": 0,
           "last_progress_at": None, "started_at": 1.0, "updated_at": 1.0, "error": None,
           "verify": {}, "verify_only": False, "screening": True}
    with open(os.path.join(s.state, cj.JOB_FILE), "w") as f:
        json.dump({"schema": 1, "job": doc}, f)
    r = s.runner()
    r.resume()
    job = finished(r)
    assert job["state"] == cj.VERIFIED and job["screening"] is True, job
    assert set(s.marks()) == {GEMMA_ID}, s.marks()


def rt_s9_the_disk_check_still_applies_to_a_screening_download():
    s = Stage(min_free_mib=2 ** 40)          # a total free-space need no disk has
    r = s.runner()
    r.start(GEMMA_ID, screening=True)
    job = finished(r)
    assert job["state"] == cj.FAILED and "needed" in (job.get("error") or ""), job
    assert catalog.read_hash_cache(s.state) == {}


# ---- RT-S10 / RT-S11: the card ------------------------------------------------------------------
def _identity(entries):
    def identity(identifier=None, *, entry_id=None):
        if entry_id is not None:
            found = next((e for e in entries if e["id"] == entry_id), None)
            return (found, catalog.identifier_for(found, HOST)) if found else None
        found = catalog.entry_for_identifier(identifier, HOST, entries, True)
        return (found, identifier) if found else None
    return identity


def _card_facts(entries, entry, models_dir, cache, marks, listed=False):
    ident = catalog.identifier_for(entry, HOST)
    return {"models_dir": models_dir, "hash_cache": cache, "ps_rows": [], "v1_models": [],
            "identifiers": {e["id"]: catalog.identifier_for(e, HOST) for e in entries
                            if e["role"] == "chat"},
            "listed": [ident] if listed else [], "actions": {"ok": True, "reason": ""},
            "location_rule": cp.LocationRule(_identity(entries), models_dir, cache, []),
            "selection": {"entries": []}, "engine_list": [], "discovery_url": "",
            "autoload": ident if listed else None, "stack": None, "machine": _machine(),
            "screening_marks": marks}


def _verified_copy(models_dir, entry):
    pin = entry["files"][0]
    path = catalog.pinned_path(models_dir, pin)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(pin["size"])
    return {path: catalog.cache_row(os.stat(path), pin["sha256"], "2026-11-26T00:00:00Z")}


MARK = {GEMMA_ID: {"job": "j1", "marked_at": 1.0}}


def rt_s10_a_screening_copy_card_offers_no_add_and_no_load_now():
    by_id = _shipped()
    gemma = by_id[GEMMA_ID]
    entries = [gemma, by_id[CHAT_ID]]
    with tempfile.TemporaryDirectory() as models:
        cache = _verified_copy(models, gemma)
        card = cp.entry_card(gemma, _card_facts(entries, gemma, models, cache, MARK))
        assert card["state"]["state"] == catalog.VERIFIED, card["state"]
        assert card["screening"] and "downloaded for screening" in card["screening"].lower(), card
        assert f"bench --profile {GEMMA_ID}" in card["screening"], card["screening"]
        assert card["add"]["shown"] is False and card["add"]["plan"] is None, card["add"]
        assert card["load_now"]["shown"] is False, card["load_now"]
        assert card["install"]["enabled"] is False, card["install"]
        listed = cp.entry_card(gemma, _card_facts(entries, gemma, models, cache, MARK,
                                                  listed=True))
        assert listed["load_now"]["shown"] is False, "listed by hand: still no Load now"
        plain = cp.entry_card(gemma, _card_facts(entries, gemma, models, cache, {}))
        assert plain["screening"] is None and plain["add"]["shown"] is True, plain
        other = cp.entry_card(by_id[CHAT_ID], _card_facts(entries, by_id[CHAT_ID], models,
                                                          cache, MARK))
        assert other["screening"] is None, "a mark names one entry only"


def rt_s11_a_pass_record_for_this_machine_ends_the_screening_rule():
    by_id = _shipped()
    gemma = copy.deepcopy(by_id[GEMMA_ID])
    gemma["tested"] = [dict(by_id[CHAT_ID]["tested"][0])]
    assert gemma["tested"][0]["os"] == "linux" and gemma["tested"][0]["accelerator"] == "cuda"
    assert catalog.screening_copy(gemma, MARK, _machine()) is False
    assert catalog.screening_copy(by_id[GEMMA_ID], MARK, _machine()) is True
    assert catalog.screening_copy(by_id[GEMMA_ID], {}, _machine()) is False
    assert catalog.screening_copy(by_id[GEMMA_ID], MARK, None) is True, "unknown: fail closed"
    entries = [gemma, by_id[CHAT_ID]]
    with tempfile.TemporaryDirectory() as models:
        cache = _verified_copy(models, gemma)
        card = cp.entry_card(gemma, _card_facts(entries, gemma, models, cache, MARK))
        assert card["screening"] is None and card["add"]["shown"] is True, card


# ---- RT-S12: the marks file ---------------------------------------------------------------------
def rt_s12_read_screening_fails_to_no_marks():
    with tempfile.TemporaryDirectory() as state:
        assert catalog.read_screening(state) == {}
        path = os.path.join(state, catalog.SCREENING_FILE)
        for raw in ("not json", json.dumps({"schema": 99, "entries": MARK}),
                    json.dumps({"schema": catalog.SCREENING_SCHEMA, "entries": []}),
                    json.dumps([1, 2])):
            with open(path, "w") as f:
                f.write(raw)
            assert catalog.read_screening(state) == {}, raw
        with open(path, "w") as f:
            json.dump({"schema": catalog.SCREENING_SCHEMA,
                       "entries": dict(MARK, bad="not a dict")}, f)
        assert catalog.read_screening(state) == MARK


# ---- RT-S13: the CLI ----------------------------------------------------------------------------
def rt_s13_the_cli_flag_and_the_job_line():
    assert catalog_cli.install_body(GEMMA_ID, False) == {"entry": GEMMA_ID}, "unchanged"
    assert catalog_cli.install_body(GEMMA_ID, True) == {"entry": GEMMA_ID, "screening": True}
    a = catalog_cli.parser().parse_args(["install", GEMMA_ID, "--screening"])
    assert a.entry == GEMMA_ID and a.screening is True
    assert catalog_cli.parser().parse_args(["install", GEMMA_ID]).screening is False
    line = catalog_cli.describe_job({"entry": GEMMA_ID, "state": "verified", "screening": True})
    assert "screening" in line, line
    assert "screening" not in catalog_cli.describe_job({"entry": GEMMA_ID, "state": "verified"})
    card = {"id": GEMMA_ID, "state": {"state": "verified"},
            "install": {"label": "Install", "enabled": False, "reason": "nothing to install"}}
    assert "screening" not in catalog_cli._entry_line(card)
    line = catalog_cli._entry_line(dict(card, screening="Downloaded for screening: ..."))
    assert "[verified]" in line and "downloaded for screening" in line, line


# ---- RT-S15 / RT-S16 ----------------------------------------------------------------------------
def rt_s15_the_mark_covers_every_entry_pinning_the_same_files():
    by_id = _shipped()
    approved, ctx, gemma = by_id[CHAT_ID], by_id[CTX_ID], by_id[GEMMA_ID]
    marks = {CTX_ID: {"job": "j2", "marked_at": 1.0, "files": catalog.pinned_files(ctx)}}
    windows = _machine(os_name="windows")
    assert catalog.screening_copy(approved, marks, windows) is True, "no windows record"
    assert catalog.screening_copy(approved, marks, _machine()) is False, "it passes on linux"
    assert catalog.screening_copy(gemma, marks, windows) is False, "other files"
    subset = copy.deepcopy(approved)
    extra = {"path": "x/mmproj-extra.gguf", "size": 1, "sha256": "0" * 64}
    wider = {CTX_ID: dict(marks[CTX_ID], files=catalog.pinned_files(ctx) + [extra])}
    assert catalog.screening_copy(subset, wider, windows) is True, "a subset is covered"
    subset["files"] = subset["files"] + [extra, dict(extra, path="x/other.gguf")]
    assert catalog.screening_copy(subset, wider, windows) is False, "a superset is not"
    no_files = {CTX_ID: {"job": "j2", "marked_at": 1.0}}
    assert catalog.screening_copy(approved, no_files, windows) is False, "id only"
    entries = [approved, ctx]
    with tempfile.TemporaryDirectory() as models:
        cache = _verified_copy(models, approved)
        facts = dict(_card_facts(entries, approved, models, cache, marks), machine=windows)
        card = cp.entry_card(approved, facts)
        assert card["screening"] and card["add"]["shown"] is False, card
        card = cp.entry_card(approved, _card_facts(entries, approved, models, cache, marks))
        assert card["screening"] is None and card["add"]["shown"] is True, card


def rt_s16_a_verify_only_job_leaves_the_mark():
    s = Stage()
    s.write()
    os.makedirs(s.state)
    with open(os.path.join(s.state, catalog.SCREENING_FILE), "w") as f:
        json.dump({"schema": catalog.SCREENING_SCHEMA, "entries": MARK}, f)
    r = s.runner()
    r.start(GEMMA_ID, verify_only=True)
    assert finished(r)["state"] == cj.VERIFIED
    assert set(s.marks()) == {GEMMA_ID}, s.marks()


# ---- bug_mmproj_beside_chat_entry Phase 1 -------------------------------------------------------
GEMMA_PROJ = 209522240          # mmproj-F32.gguf as LM Studio placed it beside gemma (laptop)


def _beside(s, name, size):
    """What LM Studio's download leaves beside the pinned GGUF: a sparse `name`."""
    path = os.path.join(os.path.dirname(s.path), name)
    with open(path, "wb") as f:
        f.truncate(size)
    return path


def rt_02_the_install_reports_the_projector_it_finds_beside_the_verified_file():
    """RT-02's job half (FR-1, FR-4, OD-3): the pinned GGUF plus the mmproj-F32.gguf LM
    Studio placed beside it. The job still ends `verified` (every pinned sha256 matches) and
    records the projector reason, the one projector_reason() the load refuses with; the CLI
    job line says "verified, projector beside"; the card's state is that install state,
    Install is done, and Add and Load now are shown disabled with the reason."""
    s = Stage()
    s.write()
    proj = _beside(s, "mmproj-F32.gguf", GEMMA_PROJ)
    r = s.runner()
    r.start(GEMMA_ID, screening=True)
    job = finished(r)
    reason = catalog.projector_reason(s.entry, s.models)
    assert reason == catalog.projector_refusal(s.entry, proj) and reason, reason
    assert job["state"] == cj.VERIFIED and job["projector"] == reason, job
    line = catalog_cli.describe_job(job)
    assert line == (f"{GEMMA_ID}: verified, projector beside (screening copy: for bench "
                    f"--profile only): {reason}"), line
    assert "mmproj-F32.gguf" in line and "0.21 GB" in line and "measured without it" in line
    by_id = _shipped()
    entries = [s.entry, by_id[CHAT_ID]]
    cache = catalog.read_hash_cache(s.state)
    for listed in (False, True):
        card = cp.entry_card(s.entry, _card_facts(entries, s.entry, s.models, cache, {},
                                                  listed=listed))
        assert card["state"]["state"] == catalog.PROJECTOR_BESIDE, card["state"]
        assert card["state"]["projector_reason"] == reason, card["state"]
        assert card["install"]["enabled"] is False, card["install"]
        assert card["install"]["reason"] == cp.VERIFIED_NOTE, card["install"]
        if listed:
            assert card["load_now"]["shown"] is True and card["load_now"]["enabled"] is False
            assert card["load_now"]["reason"] == reason, card["load_now"]
        else:
            assert card["add"]["shown"] is True and card["add"]["enabled"] is False, card["add"]
            assert card["add"]["reason"] == reason and card["add"]["plan"] is None, card["add"]
        entry_line = catalog_cli._entry_line(card)
        assert "[verified, projector beside]" in entry_line, entry_line
        assert entry_line.endswith(f"; not loaded: {reason}") and "\n" not in entry_line
    os.unlink(proj)
    r.start(GEMMA_ID, screening=True)
    job = finished(r)
    assert job["state"] == cj.VERIFIED and job.get("projector") is None, job
    assert catalog_cli.describe_job(job) == f"{GEMMA_ID}: verified (screening copy: for " \
                                            f"bench --profile only)"


def rt_07_a_projector_still_downloading_is_reported_at_install():
    """RT-07's job half (EC-1): downloading_mmproj-F32.gguf.part beside a complete GGUF is
    never a clean `verified`: the job names the pending projector."""
    s = Stage()
    s.write()
    _beside(s, "downloading_mmproj-F32.gguf.part", 100000000)
    r = s.runner()
    r.start(GEMMA_ID, screening=True)
    job = finished(r)
    assert job["state"] == cj.VERIFIED, job
    assert job["projector"] and "still downloading" in job["projector"], job
    assert "mmproj-F32.gguf" in job["projector"], job
    assert "verified, projector beside" in catalog_cli.describe_job(job)


def rt_08_the_install_moves_nothing_in_the_models_folder():
    """RT-08 (FR-5, D-C6): the install verdict, state_of, the card and the refusal leave the
    models tree as it was (names, sizes, mtimes)."""
    s = Stage()
    s.write()
    proj = _beside(s, "mmproj-F32.gguf", GEMMA_PROJ)
    _beside(s, "downloading_mmproj-F16.gguf.part", 4096)
    before = _tree(s.models)
    r = s.runner()
    r.start(GEMMA_ID, screening=True)
    finished(r)
    cache = catalog.read_hash_cache(s.state)
    entries = [s.entry]
    cp.entry_card(s.entry, _card_facts(entries, s.entry, s.models, cache, {}, listed=True))
    catalog.projector_refusal(s.entry, proj)
    assert _tree(s.models) == before


TESTS = [rt_s1_screening_skips_only_the_test_record_clause,
         rt_s2_screening_keeps_runtime_vram_machine_and_accelerator,
         rt_s3_screening_refusal_candidates_only_and_the_setting_on,
         rt_s3b_an_approved_entry_is_screened_where_it_has_no_test_record_yet,
         rt_s3c_a_verify_of_files_already_here_needs_no_test_record,
         rt_s4_install_decision_with_screening,
         rt_s5_a_screening_job_verifies_marks_and_bench_sees_it_verified,
         rt_s6_the_mark_is_written_before_any_byte_is_verified,
         rt_s7_a_normal_verified_install_clears_only_that_entrys_mark,
         rt_s8_a_resumed_screening_job_keeps_the_mode_and_marks_at_verified,
         rt_s9_the_disk_check_still_applies_to_a_screening_download,
         rt_s10_a_screening_copy_card_offers_no_add_and_no_load_now,
         rt_s11_a_pass_record_for_this_machine_ends_the_screening_rule,
         rt_s12_read_screening_fails_to_no_marks,
         rt_s13_the_cli_flag_and_the_job_line,
         rt_s15_the_mark_covers_every_entry_pinning_the_same_files,
         rt_s16_a_verify_only_job_leaves_the_mark,
         rt_02_the_install_reports_the_projector_it_finds_beside_the_verified_file,
         rt_07_a_projector_still_downloading_is_reported_at_install,
         rt_08_the_install_moves_nothing_in_the_models_folder]


if __name__ == "__main__":
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        shutil.rmtree(_SANDBOX, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
