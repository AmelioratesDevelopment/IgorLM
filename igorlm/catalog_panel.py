"""
The Model catalog, LM Studio and About panels' payload (feature_lmstudio_model_catalog Phase 2).

GET /settings/api/catalog answers `Panel.state()`:

  {"catalog":  {"file", "problems", "candidates": {"on", "note", "file", "env", "hidden"}},
   "entries":  [one card per visible entry: its pins, size, tested_on, fit, state, install],
   "lmstudio": {"supported", "found", "lms", "home", "kind", "app", "models_dir", "api",
                "api_up", "running", "runtime", "guidance", "machine", ...},
   "actions":  {"ok", "reason"}            catalog.catalog_actions_allowed() (FR-10)
   "job":      the install job (catalog_jobs.Runner.job()), or None
   "poll":     True while that job runs, or while a listed catalog autoload model is not
               loaded (the page then polls every 2 s)
   "about":    {"credit", "licence", "commit", "docs": {"file", "section"}},
   "setup":    setup_check.evaluate()'s checklist (feature_lmstudio_setup_assistant FR-S5)}

and `Panel.badges()` gives model_select.build_state() FR-14's index.

Slice 3b (Tasks 3.3, 3.5, 3.6): each card also carries "add" (add_state(): "Add to my list (loads
it now)" and its plan, add_plan(), which the Models tab reviews and saves) and "load_now"
(load_now_state()); state_of() judges the identifier the injected identity port
(server._catalog_identity) names, over the RAW `lms ps` rows of the same discovery read.
LocationRule is model_select's catalog port (FR-17's predicate and the pins).

Each card's Install (Phase 3, slice 3a, Task 3.5) is install_state(): enabled where the gate is
open, the entry fits, no job runs and state_of() is "not downloaded" or "downloaded, not
verified"; labelled "Verify" when every pinned file is already on disk at its size (no download
will happen: the same route and job). A hash mismatch or a wrong size (D-C21) disables it with
its reason: pressing Install cannot repair either. install_refusal() is the one rule the card
and the install route share. A non-chat entry (the approved vision entry) is never downloaded:
it offers Verify, checksum only, once every file is on disk (user decision 2026-11-22), and
the role refusal otherwise. Nothing here runs `lms` itself:
discovery goes through the injected runner (the daemon's gated server._lms), and the only other
I/O is file reads, one bounded GET of LM Studio's /api/v1/models (and, only when that fails,
one of /v1/models for the setup checklist) at the discovery address and at each enabled
engine's address, all asked at the same time (feature_lmstudio_setup_assistant NFR-S5), H5's
read-only GPU query, one disk-usage call, where IgorLM manages LM Studio the injected launch
preview (the healer's plan, read-only: no lock and no launch) and the setup-actions journal,
and, once at daemon start, `git rev-parse`. Each state() also writes the checklist's small
summary file into the state directory (setup_check.write_summary). fresh_checklist() drops
every cached fact first: a confirmed setup action (setup_actions.run()) judges and re-judges
from facts read now. NFR-2: the lms- and API-derived facts are cached for
5 s (discovery's own cache, and FACTS_TTL_S here), a GPU once read for the daemon's lifetime
(an unknown one for 5 s), and the callers run all of it in a worker thread. Stdlib only.
"""
from __future__ import annotations

import concurrent.futures
import copy
import math
import os
import platform
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from igorlm import briefing_log
from igorlm import catalog
from igorlm import catalog_jobs
from igorlm import lmstudio
from igorlm import lmstudio_busy
from igorlm import lmstudio_jobs
from igorlm import lmstudio_locate
from igorlm import lmstudio_manage
from igorlm import lmstudio_power
from igorlm import lmstudio_runtimes
from igorlm import lmstudio_settings
from igorlm import model_profiles
from igorlm import model_select as ms
from igorlm import net_interfaces
from igorlm import setup_actions
from igorlm import setup_check
from igorlm import setup_facts
from igorlm import version
from igorlm.credit import CREDIT                    # the author credit on About
from igorlm.release import layout

# The daemon's identity (daemon.repo, which launch.probe() compares and Home shows) is the stable
# root of its tree: <app>/current on the current release, whether the process was started
# through <app>/current or from a cwd the kernel resolved to versions/<v>; a checkout's resolved
# path otherwise (bug_release_install_fresh_findings FR-4).
REPO = layout.stable_root(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LICENCE = "MIT"
DOCS_FILE = os.path.join(REPO, "README.md")
DOCS_SECTION = "Settings: the ordered model list"
# Why Install is refused, beside the gate's, the fit's and a running job's (Task 3.5).
ROLE_REFUSAL = "Only chat models can be installed from the catalog in this version"
HIDDEN_REFUSAL = ("This is a candidate entry, shown only while the catalog-candidates Setting "
                  "is on")
WRONG_SIZE_REPAIR = ("LM Studio reports this file as downloaded, so pressing Install cannot "
                     "repair it: remove it in LM Studio (My Models), then press Install")
VERIFIED_NOTE = "Every pinned file is verified: there is nothing to install"
# feature_vram_tiers, user decision 2026-11-26: a screening copy's card line.
SCREENING_NOTE = ("Downloaded for screening: this copy is only for igorlmctl bench --profile "
                  "{id}. It is not offered for your model list or Load now until the catalog "
                  "has a passing test record for this machine")
VERIFY_NOTE = ("The file is already in LM Studio's models folder: Verify checks its size and "
               "sha256, with no download")
# FR-21 (feature_model_profiles Task 4.5): how a vision entry is served, beside the Install
# refusal (ROLE_REFUSAL stays: Install of a vision entry is never offered, D-15).
SERVED_TEXT = ("IgorLM runs this model itself; placement: {placement} ({source}). Change it "
               "under Model configuration on Home")
UNKNOWN_COMMIT = "unknown"
API_TIMEOUT_S = setup_facts.API_TIMEOUT_S     # NFR-2: the whole answer within 1 s
FACTS_TTL_S = 5.0                    # NFR-2: as discovery's cache
GIT_TIMEOUT_S = 5
_OS_NAMES = {"Linux": "linux", "Windows": "windows", "Darwin": "darwin"}   # tested[].os values
_CARD_FIELDS = ("id", "status", "role", "display_name", "model_key", "publisher", "source",
                "load", "fast_method", "runtime", "requires")
_TESTED_FIELDS = ("os", "accelerator", "gpu", "host", "date", "lmstudio", "runtime")


# ---- pure parts -----------------------------------------------------------------------------
def repo_commit(root: str = REPO) -> str:
    """`git rev-parse --short HEAD` of the checkout IgorLM runs from; a release tree's commit
    from its RELEASE.json (version.py, FR-1); else "unknown"."""
    rel = version.release_facts(root)
    if rel is not None:
        return rel.commit[:version.SHORT_SHA] if rel.commit else UNKNOWN_COMMIT
    try:
        r = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=GIT_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN_COMMIT
    out = r.stdout.strip()
    return out if r.returncode == 0 and out else UNKNOWN_COMMIT


def about(commit: str) -> dict:
    """The About panel's facts (FR-11)."""
    return {"credit": CREDIT, "licence": LICENCE, "commit": commit,
            "docs": {"file": DOCS_FILE, "section": DOCS_SECTION}}


def tested_on(entry_doc: dict) -> list[dict]:
    """FR-5's tested-on chips: one per passing test record."""
    return [{k: t.get(k) for k in _TESTED_FIELDS}
            for t in entry_doc["tested"] if t.get("result") == "pass"]


def install_refusal(entry_doc: Mapping, fit_result: tuple[str, str], actions: Mapping,
                    job: Mapping | None, files_present: bool = False,
                    maintenance: Mapping | None = None) -> str | None:
    """Why Install (or Verify) may not start for this entry now, or None: the gate's reason
    (FR-10), an LM Studio management job past waiting-idle (`maintenance`, its record:
    lmstudio_busy's rule, feature_lmstudio_management RT-3), a running job (one slot), then for
    a role other than chat the role refusal unless every file is already on disk
    (`files_present`: a checksum-only Verify, no download and no load; user decision
    2026-11-22), and for chat the fit's reason (EC-10), except that a missing test record
    for this system does not refuse such a Verify either (2026-12-24). The role comes before the fit, so an
    unfit machine is never told a vision model could be installed. The card and the install
    route both ask it."""
    if not actions.get("ok"):
        return actions.get("reason") or "catalog actions are not allowed on this host"
    held = maintenance_refusal({"maintenance": maintenance})
    if held:
        return held
    if job and job.get("state") in catalog_jobs.NON_TERMINAL:
        return catalog_jobs.running_text(job)
    if entry_doc["role"] != "chat":
        return None if files_present else ROLE_REFUSAL
    verdict, reason = fit_result
    if verdict == catalog.UNTESTED and files_present:
        # Every file is on disk, so what starts is a checksum-only Verify: no download, and
        # the job never loads anything. Whether a file is the catalog's file is the same
        # question on every system, so no test record for this one is asked for (the owner's
        # decision, 2026-12-24: on a system without a record yet, Windows then, Verify was
        # refused and Setup could never finish). Installing (a download) where the entry has
        # no record stays refused, and whether the model and runtime are an approved profile
        # here is still what the test records say (Setup's S12 and S16).
        return None
    return reason if verdict != catalog.FITS else None


def install_decision(entry_doc: Mapping, facts: Mapping, shown: set,
                     screening: bool = False) -> str | None:
    """The install route's decision over facts read now (None: it may start): the gate, a
    candidate the Setting hides (not in `shown`), then install_refusal() with whether every
    file is already on disk (a non-chat entry may only be Verified) and the LM Studio
    management job's record (RT-3).

    `screening` (feature_vram_tiers, user decision 2026-11-26): first
    catalog.screening_refusal() (whether this entry may be screened at all: a candidate is in
    `shown` exactly while the catalog-candidates Setting is on), then the gate and the same
    install_refusal() over fit(screening=True), which skips only the test-record clause."""
    if screening:
        # A candidate is in `shown` exactly while the Setting is on. An approved entry is
        # always shown, so where one may be screened at all (this machine's kind has no test
        # record for it yet) the Setting itself is asked: facts["candidates_on"], absent
        # reads as off. Everywhere else the answer is what it was: an approved entry is
        # told it installs normally, whatever the Setting says.
        first_record = (entry_doc.get("status") == "approved"
                        and catalog.untested_here(entry_doc, facts.get("machine")))
        on = bool(facts.get("candidates_on")) if first_record else entry_doc["id"] in shown
        why = catalog.screening_refusal(entry_doc, on, facts.get("entries"),
                                        facts.get("machine"))
        if why:
            return why
    actions = facts.get("actions") or {}
    if not actions.get("ok"):
        return actions.get("reason") or "catalog actions are not allowed on this host"
    if entry_doc["id"] not in shown:
        return HIDDEN_REFUSAL
    present = catalog.state_of(entry_doc, facts)["state"] == catalog.UNVERIFIED
    verdict = catalog.fit(entry_doc, facts.get("machine"), screening=screening)
    return install_refusal(entry_doc, verdict, actions, None, files_present=present,
                           maintenance=facts.get("maintenance"))


def _state_refusal(state: Mapping) -> str | None:
    """Why the files' state leaves nothing for Install to do or repair, or None."""
    st = state["state"]
    if st in catalog.VERIFIED_STATES:
        return VERIFIED_NOTE
    bad = [f for f in state["files"] if f["status"] in ("mismatch", "wrong_size")]
    if st == catalog.HASH_MISMATCH:
        named = ", ".join(f["path"] for f in bad if f["status"] == "mismatch")
        return (f"hash mismatch: {named} is kept and named here (D-C6); remove it in LM Studio "
                f"(My Models), then press Install")
    if st == catalog.WRONG_SIZE:
        f = next(f for f in bad if f["status"] == "wrong_size")
        return f"wrong size: {f['path']} is {f['size']} of {f['pinned']} bytes. {WRONG_SIZE_REPAIR}"
    return None


def _to_download(entry_doc: Mapping, state: Mapping) -> tuple[int, int]:
    """(bytes still to download, bytes of LM Studio's .part files already here)."""
    pins = {i: p for i, p in enumerate(entry_doc["files"])}
    todo = partial = 0
    for i, f in enumerate(state["files"]):
        if f["status"] in ("missing", "wrong_size"):
            part = f.get("partial") or 0
            partial += part
            todo += max(0, pins[i]["size"] - part)
    return todo, partial


def install_state(entry_doc: Mapping, fit_result: tuple[str, str], actions: Mapping,
                  state: Mapping, job: Mapping | None = None,
                  models_dir: str | None = None, maintenance: Mapping | None = None) -> dict:
    """The card's Install button: {"enabled", "reason", "label" (Install, or Verify when every
    file is on disk at its size), "download_bytes", "folder", "note"}. The files' own state
    (verified, hash mismatch, wrong size) explains first, then install_refusal()."""
    todo, partial = _to_download(entry_doc, state)
    unverified = state["state"] == catalog.UNVERIFIED
    note = VERIFY_NOTE if unverified else ""
    if partial:
        note = (f"LM Studio's partial download ({partial / 1e9:.1f} GB) is in the models "
                f"folder: Install continues it")
    why = _state_refusal(state) or install_refusal(entry_doc, fit_result, actions, job,
                                                   files_present=unverified,
                                                   maintenance=maintenance)
    return {"enabled": why is None, "reason": why or "", "label": "Verify" if unverified
            else "Install", "download_bytes": todo, "folder": models_dir, "note": note}


def served(entry_doc: Mapping, profiles: Iterable[Mapping]) -> dict | None:
    """FR-21: {"text", "href"} saying how a vision entry is served (its placement in force,
    from model_profiles.resolve()'s row in `profiles`), or None for any other role."""
    if entry_doc.get("role") != "vision":
        return None
    row = next((r for r in profiles if r.get("entry") == entry_doc["id"]), None)
    item = (row or {}).get("settings", {}).get(model_profiles.VISION_PLACEMENT)
    placement, source = ((item["display"], item["source"]) if item
                         else (model_profiles.PLACEMENT_LABELS[model_profiles.AUTO],
                               model_profiles.SRC_DEFAULT))
    return {"text": SERVED_TEXT.format(placement=placement, source=source), "href": "#home"}


def machine_chat(entries: list[dict], machine: Mapping | None) -> dict | None:
    """catalog.chat_for_machine() for fit()'s machine facts (None: not read yet): the chat
    entry the setup checklist, the runtime judgement and the catalog cards treat as this
    machine's (feature_vram_tiers FR-6)."""
    return catalog.chat_for_machine(entries, (machine or {}).get("accelerator"))


def setup_input(facts: Mapping, entries: list[dict]) -> dict:
    """setup_check.evaluate()'s input: `facts` plus "approved_chat", this machine's pick."""
    return dict(facts, approved_chat=machine_chat(entries, facts.get("machine")))


def tier_card(entry_doc: Mapping, pick: Mapping | None) -> dict | None:
    """A capped tier entry's tier line, measured-on caveat and whether it is this machine's
    pick (feature_vram_tiers FR-7, W3); None for an entry with no capped pass record."""
    facts = catalog.tier_facts(entry_doc)
    if facts is None:
        return None
    return dict(facts, pick=bool(pick) and pick.get("id") == entry_doc["id"])


def entry_card(entry_doc: dict, facts: Mapping) -> dict:
    """One catalog card (FR-5). `facts`: catalog.state_of()'s facts plus "machine" (fit()'s),
    "actions" ({"ok", "reason"}), "job" (the Runner's job, or None), "profiles"
    (model_profiles.resolve()'s rows, for a vision entry's "served" line, FR-21), "chat_pick"
    (machine_chat()'s entry, for a tier entry's card) and, for Add and Load now (slice 3b),
    "location_rule", "selection", "engine_list", "discovery_url", "autoload" and "stack".
    Only a capped tier entry's card has a "tier" key (feature_vram_tiers FR-7). "screening"
    is SCREENING_NOTE for a verified screening copy (catalog.screening_copy() over
    facts["screening_marks"]), else None; such a card offers no Add and no Load now."""
    verdict, reason = catalog.fit(entry_doc, facts.get("machine"))
    state = catalog.state_of(entry_doc, facts)
    job = facts.get("job")
    screening = catalog.screening_copy(entry_doc, facts.get("screening_marks") or {},
                                       facts.get("machine"))
    card = {k: entry_doc[k] for k in _CARD_FIELDS}
    card.update(notes=entry_doc.get("notes"),
                size=sum(f["size"] for f in entry_doc["files"]),
                files=[{"path": f["path"], "size": f["size"]} for f in entry_doc["files"]],
                tested_on=tested_on(entry_doc), fit={"verdict": verdict, "reason": reason},
                state=state,
                install=install_state(entry_doc, (verdict, reason), facts["actions"], state,
                                      job, facts.get("models_dir"), facts.get("maintenance")),
                job=job if job and job.get("entry") == entry_doc["id"] else None,
                add=dict(_OFF_ADD) if screening else add_state(entry_doc, state, facts),
                load_now=dict(_OFF_LOAD) if screening
                else load_now_state(entry_doc, state, facts),
                served=served(entry_doc, facts.get("profiles") or ()),
                screening=SCREENING_NOTE.format(id=entry_doc["id"])
                if screening and state["state"] in _FILES_PROVEN else None)
    tier = tier_card(entry_doc, facts.get("chat_pick"))
    if tier:
        card["tier"] = tier
    return card


# ---- slice 3b: the location rule, Add to my list and Load now (Tasks 3.3, 3.5, 3.6) ---------
# The not-shown Add and Load now (add_state's and load_now_state's own "off" answers).
_OFF_ADD = {"shown": False, "enabled": False, "reason": "", "note": "", "plan": None}
_OFF_LOAD = {"shown": False, "enabled": False, "reason": "", "stack": None, "autoload": False}
# Every pinned file proven and nothing of it loaded: VERIFIED, or PROJECTOR_BESIDE, where Add
# and Load now are shown disabled with the projector's reason (bug_mmproj_beside_chat_entry
# OD-3: the one catalog load would refuse it).
_FILES_PROVEN = (catalog.VERIFIED, catalog.PROJECTOR_BESIDE)
Identity = Callable[..., "tuple[dict, str] | None"]
ADD_LABEL = "Add to my list (loads it now)"
REVIEW_LOAD = ("Saving makes this the model IgorLM loads on this machine, and loads it now "
               "({size:.0f} GB, up to a few minutes). If another model is loaded in LM Studio on "
               "this GPU, unload it first, or the load fails and names it.")
JIT_NOTE = "LM Studio would load a second copy of it on demand (JIT is on)"


class LocationRule:
    """model_select's catalog port, built by the daemon from ONE discovery read: FR-17's
    predicate (catalog.counts_as_local, Task 3.6) and the entry's load pins (Task 3.5's
    validate() rule). `identity` is server._catalog_identity (a port: this module never reads
    the hostname); the file rule is catalog.files_verified over `models_dir` and the hash
    cache; `ps_rows` are that read's RAW `lms ps` rows (None: unknown)."""

    def __init__(self, identity: Identity, models_dir: str | None, hash_cache: Mapping,
                 ps_rows: list | None, caps: Mapping = catalog.LMS_CAPS):
        self._identity, self._models_dir, self._cache = identity, models_dir, hash_cache
        self._ps, self._caps = ps_rows, caps

    def counts_as_local(self, identifier: str) -> tuple[bool, str]:
        """(True, why) when `identifier` may count as on this machine before it is loaded."""
        ident = self._identity(identifier)
        if ident is None:
            return catalog.counts_as_local(None, False, self._caps, None)
        entry, name = ident
        files_ok = catalog.files_verified(entry, self._models_dir, self._cache)
        return catalog.counts_as_local(ident, files_ok, self._caps,
                                       catalog.instance_view(entry, name, self._ps))

    def pins(self, identifier: str) -> Mapping | None:
        """The catalog entry's load pins when `identifier` is a catalog identifier here."""
        entry = self.entry_for(identifier)
        return entry["load"] if entry else None

    def entry_for(self, identifier: str) -> Mapping | None:
        """The catalog entry the identity port names for `identifier` (the one the healer
        loads), or None when it is not a catalog identifier here."""
        ident = self._identity(identifier)
        return ident[0] if ident else None


def _entry_ref(e: Mapping, by_engine: Mapping) -> tuple[str | None, str | None]:
    """(model, url) of a selection entry: its own, or its backends.toml engine's."""
    if "model" in e:
        return e.get("model"), e.get("url")
    eng = by_engine.get(e.get("name")) or {}
    return eng.get("model"), eng.get("url")


def _new_entry(entry_doc: Mapping, identifier: str, url: str, taken: set) -> dict:
    """FR-9's pre-filled entry: the catalog's pins, reasoning-effort, enabled and autoload."""
    pins = entry_doc["load"]
    return {"name": ms.unique_name(identifier, taken), "model": identifier, "url": url,
            "enabled": True, "autoload": True, "context_budget": pins["context_length"],
            "parallel": pins["parallel"] or 1, "suppresses_reasoning": True}


def _move_autoload_and_disable(entry_doc: Mapping, doc: Mapping,
                               engines: list) -> tuple[list, list, str | None]:
    """(copied entries, disabled [{name, model}], the autoload holder): autoload cleared on
    every entry, and each enabled entry of the entry's model at this host's address disabled
    (G9: LM Studio would JIT-load a second copy)."""
    by_engine = {e["name"]: e for e in engines}
    entries, disabled, holder = copy.deepcopy(list(doc.get("entries", ()))), [], None
    for e in entries:
        model, where = _entry_ref(e, by_engine)
        if e.get("autoload"):
            holder = holder or e.get("name")
            e["autoload"] = False
        if (e.get("enabled") and catalog.is_entry_variant(entry_doc, model)
                and ms.is_this_host(where)):
            e["enabled"] = False
            disabled.append({"name": e.get("name"), "model": model})
    return entries, disabled, holder


def add_plan(entry_doc: dict, identifier: str, doc: Mapping, engines: Iterable[Mapping],
             url: str) -> dict:
    """What "Add to my list (loads it now)" proposes (Task 3.5, FR-9; G9): the new entry for
    `identifier` at this host's LM Studio `url` (the catalog's pins and fast method, autoload),
    inserted at rank 0 of `doc`'s entries, autoload cleared on the entry that held it, and every
    enabled entry of the entry's model (is_entry_variant) at this host's address disabled, so
    LM Studio never JIT-loads a second copy. {"entry", "selection" (the proposed list, unsaved),
    "disabled" [{name, model}], "disable" [names], "autoload_from", "review" [lines]}. The page
    applies entry/disable/autoload_from to the list it shows; nothing here saves."""
    new = _new_entry(entry_doc, identifier, url, {e.get("name") for e in doc.get("entries", ())})
    rest, disabled, holder = _move_autoload_and_disable(entry_doc, doc, list(engines))
    entries = [new] + rest
    size = sum(f["size"] for f in entry_doc["files"]) / 1e9
    review = [f"added: {new['name']} ({identifier}) at rank 1, the model IgorLM loads"]
    if holder:
        review.append(f"autoload moved from {holder}")
    review += [f"disabled: {d['name']} ({d['model']}): {JIT_NOTE}" for d in disabled]
    review.append(REVIEW_LOAD.format(size=size))
    return {"entry": new, "selection": dict(copy.deepcopy(dict(doc)), entries=entries),
            "disabled": disabled, "disable": [d["name"] for d in disabled],
            "autoload_from": holder, "review": review}


def _other_note(state: Mapping) -> str:
    """Before Add (EC-16): another instance of the model is loaded here under another name."""
    other = state.get("other_instance")
    if not other:
        return ""
    where = " from the verified file" if other.get("same_file") else ""
    return (f"loaded as {other['identifier']}{where}, not as {state['identifier']}: unload "
            f"{other['identifier']} in LM Studio first, or the load is refused")


def maintenance_refusal(facts: Mapping) -> str | None:
    """Why nothing may load in LM Studio now because an LM Studio management job holds it
    (lmstudio_jobs.disturbing() of facts["maintenance"], lmstudio_busy's wording), or None.
    Install, Add to my list and Load now ask it (feature_lmstudio_management RT-3, gate L3)."""
    if lmstudio_jobs.disturbing(facts.get("maintenance")):
        return lmstudio_busy.reasons({"management_job_running": True})[0]
    return None


def _add_allowed(facts: Mapping, rule: LocationRule, ident: str) -> tuple[bool, str]:
    """(ok, why): an LM Studio management job holding it (gate L3), the gate (FR-10, EC-14),
    then FR-17's rule for the identifier."""
    held = maintenance_refusal(facts)
    if held:
        return False, held
    actions = facts.get("actions") or {}
    if not actions.get("ok"):
        return False, actions.get("reason") or "catalog actions are not allowed on this host"
    return rule.counts_as_local(ident)


def shared_identifier_refusal(entry_doc: Mapping, ident: str | None,
                              rule: LocationRule | None) -> str:
    """Why this card may not add or load its identifier ("" when it may): the identity port
    names another entry for it, the approved entry of the same model key (OD-C4 (a)), so the
    healer would load that entry's settings, never this candidate's."""
    owner = rule.entry_for(ident) if rule is not None and ident else None
    if owner is None or owner["id"] == entry_doc["id"]:
        return ""
    return catalog.shared_identifier_text(entry_doc, owner, ident)


def add_state(entry_doc: dict, state: Mapping, facts: Mapping) -> dict:
    """The card's "Add to my list (loads it now)": {"shown", "enabled", "reason", "note",
    "plan"}. Shown for a verified entry whose catalog identifier is not in the list; enabled
    when the gate is open (FR-10, EC-14) and FR-17's rule holds for it (its reason otherwise).
    A candidate whose identifier the identity gives another entry is never offered a plan
    (shared_identifier_refusal). The note says, before Add, what the healer would refuse
    (EC-16). A projector beside the verified file (PROJECTOR_BESIDE) shows Add disabled with
    its reason (bug_mmproj_beside_chat_entry OD-3)."""
    ident, rule = state.get("identifier"), facts.get("location_rule")
    shown = bool(ident) and state["state"] in _FILES_PROVEN and not state.get("listed") \
        and rule is not None and entry_doc["role"] == "chat"
    off = dict(_OFF_ADD)
    if not shown:
        return off
    if state["state"] == catalog.PROJECTOR_BESIDE:
        return dict(off, shown=True, reason=state["projector_reason"])
    shared = shared_identifier_refusal(entry_doc, ident, rule)
    if shared:
        return dict(off, shown=True, reason=shared)
    ok, why = _add_allowed(facts, rule, ident)
    note = _other_note(state)
    plan = add_plan(entry_doc, ident, facts.get("selection") or {"entries": []},
                    facts.get("engine_list") or (), facts.get("discovery_url") or "")
    return {"shown": True, "enabled": bool(ok), "reason": "" if ok else why, "note": note,
            "plan": plan}


def load_now_state(entry_doc: dict, state: Mapping, facts: Mapping) -> dict:
    """The card's "Load now" (Task 3.5, EC-25): shown while the catalog identifier is listed
    and not loaded here, with the healer's stack state. Enabled only for the autoload model,
    by catalog.load_now_refusal() over the gate, the identity and the instance view; a listed
    entry that is not the autoload model says what to do instead (the healer never loads it),
    and so does a candidate whose identifier the identity gives another entry, and a
    projector beside the verified file (PROJECTOR_BESIDE, OD-3: disabled with its reason; the
    page does not poll, since the healer refuses it too)."""
    ident = state.get("identifier")
    shown = (bool(ident) and state["state"] in _FILES_PROVEN and bool(state.get("listed"))
             and entry_doc["role"] == "chat")
    if not shown:
        return dict(_OFF_LOAD)
    if state["state"] == catalog.PROJECTOR_BESIDE:
        return dict(_OFF_LOAD, shown=True, reason=state["projector_reason"])
    shared = shared_identifier_refusal(entry_doc, ident, facts.get("location_rule"))
    if shared:
        return {"shown": True, "enabled": False, "reason": shared, "stack": None,
                "autoload": False}
    if facts.get("autoload") != ident:
        return {"shown": True, "enabled": False, "reason": catalog.not_autoload_text(ident),
                "stack": None, "autoload": False}
    held = maintenance_refusal(facts)
    if held:
        return {"shown": True, "enabled": False, "reason": held, "stack": facts.get("stack"),
                "autoload": True}
    actions = facts.get("actions") or {}
    view = catalog.instance_view(entry_doc, ident, facts.get("ps_rows"))
    status, why = catalog.load_now_refusal((bool(actions.get("ok")), actions.get("reason") or
                                            ""), (entry_doc, ident), view)
    return {"shown": True, "enabled": status == 202, "reason": why,
            "stack": facts.get("stack"), "autoload": True}


def polls_for(load_now: Mapping) -> bool:
    """Whether a card's Load now keeps the page polling: only for the listed autoload model
    that is not loaded (the healer's state moves), never for a disabled or other entry."""
    return bool(load_now.get("shown")) and bool(load_now.get("autoload"))


def autoload_model(doc: Mapping, engines: Iterable[Mapping]) -> str | None:
    """The identifier of the list's first enabled autoload entry (the healer's model), or
    None."""
    by_engine = {e["name"]: e for e in engines}
    for e in doc.get("entries", ()):
        if e.get("enabled") and e.get("autoload"):
            return _entry_ref(e, by_engine)[0]
    return None


def badge_index(entries: Iterable[dict], models_dir: str | None,
                hash_cache: Mapping) -> list[tuple[dict, bool]]:
    """FR-14's index for model_select.build_state(): (approved entry, every pinned file
    verified here by size and the hash cache). Candidates are never "approved"."""
    facts = {"models_dir": models_dir, "hash_cache": hash_cache}
    return [(e, catalog.state_of(e, facts)["state"] in _FILES_PROVEN)
            for e in entries if e["status"] == "approved"]


def listed_models(doc: Mapping, engines: Iterable[Mapping]) -> set[str]:
    """The identifiers the saved (or migrated) list routes to: state_of()'s "in your list"."""
    by_name = {e["name"]: e.get("model") for e in engines}
    out = {e.get("model") or by_name.get(e.get("name")) for e in doc["entries"]}
    return {m for m in out if isinstance(m, str)}


def lmstudio_section(lm: Mapping, url: str, api_up: bool, machine: Mapping) -> dict:
    """The LM Studio panel's payload: the locator facts, where the API was checked and whether
    it answered, and this machine's OS and GPU."""
    return dict(lm, found=bool(lm.get("lms") or lm.get("installs")), api=url, api_up=api_up,
                machine={"os": machine["os"], "accelerator": machine["accelerator"]})


def _accelerator_ttl(acc: Mapping) -> float:
    """How long an H5 read is kept: for the daemon's life once it found a GPU kind."""
    return FACTS_TTL_S if acc.get("kind") in (None, "unknown") else math.inf


def _host_of(mach: Mapping, runtimes: Mapping) -> dict:
    """The profile layer's host facts: fit()'s machine facts plus, from the runtimes
    inventory's summary, whether the selected runtime's folder exists and which runtimes are
    installed (model_profiles.runtime_judgement reads both, EC-2)."""
    return dict(mach, selected_installed=runtimes.get("selected_installed"),
                installed_runtimes=runtimes.get("installed"))


# ---- the facts, over injected ports ---------------------------------------------------------
class Panel:
    """The panels' facts over injected ports, cached (NFR-2).

    Attributes:
        runner: the gated `lms` runner discovery uses (the daemon's server._lms).
        applies: () -> bool, whether IgorLM manages this host's LM Studio (FR-A2).
        commit: the IgorLM commit shown on About.
        job: () -> the install job (catalog_jobs.Runner.job) or None; read fresh, never
            cached. use_jobs() wires it.
        identity: server._catalog_identity (slice 3b): (identifier=None, *, entry_id=None) ->
            (entry, identifier) | None. Without it no card is judged loaded and no Add or
            Load now is offered (a port: this module never reads the hostname).
        autoload: () -> the healer's model (server._chat_model, which honours
            IGORLM_CHAT_MODEL), else the list's first enabled autoload entry.
        owner: () -> setup's S17/S18 fact (server._setup_owner_facts: the LM Studio role,
            its owner and the keeper, keeper.setup_fact()); without it S17 and S18 are n/a
            ("not read").
    """

    def __init__(self, runner: Callable[..., tuple[int, str]], applies: Callable[[], bool],
                 commit: str = UNKNOWN_COMMIT, locator: Any = lmstudio_locate,
                 state_dir: Callable[[], str] = briefing_log.state_dir,
                 clock: Callable[[], float] = time.monotonic,
                 launch_preview: Callable[[], Mapping] | None = None,
                 job: Callable[[], Mapping | None] | None = None,
                 identity: Identity | None = None,
                 stack_state: Callable[[], Mapping] | None = None,
                 autoload: Callable[[], str | None] | None = None,
                 owner: Callable[[], Mapping] | None = None):
        self.runner, self.applies, self.commit = runner, applies, commit
        self._locator, self._state_dir, self._clock = locator, state_dir, clock
        self._launch_preview = launch_preview
        self.job: Callable[[], Mapping | None] = job or (lambda: None)
        self.identity = identity
        self._stack_state = stack_state
        self._autoload = autoload
        self._owner = owner
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, Any]] = {}
        self._last_host: tuple[float, dict] | None = None   # (read at, the host facts)
        self._sizes = lmstudio_runtimes.SizeCache()     # runtime folder sizes (NFR-2)

    def use_jobs(self, job: Callable[[], Mapping | None]) -> None:
        """Read the install job through `job` (settings_page.wire_catalog_jobs)."""
        self.job = job

    def refresh(self) -> None:
        """Forget every cached fact except the GPU (kept for the daemon's life, see
        machine()), and clear discovery's cache, so the next facts() reads them now."""
        with self._lock:
            kept = self._cache.get("accelerator")
            self._cache.clear()
            if kept is not None:
                self._cache["accelerator"] = kept
        ms.clear_discovery()

    def _cached(self, key: str, ttl: float | Callable[[Any], float],
                build: Callable[[], Any]) -> Any:
        """`build()`'s value, kept `ttl` seconds (or `ttl(value)` seconds, so a failed read
        can be kept briefly and a good one long). Two threads may both build on a miss; the
        values are equivalent, so the later write simply wins."""
        now = self._clock()
        with self._lock:
            hit = self._cache.get(key)
        if hit and hit[0] > now:
            return hit[1]
        value = build()
        keep = ttl(value) if callable(ttl) else ttl
        with self._lock:
            self._cache[key] = (now + keep, value)
        return value

    def lmstudio_facts(self) -> dict:
        """catalog.lmstudio_facts() over the locator (H1-H4) and the runtime reader."""
        return self._cached("lmstudio", FACTS_TTL_S, lambda: catalog.lmstudio_facts(
            self._locator, lmstudio.runtime_selected))

    def manage_facts(self, lm: Mapping) -> dict:
        """feature_lmstudio_management's read-only facts, each read once per call (the merge
        gate's L3): the management job's record, read fresh (the install refusal asks it,
        RT-3); the runtimes inventory (a listdir; the cached /proc and size reads), whose
        summary S12 reads and whose rows the Runtimes card shows ("inventory"); and the server
        settings S8/S10 read (lmstudio_settings: LM Studio's files and its listening address),
        cached as the others are."""
        maintenance = lmstudio_jobs.read_record(self._state_dir())
        inv = self._inventory(lm, maintenance)
        home, api = lm.get("home"), lm.get("api")
        server = self._cached(f"server {home} {api}", FACTS_TTL_S, lambda: (
            lmstudio_settings.server_settings(home, api).as_facts()))
        return {"runtimes": inv.summary(), "server_settings": server,
                "maintenance": maintenance, "inventory": inv}

    def _inventory(self, lm: Mapping, record: Mapping | None) -> lmstudio_runtimes.Inventory:
        """The runtimes inventory with every mark: the selection, the engines in use (/proc),
        the management job's rollback target and the folder sizes (SizeCache)."""
        home, sel = lm.get("home"), lm.get("runtime")
        backends = lmstudio_power.backends_dir(home or "")
        return lmstudio_runtimes.inventory(
            home, (sel["name"], sel["version"]) if sel else None,
            engine_exes=self._engine_exes(backends),
            rollback=lmstudio_jobs.rollback_target(record),
            sizes=self._sizes.sizes(backends) if backends else None)

    def _engine_exes(self, backends: str) -> list[str]:
        """The exe of every process this user runs from LM Studio's runtimes folder (the
        inventory's "in use" mark), cached as the other facts are; /proc only, no command."""
        def read() -> list[str]:
            return [p.exe for p in lmstudio_power.read_procs()
                    if lmstudio_power.is_backend_exe(p.exe, backends)]
        return self._cached("engine-exes " + backends, FACTS_TTL_S, read) if backends else []

    def manage_card(self, facts: Mapping | None = None,
                    entries: list[dict] | None = None) -> dict:
        """The LM Studio tab's management block (feature_lmstudio_management Phases 3-5, the
        unblocked part): the LM Studio card (version and how to update, D-P0-1, D-P0-2), the
        Runtimes card (the inventory, the last update check, the other extensions, D-P0-5),
        the Server settings card, and the M1 offer. Files, /proc and the last check only: it
        runs no `lms` (NFR-2), and on a view-only host every offer is disabled view-only.
        `facts` (this poll's facts(), whose inventory, job record and server settings are
        reused, so each is read once per poll) or None to read them here. The Runtimes card
        marks the versions tested for this machine's chat entry (machine_chat(); the merge
        gate's L1)."""
        lm = self.lmstudio_facts()
        manage = self.manage_facts(lm) if facts is None else facts
        mach = self.machine(lm) if facts is None else facts["machine"]
        inv = manage["inventory"]
        check = lmstudio_manage.read_check(self._state_dir())
        system = _OS_NAMES.get(platform.system(), platform.system().lower())
        kind, version, record = self._cached(
            "kind " + str(lm.get("app")), FACTS_TTL_S,
            lambda: lmstudio_manage.kind_facts(lm.get("installs") or (), system))
        server = manage["server_settings"]
        return {"lmstudio": lmstudio_manage.version_card(kind, version, record),
                "runtimes": lmstudio_manage.runtimes_card(
                    inv, check, tested=self._tested_runtimes(mach, inv, entries)),
                "server": lmstudio_manage.server_card(server),
                "offers": {setup_actions.CHECK_RUNTIMES: setup_actions.manage_offer(
                    setup_actions.CHECK_RUNTIMES, self.action_card(lm, check))}}

    @staticmethod
    def _tested_runtimes(mach: Mapping, inv: lmstudio_runtimes.Inventory,
                         entries: list[dict] | None) -> list[str]:
        """This machine's chat entry's tested runtimes (machine_chat(); the same records
        S12 and S16 compare with, model_profiles.runtime_judgement), or [] without one.
        `entries`: the catalog's, as the caller loaded them (None: load them here)."""
        chat = machine_chat(catalog.load()[0] if entries is None else entries, mach)
        judged = (model_profiles.runtime_judgement(chat, _host_of(mach, inv.summary()))
                  if chat else None)
        return list(judged["tested"]) if judged else []

    def action_card(self, lm: Mapping | None = None, check: Mapping | None = None) -> dict:
        """lmstudio_manage.action_card() for this host: the lms path, and why no management
        action can run here (view-only first, then no lms) or None."""
        lm = self.lmstudio_facts() if lm is None else lm
        check = lmstudio_manage.read_check(self._state_dir()) if check is None else check
        applies = bool(self.applies())
        view_only = catalog.view_only_reason(applies)
        # The binary the daemon's runner runs (the launch preview's, server.LMS_BIN), as
        # setup_actions._lms() names it; H1's path only where no preview was asked.
        launch = self._launch(applies) or {}
        lms = launch.get("lms") or lm.get("lms")
        gate = (f"{setup_actions.VIEW_ONLY}: {view_only}" if view_only else
                f"IgorLM runs lms from {lms}, and it is not there"
                if launch.get("lms") and launch.get("lms_found") is False else
                None if lms else "lms was not found, so IgorLM cannot ask LM Studio")
        return lmstudio_manage.action_card(lms, gate, check)

    def _read_accelerator(self) -> dict:
        try:
            return self._locator.accelerator()
        except NotImplementedError:                   # lmstudio_locate.UnsupportedOS
            return dict(lmstudio_locate.UNKNOWN_ACCELERATOR)

    def accelerator(self, build: bool = True) -> dict | None:
        """This machine's GPU (H5), cached as machine() keeps it. With `build` False only a
        cached read is returned (None before the first one), so a caller that must never run
        nvidia-smi (the profile blocks, NFR-2 of feature_model_profiles) can ask too."""
        if build:
            return self._cached("accelerator", _accelerator_ttl, self._read_accelerator)
        with self._lock:
            hit = self._cache.get("accelerator")
        return hit[1] if hit and hit[0] > self._clock() else None

    def host(self, build: bool = True) -> dict | None:
        """fit()'s machine facts (OS, GPU and LM Studio's selected runtime) for the profile
        layer (feature_model_profiles: the runtime is part of the approved combination). With
        `build` False only cached reads are used, and None comes back until both the GPU and
        LM Studio's facts were read once (the profile blocks never run nvidia-smi, NFR-2).
        The last read is kept whatever its age (stale-while-revalidate: host_age() tells the
        caller when to refresh it in the background), because Home polls less often than the
        facts' own TTL."""
        if build:
            lm = self.lmstudio_facts()
            sel = lm.get("runtime")
            host = _host_of(self.machine(lm), lmstudio_runtimes.inventory(
                lm.get("home"), (sel["name"], sel["version"]) if sel else None).summary())
            self._keep_host(host)
            return host
        with self._lock:
            last = self._last_host
        return dict(last[1]) if last else None

    def _keep_host(self, host: Mapping) -> None:
        """Remember the last host facts read (host(build=False) answers them)."""
        with self._lock:
            self._last_host = (self._clock(), dict(host))

    def host_age(self) -> float | None:
        """Seconds since host() or facts() last read the host facts, or None before the
        first."""
        with self._lock:
            last = self._last_host
        return None if last is None else max(0.0, self._clock() - last[0])

    def machine(self, lm: Mapping) -> dict:
        """fit()'s machine facts: the OS family, H5 and the runtime. A GPU that was read is
        kept for the daemon's life; an "unknown" (no tool, a slow or failed query) only for
        FACTS_TTL_S, so one bad moment never pins every fit verdict to "unknown"."""
        system = platform.system()
        return {"os": _OS_NAMES.get(system, system.lower()),
                "accelerator": self.accelerator(),
                "runtime": lm.get("runtime")}

    def _v1_models(self, url: str) -> list | None:
        """/api/v1/models' "models" at `url`, or None when LM Studio does not answer."""
        def read() -> list | None:
            try:
                data = ms.get_json(url + "/api/v1/models", API_TIMEOUT_S)
            except (OSError, ValueError):
                return None
            models = data.get("models") if isinstance(data, dict) else None
            return models if isinstance(models, list) else None
        return self._cached("v1 " + url, FACTS_TTL_S, read)

    def _compat_up(self, url: str) -> bool:
        """Whether the OpenAI-compatible /v1/models answers at `url`, cached as _v1_models is."""
        return self._cached("compat " + url, FACTS_TTL_S,
                            lambda: setup_facts.compat_api_up(url))

    def _ask(self, url: str) -> tuple[list | None, bool | None]:
        """What the LM Studio at `url` answers: (_v1_models(), then _compat_up() or None when
        REST v1 answered and it was not asked). At most API_TIMEOUT_S plus
        setup_facts.COMPAT_TIMEOUT_S on a miss; each answer is cached, a failed one too."""
        v1 = self._v1_models(url)
        return v1, (None if v1 is not None else self._compat_up(url))

    def _ask_all(self, urls: Iterable[str]) -> dict[str, tuple[list | None, bool | None]]:
        """_ask() of every distinct address, all at the same time (NFR-S5): the wait is the
        slowest single address, never the sum. The threads live for this call only."""
        distinct = list(dict.fromkeys(urls))
        if len(distinct) == 1:
            return {distinct[0]: self._ask(distinct[0])}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(distinct)) as pool:
            return dict(zip(distinct, pool.map(self._ask, distinct)))

    def _launch(self, applies: bool) -> dict | None:
        """The launch preview (setup_facts' "launch"), cached as the other facts are; None on a
        view-only host or where no preview port was given."""
        if not applies or self._launch_preview is None:
            return None
        return self._cached("launch", FACTS_TTL_S, lambda: dict(self._launch_preview()))

    def _link_last(self, applies: bool) -> dict | None:
        """setup_actions.last_link_change(), cached as the other facts are; None on a
        view-only host, where A3 is never offered."""
        if not applies:
            return None
        return self._cached("link_last", FACTS_TTL_S,
                            lambda: setup_actions.last_link_change(self._state_dir()))

    def _owner_fact(self) -> dict | None:
        """S17's and S18's fact (the owner port), cached as the other facts are; None without
        the port."""
        if self._owner is None:
            return None
        return self._cached("owner", FACTS_TTL_S, lambda: dict(self._owner()))

    def _interfaces(self) -> dict | None:
        """S8's interface facts (net_interfaces.read_interfaces(): /sys and /proc, read-only),
        cached as the other facts are; None off Linux."""
        return self._cached("interfaces", FACTS_TTL_S, net_interfaces.read_interfaces)

    def location_rule(self, found: Mapping) -> LocationRule | None:
        """model_select's catalog port over discovery result `found` (its RAW `lms ps` rows),
        the hash cache and the models folder; None without an identity port."""
        if self.identity is None:
            return None
        return LocationRule(self.identity, self.lmstudio_facts().get("models_dir"),
                            catalog.read_hash_cache(self._state_dir()), found.get("lms_ps"))

    def _identifiers(self) -> dict[str, str]:
        """{entry id: this host's catalog identifier} for every visible chat entry (the
        identity port's by-entry-id answer; the catalog loads only chat entries, so a verified
        vision entry gets no identifier and no residency); {} without the port."""
        if self.identity is None:
            return {}
        entries, _problems = catalog.load()
        out = {}
        for e in catalog.visible(entries, self._candidates()["on"]):
            if e["role"] != "chat":
                continue
            ident = self.identity(entry_id=e["id"])
            if ident:
                out[e["id"]] = ident[1]
        return out

    def _catalog_facts(self, doc: Mapping, engines: list, found: Mapping, url: str) -> dict:
        """The slice-3b facts state_of(), the cards and setup's S15 read (Tasks 3.3, 3.5)."""
        return {"ps_rows": found.get("lms_ps"), "identifiers": self._identifiers(),
                "location_rule": self.location_rule(found), "selection": doc,
                "engine_list": engines, "discovery_url": url,
                "autoload": (self._autoload() if self._autoload is not None
                             else autoload_model(doc, engines)),
                "stack": dict(self._stack_state()) if self._stack_state else None}

    def facts(self) -> dict:
        """state_of()'s and fit()'s facts for this machine, the gate, the LM Studio panel, and
        what the setup checklist judges besides: "applies", "engines" and "setup"
        (setup_facts.extra()'s new facts, with one row per enabled engine), and the slice-3b
        catalog facts (_catalog_facts)."""
        doc, _version, _source, _note = ms.editable()
        engines, problem = ms.engines_or_note()
        enabled, _problem = ms.enabled_engines_or_note()
        found = ms.discovery_for(doc, engines, self.runner)
        url = found.get("url") or ms.discovery_url(doc, engines)
        asked = self._ask_all([url] + [e["url"] for e in enabled])
        v1, compat = asked[url]
        answers = {u: (models is not None, old_api) for u, (models, old_api) in asked.items()}
        lm = self.lmstudio_facts()
        mach = self.machine(lm)
        applies, rows = bool(self.applies()), found.get("rows") or []
        ok, reason = catalog.catalog_actions_allowed(applies, v1 is not None, url)
        manage = self.manage_facts(lm)
        host = _host_of(mach, manage["runtimes"])
        self._keep_host(host)
        entries, _problems = catalog.load()
        profiles = [model_profiles.resolve(e, mach["accelerator"], state=self._state_dir(),
                                           host=host) for e in entries]
        catalog_facts = self._catalog_facts(doc, engines, found, url)
        return {**catalog_facts,
                "machine": mach, "rows": rows, "v1_models": v1, "profiles": profiles,
                "models_dir": lm.get("models_dir"),
                "hash_cache": catalog.read_hash_cache(self._state_dir()),
                "screening_marks": catalog.read_screening(self._state_dir()),
                "listed": listed_models(doc, engines), "actions": {"ok": ok, "reason": reason},
                "job": self.job(),
                "lmstudio": lmstudio_section(lm, url, v1 is not None, mach),
                "applies": applies, "engines": {"count": len(engines), "problem": problem},
                "setup": setup_facts.extra(
                    setup_facts.host_facts(self._locator, lm), applies, rows, compat,
                    setup_facts.engine_rows(enabled, answers, ms.engine_locations(
                        found, doc, engines, catalog_facts["location_rule"])),
                    launch=self._launch(applies), link_last=self._link_last(applies),
                    owner=self._owner_fact(), interfaces=self._interfaces()),
                **manage}

    def _setup(self, facts: Mapping, entries: list[dict], write: bool) -> dict:
        """The setup checklist over `facts` and this machine's chat entry (setup_input), and
        (FR-S8) its summary file; a summary that cannot be written never stops the answer."""
        result = setup_check.evaluate(setup_input(facts, entries), platform.system())
        if write:
            setup_check.write_summary(result, self._state_dir())
        return result

    def checklist(self, write: bool = True) -> dict:
        """The setup checklist alone (`igorlmctl setup`); state() carries the same one."""
        entries, _problems = catalog.load()
        return self._setup(self.facts(), entries, write)

    def fresh_checklist(self, write: bool = True) -> dict:
        """checklist() over facts read now (refresh() first): what setup_actions.run()
        judges a confirmation, and an action's outcome, against."""
        self.refresh()
        return self.checklist(write)

    def state(self) -> dict:
        """GET /settings/api/catalog's payload (see the module docstring)."""
        entries, problems = catalog.load()
        candidates = self._candidates()
        shown = catalog.visible(entries, candidates["on"])
        facts = self.facts()
        job = facts["job"]
        card_facts = dict(facts, chat_pick=machine_chat(entries, facts.get("machine")))
        cards = [entry_card(e, card_facts) for e in shown]
        return {"catalog": {"file": catalog.catalog_path(), "problems": problems,
                            "candidates": dict(candidates, hidden=len(entries) - len(shown))},
                "entries": cards,
                "lmstudio": facts["lmstudio"], "actions": facts["actions"], "job": job,
                "poll": bool(job and job.get("state") in catalog_jobs.NON_TERMINAL)
                or any(polls_for(c["load_now"]) for c in cards),
                "about": about(self.commit),
                "setup": self._setup(facts, entries, write=True),
                "manage": self.manage_card(facts, entries)}

    def install_check(self, entry_doc: Mapping, screening: bool = False) -> str | None:
        """Why the install route refuses `entry_doc` now (None: it may start):
        install_decision() over facts read now (`screening`: a screening install). A running
        job is the caller's check (the Runner it holds)."""
        entries, _problems = catalog.load()
        on = self._candidates()["on"]
        shown = {e["id"] for e in catalog.visible(entries, on)}
        return install_decision(entry_doc, dict(self.facts(), entries=entries,
                                                candidates_on=on), shown, screening=screening)

    def badges(self) -> list[tuple[dict, bool]] | None:
        """build_state()'s FR-14 index, or None (no badges at all) when the catalog is invalid:
        an invalid catalog must not label every model "not in catalog"."""
        entries, problems = catalog.load()
        if problems:
            return None
        return badge_index(entries, self.lmstudio_facts().get("models_dir"),
                           catalog.read_hash_cache(self._state_dir()))

    def _candidates(self) -> dict:
        """D-C7's Setting as the panel shows it: {"on", "note", "file", "env"}."""
        knob = catalog.candidates_setting(self._state_dir())
        value, note = knob.read()
        return {"on": value == "on", "note": note, "file": knob.path, "env": knob.env}
