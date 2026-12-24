"""
The approved model catalog: the one source of every trusted LM Studio configuration.

`igorlm/approved_models.json` pins, per entry, the exact model files (Hugging Face source,
path, size, sha256), the load parameters it was tested with, its fast method, the minimum
runtime, its hardware needs and one test record per platform (feature_lmstudio_model_catalog
FR-1, FR-2). This module owns the rules over it, and every consumer (the daemon, the CLI, the
installer, the healer) shares it:

  load / validate_doc       the strict validator; an invalid catalog fails closed
  entry / visible           look-ups (candidates only behind the catalog-candidates Setting)
  identifier_for / entry_for_identifier
                            <hostname-slug>-<model_key>, a device-unique LM Studio identifier,
                            and its reverse (only server._catalog_identity calls them outside)
  load_plan / load_target   the ONLY builder of pinned `lms load` arguments (One Enforcement
                            Site), aimed at this machine's `lms ls` row for the pinned file
  fit / state_of / matches  pure verdicts over machine facts, RAW `lms ps` rows and discovery
  local_row / instance_view the one residency rule (this machine's row of an identifier) and
                            the one residency reader over RAW `lms ps --json` rows
  files_verified / projector_files / load_refusal / counts_as_local / load_now_refusal
                            the healer's refusals, FR-17's location rule and Load now's rule
  projector_reason          the one projector verdict the install job records and the
                            catalog load refuses with (bug_mmproj_beside_chat_entry)
  merge_pin_fields / apply_pin_fields
                            the K/V pins merged into LM Studio's per-model defaults file
  pinned_path / partial_path / disk_need_bytes / cache_row
                            the install job's file rules, shared with state_of and setup's S13
                            (the one builder of each: the `.part` name, the disk need, a
                            hash-cache row)
  catalog_actions_allowed   FR-10's one gate for every catalog action: (ok, reason)
  badge / candidates_setting / read_hash_cache   the Settings view's rules (FR-14, D-C7, FR-7)
  gpu_class / entry_class / chat_for_machine
                            the one GPU class rule (D-2; a capped record by its tier) and THE
                            selection of a machine's chat entry (approved_chat: no machine)
  tier_facts                a capped tier entry's tier line and measured-on caveat (worded by
                            vram_tiers.tier_label / vram_tiers.caveat)
  installer_pins            the installer's KEY=value view (python3 -m igorlm.catalog)
  lmstudio_facts            the LM Studio facts payload, composed from the locator contract
  install_guidance          the "LM Studio is missing" text, displayed and never executed

Nothing here runs a process or opens a socket. load_plan returns argv (and the K/V fields with
where they go) for the caller to run; the only writer is apply_pin_fields, which the healer
calls just before a catalog load (LM Studio's one per-model defaults file, plus a one-time
backup in the IgorLM state directory). Stdlib only, so the CLI and install.sh import it on
system python3 (NFR-1).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import re
import shlex
import sys
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Any, NamedTuple

from igorlm import context_fit                 # the window rule (stdlib)
from igorlm import lms_variants as _variants   # "is this lms row model X" (stdlib)
from igorlm import setting
from igorlm import vram_tiers                  # the tier budgets (stdlib; imports catalog lazily)
from igorlm.hostos import files as hostfiles

SCHEMA = 1
CATALOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "approved_models.json")
CATALOG_ENV = "IGORLM_CATALOG_FILE"           # tests only: point load() at a fixture catalog
HOST_SLUG_MAX = 32
# D-C1 (b): LM Studio's per-model default config, the GUI's own file under its home.
MODEL_DEFAULT_CONFIG_DIR = ".internal/user-concrete-model-default-config"

# fit() verdicts (FR-5)
FITS, TOO_LITTLE_VRAM, UNTESTED, RUNTIME_TOO_OLD, UNKNOWN = (
    "fits", "too little VRAM", "untested here", "runtime too old", "unknown")
# fit(screening=True) only: the entry requires another accelerator than this machine's (the
# clause a matching pass record carries for a normal install).
OTHER_ACCELERATOR = "other accelerator"
# runtime_match() tiers (feature_lmstudio_management FR-7, D-M5)
TIER_TOO_OLD, TIER_NOT_APPROVED, TIER_APPROVED, TIER_UNKNOWN = (
    "too-old", "not-approved", "approved", "unknown")
# state_of() states (FR-5). WRONG_SIZE (D-C21, spike G6): LM Studio downloads into
# downloading_<name>.part and renames it when complete, so a final file of another size is not
# a download in progress; LM Studio answers already_downloaded for it, so Install cannot repair
# it.
NOT_DOWNLOADED, UNVERIFIED, VERIFIED, HASH_MISMATCH, WRONG_SIZE = (
    "not downloaded", "downloaded, not verified", "verified", "hash mismatch", "wrong size")
LOADED_AS_PINNED, LOADED_DIFFERENTLY, IN_LIST = (
    "loaded as pinned", "loaded differently", "in your list")
# bug_mmproj_beside_chat_entry OD-3 (user, 2026-11-27): every pinned file is verified, but a
# projector the entry does not declare sits beside the GGUF (LM Studio's downloader placed it,
# or is still writing it), so the one catalog load refuses: Install is done, Add and Load now
# are disabled with projector_refusal()'s reason.
PROJECTOR_BESIDE = "verified, projector beside"
# Per-file verify statuses, worst first (the job's verify map uses the same words).
_FILE_STATES = (("mismatch", HASH_MISMATCH), ("wrong_size", WRONG_SIZE),
                ("missing", NOT_DOWNLOADED), ("unverified", UNVERIFIED))
# The states Install (or Verify) can act on; never HASH_MISMATCH or WRONG_SIZE (Task 3.5).
INSTALLABLE_STATES = (NOT_DOWNLOADED, UNVERIFIED)
# Room the install job keeps beyond what it still has to download (one site: the job and
# setup's S13 both read disk_need_bytes()).
DISK_MARGIN_BYTES = 2 * 1024 ** 3
# bug_mmproj_beside_chat_entry Phase 1: the disk rule counts the pinned files only, and LM
# Studio's downloader may add a projector it cannot know the size of (up to 2.3 GB seen).
PROJECTOR_DISK_NOTE = ("LM Studio may also place a vision projector from the same repo, which "
                       "this check does not count")
_MIB = 1024 ** 2
# LM Studio's in-progress name for a download, in the final folder (spike G6, Step 6).
PARTIAL_PREFIX, PARTIAL_SUFFIX = "downloading_", ".part"

_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")        # no leading '-': never an lms flag
_MODEL_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")   # a token, short enough that an
#                                                     identifier_for() result fits IDENTIFIER
_TARGET = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}(@[A-Za-z0-9._-]{1,32})?")  # an lms key
_HF_URL = re.compile(r"https://huggingface\.co/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_VERSION = re.compile(r"[0-9]+(\.[0-9]+)*")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_COMMIT = re.compile(r"[0-9a-f]{7,40}")
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
KV_TYPES = ("f16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1")
FAST_METHODS = ("reasoning-effort", "assistant-prefill")
OSES = ("linux", "windows", "darwin")
ACCELERATORS = ("cuda", "metal", "none")
# feature_model_profiles D-2: a GPU class is <kind>-<tier>gb, the largest tier with vram >=
# TIER_FRACTION x tier GiB in whole MiB (class_floor_mib; model_profiles re-exports these).
TIERS_GB = (4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 192)
TIER_FRACTION = 0.95
GPU_KINDS = ("cuda", "metal")
CPU_CLASS = "cpu"
# feature_vram_tiers (OD-3, FR-2, FR-5): the tiers a capped record may claim, the desktop
# allowance and the verdicts are vram_tiers' (TIERS, ALLOWANCE_MIB, WITHIN/OVER/UNMEASURED);
# the smallest chat context is context_fit.min_chat_context(). The class floor formula stays
# here (class_floor_mib, for every class) and vram_tiers.floor_mib() reads it.
CAP_VERDICTS = (vram_tiers.WITHIN, vram_tiers.OVER, vram_tiers.UNMEASURED)


class CatalogError(ValueError):
    """The catalog cannot answer: it is invalid, unreadable, or lacks a needed entry."""


class LoadPlan(NamedTuple):
    """`lms` argv for one pinned load, and the K/V config the caller merges into LM Studio's
    per-model defaults file first ({"path", "fields"}; None when K/V is not pinned). load_plan
    writes nothing itself: apply_pin_fields() is the writer."""
    argv: list[str]
    config: dict | None


# ---- validation (FR-1, FR-2) --------------------------------------------------------------
# A field's nullability: never, only in a candidate entry (not pinned yet: LM Studio's
# default), or always (a fact the record may not know, such as the tested card's VRAM).
# OPTIONAL: the key may be absent; when present it is checked and may not be null.
NEVER, CANDIDATE, ALWAYS, OPTIONAL = 0, 1, 2, 3
Check = Callable[[Any], str]


def _text(v: Any) -> str:
    return "" if isinstance(v, str) and v.strip() else "must be a non-empty string"


def _match(rx: re.Pattern, what: str) -> Check:
    def check(v: Any) -> str:
        return "" if isinstance(v, str) and rx.fullmatch(v) else f"must be {what}, got {v!r}"
    return check


def _choice(*allowed: str) -> Check:
    def check(v: Any) -> str:
        return "" if v in allowed else f"must be one of {', '.join(allowed)}, got {v!r}"
    return check


def _pos_int(v: Any) -> str:
    ok = isinstance(v, int) and not isinstance(v, bool) and v > 0
    return "" if ok else f"must be a positive integer, got {v!r}"


def _nonneg_int(v: Any) -> str:
    ok = isinstance(v, int) and not isinstance(v, bool) and v >= 0
    return "" if ok else f"must be a non-negative integer, got {v!r}"


def _bool(v: Any) -> str:
    return "" if isinstance(v, bool) else f"must be true or false, got {v!r}"


def _gpu(v: Any) -> str:
    if v in ("max", "off"):
        return ""
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1
    return "" if ok else f"must be \"max\", \"off\" or a number in 0..1, got {v!r}"


def _list(v: Any) -> str:
    return "" if isinstance(v, list) else f"must be a list, got {v!r}"


def _rel_path(v: Any) -> str:
    if not isinstance(v, str) or not v or v.startswith("/") or "\\" in v:
        return f"must be a relative path using '/', got {v!r}"
    if any(ord(c) < 0x20 or c == "\x7f" for c in v):
        return f"must not contain control characters, got {v!r}"
    if any(part in ("", ".", "..") for part in v.split("/")):
        return f"must not contain '..', '.' or empty segments, got {v!r}"
    return ""


_KV = {"k": (_choice(*KV_TYPES), NEVER), "v": (_choice(*KV_TYPES), NEVER)}
_SOURCE = {"url": (_match(_HF_URL, "https://huggingface.co/<org>/<repo>"), NEVER),
           "quantization": (_match(_TOKEN, "a quantization name"), NEVER)}
_FILE = {"path": (_rel_path, NEVER), "size": (_pos_int, NEVER),
         "sha256": (_match(_SHA256, "64 lowercase hex characters"), NEVER)}
_LOAD = {"context_length": (_pos_int, NEVER), "parallel": (_pos_int, CANDIDATE),
         "gpu": (_gpu, CANDIDATE), "flash_attention": (_bool, CANDIDATE),
         "kv_cache": (_KV, CANDIDATE), "offload_kv_cache_to_gpu": (_bool, CANDIDATE),
         "vision_projector": (_bool, NEVER)}
_FAST = {"local": (_choice(*FAST_METHODS), ALWAYS), "lm_link": (_choice(*FAST_METHODS), ALWAYS)}
_RUNTIME = {"engine": (_text, NEVER), "min_version": (_match(_VERSION, "a version"), CANDIDATE),
            "why": (_text, NEVER)}
_REQUIRES = {"accelerator": (_choice(*ACCELERATORS), CANDIDATE),
             "min_vram_mib": (_nonneg_int, CANDIDATE),      # 0: placed on the CPU (D-8)
             "min_free_disk_mib": (_pos_int, CANDIDATE)}


def _int(v: Any) -> str:
    return "" if _mib(v) is not None else f"must be an integer, got {v!r}"


def _cap_tier(v: Any) -> str:
    ok = _mib(v) is not None and v in vram_tiers.TIERS
    return "" if ok else f"must be one of {', '.join(map(str, vram_tiers.TIERS))}, got {v!r}"


def _run_ids(v: Any) -> str:
    ok = isinstance(v, list) and v and all(isinstance(r, str) and r.strip() for r in v)
    return "" if ok else f"must name at least one bench run id, got {v!r}"


# feature_vram_tiers FR-2/FR-4: a pass record measured on a larger card held to a tier budget
# carries the run's cap block (vram_tiers.CAP_KEYS), plus the ids of the runs it was copied
# from (R7). A bench run's own cap has no `runs`: the Phase 3 tooling that writes a pass record
# from two runs adds it.
_CAP = {"tier_gb": (_cap_tier, NEVER), "floor_mib": (_pos_int, NEVER),
        "allowance_mib": (_nonneg_int, NEVER), "budget_mib": (_pos_int, NEVER),
        "footprint_peak_mib": (_pos_int, ALWAYS), "headroom_mib": (_int, ALWAYS),
        "verdict": (_choice(*CAP_VERDICTS), NEVER),
        "method": (_choice(vram_tiers.METHOD), NEVER), "runs": (_run_ids, NEVER)}
_TESTED = {"date": (_match(_DATE, "YYYY-MM-DD"), NEVER), "tester": (_text, NEVER),
           "host": (_text, NEVER), "os": (_choice(*OSES), NEVER),
           "accelerator": (_choice(*ACCELERATORS), NEVER), "gpu": (_text, NEVER),
           "vram_mib": (_pos_int, ALWAYS), "lmstudio": (_text, NEVER),
           "runtime": (_text, NEVER), "igorlm": (_match(_COMMIT, "a git commit"), ALWAYS),
           "result": (_choice("pass", "fail"), NEVER), "evidence": (_text, NEVER),
           "cap": (_CAP, OPTIONAL)}
_ENTRY = {"id": (_match(_ID, "[a-z0-9][a-z0-9._-]{0,63}"), NEVER),
          "status": (_choice("approved", "candidate"), NEVER),
          "role": (_choice("chat", "vision"), NEVER), "display_name": (_text, NEVER),
          "model_key": (_match(_MODEL_KEY, "a model key of at most 64 characters with no "
                                          "leading '-'"), NEVER),
          "publisher": (_text, NEVER), "format": (_text, NEVER), "arch": (_text, NEVER),
          "source": (_SOURCE, NEVER), "load": (_LOAD, NEVER), "fast_method": (_FAST, NEVER),
          "runtime": (_RUNTIME, NEVER), "requires": (_REQUIRES, NEVER),
          "files": (_list, NEVER), "tested": (_list, NEVER), "notes": (_text, OPTIONAL),
          # feature_vram_tiers OD-13 (a): an entry measured to show users an option (12C, the
          # approved file at a partial-GPU ratio) and never approvable in v1 (_check_entry).
          "measurement_only": (_bool, OPTIONAL)}


def _null_problem(nullable: int, candidate: bool) -> str:
    """Why a null value is refused for a field of this nullability ("" when it is allowed)."""
    if nullable == ALWAYS or (nullable == CANDIDATE and candidate):
        return ""
    if nullable == CANDIDATE:
        return "must be set (null leaves it unpinned, allowed only in a candidate)"
    return "must be set"


def _check_obj(obj: Any, spec: dict, where: str, candidate: bool, out: list[str]) -> None:
    """Append to `out` one problem per wrong field of `obj` against `spec`, named by its
    dotted path; unknown keys are problems too (a typo must not pass as an unset pin)."""
    if not isinstance(obj, dict):
        out.append(f"{where}: must be an object")
        return
    for key in sorted(set(obj) - set(spec)):
        out.append(f"{where}.{key}: unknown key")
    for key, (check, nullable) in spec.items():
        field = f"{where}.{key}"
        if key not in obj:
            if nullable != OPTIONAL:
                out.append(f"{field}: missing")
        elif obj[key] is None:
            if msg := _null_problem(nullable, candidate):
                out.append(f"{field}: {msg}")
        elif isinstance(check, dict):
            _check_obj(obj[key], check, field, candidate, out)
        elif msg := check(obj[key]):
            out.append(f"{field}: {msg}")


def _check_items(entry: dict, key: str, spec: dict, where: str, out: list[str]) -> list:
    """Check each record of the entry's list `key` (its list type is checked by _ENTRY)."""
    items = entry.get(key)
    items = items if isinstance(items, list) else []
    for i, item in enumerate(items):
        _check_obj(item, spec, f"{where}: {key}[{i}]", False, out)
    return items


def _check_entry(entry: Any, index: int, out: list[str]) -> None:
    if not isinstance(entry, dict):
        out.append(f"entries[{index}]: must be an object")
        return
    eid = entry.get("id")
    where = f"entry {eid!r}" if isinstance(eid, str) else f"entries[{index}]"
    found: list[str] = []
    _check_obj(entry, _ENTRY, "", entry.get("status") == "candidate", found)
    out.extend(f"{where}: {p.lstrip('.')}" for p in found)
    files = _check_items(entry, "files", _FILE, where, out)
    if not files and isinstance(entry.get("files"), list):
        out.append(f"{where}: files: must pin at least one file")
    tested = _check_items(entry, "tested", _TESTED, where, out)
    out.extend(_approval_problems(entry, tested, where))
    out.extend(_tier_problems(entry, tested, where))


def tested_record_problems(record: Any) -> list[str]:
    """Every problem validate_doc() would find in one `tested` record by itself: its fields
    (_TESTED) and, for a capped record, its cap against its tier (R7). [] when valid. The
    pass-record writer (tier_approval.pass_record) checks the record it builds with this
    before printing it; the entry-level rules (FR-5's floor, context, one tier) stay
    validate_doc()'s."""
    out: list[str] = []
    _check_obj(record, _TESTED, "tested", False, out)
    if isinstance(record, dict) and isinstance(record.get("cap"), dict):
        out.extend(f"tested.{p}" for p in _cap_problems(record))
    return out


def _approval_problems(entry: dict, tested: list, where: str) -> list[str]:
    """What an APPROVED entry needs beyond its fields: a pass record, and no measurement_only
    flag (feature_vram_tiers OD-13 (a): such an entry is measured, never offered)."""
    if entry.get("status") != "approved":
        return []
    out = []
    if not any(isinstance(t, dict) and t.get("result") == "pass" for t in tested):
        out.append(f"{where}: tested: an approved entry needs a record with result \"pass\"")
    if entry.get("measurement_only") is True:
        out.append(f"{where}: status: a measurement only entry is never approved (it is "
                   f"measured to show an option, not offered as a configuration)")
    return out


# ---- feature_vram_tiers FR-5: the tier rules -------------------------------------------------
def class_floor_mib(tier_gb: int) -> int:
    """The least memory (whole MiB) a card of class `<kind>-<tier_gb>gb` has: TIER_FRACTION x
    tier GiB, truncated (3,891 / 7,782 / 11,673 / 15,564 for the plan's tiers). gpu_class()
    classes by it, so a tier entry's requires.min_vram_mib and its class agree to the MiB. The
    one floor formula: vram_tiers.floor_mib() (the tier budgets) reads it."""
    return int(TIER_FRACTION * tier_gb * 1024)


def _tier_problems(entry: dict, tested: list, where: str) -> list[str]:
    """Every capped record's cap problems, then the approved tier entry's (FR-5)."""
    out = []
    for i, t in enumerate(tested):
        if isinstance(t, dict) and isinstance(t.get("cap"), dict):
            out.extend(f"{where}: tested[{i}].{p}" for p in _cap_problems(t))
    return out + [f"{where}: {p}" for p in _tier_entry_problems(entry, tested)]


def _cap_problems(record: dict) -> list[str]:
    """A capped record's cap that disagrees with itself or its tier (R7: the cap is copied
    from the run, never retyped). Only a cap whose fields pass _CAP is checked here."""
    shape: list[str] = []
    _check_obj(record["cap"], _CAP, "cap", False, shape)
    acc = record.get("accelerator")
    out = [] if acc == "cuda" else [f"cap: a tier cap is measured on a cuda card, got "
                                     f"accelerator {acc!r}"]
    if shape:
        return out
    return out + _cap_budget_problems(record["cap"]) + _cap_verdict_problems(record["cap"])


def _cap_budget_problems(cap: dict) -> list[str]:
    """The floor, the allowance (OD-3) and the budget, against the tier."""
    tier, floor, allowance = cap["tier_gb"], cap["floor_mib"], cap["allowance_mib"]
    out = []
    if floor != vram_tiers.floor_mib(tier):
        out.append(f"cap.floor_mib: must be {vram_tiers.floor_mib(tier)} for the {tier} GB tier, "
                   f"got {floor}")
    if allowance != vram_tiers.ALLOWANCE_MIB:
        out.append(f"cap.allowance_mib: must be {vram_tiers.ALLOWANCE_MIB} (the desktop "
                   f"allowance), "
                   f"got {allowance}")
    if cap["budget_mib"] != floor - allowance:
        out.append(f"cap.budget_mib: must be floor_mib - allowance_mib ({floor - allowance}), "
                   f"got {cap['budget_mib']}")
    return out


def _cap_verdict_problems(cap: dict) -> list[str]:
    """The headroom and the verdict, against the footprint peak and the budget."""
    peak, budget = cap["footprint_peak_mib"], cap["budget_mib"]
    out = []
    headroom = None if peak is None else budget - peak
    if cap["headroom_mib"] != headroom:
        out.append(f"cap.headroom_mib: must be budget_mib - footprint_peak_mib ({headroom}), "
                   f"got {cap['headroom_mib']}")
    verdict = (vram_tiers.UNMEASURED if peak is None
               else vram_tiers.WITHIN if peak <= budget else vram_tiers.OVER)
    if cap["verdict"] != verdict:
        out.append(f"cap.verdict: the footprint {peak} against the budget {budget} is "
                   f"{verdict!r}, got {cap['verdict']!r}")
    return out


def _capped_passes(tested: list) -> list[tuple[int, dict]]:
    """(index, cap) of each pass record carrying a cap object."""
    return [(i, t["cap"]) for i, t in enumerate(tested) if isinstance(t, Mapping)
            and t.get("result") == "pass" and isinstance(t.get("cap"), Mapping)]


def _one_tier(caps: list[tuple[int, dict]]) -> tuple[Any, list[str]]:
    """The one tier the capped records name, or a problem when they name several."""
    named: list[Any] = []
    for _i, c in caps:                    # a list, not a set: a malformed tier may be unhashable
        if c.get("tier_gb") not in named:
            named.append(c.get("tier_gb"))
    if len(named) > 1:
        return None, [f"tested: capped pass records name tiers {', '.join(map(str, named))}; "
                      f"an entry is held to one tier"]
    return named[0], []


def _tier_requirements(entry: dict, tier: int) -> list[str]:
    """An approved tier entry's floor, accelerator and context."""
    req = entry.get("requires") if isinstance(entry.get("requires"), dict) else {}
    load_ = entry.get("load") if isinstance(entry.get("load"), dict) else {}
    out = []
    if req.get("min_vram_mib") != vram_tiers.floor_mib(tier):
        out.append(f"requires.min_vram_mib: an approved {tier} GB tier entry needs the tier "
                   f"floor {vram_tiers.floor_mib(tier)}, got {req.get('min_vram_mib')!r}")
    if req.get("accelerator") != "cuda":
        out.append(f"requires.accelerator: an approved tier entry needs \"cuda\", got "
                   f"{req.get('accelerator')!r}")
    ctx = load_.get("context_length")
    least = context_fit.min_chat_context()
    if not isinstance(ctx, int) or ctx < least:
        out.append(f"load.context_length: an approved tier entry needs at least "
                   f"{least} (IgorLM's smallest input window), got {ctx!r}")
    return out


def _tier_entry_problems(entry: dict, tested: list) -> list[str]:
    """FR-5 for an approved chat entry whose pass records carry a cap: one tier, its floor as
    requires.min_vram_mib, cuda, a context IgorLM's input floor fits, every cap within."""
    caps = _capped_passes(tested)
    if not caps or entry.get("status") != "approved" or entry.get("role") != "chat":
        return []
    tier, problems = _one_tier(caps)
    if problems or tier not in vram_tiers.TIERS:   # a bad tier is reported by _CAP already
        return problems
    return _tier_requirements(entry, tier) + [
        f"tested[{i}].cap.verdict: an approved tier entry needs every cap "
        f"\"{vram_tiers.WITHIN}\", got {c.get('verdict')!r}"
        for i, c in caps if c.get("verdict") != vram_tiers.WITHIN]


def _shared_class_problems(entries: list[dict]) -> list[str]:
    """Two approved chat entries of one GPU class: chat_for_machine() picks one chat entry per
    class, so a second one would be chosen by file order or never (FR-5, register row 2.3)."""
    owner: dict[str, str] = {}
    out = []
    for e in entries:
        if e.get("status") != "approved" or e.get("role") != "chat":
            continue
        cls = entry_class(e)
        if cls is None:
            continue
        if cls in owner and owner[cls] != e["id"]:
            out.append(f"entries {owner[cls]!r} and {e['id']!r}: both approved chat entries of "
                       f"class {cls}; IgorLM picks one chat entry per GPU class, so at most "
                       f"one approved chat entry per class")
        owner.setdefault(cls, e["id"])
    return out


def validate_doc(doc: Any) -> list[str]:
    """Every problem in the catalog document `doc`, each naming its field; [] when valid."""
    if not isinstance(doc, dict):
        return ["catalog: must be a JSON object with \"schema\" and \"entries\""]
    out: list[str] = []
    if doc.get("schema") != SCHEMA:
        out.append(f"schema: must be {SCHEMA}, got {doc.get('schema')!r}")
    for key in sorted(set(doc) - {"schema", "entries"}):
        out.append(f"{key}: unknown key")
    entries = doc.get("entries")
    if not isinstance(entries, list):
        return out + ["entries: must be a list"]
    seen: set[str] = set()
    for i, entry in enumerate(entries):
        _check_entry(entry, i, out)
        eid = entry.get("id") if isinstance(entry, dict) else None
        if isinstance(eid, str):
            if eid in seen:
                out.append(f"entries[{i}]: duplicate id {eid!r}")
            seen.add(eid)
    named = [e for e in entries if isinstance(e, dict) and isinstance(e.get("id"), str)]
    return (out + _shared_key_problems(named) + _shared_file_problems(named)
            + _shared_class_problems(named))


def _key_class(entry: dict) -> str | None:
    """The GPU class that lets an approved entry share its model key: a chat entry's class
    (entry_class), None for a vision entry or an unclassifiable chat entry (which share it
    with no one)."""
    return entry_class(entry) if entry.get("role") == "chat" else None


def _key_clash(owners: Iterable[tuple[str, str | None]], eid: str,
               cls: str | None) -> str | None:
    """The id of the first other approved entry of the key that `eid` (of class `cls`) may not
    share it with: one of the same class, or either side unclassed. A repeated id is
    reported once, by validate_doc, so it is never its own clash."""
    return next((oid for oid, ocls in owners
                 if oid != eid and (cls is None or ocls is None or cls == ocls)), None)


def _shared_key_problems(entries: list[dict]) -> list[str]:
    """Two approved entries with one model key in one GPU class: one catalog identifier
    (D-C15) would name two pin sets on one machine, and the healer could load either. Approved
    chat entries of one key in DIFFERENT classes are allowed (user decision 2026-11-25 (1)):
    chat_for_machine() gives a machine one of them, and entry_for_identifier() names that one
    for the shared identifier. A vision or unclassifiable entry shares its key with no approved
    entry. A candidate may share an approved entry's key (OD-C4 (a)); entry_for_identifier()
    then names the approved one."""
    owners: dict[str, list[tuple[str, str | None]]] = {}
    out = []
    for e in entries:
        key = e.get("model_key")
        if e.get("status") != "approved" or not isinstance(key, str):
            continue
        cls = _key_class(e)
        clash = _key_clash(owners.get(key, ()), e["id"], cls)
        if clash is not None:
            where = f" in class {cls}" if cls else ""
            out.append(f"entries {clash!r} and {e['id']!r}: both approved with model_key "
                       f"{key!r}{where}; one identifier would name two pin sets on one "
                       f"machine, so at most one approved entry per model key per GPU class")
        owners.setdefault(key, []).append((e["id"], cls))
    return out


def _shared_file_problems(entries: list[dict]) -> list[str]:
    """Two entries pinning one path with a different size or sha256: the hash cache is keyed
    by path, so one verified file would prove one entry and contradict the other. A path one
    entry pins twice is refused too. Every pin is compared with the path's first pin."""
    pinned: dict[str, tuple[str, Any, Any]] = {}
    out = []
    for e in entries:
        files = e.get("files") if isinstance(e.get("files"), list) else []
        own: set[str] = set()
        for pin in (f for f in files if isinstance(f, dict) and isinstance(f.get("path"), str)):
            path = pin["path"]
            if path in own:
                out.append(f"entry {e['id']!r}: files path {path!r} is pinned twice")
            own.add(path)
            first = pinned.setdefault(path, (e["id"], pin.get("size"), pin.get("sha256")))
            if first[0] != e["id"] and first[1:] != (pin.get("size"), pin.get("sha256")):
                out.append(f"entries {first[0]!r} and {e['id']!r}: files path {path!r} "
                           f"is pinned with a different size or sha256 (one file, one hash)")
    return out


def catalog_path(path: str | None = None) -> str:
    """The catalog file: `path`, else IGORLM_CATALOG_FILE (tests only), else the shipped one."""
    return path or os.environ.get(CATALOG_ENV) or CATALOG_FILE


def load(path: str | None = None) -> tuple[list[dict], list[str]]:
    """(entries, problems). Any problem fails the whole catalog closed: entries is then [], so
    nothing is ever offered from a catalog that is partly wrong. Every problem names the file."""
    path = catalog_path(path)
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        return [], [f"{path}: cannot read the catalog: {e}"]
    problems = validate_doc(doc)
    if problems:
        return [], [f"{path}: {p}" for p in problems]
    return copy.deepcopy(doc["entries"]), []


def entry(entry_id: str, entries: list[dict] | None = None) -> dict | None:
    """The entry whose id equals `entry_id` exactly, from `entries` or the loaded catalog.
    None when there is no such id, and also when the loaded catalog is invalid (it fails
    closed); a caller that must tell the two apart calls load() and reads its problems."""
    pool = load()[0] if entries is None else entries
    return next((e for e in pool if e["id"] == entry_id), None)


def visible(entries: Iterable[dict], candidates_on: bool) -> list[dict]:
    """Approved entries, plus candidates when the catalog-candidates Setting is on (D-C7)."""
    return [e for e in entries if e["status"] == "approved" or candidates_on]


# ---- identifiers and the load plan (FR-8, D-C1, D-C15) ------------------------------------
def _host_slug(hostname: str) -> str:
    """Lowercase ASCII [a-z0-9-] of `hostname`, capped, "host" when nothing survives."""
    ascii_text = unicodedata.normalize("NFKD", str(hostname)).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    return slug[:HOST_SLUG_MAX].strip("-") or "host"


def identifier_for(entry_doc: dict, hostname: str) -> str:
    """D-C15: `<hostname-slug>-<model_key>`, a device-unique identifier that is never the bare
    key. The slug is lowercase [a-z0-9-], at most HOST_SLUG_MAX characters, and "host" when
    nothing ASCII survives (deterministic)."""
    return f"{_host_slug(hostname)}-{entry_doc['model_key']}"


def _gpu_arg(gpu: str | float) -> str:
    """`--gpu`'s value: "max"/"off" as is, a ratio without trailing zeros."""
    return gpu if isinstance(gpu, str) else f"{gpu:g}"


# Pins with no `lms load` flag, applied only through LM Studio's per-model defaults file.
# G1 answered (spike 2026-11-20, Step 3): only the K/V cache types are written there; flash
# attention and K/V offload are LM Studio's defaults, checked by state_of() after the load.
_CONFIG_ONLY_PINS = ("kv_cache",)
# The installed lms's capabilities (spike 2026-11-20; D-C20): the pilot's lms (LM Studio
# 0.4.28) accepts the hidden --local and has no --engine-config-file; --exact wants a full path.
# One constant: _load_spec and the FR-17 predicate (counts_as_local) both read it, so the rule
# and the loader cannot disagree about --local.
LMS_CAPS = MappingProxyType({"local_flag": True, "exact_flag": False,
                             "engine_config_file": False})
# What a loaded-as-pinned verdict cannot prove (G4 answered "no": no instance view reports it).
KV_NOTE = "K/V cache type: written to LM Studio's model defaults, not confirmable"


def _config_fields(pins: Mapping[str, Any]) -> list[dict]:
    """The K/V cache fields in the shape and order LM Studio's GUI wrote them (Step 3:
    `{checked: true, value: <type>}` under llm.load.llama.vCacheQuantizationType, then k)."""
    kv = pins["kv_cache"]
    if kv is None:
        return []
    return [{"key": f"llm.load.llama.{side}CacheQuantizationType",
             "value": {"checked": True, "value": kv[side]}} for side in ("v", "k")]


def _kv_config(entry_doc: dict) -> dict | None:
    """D-C1 (b): {"path", "fields"}, the K/V fields and the entry's own per-model defaults
    file (relative to LM Studio's home) they are merged into; None when K/V is not pinned."""
    fields = _config_fields(entry_doc["load"])
    if not fields:
        return None
    return {"path": f"{MODEL_DEFAULT_CONFIG_DIR}/{entry_doc['files'][0]['path']}.json",
            "fields": fields}


def _check_load_inputs(entry_doc: dict, identifier: Any, target: Any) -> None:
    """Raise ValueError unless `identifier` and the load target are safe argv values."""
    if not isinstance(identifier, str) or not IDENTIFIER.fullmatch(identifier):
        raise ValueError(f"not a valid LM Studio identifier: {identifier!r}")
    if not _MODEL_KEY.fullmatch(str(entry_doc.get("model_key"))):
        raise ValueError(f"not a valid model key: {entry_doc.get('model_key')!r}")
    if not isinstance(target, str) or not _TARGET.fullmatch(target):
        raise ValueError(f"not a valid lms load target: {target!r}")


def load_plan(entry_doc: dict, identifier: str, caps: Mapping[str, Any] | None,
              target: str | None = None) -> LoadPlan:
    """The ONE builder of a pinned `lms load` (the healer's _load_spec is its only caller).

    Every argv element comes from the validated entry, `identifier` or `target`; nothing
    user-typed. `target` is what `lms load` resolves: the modelKey of this machine's `lms ls`
    row for the verified file (load_target(); P3-1: the bare key with one variant on disk,
    `key@quant` with several), default the entry's model key. Context length, parallel and GPU
    offload are flags; the K/V types travel in the returned config (D-C1 (b)). `caps`
    (LMS_CAPS) adds --local / --exact. An unpinned (null) candidate field emits no flag.

    Raises:
        ValueError: `identifier` or `target` is not a safe lms value, or the model key is bad.
    """
    target = entry_doc.get("model_key") if target is None else target
    _check_load_inputs(entry_doc, identifier, target)
    caps = caps or {}
    pins = entry_doc["load"]
    argv = ["load", target, "--identifier", identifier,
            "--context-length", str(pins["context_length"])]
    if pins["parallel"] is not None:
        argv += ["--parallel", str(pins["parallel"])]
    if pins["gpu"] is not None:
        argv += ["--gpu", _gpu_arg(pins["gpu"])]
    argv.append("--yes")
    argv += [flag for cap, flag in (("local_flag", "--local"), ("exact_flag", "--exact"))
             if caps.get(cap) is True]
    return LoadPlan(argv, _kv_config(entry_doc))


# ---- verdicts over facts (FR-5, FR-14) ----------------------------------------------------
def _version(text: Any) -> tuple[int, ...] | None:
    """"2.31.2" as (2, 31, 2), so versions compare numerically; None when it is not one."""
    if not isinstance(text, str) or not _VERSION.fullmatch(text):
        return None
    return tuple(int(p) for p in text.split("."))


# One wording for where a runtime is chosen and listed (the merge gate's L2): S12's and S16's
# fixes, doctor's runtime fix and the reasons below all use these.
RUNTIMES_CARD = "the LM Studio tab's Runtimes card"
RUNTIME_PLACE = "in LM Studio (Runtime)"
RUNTIMES_CARD_MARKS = f"{RUNTIMES_CARD} lists the installed ones and marks the tested ones"


def tested_runtime_advice(tested: Iterable[str]) -> str:
    """What to do about a runtime that is too old or untested: select a tested one (named)
    when the approved profile has pass records naming runtimes, else a newer one. Following
    it never leaves S16 "not approved" (feature_model_profiles, user decision 2026-11-23)."""
    names = ", ".join(tested)
    if names:
        return (f"select (or download) a tested runtime ({names}) {RUNTIME_PLACE}; "
                f"{RUNTIMES_CARD_MARKS}")
    return f"select or download a newer one {RUNTIME_PLACE}; {RUNTIMES_CARD} lists them"


def runtime_verdict(entry_doc: dict, runtime: Mapping | None,
                    tested: Iterable[str] = ()) -> tuple[str, str] | None:
    """A runtime refusal (verdict, reason), or None when the runtime does not stop the fit.
    The one comparison of the selected runtime with an entry: fit() uses it, and the setup
    checklist's runtime check (setup_check S12) reads it through runtime_match(), which passes
    the `tested` runtimes so a too-old reason names them."""
    need = entry_doc["runtime"]["min_version"]
    engine = entry_doc["runtime"]["engine"]
    if need is None:
        return None
    if not runtime or _version(runtime.get("version")) is None:
        return UNKNOWN, "LM Studio's selected runtime is not known"
    name, have = str(runtime.get("name") or ""), runtime["version"]
    if not name.startswith(engine):
        return UNKNOWN, f"LM Studio's selected runtime is {name or 'unnamed'}, not {engine}"
    if _version(have) < _version(need):
        return RUNTIME_TOO_OLD, (f"LM Studio's runtime is {have}; this entry needs {need} or "
                                 f"later ({entry_doc['runtime']['why']}): "
                                 f"{tested_runtime_advice(tested)}")
    return None


class Match(NamedTuple):
    """runtime_match()'s answer.

    Attributes:
        tier: TIER_TOO_OLD | TIER_NOT_APPROVED | TIER_APPROVED | TIER_UNKNOWN.
        tested: The "<name> <version>" runtimes of the pass records compared with, in order.
        reason: One sentence for the checklist and the profile status.
    """
    tier: str
    tested: tuple[str, ...]
    reason: str


def parse_tested_runtime(text: Any) -> tuple[str, str] | None:
    """A pass record's runtime, "<name> <version>" (approved_models.json's tested[].runtime),
    as (name, version), or None when it has another shape."""
    parts = text.split() if isinstance(text, str) else []
    if len(parts) != 2 or _version(parts[1]) is None:
        return None
    return parts[0], parts[1]


def pass_records(entry_doc: Mapping, machine: Mapping | None) -> list[dict]:
    """The entry's own passing tested[] records for this machine's OS and, when it is known,
    its accelerator kind: what S12 compares with until feature_model_profiles supplies the
    active profile's records."""
    if not machine:
        return []
    os_name = machine.get("os")
    kind = (machine.get("accelerator") or {}).get("kind")
    known = kind not in (None, "unknown")
    return [dict(t) for t in entry_doc.get("tested") or ()
            if t.get("result") == "pass" and t.get("os") == os_name
            and (not known or t.get("accelerator") == kind)]


def runtime_match(entry_doc: dict, records: Iterable[Mapping],
                  selected: Mapping | None) -> Match:
    """The three-tier runtime comparison (feature_lmstudio_management FR-7, D-M5): below the
    entry's runtime.min_version is too-old (runtime_verdict's rule and text, called here, not
    copied); at or above it, approved only when the selected runtime's name AND version equal
    one passing record's "<name> <version>", else not-approved; a selection that is not known
    is unknown. `records` are the active profile's pass records (feature_model_profiles'
    resolve() passes them; S12 passes pass_records()). Pure."""
    tested = tuple(str(r.get("runtime")) for r in records
                   if r.get("result", "pass") == "pass"
                   and parse_tested_runtime(r.get("runtime")) is not None)
    refusal = runtime_verdict(entry_doc, selected, tested)
    if refusal is not None:
        verdict, reason = refusal
        return Match(TIER_TOO_OLD if verdict == RUNTIME_TOO_OLD else TIER_UNKNOWN, tested,
                     reason)
    if not selected or _version(selected.get("version")) is None:
        return Match(TIER_UNKNOWN, tested, "LM Studio's selected runtime is not known")
    have = f"{selected.get('name')} {selected['version']}"
    if any(parse_tested_runtime(t) == (selected.get("name"), selected["version"])
           for t in tested):
        return Match(TIER_APPROVED, tested, f"LM Studio's runtime is {have}, the one the "
                                            f"approved configuration was tested on")
    return Match(TIER_NOT_APPROVED, tested,
                 f"Custom configuration: not approved: LM Studio's runtime is {have}; " +
                 (f"it is not one the approved profile was tested on: "
                  f"{tested_runtime_advice(tested)}"
                  if tested else "no pass record names a runtime it was tested on"))


def vram_verdict(entry_doc: dict, acc: Mapping) -> tuple[str, str]:
    """The GPU-memory half of fit() (and the bench session's FR-C14 check): fits, too little
    VRAM, or unknown. A need of 0 (an entry
    placed on the CPU) fits without reading this machine's GPU memory."""
    need = entry_doc["requires"]["min_vram_mib"]
    if need is None or need == 0:
        return FITS, ""
    have = acc.get("vram_mib") or acc.get("unified_mib")
    if not isinstance(have, int):
        return UNKNOWN, "this machine's GPU memory is not known"
    if have < need:
        return TOO_LITTLE_VRAM, (f"this machine has {have} MiB of GPU memory; this entry needs "
                                 f"{need} MiB")
    return FITS, ""


def _passes_here(entry_doc: Mapping, os_name: str, kind: str) -> bool:
    """True iff the entry has a passing test record for this OS family and accelerator kind
    (D-C3's strict match: the clause D-C7's install gate rests on)."""
    return any(t.get("result") == "pass" and t.get("os") == os_name
               and t.get("accelerator") == kind for t in entry_doc.get("tested") or ())


def fit(entry_doc: dict, machine: Mapping | None, screening: bool = False) -> tuple[str, str]:
    """(verdict, reason) for this machine: fits | too little VRAM | untested here |
    runtime too old | unknown (| other accelerator, screening only). `machine` is {"os":
    linux|windows|darwin, "accelerator": H5's dict, "runtime": {"name", "version"} or None}.
    Approval is strict (D-C3): a pass record must match this OS family and accelerator kind.

    `screening` (feature_vram_tiers, user decision 2026-11-26: a screening download for
    `bench --profile`) skips ONLY that pass-record clause; in its place the entry's
    requires.accelerator, when set, must be this machine's kind. The machine-known rule, the
    runtime verdict and the VRAM verdict stay: a 12 GB entry fits a 16 GB card, an entry the
    card cannot hold is refused (the bench session would refuse to load it anyway)."""
    if not machine:
        return UNKNOWN, "nothing is known about this machine yet"
    os_name = machine.get("os")
    acc = machine.get("accelerator") or {}
    kind = acc.get("kind")
    if not os_name or kind in (None, "unknown"):
        return UNKNOWN, "this machine's OS or GPU is not known"
    if screening:
        want = entry_doc["requires"].get("accelerator")
        if want is not None and want != kind:
            return OTHER_ACCELERATOR, (f"this entry requires {want}; this machine's GPU is "
                                       f"{kind}")
    elif not _passes_here(entry_doc, os_name, kind):
        return UNTESTED, (f"no passing test record for {os_name} with {kind}; a tester must "
                          f"record one before this entry can be installed here")
    return runtime_verdict(entry_doc, machine.get("runtime")) or vram_verdict(entry_doc, acc)


def untested_here(entry_doc: Mapping, machine: Mapping | None) -> bool:
    """True iff `machine`'s OS and accelerator kind are known and `entry_doc` has no passing
    test record for them (fit()'s "untested here"): the one case in which an approved entry
    cannot be installed the normal way."""
    os_name = (machine or {}).get("os")
    kind = ((machine or {}).get("accelerator") or {}).get("kind")
    if not os_name or kind in (None, "unknown"):
        return False
    return not _passes_here(entry_doc, os_name, kind)


def screening_refusal(entry_doc: Mapping, candidates_on: bool,
                      entries: Iterable[Mapping] | None = None,
                      machine: Mapping | None = None) -> str | None:
    """Why `entry_doc` may not be installed for screening (None: it may): only while the
    catalog-candidates Setting is on (D-C7), and only an entry that cannot be installed the
    normal way: a candidate, or an approved entry on a `machine` whose OS and accelerator it
    has no passing test record for (the owner's decision, 2026-12-23: an approved entry is
    installed only where it passed, and it can only pass where a tester may verify and
    measure it, so without this a new system could never get its first record. Windows was
    that system). An approved entry that passed on this machine's kind installs normally and
    is refused here, as before, and so is one whose machine is not known. Never a
    measurement-only entry (OD-13 (a): never approvable, and its file is another entry's,
    which a normal or screening install of that entry brings; the refusal names those entries
    from `entries`, the loaded catalog when None)."""
    if not candidates_on:
        return (f"a screening install needs the catalog-candidates Setting on "
                f"({CANDIDATES_ENV}=on or <state>/{CANDIDATES_FILE} reading \"on\")")
    status = entry_doc.get("status")
    if status == "approved" and untested_here(entry_doc, machine):
        return None
    if status != "candidate":
        return (f"{entry_doc['id']} is {status}: only a candidate entry is "
                f"installed for screening (an approved entry installs normally where it has "
                f"a passing test record)")
    if entry_doc.get("measurement_only"):
        pool = load()[0] if entries is None else entries
        owners = [e["id"] for e in pool if not e.get("measurement_only")
                  and e["id"] != entry_doc["id"] and _same_files(e, entry_doc)]
        named = f" (install {' or '.join(owners)})" if owners else ""
        return (f"{entry_doc['id']} is measurement only: it reuses another entry's file and is "
                f"never installed for screening{named}")
    return None


def pinned_files(entry_doc: Mapping) -> list[dict]:
    """The entry's pinned files as [{"path", "sha256"}] (a screening mark records them)."""
    return [{"path": f.get("path"), "sha256": f.get("sha256")}
            for f in entry_doc.get("files") or ()]


def _pins(e: Mapping) -> set:
    """An entry's (or a screening mark's) pinned files as {(path, sha256)}."""
    return {(f.get("path"), f.get("sha256")) for f in e.get("files") or ()
            if isinstance(f, Mapping)}


def _same_files(a: Mapping, b: Mapping) -> bool:
    """True iff two entries pin the same files (path and sha256)."""
    return _pins(a) == _pins(b)


def _mark_covers(mark: Mapping, entry_doc: Mapping) -> bool:
    """True iff a screening mark's recorded files include every file `entry_doc` pins (a
    mark without a files list covers no other entry)."""
    if not isinstance(mark.get("files"), list):
        return False
    pins = _pins(entry_doc)
    return bool(pins) and pins <= _pins(mark)


def screening_copy(entry_doc: Mapping, marks: Mapping, machine: Mapping | None) -> bool:
    """True iff the entry's files here are a screening copy: a screening install marked it,
    or marked another entry whose files include all of this entry's (read_screening()'s
    `marks`; the hash cache proves files by path, so the copy is every such entry's), and
    the entry still has no passing record for this machine (D-C7 would refuse a normal
    install). Such a copy is only for `bench --profile`: the card offers no Add to my list
    and no Load now. Once a pass record for this machine is in the catalog the same verified
    file is an ordinary copy. An unknown machine fails closed."""
    if entry_doc.get("id") not in marks and not any(_mark_covers(m, entry_doc)
                                                     for m in marks.values()):
        return False
    os_name = (machine or {}).get("os")
    kind = ((machine or {}).get("accelerator") or {}).get("kind")
    if not os_name or kind in (None, "unknown"):
        return True
    return not _passes_here(entry_doc, os_name, kind)


def _pinned_quant(entry_doc: Mapping) -> str | None:
    """The entry's pinned quantization (source.quantization), or None."""
    quant = (entry_doc.get("source") or {}).get("quantization")
    return quant if isinstance(quant, str) and quant else None


def is_entry_variant(entry_doc: Mapping, model_key: str | None) -> bool:
    """True iff LM Studio model key `model_key` is the entry's model: its bare key (one
    variant on disk) or `model_key@<pinned quant>`, the name LM Studio gives it once the key
    has several variants (bug_vision_two_variants FR-8). Another quant is not the entry's."""
    return _variants.is_pinned_variant(model_key, entry_doc["model_key"],
                                       _pinned_quant(entry_doc))


def matches(entry_doc: dict, row: Mapping) -> bool:
    """True iff discovery row `row` is the entry's model (is_entry_variant) on THIS host (lms
    proves the location). The file half of a match is state_of()'s hash check."""
    return is_entry_variant(entry_doc, row.get("model_key")) and row.get("location") == "local"


def pinned_path(models_dir: str, pin: Mapping) -> str:
    """The absolute path of pinned file `pin` under LM Studio's models folder (H4). The hash
    cache is keyed by this path, never by a realpath (EC-27: a symlinked file stays keyed by
    where LM Studio sees it)."""
    return os.path.join(models_dir, *pin["path"].split("/"))


def partial_path(models_dir: str, pin: Mapping) -> str:
    """Where LM Studio keeps `pin` while it downloads it: downloading_<file name>.part in the
    final folder (spike G6). The one builder of that name (the job and _file_state)."""
    final = pinned_path(models_dir, pin)
    return os.path.join(os.path.dirname(final),
                        PARTIAL_PREFIX + os.path.basename(final) + PARTIAL_SUFFIX)


def size_of(path: str) -> int | None:
    """os.stat(path).st_size through any symlink, or None when there is no such file."""
    try:
        return os.stat(path).st_size
    except (OSError, ValueError):
        return None


def disk_need_bytes(entry_doc: Mapping, models_dir: str | None) -> int:
    """The free bytes the install job needs in the models folder: 0 when every pinned file is
    already there at its pinned size (nothing to download, so Verify needs no room), else
    max(requires.min_free_disk_mib, what is still to download + DISK_MARGIN_BYTES). A file
    counts as there only with no .part beside it (the job's own `checking` rule). What is
    still to download is each other file's size less its .part (LM Studio continues it,
    spike Step 6). The one disk rule: the job and setup's S13 both call it. A projector the
    entry does not declare is not counted (PROJECTOR_DISK_NOTE says so in their texts)."""
    remaining = 0
    for pin in entry_doc["files"]:
        part = size_of(partial_path(models_dir, pin)) if models_dir else None
        if models_dir and part is None and size_of(pinned_path(models_dir, pin)) == pin["size"]:
            continue                       # on disk, and LM Studio is not writing it (G6)
        remaining += max(0, pin["size"] - (part or 0))
    if remaining == 0:
        return 0
    floor = ((entry_doc.get("requires") or {}).get("min_free_disk_mib") or 0) * _MIB
    return max(floor, remaining + DISK_MARGIN_BYTES)


def disk_note(entry_doc: Mapping) -> str:
    """PROJECTOR_DISK_NOTE as a "; ..." suffix for disk_need_bytes()'s texts (the job's
    disk_short detail, setup's S13), or "" for an entry that declares its own mmproj*.gguf
    (then the rule counts it). Only a chat entry is ever downloaded, so only it gets the note."""
    declares = any(_PROJECTOR.fullmatch(os.path.basename(f["path"])) for f in entry_doc["files"])
    return "" if declares or entry_doc.get("role") != "chat" else f"; {PROJECTOR_DISK_NOTE}"


def cache_row(st: os.stat_result, sha256: str, verified_at: str) -> dict:
    """One hash-cache row for a file whose stat is `st` (the one row builder: the job writes
    it, cache_row_trusted reads it)."""
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256,
            "verified_at": verified_at}


def _file_state(pin: dict, models_dir: str | None, cache: Mapping) -> dict:
    """{"path", "status": ok | mismatch | wrong_size | missing | unverified} of one pinned
    file, from its size and the hash cache only (no hashing). A wrong size adds "size" and
    "pinned"; a missing file with LM Studio's .part beside it adds "partial" (its bytes)."""
    path = pinned_path(models_dir, pin) if models_dir else pin["path"]
    try:
        st = os.stat(path) if models_dir else None
    except (OSError, ValueError):
        st = None
    if st is None:
        part = size_of(partial_path(models_dir, pin)) if models_dir else None
        return {"path": path, "status": "missing", **({} if part is None else {"partial": part})}
    if st.st_size != pin["size"]:
        return {"path": path, "status": "wrong_size", "size": st.st_size, "pinned": pin["size"]}
    row = cache.get(path) or {}
    if not cache_row_trusted(row, st):
        return {"path": path, "status": "unverified"}
    return {"path": path, "status": "ok" if row["sha256"] == pin["sha256"] else "mismatch"}


def cache_row_trusted(row: Mapping, st: os.stat_result) -> bool:
    """True iff a hash-cache row still describes the file as it is now (same size and
    mtime_ns) and carries a hash; any other row is not evidence either way."""
    return (row.get("size") == st.st_size and row.get("mtime_ns") == st.st_mtime_ns
            and isinstance(row.get("sha256"), str))


def _v1_records(entry_doc: Mapping, v1_models: Iterable[Mapping]) -> list[Mapping]:
    """The /api/v1/models records of the entry's model (FR-8, EC-14): `key@<pinned quant>`
    records (E4: `qwen3.8-27b@iq3_xxs`), and bare-key records whose selected_variant /
    variants (the hub scheme) name the pinned variant, or that list no variants at all."""
    return [m for m in v1_models if isinstance(m, Mapping) and _v1_is_entry(entry_doc, m)]


def _v1_is_entry(entry_doc: Mapping, model: Mapping) -> bool:
    """True iff /api/v1/models record `model` is the entry's: a `key@quant` record at the
    pinned quant, or a bare-key record whose hub variants name the pinned one. A bare-key
    record that lists no variants is one variant on disk, so it is the key's, as before."""
    key = model.get("key")
    if key != entry_doc["model_key"]:
        return is_entry_variant(entry_doc, key)
    hub = [v for v in [model.get("selected_variant"), *(model.get("variants") or ())]
           if isinstance(v, str)]
    return not hub or any(is_entry_variant(entry_doc, v) for v in hub)


def _v1_config(entry_doc: dict, identifier: str, v1_models: Iterable[Mapping]) -> dict | None:
    """/api/v1/models' loaded_instances[].config for `identifier`, or None when not listed."""
    for model in _v1_records(entry_doc, v1_models):
        for inst in model.get("loaded_instances") or ():
            if inst.get("id") == identifier:
                return inst.get("config") or {}
    return None


# The pins /api/v1/models reports back. gpu and kv_cache are not reported there, so a loaded
# instance cannot be checked against them here (Phase 3's post-load check, after the spike).
VERIFIABLE_PINS = ("context_length", "parallel", "flash_attention", "offload_kv_cache_to_gpu")


def _config_diff(entry_doc: dict, identifier: str, v1_models: Iterable[Mapping]) -> dict:
    """{pin: {"pinned", "loaded"}} for each verifiable pin the instance does not match."""
    config = _v1_config(entry_doc, identifier, v1_models)
    if config is None:
        return {"config": "/api/v1/models does not list this instance's configuration"}
    pins = entry_doc["load"]
    return {k: {"pinned": pins[k], "loaded": config.get(k)}
            for k in VERIFIABLE_PINS if pins[k] is not None and config.get(k) != pins[k]}


def state_of(entry_doc: dict, facts: Mapping) -> dict:
    """The entry's one read-only verdict on this machine (FR-5; Task 3.3).

    `facts`: "identifiers" ({entry id: the catalog identifier server._catalog_identity()
    names for this host}), "ps_rows" (the RAW `lms ps --json` rows, None when that read
    failed), "v1_models" (/api/v1/models "models", None when that read failed: a loaded
    instance's settings are then unknown, "config_unknown", never a diff), "models_dir" (H4),
    "hash_cache" ({abs path:
    {size, mtime_ns, sha256}}) and optionally "listed" (identifiers in the saved list).

    Returns {"state", "files", "identifier", "diff", "residency" (instance_view()'s status, None
    without an identifier), "listed", "other_instance" ({identifier, file, same_file, diff} of
    a local instance of the model under another identifier, or None), "file_instances" (the
    local identifiers loaded from the verified file, D-C22), "projector" (a stray mmproj*.gguf
    beside the pinned GGUF or LM Studio's .part of one, D-C19), "projector_reason"
    (projector_refusal() of it, or None), "kv_note"}. Loaded verdicts need every file verified
    and a settled local row of the catalog identifier: the file (EC-20), then VERIFIABLE_PINS;
    the identifier on another device is "loaded differently" (EC-08). A verified entry with a
    projector beside it and no loaded verdict is PROJECTOR_BESIDE (OD-3). Nothing here
    hashes."""
    cache = facts.get("hash_cache") or {}
    files = [_file_state(f, facts.get("models_dir"), cache) for f in entry_doc["files"]]
    statuses = {f["status"] for f in files}
    state = next((s for status, s in _FILE_STATES if status in statuses), VERIFIED)
    identifier = (facts.get("identifiers") or {}).get(entry_doc["id"])
    rows = facts.get("ps_rows")
    projector = next(iter(projector_files(entry_doc, facts.get("models_dir"))), None)
    out = {"state": state, "files": files, "identifier": identifier, "diff": {},
           "residency": None, "listed": bool(identifier) and identifier in (facts.get("listed")
                                                                             or ()),
           "other_instance": None, "file_instances": [], "kv_note": None,
           "config_unknown": False, "projector": projector,
           "projector_reason": projector_refusal(entry_doc, projector) if projector else None}
    if state != VERIFIED:
        return out
    out["file_instances"] = _file_instances(entry_doc, rows)
    if identifier:
        view = instance_view(entry_doc, identifier, rows)
        out["residency"] = view["status"]
        out.update(_residency_verdict(entry_doc, identifier, view, facts, out["listed"]))
    if out["state"] == VERIFIED and projector:
        out["state"] = PROJECTOR_BESIDE
    return out


def _file_instances(entry_doc: Mapping, rows: Iterable | None) -> list[str]:
    """D-C22: the identifiers of this machine's settled instances of the entry's model loaded
    from the pinned (verified) file, whatever their identifier (a row still loading is not)."""
    want = entry_doc["files"][0]["path"]
    return [r["identifier"] for r in rows or () if isinstance(r, Mapping)
            and _variants.is_local(r) and isinstance(r.get("identifier"), str)
            and r.get("status") != "loading"
            and is_entry_variant(entry_doc, r.get("modelKey"))
            and _variants.weights_relpath(r) == want]


def _residency_verdict(entry_doc: dict, identifier: str, view: Mapping, facts: Mapping,
                       listed: bool) -> dict:
    """The verified entry's loaded verdict from its instance view (Task 3.3, steps 0-4)."""
    status = view["status"]
    if status.startswith("peer:"):                                       # EC-08
        return {"state": LOADED_DIFFERENTLY,
                "diff": {"device": {"pinned": "this machine", "loaded": status[len("peer:"):]}}}
    if status == "local":
        row = view["row"]
        if row.get("status") == "loading":           # judged once settled (the stack state shows)
            return {}
        diff = _instance_diff(entry_doc, identifier, row, facts)
        if diff:
            return {"state": LOADED_DIFFERENTLY, "diff": diff}
        if "v1_models" in facts and facts["v1_models"] is None:   # the REST read failed
            return {"config_unknown": True}
        return {"state": IN_LIST if listed else LOADED_AS_PINNED, "kv_note": KV_NOTE}
    if status == "absent" and view["other_local"]:
        other = view["other_local"][0]
        row = next(r for r in facts.get("ps_rows") or () if isinstance(r, Mapping)
                   and r.get("identifier") == other and _variants.is_local(r))
        loaded = _variants.weights_relpath(row)
        return {"other_instance": {
            "identifier": other, "file": loaded,
            "same_file": loaded == entry_doc["files"][0]["path"],
            "diff": _instance_diff(entry_doc, other, row, facts)}}
    return {}


def _instance_diff(entry_doc: dict, identifier: str, row: Mapping, facts: Mapping) -> dict:
    """The file check (EC-20: the row's weights file against files[0], whose sha256 was
    verified), then the VERIFIABLE_PINS diff of /api/v1/models' config for `identifier`."""
    pinned, loaded = entry_doc["files"][0]["path"], _variants.weights_relpath(row)
    if loaded != pinned:
        return {"file": {"pinned": pinned, "loaded": loaded}}
    if "v1_models" in facts and facts["v1_models"] is None:
        return {}                         # unknown, never a diff: the REST read failed
    return _config_diff(entry_doc, identifier, facts.get("v1_models") or ())


# ---- the instance view, the healer's refusals and the location rule (Tasks 3.4, 3.5, 3.6) ---
UNKNOWN_RESIDENCY = "unknown"


def _identity_pool(identifier: Any, hostname: str, entries: Iterable[dict],
                   candidates_on: bool) -> list[dict]:
    """The visible chat entries whose identifier on `hostname` is `identifier` ([] for a
    non-string or empty one)."""
    if not isinstance(identifier, str) or not identifier:
        return []
    return [e for e in visible(entries, candidates_on)
            if e["role"] == "chat" and identifier_for(e, hostname) == identifier]


def entry_for_identifier(identifier: Any, hostname: str, entries: Iterable[dict],
                         candidates_on: bool,
                         machine: Callable[[], Mapping | None] | None = None) -> dict | None:
    """The visible `role: chat` entry whose identifier_for(e, hostname) is `identifier`, else
    None: a non-catalog identifier, another host's slug, a hidden candidate or a vision entry.
    Entries of one model key share the identifier (OD-C4 (a): the same file at another
    context); an approved one then wins in any catalog order, so the healer never loads a
    candidate's pins for it. Approved entries of one key in different GPU classes (user
    decision 2026-11-25 (1)) share it too: then `machine` (a thunk giving fit()'s
    machine["accelerator"], called only in that case) decides, by chat_for_machine() over
    them, so the healer loads the pins this machine was set up with; a thunk that gives None
    (the GPU not read yet, or its read failed) gets the largest-class one, as with no machine
    facts. Only server._catalog_identity() calls it outside this module (identity
    centralization)."""
    pool = _identity_pool(identifier, hostname, entries, candidates_on)
    approved = [e for e in pool if e["status"] == "approved"]
    if len(approved) > 1:
        return chat_for_machine(approved, machine() if machine else None)
    return next(iter(approved), None) or next(iter(pool), None)


def shared_identifier_text(entry_doc: Mapping, owner: Mapping, identifier: str) -> str:
    """Why a candidate's card cannot add or load `identifier`: the identity names another entry
    `owner` for it (one model key, OD-C4 (a); the approved one when there is one), so the
    healer would load the owner's settings. Only a bench session loads the candidate at its
    own pins."""
    kind = "approved entry" if owner.get("status") == "approved" else "catalog entry"
    return (f"{identifier} is the identifier of the {kind} {owner['id']}, so IgorLM "
            f"would load that entry's settings, not these: only a bench session loads "
            f"{entry_doc['id']} (igorlmctl bench --profile {entry_doc['id']})")


def local_row(ps_rows: Iterable, identifier: str | None) -> Mapping | None:
    """This machine's RAW `lms ps --json` row for `identifier`, or None: the ONE residency
    rule (the identifier, compared exactly, with a falsy deviceIdentifier, no type or status
    filter). An LM Link peer's row never counts, whatever it is named. instance_view() and
    the bench probe (bench_probe.instance_path) both decide through here."""
    return next((r for r in ps_rows if isinstance(r, Mapping)
                 and r.get("identifier") == identifier and not r.get("deviceIdentifier")), None)


def instance_view(entry_doc: Mapping, identifier: str, ps_rows: Iterable | None) -> dict:
    """The ONE residency reader over RAW `lms ps --json` rows (None: the read failed).

    {"status": "unknown" | "local" | "peer:<device>" | "absent", "row": the matched row,
     "other_local": identifiers of this machine's rows of the entry's model (is_entry_variant)
     under another identifier, whatever their status, "key_on_peer": any row of the entry's
     model on another device (None when unknown)}. "local" is _chat_model_loaded()'s own test
    (local_row(): this identifier with a falsy deviceIdentifier, no type or status filter) and
    wins over a peer row of the same identifier. A discovery-shaped row (model/location) never
    matches."""
    if ps_rows is None:
        return {"status": UNKNOWN_RESIDENCY, "row": None, "other_local": [],
                "key_on_peer": None}
    rows = [r for r in ps_rows if isinstance(r, Mapping)]
    local = local_row(rows, identifier)
    peer = next((r for r in rows if r.get("identifier") == identifier
                 and r.get("deviceIdentifier")), None)
    ours = [r for r in rows if is_entry_variant(entry_doc, r.get("modelKey"))]
    if local is not None:
        status, row = "local", local
    elif peer is not None:
        status, row = f"peer:{peer['deviceIdentifier']}", peer
    else:
        status, row = "absent", None
    return {"status": status, "row": row, "other_local": _other_local(ours, identifier),
            "key_on_peer": any(r.get("deviceIdentifier") for r in ours)}


def _other_local(ours: list, identifier: str) -> list[str]:
    """The identifiers of this machine's rows in `ours` under another identifier."""
    return [r["identifier"] for r in ours if not r.get("deviceIdentifier")
            and isinstance(r.get("identifier"), str) and r["identifier"] != identifier]


def files_verified(entry_doc: dict, models_dir: str | None, hash_cache: Mapping) -> bool:
    """True iff every pinned file is proven by the hash cache as it is now: state_of()'s file
    rule (_file_state), with no hashing. The healer's EC-24 check and the FR-17 predicate."""
    return bool(models_dir) and all(
        _file_state(f, models_dir, hash_cache or {})["status"] == "ok" for f in entry_doc["files"])


def files_refusal(entry_doc: dict, models_dir: str | None, hash_cache: Mapping) -> str:
    """EC-24's refusal, naming the first file the hash cache no longer proves."""
    bad = next((f for f in entry_doc["files"]
                if not models_dir or _file_state(f, models_dir, hash_cache or {})["status"]
                != "ok"), entry_doc["files"][0])
    return (f"{bad['path']} is not proven by its sha256 here (changed, missing or never "
            f"verified): Install it again in Settings → Model catalog to verify")


_PROJECTOR = re.compile(r"mmproj.*\.gguf", re.IGNORECASE)
# LM Studio's in-progress name for a projector it is still downloading (EC-1).
_PROJECTOR_PART = re.compile(re.escape(PARTIAL_PREFIX) + r"(mmproj.*\.gguf)"
                             + re.escape(PARTIAL_SUFFIX), re.IGNORECASE)
_GB = 1000 ** 3
_MEASURED_WITHOUT = "This entry was measured without it and LM Studio may load it too."
_NO_MOVE = "(IgorLM never moves files in LM Studio's folder), then press Load now"
_NAME_MAX = 80          # with the fixed words and the folder dropped, the text stays < 300


def projector_files(entry_doc: Mapping, models_dir: str | None) -> list[str]:
    """D-C19: every mmproj*.gguf in the pinned GGUF's folder under the models folder (never a
    symlink target's folder) that the entry does not list itself, sorted, then LM Studio's
    downloading_mmproj*.gguf.part of any other (bug_mmproj_beside_chat_entry EC-1: one still
    being written). LM Studio may load such a file with the model, and the entry was measured
    without it. A folder that cannot be listed has none. Reads only; nothing is moved."""
    if not models_dir:
        return []
    folder = os.path.dirname(pinned_path(models_dir, entry_doc["files"][0]))
    pinned = (pinned_path(models_dir, f) for f in entry_doc["files"])
    own = {os.path.basename(p) for p in pinned if os.path.dirname(p) == folder}
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    done = [n for n in names if _PROJECTOR.fullmatch(n) and n not in own]
    parts = [n for n in names if (m := _PROJECTOR_PART.fullmatch(n)) and m.group(1) not in own]
    return [os.path.join(folder, n) for n in done + parts]


def projector_refusal(entry_doc: Mapping, path: str) -> str:
    """Why the one catalog load refuses with projector `path` beside the model
    (bug_mmproj_beside_chat_entry FR-2): only what IgorLM established, the file, its size
    on disk (a .part's bytes so far), that the entry was measured without it, and D-C6's rule
    that IgorLM never moves files in LM Studio's folder. Never a fit claim (none is
    computed). It names the model's folder unless that would pass the recovery's 300-character
    cut (NFR-1); a file name longer than _NAME_MAX is shortened, so the cut always holds."""
    size = size_of(path)
    gb = "size unknown" if size is None else f"{size / _GB:.2f} GB"
    base = os.path.basename(path)
    part = _PROJECTOR_PART.fullmatch(base)
    name = part.group(1) if part else base
    name = name if len(name) <= _NAME_MAX else name[:_NAME_MAX - 1] + "…"
    text = ""
    for in_folder in (f" in {os.path.dirname(entry_doc['files'][0]['path'])}", ""):
        if part:
            text = (f"{name} ({gb} so far) is still downloading beside the "
                    f"model{in_folder}. {_MEASURED_WITHOUT} Once done, move it out {_NO_MOVE}")
        else:
            text = (f"{name} ({gb}) is beside the model{in_folder}. {_MEASURED_WITHOUT} Move it "
                    f"out {_NO_MOVE}")
        if len(text) < 300:
            break
    return text


def projector_reason(entry_doc: Mapping, models_dir: str | None) -> str:
    """The one projector verdict (bug_mmproj_beside_chat_entry RT-02): projector_refusal() of
    the first projector_files() entry, or "" when there is none. The install job records it
    after its verify loop and the one catalog load (server._catalog_load_spec) refuses with
    it, so the install and the load never disagree (FR-1, FR-8)."""
    found = projector_files(entry_doc, models_dir)
    return projector_refusal(entry_doc, found[0]) if found else ""


def peer_text(identifier: str, device: str) -> str:
    """EC-09's message: `identifier` is already served by an LM Link device."""
    return (f"refusing to load as {identifier!r}: that identifier is already served by the LM "
            f"Link device {device}; unload it there or pick another host name")


def load_refusal(entry_doc: Mapping, view: Mapping, caps: Mapping[str, Any]) -> str:
    """Why the healer must not load the entry now ("" when it may), from its instance view
    alone (Task 3.4 step 2): an unknown view (lms ps failed), another local instance of the
    model (EC-16: never a second copy), or this identifier served by another device (EC-09).
    D-C20 (2026-11-22): no refusal while an LM Link peer shares the key; every catalog load
    passes --local (`caps`), so it lands on this machine."""
    del caps                       # D-C20: read by load_plan; no peer-key rule here
    key = entry_doc["model_key"]
    status = view["status"]
    if status == UNKNOWN_RESIDENCY:
        return (f"lms ps failed, so whether {key} is already loaded here is unknown; no catalog "
                f"load is attempted")
    if view["other_local"]:
        return (f"{key} is already loaded as {view['other_local'][0]}; unload it in LM Studio, "
                f"then press Load now in Settings → Model catalog (or IgorLM loads it on the "
                f"next chat call)")
    if status.startswith("peer:"):
        row = view["row"] or {}
        return peer_text(str(row.get("identifier")), status[len("peer:"):])
    return ""


def load_target(entry_doc: Mapping, ls_rows: Iterable | None) -> tuple[str | None, str]:
    """(target, "") or (None, why): the modelKey of this machine's `lms ls` row for the pinned
    file (P3-1, 2026-11-20: LM Studio refuses `key@quant` while one variant is on disk and
    names the row by the bare key; with several it names it `key@quant`)."""
    want = entry_doc["files"][0]["path"]
    if ls_rows is None:
        return None, (f"lms ls failed, so the local copy of {want} cannot be named; no catalog "
                      f"load is attempted")
    for row in ls_rows:
        if (isinstance(row, Mapping) and _variants.is_local(row)
                and is_entry_variant(entry_doc, row.get("modelKey"))
                and _variants.weights_relpath(row) == want
                and isinstance(row.get("modelKey"), str) and _TARGET.fullmatch(row["modelKey"])):
            return row["modelKey"], ""
    return None, (f"lms ls lists no local {entry_doc['model_key']} row for {want}; no catalog "
                  f"load is attempted")


def counts_as_local(identity: tuple[dict, str] | None, files_ok: bool,
                    caps: Mapping[str, Any], view: Mapping | None) -> tuple[bool, str]:
    """FR-17 (Task 3.6): (True, why) when a not-yet-loaded identifier may count as `local`:
    `identity` (server._catalog_identity()'s answer: a visible chat entry of this host), its
    files verified here, and the loader's --local (`caps`, LMS_CAPS). D-C20 chose G2 (a)
    (2026-11-22): the view is not consulted (no peer-key term)."""
    del view                       # D-C20: G2 (a); kept so the predicate's inputs stay one set
    if identity is None:
        return False, "not a catalog identifier for this machine"
    if not files_ok:
        return False, "its files are not verified on this machine"
    if caps.get("local_flag") is not True:
        return False, "this lms has no --local, so a load could land on an LM Link peer"
    return True, "a verified catalog model for this machine; IgorLM loads it with --local"


def not_autoload_text(identifier: str) -> str:
    """A listed catalog identifier that is not the autoload model: the healer never loads it
    (setup's S15 and the card's Load now say the same)."""
    return (f"{identifier} is in your list but not the model IgorLM loads: make it the "
            f"autoload model in Models (enabled) and Save")


NO_CATALOG_AUTOLOAD = ("the autoload model is not a catalog model of this machine: Load now "
                       "loads only a listed catalog entry")


def load_now_refusal(gate: tuple[bool, str], identity: tuple[dict, str] | None,
                     view: Mapping | None) -> tuple[int, str]:
    """Load now's one decision (Task 3.5, EC-25): (202, "") to kick the healer, else (409,
    why): the gate closed, the autoload identifier not a catalog one, already loaded here, or
    its residency unknown (lms ps failed). Absent or on a peer kicks: the healer's own
    load_refusal decides then."""
    ok, reason = gate
    if not ok:
        return 409, reason
    if identity is None or view is None:
        return 409, NO_CATALOG_AUTOLOAD
    ident = identity[1]
    if view["status"] == "local":
        return 409, f"{ident} is already loaded on this machine"
    if view["status"] == UNKNOWN_RESIDENCY:
        return 409, f"cannot tell whether {ident} is loaded (lms ps failed); try again shortly"
    return 202, ""


# ---- LM Studio's per-model defaults file (G1 branch (b), Task 3.4) --------------------------
BACKUP_DIR = "lmstudio-config-backup"
_ABSENT_MARKER = {"absent": True}


def merge_pin_fields(existing: Any, fields: list[dict]) -> tuple[dict, bool]:
    """(doc, changed): `existing` (LM Studio's per-model defaults document, None when there
    is no file) with each of `fields` replaced or added by "key" inside load.fields; every
    other field is kept as it was. None becomes the GUI's document shape. Pure.

    Raises:
        ValueError: `existing` is not that document's shape.
    """
    if existing is None:
        return {"preset": "", "operation": {"fields": []},
                "load": {"fields": copy.deepcopy(fields)}}, True
    load = existing.get("load") if isinstance(existing, dict) else None
    current = load.get("fields") if isinstance(load, dict) else None
    if not isinstance(current, list):
        raise ValueError("not LM Studio's per-model defaults document (no load.fields list)")
    doc = copy.deepcopy(existing)
    out, changed = doc["load"]["fields"], False
    for field in fields:
        at = next((i for i, f in enumerate(out)
                   if isinstance(f, dict) and f.get("key") == field["key"]), None)
        if at is None:
            out.append(copy.deepcopy(field))
            changed = True
        elif out[at] != field:
            out[at] = copy.deepcopy(field)
            changed = True
    return doc, changed


def _read_doc(path: str) -> Any:
    """The JSON at `path`, None when there is no file. Raises ValueError when unparsable."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def _write_json_atomic(path: str, doc: Any) -> None:
    """Write `doc` to `path` through a dot-named temp sibling and one rename."""
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(folder, f".{os.path.basename(path)}.igorlm-tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
        hostfiles.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def pin_files(lmstudio_home: str, config: Mapping, state_dir: str) -> tuple[str, str]:
    """(LM Studio's per-model defaults file, the one-time backup of it) for load_plan()'s
    `config`: the two files apply_pin_fields() may write (the bench session saves and puts
    them back, feature_igorlm_bench FR-C12)."""
    rel = config["path"][len(MODEL_DEFAULT_CONFIG_DIR) + 1:]
    return (os.path.join(lmstudio_home, *config["path"].split("/")),
            os.path.join(state_dir, BACKUP_DIR, *rel.split("/")))


def apply_pin_fields(lmstudio_home: str, config: Mapping, state_dir: str) -> bool:
    """The thin writer over merge_pin_fields(): merge `config` (load_plan()'s {"path",
    "fields"}) into LM Studio's per-model defaults file under `lmstudio_home`. Writes nothing
    when the fields already match (False). Before the first change it keeps a one-time backup
    of the original (or an "absent" marker) at <state_dir>/lmstudio-config-backup/<files[0]
    path>.json, never overwritten and never inside LM Studio's .internal tree. True when written.

    Raises:
        ValueError: the existing file is not JSON or not that document's shape.
        OSError: the file or the backup cannot be written.
    """
    target, backup = pin_files(lmstudio_home, config, state_dir)
    existing = _read_doc(target)
    doc, changed = merge_pin_fields(existing, config["fields"])
    if not changed:
        return False
    if not os.path.exists(backup):
        _write_json_atomic(backup, _ABSENT_MARKER if existing is None else existing)
    _write_json_atomic(target, doc)
    return True


# ---- the Settings view's rules (Phase 2: FR-5, FR-10, FR-14) ------------------------------
# Every pinned file proven: Install has nothing left to do. PROJECTOR_BESIDE is one (OD-3:
# Install shows done; Add and Load now say why they are disabled).
VERIFIED_STATES = (VERIFIED, PROJECTOR_BESIDE, LOADED_AS_PINNED, LOADED_DIFFERENTLY, IN_LIST)
# FR-14's badge (D-C10: a badge only; an unapproved model stays usable). The middle value says
# a model has a catalog entry's key but its files are not proven here: calling it "not in
# catalog" would be false, calling it "approved" unproven.
BADGE_APPROVED, BADGE_UNVERIFIED, BADGE_NONE = (
    "approved", "catalog model, not verified here", "not in catalog")
MANAGED_ELSEWHERE = "LM Studio is managed outside IgorLM on this host"
API_DOWN = "LM Studio's API is not answering"
# D-C7: candidate entries are shown only while this Setting is on.
CANDIDATES_FILE, CANDIDATES_ENV, CANDIDATES_DEFAULT = (
    "catalog-candidates", "IGORLM_CATALOG_CANDIDATES", "off")
# FR-7's hash cache in the state directory: {schema, files: {abs path: {size, mtime_ns,
# sha256, verified_at}}}. Phase 3's verify step is its one writer; Settings only reads it.
HASH_CACHE_FILE, HASH_CACHE_SCHEMA = "catalog-verified.json", 1
# Screening marks in the state directory (feature_vram_tiers, user decision 2026-11-26):
# {schema, entries: {entry id: {job, marked_at}}}. The install job is its one writer: a
# screening job marks its entry when it starts, a normal job that reaches verified clears it.
SCREENING_FILE, SCREENING_SCHEMA = "catalog-screening.json", 1


def view_only_reason(applies: bool) -> str | None:
    """Why this host is view-only, or None where IgorLM manages LM Studio (`applies`:
    lmstudio.applies() over the engines it serves). The one site of that rule: the catalog
    gate below and the setup checklist's gate (setup_check) both read it."""
    if applies:
        return None
    return (f"{MANAGED_ELSEWHERE}: no engine IgorLM uses is on this machine's loopback "
            f"address, so the catalog is view-only here; install and load models in LM Studio "
            f"itself")


def catalog_actions_allowed(applies: bool, api_up: bool,
                            api: str | None = None) -> tuple[bool, str]:
    """FR-10, the one gate for every catalog action: (ok, reason). IgorLM changes LM Studio
    only where it manages it (view_only_reason()) and only while LM Studio's API answers
    (`api_up`, at `api`). Otherwise the catalog is view-only and `reason` says why and what
    to do."""
    view_only = view_only_reason(applies)
    if view_only:
        return False, view_only
    if not api_up:
        where = f" at {api}" if api else ""
        return False, f"{API_DOWN}{where}: start LM Studio, then reload this page"
    return True, ""


def badge(row: Mapping, stored_id: str | None,
          index: Iterable[tuple[dict, bool]]) -> dict:
    """FR-14: {"badge", "entry"} for one model row ({"model_key", "location"}). `index` holds
    (approved entry, its files verified here). `approved` needs a stored `catalog` id naming an
    entry, or a verified entry that matches() the row (its pinned variant, on this host); a row
    that only carries an entry's key, or another `key@quant` variant of it, is
    BADGE_UNVERIFIED; anything else BADGE_NONE."""
    index = list(index)
    for e, verified in index:
        if stored_id == e["id"] or (verified and matches(e, row)):
            return {"badge": BADGE_APPROVED, "entry": e["id"]}
    for e, _verified in index:
        if _variants.same_model(row.get("model_key"), e["model_key"]):
            return {"badge": BADGE_UNVERIFIED, "entry": e["id"]}
    return {"badge": BADGE_NONE, "entry": None}


def candidates_setting(state: str) -> setting.Setting:
    """D-C7's Setting: <state>/catalog-candidates, then IGORLM_CATALOG_CANDIDATES, then off."""
    return setting.Setting("catalog candidates", CANDIDATES_DEFAULT, CANDIDATES_ENV,
                           os.path.join(state, CANDIDATES_FILE), values=("on", "off"))


def read_hash_cache(state: str) -> dict:
    """The hash cache's files map ({abs path: row}), or {} when it is absent, unreadable or not
    the current schema: a missing proof is "not verified", never an error."""
    try:
        with open(os.path.join(state, HASH_CACHE_FILE), encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict) or doc.get("schema") != HASH_CACHE_SCHEMA:
        return {}
    files = doc.get("files")
    if not isinstance(files, dict):
        return {}
    return {k: v for k, v in files.items() if isinstance(k, str) and isinstance(v, dict)}


def read_screening(state: str) -> dict:
    """The screening marks ({entry id: row}), or {} when the file is absent, unreadable or not
    the current schema; a row that is not an object is skipped."""
    try:
        with open(os.path.join(state, SCREENING_FILE), encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict) or doc.get("schema") != SCREENING_SCHEMA:
        return {}
    rows = doc.get("entries")
    if not isinstance(rows, dict):
        return {}
    return {k: v for k, v in rows.items() if isinstance(k, str) and isinstance(v, dict)}


# ---- GPU classes and the one chat selection (model_profiles D-2, feature_vram_tiers FR-6) ---
def _mib(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _cap_class(kind: str, acc: Mapping) -> str | None:
    """`<kind>-<tier>gb` for a pass record carrying a cap (FR-4), else None."""
    cap = acc.get("cap")
    tier = _mib(cap.get("tier_gb")) if isinstance(cap, Mapping) else None
    return f"{kind}-{tier}gb" if tier in vram_tiers.TIERS else None


def gpu_class(acc: Mapping | None, fallback_vram_mib: int | None = None) -> str | None:
    """The class of a machine's accelerator dict ({"kind", "vram_mib", "unified_mib"}) or of a
    pass record ({"accelerator", "vram_mib", optional "cap"}): "cpu" for kind none,
    `<kind>-<tier>gb` for CUDA/Metal (Metal by its unified memory), None when the kind or the
    memory is not known. A record with a cap is classed by its cap.tier_gb: it was measured on
    a larger card held to that tier's budget (feature_vram_tiers FR-4); its vram_mib stays the
    card it ran on. A null memory uses `fallback_vram_mib` (the entry's requires.min_vram_mib)."""
    if not acc:
        return None
    kind = acc.get("kind", acc.get("accelerator"))
    if kind == "none":
        return CPU_CLASS
    if kind not in GPU_KINDS:
        return None
    capped = _cap_class(kind, acc)
    if capped:
        return capped
    mib = _memory_mib(acc, kind, fallback_vram_mib)
    if mib is None:
        return None
    tiers = [t for t in TIERS_GB if mib >= class_floor_mib(t)]
    return f"{kind}-{tiers[-1]}gb" if tiers else None


def _memory_mib(acc: Mapping, kind: str, fallback_vram_mib: int | None = None) -> int | None:
    """The memory gpu_class() classes by: vram_mib (Metal: unified_mib first), else the
    fallback, as whole MiB; None when neither is an integer."""
    mib = acc.get("vram_mib")
    if kind == "metal":
        mib = acc.get("unified_mib") or mib
    return _mib(mib) if _mib(mib) is not None else _mib(fallback_vram_mib)


def class_key(cls: str | None) -> tuple[str, int] | None:
    """("cuda", 16) for "cuda-16gb", ("none", 0) for "cpu", None for None."""
    if cls is None:
        return None
    if cls == CPU_CLASS:
        return "none", 0
    kind, _, tier = cls.rpartition("-")
    return kind, int(tier[:-2])


def passing_records(entry: Mapping) -> list[dict]:
    """Every tested record of the entry with result "pass", on any OS and GPU (pass_records()
    is the subset for one machine)."""
    tested = entry.get("tested")
    return [t for t in (tested if isinstance(tested, list) else ())
            if isinstance(t, Mapping) and t.get("result") == "pass"]


def records_class(entry: Mapping, passes: list[dict]) -> str | None:
    """v1's one class per entry: the smallest class among `passes` of the first record's kind
    (a profile tested on a smaller GPU applies upward, D-2), raised to the class of the entry's
    requires.min_vram_mib when that is of the same kind and larger. So a catalog edit re-classes
    an entry upward by its requirement alone (user decision 2026-11-25 (1): the 172K entry,
    tested on 16 GB cards, offered to 24 GB+ ones), and an approved tier entry's class is its
    tier, since the validator holds its min_vram_mib to the tier floor. A candidate is not held
    to that rule, so a capped candidate with a larger requirement classes by the requirement
    while its card's tier line names the cap's tier; candidates are never selected."""
    req = entry.get("requires")
    req = req if isinstance(req, Mapping) else {}
    fallback = req.get("min_vram_mib")
    classes = [c for c in (gpu_class(t, fallback) for t in passes) if c]
    if not classes:
        return None
    kind = class_key(classes[0])[0]
    tested = min((c for c in classes if class_key(c)[0] == kind), key=lambda c: class_key(c)[1])
    return _raised_to_requirement(req, tested)


def _raised_to_requirement(req: Mapping, tested: str) -> str:
    """`tested` (a GPU class), or the class of requires.min_vram_mib when that is of the same
    kind and larger."""
    kind, tier = class_key(tested)
    needed = class_key(gpu_class({"kind": req.get("accelerator"),
                                  "vram_mib": req.get("min_vram_mib")}))
    if needed is not None and needed[0] == kind and needed[1] > tier:
        return f"{kind}-{needed[1]}gb"
    return tested


def entry_class(entry: Mapping) -> str | None:
    """The GPU class an entry's pass records give it (model_profiles' profile class)."""
    return records_class(entry, passing_records(entry))


def _class_tier(cls: str | None) -> int:
    """A class's size for ranking: its tier in GB, 0 for cpu, -1 when not classifiable."""
    key = class_key(cls)
    return -1 if key is None else key[1]


def _approved_chats_ranked(entries: Iterable[dict]) -> list[tuple[dict, str | None]]:
    """(entry, class) of every approved chat entry, the largest class first; a tie (only an
    invalid catalog has one, _shared_class_problems) goes to the smallest id."""
    return sorted(((e, entry_class(e)) for e in entries
                   if e.get("role") == "chat" and e.get("status") == "approved"),
                  key=lambda pair: (-_class_tier(pair[1]), str(pair[0].get("id"))))


def _machine_key(machine: Mapping | None) -> tuple[str, int] | None:
    """(kind, tier) of a RECOGNISED GPU (a CUDA or Metal card whose memory is known): its
    class, or tier 0 for a card below the smallest class. None for no facts, a CPU-only
    machine, an unknown kind or unknown memory."""
    mine = class_key(gpu_class(machine))
    if mine is not None:
        return mine if mine[0] in GPU_KINDS else None
    kind = (machine or {}).get("kind")
    if kind in GPU_KINDS and _memory_mib(machine, kind) is not None:
        return kind, 0
    return None


def _at_or_below(cls: str | None, mine: tuple[str, int]) -> bool:
    """Whether class `cls` is of the machine's kind and no larger than its class (D-2)."""
    key = class_key(cls)
    return key is not None and key[0] == mine[0] and key[1] <= mine[1]


def chat_for_machine(entries: Iterable[dict], machine: Mapping | None = None) -> dict | None:
    """THE selection of the chat entry IgorLM is set up around on a machine (FR-6): the
    approved chat entry of the largest class at or below the machine's GPU class, of the same
    kind (D-2). Chosen by class alone, never by fit(): a Windows card whose tier entry has only
    Linux records still gets that entry, and its card says "untested here" (EC-6).

    A recognised card smaller than every approved entry of its kind gets the SMALLEST of them
    (user decision 2026-11-25 (2)); setup's S11 then warns that it does not fit. With no
    machine facts, a CPU-only machine, an unknown kind or memory, or no approved entry of the
    machine's kind, the answer is the largest-class approved chat entry: 0.9.6's "the approved
    chat entry" while the catalog has one (RT-1). File order never decides. `machine` is
    fit()'s machine["accelerator"]. None when no chat entry is approved.

    Only the catalog decides what this returns: a 16 GB card keeps today's 172K entry until a
    reviewed catalog edit approves a capped cuda-16gb entry and re-classes the 172K (the
    validator refuses two approved chat entries of one class, and two approved entries of one
    model key in one class).
    """
    ranked = _approved_chats_ranked(entries)
    mine = _machine_key(machine)
    if mine is not None:
        fitting = next((e for e, cls in ranked if _at_or_below(cls, mine)), None)
        if fitting is not None:
            return fitting
        own_kind = [e for e, cls in ranked if (class_key(cls) or ("",))[0] == mine[0]]
        if own_kind:
            return own_kind[-1]      # ranked largest first, ties by id: the smallest class
    return ranked[0][0] if ranked else None


# ---- the tier line and the measured-on caveat (feature_vram_tiers FR-7, NFR-4) --------------
def _all_within(records: list[dict]) -> bool:
    """Whether every capped record names a plan tier and is within its budget."""
    return all(_mib(t["cap"].get("tier_gb")) in vram_tiers.TIERS
               and t["cap"].get("verdict") == vram_tiers.WITHIN for t in records)


def tier_facts(entry: Mapping) -> dict | None:
    """{"tier_gb", "label", "caveat"} for an entry whose capped pass records are ALL within
    budget, else None: an over-budget or unmeasured cap never claims a tier, even beside a
    within one (NFR-4, EC-1, EC-9).
    The measured-on card is the smallest card those records ran on (their vram_mib); caveat
    is None when that card is of the tier."""
    caps = [t for t in passing_records(entry) if isinstance(t.get("cap"), Mapping)]
    if not caps or not _all_within(caps):
        return None                           # no "best of two" (EC-9)
    tier = min(t["cap"]["tier_gb"] for t in caps)
    cards = [c for c in (gpu_class({"accelerator": t.get("accelerator"),
                                    "vram_mib": t.get("vram_mib")}) for t in caps) if c]
    measured = min(cards, key=_class_tier, default=None)
    return {"tier_gb": tier, "label": vram_tiers.tier_label(tier),
            "caveat": vram_tiers.caveat(tier, measured)}


# ---- the installer's view (FR-15) ---------------------------------------------------------
def _vision_entry(entries: list[dict]) -> dict | None:
    """The first approved vision entry, else its first candidate (the one the installer has
    always fetched)."""
    pool = [e for e in entries if e["role"] == "vision"]
    return next((e for e in pool if e["status"] == "approved"), None) or next(iter(pool), None)


def approved_chat(entries: list[dict]) -> dict | None:
    """chat_for_machine() with no machine facts: the largest-class approved chat entry (the
    installer's CHAT_* entry where no card was read), or None when the catalog has none."""
    return chat_for_machine(entries, None)


def _pins_for(prefix: str, e: dict) -> list[tuple[str, str]]:
    """One entry's installer pins under `prefix` (CHAT or VISION)."""
    src = e["source"]
    pins = [(f"{prefix}_MODEL", e["model_key"]),
            (f"{prefix}_GET", f"{src['url']}@{src['quantization'].lower()}"),
            (f"{prefix}_CTX", str(e["load"]["context_length"]))]
    if e["load"]["parallel"] is not None:
        pins.append((f"{prefix}_PARALLEL", str(e["load"]["parallel"])))
    for i, f in enumerate(e["files"], 1):
        pins += [(f"{prefix}_FILE_{i}", f["path"]), (f"{prefix}_SIZE_{i}", str(f["size"])),
                 (f"{prefix}_SHA256_{i}", f["sha256"])]
    return pins


def installer_pins(entries: list[dict] | None = None, machine: Mapping | None = None, *,
                   chat: Mapping | None = None) -> list[tuple[str, str]]:
    """(KEY, value) pairs for install.sh: the chat entry chat_for_machine() picks for
    `machine` (fit()'s machine["accelerator"]; None: no card read, the largest-class approved
    entry) as CHAT_*, and the vision entry (VISION_*: approved first, else the candidate the
    installer has always fetched). `chat`: the entry a caller already picked for `machine`
    (install_card.card_pins), used instead of picking again; None picks it here.

    Raises:
        CatalogError: the catalog is invalid or has no approved chat entry.
    """
    if entries is None:
        entries, problems = load()
        if problems:
            raise CatalogError("\n".join(problems))
    if chat is None:
        chat = chat_for_machine(entries, machine)
    if chat is None:
        raise CatalogError(f"{catalog_path()}: no approved chat entry")
    pins = _pins_for("CHAT", chat)
    vision = _vision_entry(entries)
    return pins + (_pins_for("VISION", vision) if vision else [])


# ---- LM Studio facts and guidance (FR-3, FR-4, Task 1.3, Task 1.4) ------------------------
_DOWNLOAD_PAGE = "https://lmstudio.ai"
# Re-checked 2026-11-14 against lmstudio.ai/docs/developer/core/headless_llmster (the install
# line) and lmstudio.ai/docs/cli ("run LM Studio at least once"). The bootstrap line is the
# plan's; the current docs page no longer shows it.
_NOTE = "You need to run LM Studio at least once before you can use lms."
_LINUX_GUIDANCE = {
    "download_page": _DOWNLOAD_PAGE,
    "headless": "curl -fsSL https://lmstudio.ai/install.sh | bash",
    "bootstrap": "~/.lmstudio/bin/lms bootstrap",
    "note": _NOTE,
}
# Checked 2026-12-19 from a Windows 11 machine: lmstudio.ai/install.ps1 serves LM Studio's
# PowerShell installer of the headless daemon; %USERPROFILE%\.lmstudio\bin\lms.exe is where
# LM Studio puts its CLI, the `cmd /c` line resolves and runs that program from cmd and from
# PowerShell alike, and lms's own bootstrap code adds that bin folder to the user's PATH.
# The line is LM Studio's own spelling of it. Nothing here was run to install anything.
_WINDOWS_GUIDANCE = {
    "download_page": _DOWNLOAD_PAGE,
    "headless": "irm https://lmstudio.ai/install.ps1 | iex",
    "bootstrap": "cmd /c %USERPROFILE%/.lmstudio/bin/lms.exe bootstrap",
    "note": _NOTE,
}
# Per system: the lines above, and how the text introduces the headless install line.
_GUIDANCE = {"Linux": (_LINUX_GUIDANCE, "with"),
             "Windows": (_WINDOWS_GUIDANCE, "in PowerShell with")}


def install_guidance(system: str | None) -> dict:
    """The official "LM Studio is missing" instructions for `system` (platform.system()
    spelling), as text to display and copy; IgorLM never runs them (D-C14). Linux and
    Windows; other systems get a plain "not available yet"."""
    system = system or platform.system()
    if system not in _GUIDANCE:
        return {"supported": False, "system": system,
                "text": (f"Install guidance for {system} is not available yet: IgorLM "
                         f"supports {' and '.join(_GUIDANCE)} only for now. See "
                         f"{_DOWNLOAD_PAGE}.")}
    g, how = _GUIDANCE[system]
    text = (f"Download LM Studio from {g['download_page']}, or install it headless {how}:\n"
            f"  {g['headless']}\nThen add lms to your PATH with:\n  {g['bootstrap']}\n"
            f"{g['note']}")
    return {"supported": True, "system": system, **g, "text": text}


def lmstudio_facts(hostos_fns: Any, runtime_reader: Callable[[str], tuple[str, str] | None],
                   env: Mapping[str, str] | None = None, system: str | None = None,
                   home: str | None = None) -> dict:
    """The LM Studio panel's and the catalog's facts, composed from the locator contract
    (`hostos_fns` provides H1-H4: igorlm.lmstudio_locate, on Linux and Windows) and
    `runtime_reader` (lmstudio.runtime_selected). Passed in, so tests give the real functions
    temp trees. On an OS the locator does not cover (macOS):
    {"supported": False, "reason", "guidance"}."""
    try:
        where = hostos_fns.locate_lmstudio(env=env, system=system, home=home)
        installs = hostos_fns.lmstudio_installs(where["home"], system=system)
        running = hostos_fns.process_running([i["path"] for i in installs])
    except NotImplementedError as e:              # lmstudio_locate.UnsupportedOS
        return {"supported": False, "reason": str(e), "guidance": install_guidance(system)}
    first = installs[0] if installs else {}
    runtime = runtime_reader(where["home"])
    return {"supported": True, "lms": where["lms"], "home": where["home"], "api": where["api"],
            "kind": first.get("kind"), "app": first.get("path"), "installs": installs,
            "models_dir": hostos_fns.models_dir(where["home"]), "running": running,
            "runtime": {"name": runtime[0], "version": runtime[1]} if runtime else None,
            "guidance": None if where["lms"] else install_guidance(system)}


# ---- CLI ----------------------------------------------------------------------------------
def _fail(problems: list[str]) -> int:
    for p in problems:
        print(p, file=sys.stderr)
    return 1


def _cmd_check(_args: argparse.Namespace) -> int:
    entries, problems = load()
    if problems:
        return _fail(problems + [f"{catalog_path()}: {len(problems)} problems"])
    print(f"{catalog_path()}: {len(entries)} entries, 0 problems")
    return 0


def pin_lines(pins: Iterable[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """(lines, problems) for installer-pins: one KEY=value line per pin, every value
    shell-quoted (install.sh evals each line). A value with a line break would split a line,
    so any makes problems name each such key and lines empty (fail closed). Pure."""
    pins = list(pins)
    problems = [f"installer-pins: a line break in {key}" for key, value in pins
                if "\n" in value or "\r" in value]
    if problems:
        return [], problems
    return [f"{key}={shlex.quote(value)}" for key, value in pins], []


def _cmd_list(_args: argparse.Namespace) -> int:
    entries, problems = load()
    if problems:
        return _fail(problems)
    for e in entries:
        print(f"{e['id']}  {e['status']}  {e['role']}  {e['display_name']}")
    return 0


def _cmd_installer_pins(args: argparse.Namespace) -> int:
    """KEY=value lines for install.sh. No card option: 0.9.6's output, byte for byte (the
    largest-class approved entry). --card (this machine's, read-only) or --vram-mib MIB: the
    entry chat_for_machine() picks for that card, then install_card's CHAT_DOWNLOAD,
    CARD_STATUS and CARD_LINE (feature_vram_tiers FR-15)."""
    try:
        if not args.card and args.vram_mib is None:
            pins = installer_pins()
        else:
            from igorlm import install_card   # the installer's card read (it imports catalog)
            card = (install_card.read_card() if args.card
                    else install_card.from_vram_mib(args.vram_mib))
            pins = install_card.card_pins(card)
    except CatalogError as e:
        return _fail(str(e).splitlines())
    lines, problems = pin_lines(pins)
    if problems:                # install.sh reads one KEY=value per line: fail closed
        return _fail(problems)
    for line in lines:
        print(line)
    return 0


_COMMANDS = {"check": _cmd_check, "list": _cmd_list, "installer-pins": _cmd_installer_pins}


def _mib_arg(text: str) -> int:
    """argparse type of --vram-mib: a whole number of MiB above zero."""
    if not text.isdecimal() or not text.isascii() or int(text) <= 0:
        raise argparse.ArgumentTypeError(f"not a whole number of MiB above 0: {text!r}")
    return int(text)


def main(argv: list[str] | None = None) -> int:
    """python3 -m igorlm.catalog {list,installer-pins,check}: exit 0 on success, 1 when the
    catalog is invalid (fail closed: nothing on stdout), 2 on a usage error. installer-pins
    takes --card or --vram-mib MIB (feature_vram_tiers FR-15); no other command takes either."""
    parser = argparse.ArgumentParser(prog="python3 -m igorlm.catalog",
                                     description="The approved LM Studio model catalog.")
    parser.add_argument("command", choices=sorted(_COMMANDS))
    card = parser.add_mutually_exclusive_group()
    card.add_argument("--card", action="store_true",
                      help="installer-pins: pick for this machine's card (read-only nvidia-smi)")
    card.add_argument("--vram-mib", type=_mib_arg, metavar="MIB",
                      help="installer-pins: pick for an NVIDIA card of MIB MiB")
    args = parser.parse_args(argv)
    if args.command != "installer-pins" and (args.card or args.vram_mib is not None):
        parser.error("--card and --vram-mib go with installer-pins only")
    return _COMMANDS[args.command](args)


if __name__ == "__main__":
    from igorlm.hostos import terminal as hostterminal
    hostterminal.utf8_streams()
    # Run as igorlm.catalog, not __main__: install_card imports igorlm.catalog, and one
    # module object means one CatalogError class for _cmd_installer_pins to catch.
    from igorlm import catalog as _catalog
    sys.exit(_catalog.main())
