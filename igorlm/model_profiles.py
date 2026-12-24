#!/usr/bin/env python3
"""model_profiles — the approved profile of a catalog model, the user's overrides, and the
one verdict on whether the settings in force are the approved ones.

feature_model_profiles Phase 2. IgorLM's catalog (approved_models.json) records what was
tested: the pinned load settings and the pass records. This module derives from it:

  * the **approved profile** of an approved entry: its tested settings, a stable id
    `<entry id>/<gpu class>`, the GPU class it was tested on and a `bench` slot (None until
    feature_igorlm_bench links a record). v1 derives exactly one profile per approved entry
    from its `load` and pass records (D-1); profiles() is the only accessor, so an explicit
    profile list later changes one function;
  * **gpu_class()**, the one spelling of a GPU class (`cuda-16gb`, `metal-32gb`, `cpu`), for a
    pass record and for this machine alike (D-2); it lives in catalog.py (catalog.gpu_class),
    which also selects a machine's chat entry by class (chat_for_machine), and is re-exported
    here with the class constants. A pass record carrying a cap is classed by its tier
    (feature_vram_tiers FR-4);
  * **approved_profile_for()**, the one selection: this machine's exact class, else the
    largest class of the same kind below it, else none. Autodetection (the bench plan)
    replaces its rule at this one site;
  * the **overrides** a person sets, in one state file, <state>/model-overrides.json:

        {"schema": 1, "entries": {"<entry id>": {"base": "<profile id>",
                                                 "settings": {"<key>": <value>}}}}

    written atomically under statefile.state_lock (the daemon and igorlmctl both write it);
  * **resolve()**, the one judge. Each setting's value comes from the first of

        override (the file)  >  environment knob (only where the code honours one)
                             >  approved profile  >  code default

    (setting.py's "state file > env > default" with the approved profile inserted), and the
    status is `approved`, `custom` (something differs from the approved profile: every surface
    then shows CUSTOM_TEXT with RESET_LABEL) or `none` (no approved profile applies here, so
    "not approved" is never claimed). Invalid values never apply: they fall to the next source
    with a note, in setting.py's manner.

The environment knobs that change a profiled setting (Task 2.3's list): IGORLM_VISION_PLACEMENT
(vision placement) and IGORLM_VISION_CTX (the vision context, read-only here). Image-token and
thread knobs (IGORLM_VISION_IMAGE_MAX_TOKENS, IGORLM_VISION_THREADS) are not profiled settings
in v1 (the plan's Open Question 1). Chat settings have no env knob: catalog slice 3b decided that
env does not override a catalog plan.

Chat settings reach LM Studio only through the catalog loader (catalog slice 3b), which loads
the approved pins; carrying an override there is this plan's Phase 5. Until then, an override
of a chat setting would claim `custom` about a setting LM Studio never received, so
set_override() refuses it (NOT_IN_BUILD) and resolve() notes, without applying, one that a later
build wrote. Context length and parallel then have one
home only, the profile (D-11 as changed on 2026-11-22: the model list derives them).

Stdlib only: igorlmctl (`igorlmctl profile ...`) and the setup checklist import it on the
system python3. CLI: python3 -m igorlm.model_profiles show [--json] | set <entry> <setting>
<value> | reset <entry>.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

from igorlm import briefing_log
from igorlm import catalog
from igorlm import lms_variants as _variants
from igorlm import setting
from igorlm import statefile
from igorlm.hostos import files as hostfiles

SCHEMA = 1
FILE = "model-overrides.json"
LOCK_TIMEOUT_S = 10
CUSTOM_TEXT = "Custom configuration: not approved"
RESET_LABEL = "Use approved settings"
APPROVED, CUSTOM, NONE = "approved", "custom", "none"
STATUS_WORDS = {APPROVED: "Approved profile", CUSTOM: CUSTOM_TEXT, NONE: "No approved profile"}
SRC_OVERRIDE, SRC_ENV, SRC_PROFILE, SRC_DEFAULT = (
    "override", "environment", "approved profile", "default")
SRC_OBSERVED = "in use"
SRC_LMSTUDIO = "LM Studio"             # a fact LM Studio reports: its selected runtime
# User decision 2026-11-23 (feature_lmstudio_management FR-7 / IT-4): "approved" is the whole
# tested combination of model, settings, runtime and GPU class. The runtime is judged for the
# roles LM Studio's selected runtime loads; vision runs IgorLM's own engine, whose runtime is
# its own pick (_pick_backend), so LM Studio's selection is not its runtime.
RUNTIME_ROLES = ("chat",)
RUNTIME_KEY, RUNTIME_LABEL = "runtime", "runtime"
# EC-2 (the merge gate's M1): the selected runtime's folder under extensions/backends is gone,
# so LM Studio cannot load with it; a tier of its own beside catalog's four.
TIER_NOT_INSTALLED = "not-installed"
CPU, GPU, AUTO = "cpu", "gpu", "auto"
PLACEMENTS = (CPU, GPU, AUTO)
PLACEMENT_LABELS = {CPU: "CPU", GPU: "GPU", AUTO: "Auto"}
PLACEMENT_ENV = "IGORLM_VISION_PLACEMENT"
VISION_CTX_ENV = "IGORLM_VISION_CTX"
VISION_PLACEMENT = "vision_placement"
GPU_AUTO = "auto"                      # chat `gpu`: no --gpu flag, LM Studio decides
# D-2: a class is <kind>-<tier>gb, the largest tier with vram >= TIER_FRACTION x tier GiB in
# whole MiB (catalog.class_floor_mib).
# One spelling, in catalog.py (its chat selection and validator need it, and catalog cannot
# import this module); re-exported here.
TIERS_GB, TIER_FRACTION = catalog.TIERS_GB, catalog.TIER_FRACTION
GPU_KINDS, CPU_CLASS = catalog.GPU_KINDS, catalog.CPU_CLASS
CHAT_CTX_RANGE, PARALLEL_RANGE, GPU_RATIO_RANGE = (2048, 262144), (1, 8), (0.05, 0.95)
NOT_IN_BUILD = ("not changeable yet: a chat override reaches LM Studio through the catalog "
                "loader once feature_model_profiles Phase 5 lands; until then the catalog "
                "loader loads the approved settings")
KEYS_UNCONFIRMED = ("not yet supported: LM Studio's key names for this setting are unconfirmed "
                    "(spike S-1)")
READ_ONLY = "read-only in this version: shown, not changeable"
VIEW_ONLY = f"{catalog.MANAGED_ELSEWHERE}: chat settings cannot be applied on this host"
_TRUE, _FALSE = ("true", "on", "yes", "1"), ("false", "off", "no", "0")


class Busy(OSError):
    """The overrides file's lock stayed held, or its directory cannot hold a lock file."""


# ---- value parsing (each: raw text or JSON value -> value, ValueError when invalid) ---------
def _int_between(low: int, high: int) -> Callable[[Any], int]:
    text_parse = setting.int_between(low, high)

    def parse(raw: Any) -> int:
        if isinstance(raw, bool) or isinstance(raw, float):
            raise ValueError(f"{raw!r} is not a whole number")
        return text_parse(raw)
    return parse


def _member(values: tuple[str, ...]) -> Callable[[Any], str]:
    def parse(raw: Any) -> str:
        text = raw.strip().lower() if isinstance(raw, str) else None
        if text not in values:
            raise ValueError(f"{raw!r} is not one of: {', '.join(values)}")
        return text
    return parse


def _parse_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    text = raw.strip().lower() if isinstance(raw, str) else None
    if text in _TRUE or text in _FALSE:
        return text in _TRUE
    raise ValueError(f"{raw!r} is not on or off")


def _parse_gpu(raw: Any) -> str | float:
    """off | max | auto, or a ratio in GPU_RATIO_RANGE (partial offload)."""
    if isinstance(raw, str) and raw.strip().lower() in ("off", "max", GPU_AUTO):
        return raw.strip().lower()
    try:
        ratio = float(raw) if not isinstance(raw, bool) else None
    except (TypeError, ValueError):
        ratio = None
    low, high = GPU_RATIO_RANGE
    if ratio is None or not low <= ratio <= high:
        raise ValueError(f"{raw!r} is not off, max, auto or a ratio in {low}..{high}")
    return ratio


def _parse_kv(raw: Any) -> dict[str, str]:
    """{"k", "v"} in catalog.KV_TYPES, from a dict, "q8_0" (both) or "q8_0/f16" (k/v)."""
    if isinstance(raw, Mapping):
        pair = (raw.get("k"), raw.get("v"))
    elif isinstance(raw, str):
        parts = raw.strip().lower().split("/")
        pair = (parts[0], parts[-1]) if len(parts) in (1, 2) else (None, None)
    else:
        pair = (None, None)
    if not all(p in catalog.KV_TYPES for p in pair):
        raise ValueError(f"{raw!r} is not a K/V cache type pair of {', '.join(catalog.KV_TYPES)}")
    return {"k": pair[0], "v": pair[1]}


def _placement_from_gpu(gpu: Any) -> str | None:
    """The vision entry's approved placement from its load.gpu pin: off -> cpu, max or a
    positive ratio -> gpu; None (a candidate's unpinned value) -> None."""
    if gpu is None:
        return None
    return CPU if gpu in ("off", 0) else GPU


# ---- the setting schema (the one table; no other module spells these keys) ------------------
class Spec(NamedTuple):
    """One profiled setting: its role and key, a label, `parse`, the code default (from the
    entry), the env knob honoured (None: none), why this build never stores an override of it
    (None: storable) and how the approved value is read from an entry's `load`."""
    role: str
    key: str
    label: str
    parse: Callable[[Any], Any]
    default: Callable[[Mapping], Any]
    env: str | None
    blocked: str | None
    from_load: Callable[[Mapping], Any]


def _load_key(key: str) -> Callable[[Mapping], Any]:
    return lambda entry: copy.deepcopy((entry.get("load") or {}).get(key))


def _chat(key: str, label: str, parse: Callable[[Any], Any], blocked: str = NOT_IN_BUILD) -> Spec:
    return Spec("chat", key, label, parse, _load_key(key), None, blocked, _load_key(key))


SPECS: tuple[Spec, ...] = (
    _chat("context_length", "context length", _int_between(*CHAT_CTX_RANGE)),
    _chat("gpu", "GPU offload", _parse_gpu),
    _chat("flash_attention", "flash attention", _parse_bool, KEYS_UNCONFIRMED),
    _chat("kv_cache", "K/V cache types", _parse_kv),
    _chat("offload_kv_cache_to_gpu", "K/V offload to the GPU", _parse_bool, KEYS_UNCONFIRMED),
    _chat("parallel", "parallel requests", _int_between(*PARALLEL_RANGE)),
    Spec("vision", VISION_PLACEMENT, "vision placement", _member(PLACEMENTS),
         lambda _entry: AUTO, PLACEMENT_ENV, None,
         lambda entry: _placement_from_gpu((entry.get("load") or {}).get("gpu"))),
    Spec("vision", "context_length", "context length", _int_between(1024, 262144),
         _load_key("context_length"), VISION_CTX_ENV, READ_ONLY, _load_key("context_length")),
)


def specs_for(role: str) -> tuple[Spec, ...]:
    """The profiled settings of a `role` ("chat" or "vision"), in display order."""
    return tuple(s for s in SPECS if s.role == role)


def spec(role: str, key: str) -> Spec | None:
    """The Spec of setting `key` for a `role`, or None when it is not one."""
    return next((s for s in SPECS if s.role == role and s.key == key), None)


def display(key: str, value: Any) -> str:
    """A setting's value as the surfaces print it."""
    if value is None:
        return "LM Studio's default"
    if key == VISION_PLACEMENT:
        return PLACEMENT_LABELS.get(value, str(value))
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, Mapping):
        return f"K {value.get('k')}, V {value.get('v')}"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


# ---- GPU classes and the approved profiles (D-1, D-2) ----------------------------------------
gpu_class = catalog.gpu_class
_class_key = catalog.class_key
_passes = catalog.passing_records
_profile_class = catalog.records_class


def profiles(entry: Mapping) -> list[dict]:
    """The approved profiles of a catalog entry (v1: exactly one for an approved entry with a
    classifiable pass record, none for a candidate): {"id", "entry", "role", "gpu_class",
    "settings", "tested", "bench"}. feature_igorlm_bench attaches its records here."""
    if entry.get("status") != "approved":
        return []
    passes = _passes(entry)
    cls = _profile_class(entry, passes)
    if cls is None:
        return []
    settings = {s.key: s.from_load(entry) for s in specs_for(entry.get("role", ""))}
    return [{"id": f"{entry['id']}/{cls}", "entry": entry["id"], "role": entry["role"],
             "gpu_class": cls, "settings": settings, "tested": copy.deepcopy(passes),
             "bench": None}]


def profile_by_id(profile_id: str, entries: Iterable[Mapping] | None = None) -> dict | None:
    """The approved profile whose id is `profile_id`, from `entries` or the loaded catalog."""
    pool = catalog.load()[0] if entries is None else entries
    return next((p for e in pool for p in profiles(e) if p["id"] == profile_id), None)


def approved_profile_for(entry: Mapping, machine: Mapping | None) -> dict | None:
    """The one selection (D-2): the entry's profile of this machine's exact class, else the
    largest class of the same kind below it, else None (`no approved profile`). `machine` is
    the accelerator dict (catalog.fit()'s machine["accelerator"])."""
    mine = _class_key(gpu_class(machine))
    if mine is None:
        return None
    fitting = [p for p in profiles(entry)
               if _class_key(p["gpu_class"])[0] == mine[0]
               and _class_key(p["gpu_class"])[1] <= mine[1]]
    return max(fitting, key=lambda p: _class_key(p["gpu_class"])[1], default=None)


def role_entry(entries: Iterable[Mapping], role: str, model_key: str | None = None) -> dict | None:
    """The catalog entry of `role` (approved first, else a candidate), restricted, when
    `model_key` is given, to entries of that model (any variant of its key)."""
    pool = [e for e in entries if e.get("role") == role and (
        model_key is None or _variants.same_model(model_key, e.get("model_key")))]
    return next((e for e in pool if e.get("status") == "approved"), None) or next(iter(pool), None)


# ---- the overrides file (FR-7) ------------------------------------------------------------
def overrides_path(state: str | None = None) -> str:
    """<state>/model-overrides.json (state: ~/.local/state/igorlm under the current HOME)."""
    return os.path.join(state or briefing_log.state_dir(), FILE)


def _read_doc(path: str) -> tuple[dict, str]:
    """(the file's {entry id: {"base", "settings"}} map, "") or ({}, why it was ignored)."""
    try:
        doc = json.loads(hostfiles.read_replaced(path).decode("utf-8"))
    except FileNotFoundError:
        return {}, ""
    except (OSError, UnicodeDecodeError, ValueError) as e:
        return {}, f"the model overrides file {path} is ignored ({type(e).__name__})"
    entries = doc.get("entries") if isinstance(doc, dict) else None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or not isinstance(entries, dict):
        return {}, f"the model overrides file {path} is ignored (not schema {SCHEMA})"
    return {k: v for k, v in entries.items()
            if isinstance(k, str) and isinstance(v, dict)
            and isinstance(v.get("settings"), dict)}, ""


def read_overrides(state: str | None = None) -> tuple[dict[str, dict], list[str]]:
    """({entry id: {key: stored value}}, notes). A missing file is none; garbage is a note and
    nothing applies. Values are checked by resolve(), never here."""
    entries, note = _read_doc(overrides_path(state))
    return {k: dict(v["settings"]) for k, v in entries.items() if v["settings"]}, \
        [note] if note else []


def _update(state: str | None, mutate: Callable[[dict], bool]) -> bool:
    """Read-modify-write the file under its lock; `mutate(entries)` returns whether it changed
    anything (nothing is written when not). Raises Busy (no lock) or OSError (no write)."""
    path = overrides_path(state)
    with statefile.state_lock(path, timeout=LOCK_TIMEOUT_S) as held:
        if not held:
            raise Busy(f"the model overrides file {path} could not be locked (another writer, "
                       "or the directory is not writable)")
        entries, _note = _read_doc(path)
        if not mutate(entries):
            return False
        statefile.save_state(path, {"schema": SCHEMA, "entries": entries})
        return True


def set_override(entry: Mapping, key: str, value: Any, state: str | None = None) -> Any:
    """Store `value` for setting `key` of catalog `entry`; returns the parsed value.

    Raises:
        ValueError: not a setting of this role, a setting this build never stores, or an
            invalid value (nothing is written).
        OSError: the file could not be locked (Busy) or written (nothing changes).
    """
    role = entry.get("role", "")
    s = spec(role, key)
    if s is None:
        names = ", ".join(x.key for x in specs_for(role) if x.blocked is None) or "none"
        raise ValueError(f"{key!r} is not a setting of a {role} model (settings: {names})")
    if s.blocked:
        raise ValueError(f"{s.label}: {s.blocked}")
    parsed = s.parse(value)
    base = next((p["id"] for p in profiles(entry)), None)

    def put(entries: dict) -> bool:
        slot = entries.setdefault(entry["id"], {"settings": {}})
        slot["base"] = base
        slot["settings"][key] = parsed
        return True
    _update(state, put)
    return parsed


def reset(entry_id: str, state: str | None = None) -> bool:
    """RESET_LABEL: clear every override of `entry_id` in one write. True when there was one.
    Raises OSError (Busy) when the file cannot be locked or written."""
    return _update(state, lambda entries: entries.pop(entry_id, None) is not None)


# ---- resolve (FR-8) ------------------------------------------------------------------------
def _from_override(s: Spec, stored: Mapping, path: str, notes: list[str]) -> tuple[bool, Any]:
    if s.key not in stored:
        return False, None
    raw = stored[s.key]
    if s.blocked:
        notes.append(f"the stored {s.label} override ({display(s.key, raw)}) is not applied: "
                     f"{s.blocked}")
        return False, None
    try:
        return True, s.parse(raw)
    except ValueError:
        notes.append(f"unknown {s.label} {raw!r} in {path} is ignored")
        return False, None


def _from_env(s: Spec, env: Mapping[str, str], notes: list[str]) -> tuple[bool, Any]:
    raw = (env.get(s.env) or "").strip() if s.env else ""
    if not raw:
        return False, None
    try:
        return True, s.parse(raw)
    except ValueError:
        notes.append(f"unknown {s.env} {raw!r} is ignored")
        return False, None


def _resolve_one(s: Spec, entry: Mapping, profile: Mapping | None, stored: Mapping,
                 env: Mapping[str, str], path: str) -> dict:
    """One setting: its value, source, approved value and note."""
    notes: list[str] = []
    approved = profile["settings"].get(s.key) if profile else None
    found, value = _from_override(s, stored, path, notes)
    source = SRC_OVERRIDE
    if not found:
        found, value = _from_env(s, env, notes)
        source = SRC_ENV
    if not found and approved is not None:
        found, value, source = True, approved, SRC_PROFILE
    if not found:
        value, source = s.default(entry), SRC_DEFAULT
    return {"key": s.key, "label": s.label, "value": value, "display": display(s.key, value),
            "source": source, "approved": approved,
            "approved_display": display(s.key, approved) if profile else None,
            "note": "; ".join(notes), "blocked": s.blocked}


def _diff(key: str, label: str, approved: Any, effective: Any, source: str) -> dict:
    return {"key": key, "label": label, "approved": approved, "effective": effective,
            "approved_display": display(key, approved),
            "effective_display": display(key, effective),
            "source": source}


def _model_file_diff(entry: Mapping, observed: Mapping | None) -> dict | None:
    """EC-6: a model file other than the pinned quantization is a difference."""
    have = (observed or {}).get("quantization")
    pinned = (entry.get("source") or {}).get("quantization")
    if not have or not pinned or str(have).upper() == str(pinned).upper():
        return None
    d = _diff("model_file", "model file", pinned, have, SRC_OBSERVED)
    d.update(approved_display=pinned, effective_display=have)
    return d


def _diffs(entry: Mapping, settings: Mapping[str, dict], observed: Mapping | None) -> list[dict]:
    out = [_diff(k, v["label"], v["approved"], v["value"], v["source"])
           for k, v in settings.items()
           if v["approved"] is not None and v["value"] != v["approved"]]
    file_diff = _model_file_diff(entry, observed)
    return out + ([file_diff] if file_diff else [])


def _records_for(entry: Mapping, profile: Mapping | None, host: Mapping) -> list[dict]:
    """The pass records for this machine's OS and GPU kind: the approved profile's when one
    applies, else the catalog entry's own (catalog.pass_records)."""
    source = dict(entry, tested=profile["tested"]) if profile else entry
    return catalog.pass_records(source, host)


def active_records(entry: Mapping, host: Mapping | None) -> list[dict]:
    """The one record set the runtime is compared with (FR-7 / IT-4): the approved profile's
    pass records that apply to `host` (catalog.fit()'s machine facts: "os", "accelerator",
    "runtime"), else the catalog entry's own, so S12 still checks against the tested runtimes
    where no approved profile applies. runtime_judgement() (setup's S12) uses it."""
    if not host:
        return []
    return _records_for(entry, approved_profile_for(entry, host.get("accelerator")), host)


def _missing_reason(selected: str, tested: Sequence[str],
                    installed: Sequence[str] | None) -> str:
    """S12's and S16's words for EC-2: the selected runtime's folder is gone. The advice
    never names the missing runtime as one to select: an installed tested one when there is
    one (`installed`: the inventory's "<name> <version>"s, None when not known), else
    download a tested one again or pick another installed runtime."""
    head = (f"LM Studio's selected runtime {selected} is not installed (its folder under "
            "extensions/backends is gone)")
    usable = [t for t in tested if t != selected and (installed is None or t in installed)]
    if usable:
        return (f"{head}: select an installed runtime, a tested one ({', '.join(usable)}) "
                f"{catalog.RUNTIME_PLACE}; {catalog.RUNTIMES_CARD_MARKS}")
    if tested:
        again = " again" if selected in tested else ""
        return (f"{head}: download a tested one ({', '.join(tested)}){again}, or select an "
                f"installed runtime {catalog.RUNTIME_PLACE}; {catalog.RUNTIMES_CARD_MARKS}")
    return (f"{head}: select an installed runtime {catalog.RUNTIME_PLACE}; "
            f"{catalog.RUNTIMES_CARD} lists them")


def _runtime_judgement(entry: Mapping, profile: Mapping | None,
                       host: Mapping | None) -> dict | None:
    """catalog.runtime_match() over the active records, for a role LM Studio's runtime loads;
    None when it is not judged (another role, or no host facts). host["selected_installed"]
    False (the runtimes inventory: its folder is gone, EC-2) is TIER_NOT_INSTALLED first."""
    if entry.get("role") not in RUNTIME_ROLES or not host:
        return None
    match = catalog.runtime_match(dict(entry), _records_for(entry, profile, host),
                                  host.get("runtime"))
    rt = host.get("runtime") or {}
    selected = f"{rt.get('name')} {rt.get('version')}" if rt.get("version") else None
    if rt and host.get("selected_installed") is False:
        shown = f"{rt.get('name')} {rt.get('version')}"
        reason = _missing_reason(shown, match.tested, host.get("installed_runtimes"))
        return {"tier": TIER_NOT_INSTALLED, "reason": reason,
                "tested": list(match.tested), "selected": f"{shown} (its folder is missing)"}
    return {"tier": match.tier, "reason": match.reason, "tested": list(match.tested),
            "selected": selected}


def runtime_judgement(entry: Mapping, host: Mapping | None) -> dict | None:
    """The runtime verdict setup's S12 shows: _runtime_judgement() over the approved profile
    for `host` (else the entry's own records, as active_records() gives them), the same rule
    and records resolve() uses, so S12 and S16 never disagree (IT-4). `host` may carry
    "selected_installed" and "installed_runtimes" (the runtimes inventory). None for a role
    whose runtime is not LM Studio's, or with no host facts."""
    if not host:
        return None
    return _runtime_judgement(entry, approved_profile_for(entry, host.get("accelerator")), host)


def _runtime_diff(judgement: Mapping | None) -> dict | None:
    """A runtime that is not a tested one (or is below the minimum) is a difference."""
    if not judgement or judgement["tier"] not in (catalog.TIER_NOT_APPROVED,
                                                  catalog.TIER_TOO_OLD, TIER_NOT_INSTALLED):
        return None
    tested = ", ".join(judgement["tested"]) or "no runtime recorded"
    d = _diff(RUNTIME_KEY, RUNTIME_LABEL, list(judgement["tested"]), judgement["selected"],
              SRC_LMSTUDIO)
    d.update(approved_display=tested, effective_display=judgement["selected"])
    return d


def resolve(entry: Mapping, machine: Mapping | None, *, state: str | None = None,
            env: Mapping[str, str] | None = None,
            overrides: tuple[dict[str, dict], list[str]] | None = None,
            observed: Mapping | None = None, host: Mapping | None = None) -> dict:
    """The effective settings of catalog `entry` on a machine (its accelerator dict), with
    each value's source, the differences from the approved profile and the status.

    `overrides` is read_overrides()'s answer (read from `state` when None); `observed` holds
    facts of the model actually in use ({"quantization"}) that can differ from the pins.
    `host` is catalog.fit()'s machine facts ({"os", "accelerator", "runtime"}): with it, the
    runtime LM Studio selected is part of the combination (user decision 2026-11-23), so an
    untested or too-old runtime is a difference and the status is custom; without it (or
    with the runtime not known) the runtime is not judged.
    Returns {"entry", "role", "display_name", "model_key", "status", "status_word",
    "profile_id", "gpu_class", "machine_class", "settings" {key: {...}}, "diffs",
    "runtime" (the judgement, or None), "notes"}."""
    env = os.environ if env is None else env
    stored_all, file_notes = read_overrides(state) if overrides is None else overrides
    stored = stored_all.get(entry["id"]) or {}
    profile = approved_profile_for(entry, machine)
    path = overrides_path(state)
    role = entry.get("role", "")
    settings = {s.key: _resolve_one(s, entry, profile, stored, env, path) for s in specs_for(role)}
    unknown = sorted(set(stored) - set(settings))
    notes = list(file_notes) + [v["note"] for v in settings.values() if v["note"]] + [
        f"unknown setting {k!r} for {entry['id']} in {path} is ignored" for k in unknown]
    runtime = _runtime_judgement(entry, profile, host) if profile else None
    if runtime and runtime["tier"] == catalog.TIER_UNKNOWN:
        notes.append(runtime["reason"])
    rt_diff = _runtime_diff(runtime)
    diffs = (_diffs(entry, settings, observed) + ([rt_diff] if rt_diff else [])
             if profile else [])
    status = NONE if profile is None else (CUSTOM if diffs else APPROVED)
    return {"entry": entry["id"], "role": role, "display_name": entry.get("display_name"),
            "model_key": entry.get("model_key"), "status": status,
            "status_word": STATUS_WORDS[status], "profile_id": profile and profile["id"],
            "gpu_class": profile and profile["gpu_class"], "machine_class": gpu_class(machine),
            "settings": settings, "diffs": diffs, "runtime": runtime, "notes": notes}


def effective_entry(entry: Mapping, resolved: Mapping) -> dict:
    """A copy of a chat `entry` whose `load` carries the effective chat settings (the doc 3b's
    identity site hands its loader in Phase 5); `gpu` "auto" becomes None (no --gpu flag).
    A vision entry is returned unchanged: its placement is the daemon's, never a load pin."""
    out = copy.deepcopy(dict(entry))
    if entry.get("role") != "chat":
        return out
    for key, item in (resolved.get("settings") or {}).items():
        if key in out["load"]:
            value = copy.deepcopy(item["value"])
            out["load"][key] = None if key == "gpu" and value == GPU_AUTO else value
    return out


def applicability(role: str, key: str, facts: Mapping) -> str | None:
    """Why setting `key` of a `role` model cannot be applied here (None: it can). `facts`:
    {"applies": IgorLM manages this host's LM Studio}. A reason never refuses storing a
    value that is otherwise storable (register 4.1); vision placement is an IgorLM setting,
    so it applies on every host (decide() reports what it can do there)."""
    s = spec(role, key)
    if s is None:
        return f"{key!r} is not a setting of a {role} model"
    if role == "chat" and not facts.get("applies"):
        return VIEW_ONLY
    return s.blocked


# ---- the CLI (FR-20; igorlmctl profile ...) ----------------------------------------------
def _machine() -> dict:
    """This machine's accelerator (H5; nvidia-smi through lmstudio_locate), "unknown" when it
    cannot be read or the OS is not supported yet."""
    from igorlm import lmstudio_locate
    try:
        return lmstudio_locate.accelerator()
    except NotImplementedError:
        return dict(lmstudio_locate.UNKNOWN_ACCELERATOR)


_OS_NAMES = {"Linux": "linux", "Windows": "windows", "Darwin": "darwin"}


def _host(acc: Mapping) -> dict:
    """catalog.fit()'s machine facts for the CLI: this OS, `acc` and LM Studio's selected
    runtime (read from its own preferences file; None when it cannot be read)."""
    import platform
    from igorlm import lmstudio, lmstudio_locate
    try:
        selected = lmstudio.runtime_selected(lmstudio_locate.locate_lmstudio()["home"])
    except (NotImplementedError, OSError):
        selected = None
    system = platform.system()
    return {"os": _OS_NAMES.get(system, system.lower()), "accelerator": acc,
            "runtime": {"name": selected[0], "version": selected[1]} if selected else None}


def _show_lines(res: Mapping) -> list[str]:
    head = f"{res['entry']} ({res['role']}): {res['status_word']}"
    if res["profile_id"]:
        head += f" [{res['profile_id']}]"
    lines = [head]
    for item in res["settings"].values():
        extra = f"; approved {item['approved_display']}" if item["approved_display"] else ""
        lines.append(f"  {item['key']:<24}: {item['display']} ({item['source']}{extra})")
    lines += [f"  differs: {d['label']} {d['approved_display']} -> {d['effective_display']}"
              for d in res["diffs"]]
    if res["status"] == CUSTOM:
        lines.append(f"  fix: igorlmctl profile reset {res['entry']}  ({RESET_LABEL})")
    return lines + [f"  note: {n}" for n in res["notes"]]


def _cmd_show(args: argparse.Namespace, entries: list[dict]) -> int:
    machine = _machine()
    host = _host(machine)
    overrides = read_overrides()
    rows = [resolve(e, machine, overrides=overrides, host=host) for e in entries]
    if args.json:
        print(json.dumps({"machine_class": gpu_class(machine), "models": rows}, indent=1))
        return 0
    print(f"this machine: {gpu_class(machine) or 'GPU class not known'}")
    for res in rows:
        print("\n".join(_show_lines(res)))
    return 0


def _entry_or_complain(entries: list[dict], entry_id: str) -> dict | None:
    found = catalog.entry(entry_id, entries)
    if found is None:
        print(f"model_profiles: {entry_id!r} is not a catalog entry id", file=sys.stderr)
    return found


def _cmd_set(args: argparse.Namespace, entries: list[dict]) -> int:
    entry = _entry_or_complain(entries, args.entry)
    if entry is None:
        return 2
    try:
        value = set_override(entry, args.setting, args.value)
    except ValueError as e:
        print(f"model_profiles: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"model_profiles: the model overrides could not be written: {e}", file=sys.stderr)
        return 1
    print(f"{entry['id']}: {args.setting} = {display(args.setting, value)} (override); "
          "the daemon applies it at its next check")
    return 0


def _cmd_reset(args: argparse.Namespace, entries: list[dict]) -> int:
    if catalog.entry(args.entry, entries) is None and args.entry not in read_overrides()[0]:
        print(f"model_profiles: {args.entry!r} is not a catalog entry id", file=sys.stderr)
        return 2
    try:
        cleared = reset(args.entry)
    except OSError as e:
        print(f"model_profiles: the model overrides could not be written: {e}", file=sys.stderr)
        return 1
    print(f"{args.entry}: {'overrides cleared' if cleared else 'no overrides'}; the "
          "approved profile (where one applies here) and the environment are in force")
    return 0


_COMMANDS = {"show": _cmd_show, "set": _cmd_set, "reset": _cmd_reset}


def main(argv: list[str] | None = None) -> int:
    """`show [--json]`, `set <entry> <setting> <value>`, `reset <entry>`. Exit 0 done, 1 the
    catalog is invalid or the file could not be written, 2 a usage error or a refused value."""
    ap = argparse.ArgumentParser(prog="igorlmctl profile",
                                 description="Model profiles: approved settings and overrides")
    sub = ap.add_subparsers(dest="cmd", required=True)
    show = sub.add_parser("show", help="each catalog model's settings and status")
    show.add_argument("--json", action="store_true")
    put = sub.add_parser("set", help="override one setting of a catalog model")
    put.add_argument("entry")
    put.add_argument("setting")
    put.add_argument("value")
    clear = sub.add_parser("reset", help=RESET_LABEL)
    clear.add_argument("entry")
    args = ap.parse_args(argv)
    entries, problems = catalog.load()
    if problems:
        print("model_profiles: the catalog is invalid: " + "; ".join(problems), file=sys.stderr)
        return 1
    return _COMMANDS[args.cmd](args, entries)


if __name__ == "__main__":
    from igorlm.hostos import terminal as hostterminal
    hostterminal.utf8_streams()
    sys.exit(main())
