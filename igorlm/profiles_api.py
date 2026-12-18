"""The model profiles' dashboard block and routes (feature_model_profiles Phase 4: FR-9, FR-10,
FR-14, FR-16, NFR-2, NFR-3).

settings_page.py owns the routes and the guard (`_denied()` first in every handler, through its
_get/_post factories); this module owns what they answer, over injected Ports:

  GET  /settings/api/profiles        block(): every catalog model's effective settings with
                                     their sources, the diffs from its approved profile, the
                                     status (approved / custom / none) and each setting's
                                     applicability here; the models in use (the chat autoload
                                     model and the vision model) first; the vision placement
                                     record; the CPU vision engine's host-RAM refusal while it
                                     stands. Home carries the same block as "profiles"
  POST /settings/api/profiles/set    {"entry", "setting", "value"} -> 200 block | 400 (an
                                     unknown entry, setting or value; nothing written) | 503
                                     (the overrides file could not be written). Then the change
                                     port: the daemon reconciles the placement at once (FR-14)
  POST /settings/api/profiles/reset  {"entry"} -> "Use approved settings": the entry's
                                     overrides cleared in one write, same answers

A valid value is never refused because it cannot be placed now (NFR-3): a GPU placement with
no room is stored, and the refusal is reported in the placement record. model_profiles.resolve()
is the only judge; nothing here re-derives a status. Building the block runs no subprocess
(NFR-2): the machine's GPU comes from a cache (None until it was read once).

Stdlib only.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from igorlm import catalog
from igorlm import model_profiles as mp
from igorlm import vision_placement as vp

Reply = tuple[int, dict]
GPU_UNKNOWN = ("this machine's GPU is not known yet, so no approved profile can be matched to "
               "it; it is read in the background")
ROLES_IN_USE = ("chat", "vision")
RUNTIME_UNKNOWN_YET = ("LM Studio's selected runtime is not known yet, so the chat model's "
                       "runtime is not judged; it is read in the background")
RUNTIME_FIX = (f"select (or download) a tested runtime {catalog.RUNTIME_PLACE}; "
               f"{catalog.RUNTIMES_CARD_MARKS}")


class Ports(NamedTuple):
    """What the block and the handlers read and kick.

    Attributes:
        machine: () -> this machine's accelerator dict from a cache, or None (never runs
            nvidia-smi).
        applies: () -> whether IgorLM manages this host's LM Studio.
        placement: () -> vision_placement.state_block() of the daemon's record, or None.
        in_use: () -> {"chat": the autoload model or None, "chat_entry": the catalog entry id
            server._catalog_identity() gives that model (None: not a catalog identifier of this
            host), "vision": VISION_MODEL, or None when the vision slot is not "auto"}.
        changed: (entry id) -> anything; the daemon's reconcile kick after a stored change.
        state_dir: () -> the directory holding model-overrides.json.
        entries: () -> the catalog's entries.
        host: () -> catalog.fit()'s machine facts ({"os", "accelerator", "runtime"}) from a
            cache, or None while not read yet: LM Studio's selected runtime is part of the
            approved combination (user decision 2026-11-23).
        vision_ram: () -> vision_ram.state_block() of the CPU vision engine's host-RAM refusal
            while it stands, or None (bug_vision_cpu_host_ram FR-8).
    """
    machine: Callable[[], Mapping | None]
    applies: Callable[[], bool]
    placement: Callable[[], Mapping | None]
    in_use: Callable[[], Mapping[str, str | None]]
    changed: Callable[[str], Any]
    state_dir: Callable[[], str]
    entries: Callable[[], list[dict]] = lambda: catalog.load()[0]
    host: Callable[[], Mapping | None] = lambda: None
    vision_ram: Callable[[], Mapping | None] = lambda: None


def _in_use_role(entry: Mapping, in_use: Mapping[str, str | None]) -> str | None:
    """The role an entry serves now, or None. Chat: the entry the one catalog identity
    (server._catalog_identity, catalog slice 3b) gives the autoload model; never re-derived
    here. Vision (which that identity does not cover): VISION_MODEL is the entry's model."""
    role = entry.get("role", "")
    if role == "chat":
        return role if in_use.get("chat_entry") == entry["id"] else None
    model = in_use.get(role)
    return role if model and mp.role_entry([entry], role, model) else None


def _row(entry: Mapping, ports: Ports, machine: Mapping | None,
         overrides: tuple[dict, list], in_use: Mapping, host: Mapping | None) -> dict:
    res = mp.resolve(entry, machine, state=ports.state_dir(), overrides=overrides, host=host)
    facts = {"applies": ports.applies()}
    keys = list(res["settings"])
    has_overrides = bool(overrides[0].get(entry["id"]))
    res.update(in_use=_in_use_role(entry, in_use),
               applicability={k: mp.applicability(res["role"], k, facts) for k in keys},
               storable=[k for k in keys if mp.spec(res["role"], k).blocked is None],
               # "Use approved settings" clears stored overrides; it cannot change LM Studio's
               # runtime or an environment knob, so it is offered only while overrides exist.
               reset={"entry": entry["id"], "label": mp.RESET_LABEL} if has_overrides else None)
    tier = catalog.tier_facts(entry)          # feature_vram_tiers FR-7: capped entries only
    if tier:
        res["tier"] = tier
    return res


def _unlisted(in_use: Mapping[str, str | None], rows: list[dict]) -> list[dict]:
    """Models in use with no catalog entry (EC-13): "No approved profile", never custom."""
    served = {r["in_use"] for r in rows if r["in_use"]}
    return [{"model": model, "role": role, "status": mp.NONE,
             "status_word": mp.STATUS_WORDS[mp.NONE]}
            for role in ROLES_IN_USE if (model := in_use.get(role)) and role not in served]


def block(ports: Ports) -> dict:
    """The profiles block (see the module docstring); rows in use first (chat, vision). A
    candidate has no approved profile (FR-4), so it gets a row only while the one identity
    names it as the model in use, whatever the catalog-candidates Setting says. The shipped
    64K candidate (feature_igorlm_bench OD-C4 (a)) never does: it shares the approved
    entry's identifier, and the identity names the approved entry for it."""
    machine = ports.machine()
    overrides = mp.read_overrides(ports.state_dir())
    in_use = ports.in_use() or {}
    host = ports.host()
    rows = [_row(e, ports, machine, overrides, in_use, host) for e in ports.entries()
            if e.get("status") == "approved" or _in_use_role(e, in_use)]
    rank = {role: i for i, role in enumerate(ROLES_IN_USE)}
    rows.sort(key=lambda r: rank.get(r["in_use"], len(rank)))
    chat = [r for r in rows if r["in_use"] == "chat"]
    unjudged = [r["runtime"]["reason"] for r in chat
                if r["runtime"] and r["runtime"]["tier"] == catalog.TIER_UNKNOWN]
    notes = (list(overrides[1]) + ([] if machine else [GPU_UNKNOWN])
             + ([RUNTIME_UNKNOWN_YET] if host is None and chat else unjudged[:1]))
    return {"custom_text": mp.CUSTOM_TEXT, "reset_label": mp.RESET_LABEL,
            "runtime_fix": RUNTIME_FIX,
            "machine_class": mp.gpu_class(machine), "machine_known": bool(machine),
            "applies": ports.applies(), "placement": ports.placement(),
            "vision_ram": ports.vision_ram(),
            "placements": [{"value": v, "label": vp.LABELS[v]} for v in vp.PLACEMENTS],
            "models": rows, "unlisted": _unlisted(in_use, rows), "notes": notes}


def _entry_of(ports: Ports, body: Mapping) -> dict | None:
    entry_id = body.get("entry")
    return catalog.entry(entry_id, ports.entries()) if isinstance(entry_id, str) else None


def set_value(ports: Ports, body: Mapping) -> Reply:
    """POST /settings/api/profiles/set {"entry", "setting", "value"}: 200 and block(); 400 for
    an unknown entry, setting or value; 503 when the file cannot be written."""
    entry, key = _entry_of(ports, body), body.get("setting")
    if entry is None:
        return 400, {"error": f"{body.get('entry')!r} is not a catalog entry id"}
    if not isinstance(key, str) or "value" not in body:
        return 400, {"error": 'the body must be {"entry": id, "setting": name, "value": value}'}
    try:
        mp.set_override(entry, key, body["value"], state=ports.state_dir())
    except ValueError as e:
        return 400, {"error": str(e)}
    except OSError as e:
        return 503, {"error": f"the model overrides could not be written: {e}"}
    ports.changed(entry["id"])
    return 200, block(ports)


def reset_entry(ports: Ports, body: Mapping) -> Reply:
    """POST /settings/api/profiles/reset {"entry"}: "Use approved settings". 200 and block();
    400 for an id that is neither a catalog entry nor in the overrides file; 503 unwritable."""
    entry_id = body.get("entry")
    known = _entry_of(ports, body) is not None or (
        isinstance(entry_id, str) and entry_id in mp.read_overrides(ports.state_dir())[0])
    if not known:
        return 400, {"error": f"{entry_id!r} is not a catalog entry id"}
    try:
        mp.reset(entry_id, state=ports.state_dir())
    except OSError as e:
        return 503, {"error": f"the model overrides could not be written: {e}"}
    ports.changed(entry_id)
    return 200, block(ports)


def _diff_text(d: Mapping) -> str:
    return f"{d['label']} {d['approved_display']} -> {d['effective_display']} ({d['source']})"


def _doctor_fixes(r: Mapping) -> list[str]:
    """The fixes doctor names for a row: reset while overrides are stored; a tested runtime
    when LM Studio's runtime is what differs."""
    out = []
    if r["reset"]:
        out.append(f"             fix: igorlmctl profile reset {r['entry']}  ({mp.RESET_LABEL})")
    for d in r["diffs"]:
        s = mp.spec(r["role"], d["key"])
        if d["source"] == mp.SRC_ENV and s is not None and s.env:
            out.append(f"             fix: unset {s.env} (or set it to "
                       f"{d['approved']}), then restart IgorLM")
    if any(d["key"] == mp.RUNTIME_KEY for d in r["diffs"]):
        tested = ", ".join((r.get("runtime") or {}).get("tested") or ()) or "none recorded"
        out.append(f"             fix: {RUNTIME_FIX} (tested: {tested})")
    return out


def doctor_lines(blk: Mapping) -> list[str]:
    """doctor's profile lines (Task 4.4): one per model in use, the differences and the fix
    when custom; an in-use model with no catalog entry says "No approved profile"."""
    lines = []
    for r in blk["models"]:
        if not r["in_use"]:
            continue
        head = f"profile    : {r['entry']} ({r['role']}): {r['status_word']}"
        lines.append(head + (f" [{r['profile_id']}]" if r["profile_id"] else ""))
        if r["status"] == mp.CUSTOM:
            lines.append("             differs: " + "; ".join(_diff_text(d) for d in r["diffs"]))
        lines += _doctor_fixes(r)
    lines += [f"profile    : {u['model']} ({u['role']}): {u['status_word']} "
              "(not loaded as a catalog model)"
              for u in blk["unlisted"]]
    return lines + [f"             note: {n}" for n in blk["notes"]]
