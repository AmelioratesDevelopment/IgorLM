"""The Settings TUI's payload fixtures (feature_settings_tui Task 1.4, T-30): one generator and
one loader.

The base fixtures are the REAL daemon's answers, captured from the staged daemon that
tests/test_settings_client.py runs (`python tests/test_settings_client.py --capture`):

  state_migrated.json   GET /settings/api/state before any save (seeded discovery)
  state_saved.json      the same after a save that added the discovered vision model
  catalog.json          GET /settings/api/catalog (the shipped catalog, LM Studio absent)

The variants are derived from those bases by the functions below, for states the staged daemon
cannot reach (all three catalog badges, every presence string, cooling down, a candidate entry
with a hash mismatch, an invalid catalog). Each records its base and its edit under the
`_fixture` key, which T-30 and the TUI ignore. Stdlib only: the stdlib suites load these too.
"""
from __future__ import annotations

import copy
import json
import os
from typing import Any

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(REPO, "tests", "fixtures", "tui")
CHECKOUT = "/srv/igorlm"          # the capturing checkout's path, as written into fixtures
META = "_fixture"
BASES = ("state_migrated.json", "state_saved.json", "catalog.json")
# Maps whose keys are data, not schema: T-30 compares the map's own path and never descends
# into it. A catalog entry's state.diff is {pin: {"pinned", "loaded"} or a reason}
# (catalog._config_diff, pinned by tests/test_catalog.py); the staged daemon has no LM Studio
# /api/v1 to make one non-empty.
DATA_MAPS = ("diff",)


def load(name: str) -> dict[str, Any]:
    """One fixture payload, without its `_fixture` record."""
    with open(os.path.join(DIR, name), encoding="utf-8") as f:
        doc = json.load(f)
    doc.pop(META, None)
    return doc


def key_paths(obj: Any, prefix: str = "") -> set[str]:
    """Every key path in `obj`: dict keys joined with ".", list items as "[]" (the union over
    the items). DATA_MAPS are opaque (their own path only). The `_fixture` record is skipped."""
    out: set[str] = set()
    if isinstance(obj, dict):
        if prefix.rsplit(".", 1)[-1] in DATA_MAPS:
            return out
        for k, v in obj.items():
            if k == META:
                continue
            path = f"{prefix}.{k}" if prefix else k
            out.add(path)
            out |= key_paths(v, path)
    elif isinstance(obj, list):
        for item in obj:
            out |= key_paths(item, prefix + "[]")
    return out


def state_badges(saved: dict) -> dict:
    """state_saved.json with every FR-6 display value present: the three catalog badges, the
    four presence strings, a cooling-down row, and a note."""
    doc = copy.deepcopy(saved)
    rows = [m for m in doc["models"] if m["in_selection"]]
    assert len(rows) >= 3, f"state_saved.json needs 3 list rows for the variant, has {len(rows)}"
    approved, unverified, other = rows[0], rows[1], rows[2]
    approved["catalog"] = {"badge": "approved", "entry": approved["catalog"]["entry"]}
    unverified["catalog"]["badge"] = "catalog model, not verified here"
    other["catalog"] = {"badge": "not in catalog", "entry": None}
    approved.update(present=True, loaded=True)
    unverified.update(present=True, loaded=False, healthy=False)
    other.update(present=None, loaded=None)
    entry = next(e for e in doc["selection"]["entries"] if e["name"] == other["name"])
    gone_entry = dict(copy.deepcopy(entry), name="mine-c", enabled=True)
    gone_entry.pop("context_budget", None)
    gone = dict(copy.deepcopy(other), name="mine-c", present=False, loaded=False,
                context_budget=None, budget_source=None, live_context=None, healthy=None,
                catalog={"badge": "not in catalog", "entry": None})
    doc["selection"]["entries"].append(gone_entry)
    doc["models"].insert(len(rows), gone)
    doc["note"] = "models.json was written but not applied: the balancer is not running"
    doc[META] = {"base": "state_saved.json",
                 "edit": "badges approved / not verified / not in catalog on the list rows; "
                         "presence loaded, downloaded (cooling down), unknown, and a fourth "
                         "row mine-c, not listed and with no context budget; a note"}
    return doc


def catalog_entries(base: dict) -> dict:
    """catalog.json plus a candidate entry whose files fail their hash, with a diff, and an
    unfit verdict; the approved entry stays as captured."""
    doc = copy.deepcopy(base)
    cand = copy.deepcopy(doc["entries"][0])
    cand.update(id=cand["id"] + "-candidate", status="candidate",
                display_name=cand["display_name"] + " (candidate)", notes="", tested_on=[])
    cand["fit"] = {"verdict": "too big", "reason": "needs 16000 MiB of GPU memory, this has 8192"}
    cand["state"] = {"state": "hash mismatch",
                     "files": [dict(cand["state"]["files"][0], status="hash mismatch")],
                     "identifier": None,
                     "diff": {"context_length": {"pinned": 172032, "loaded": 8192},
                              "flash_attention": "not reported"}}
    cand["install"] = {"enabled": False, "reason": "candidate entries cannot be installed"}
    doc["entries"].append(cand)
    doc[META] = {"base": "catalog.json",
                 "edit": "a second, candidate entry: hash mismatch with a diff, fit too big"}
    return doc


def catalog_invalid(base: dict) -> dict:
    """catalog.json as an invalid catalog file leaves it: problems and no entries."""
    doc = copy.deepcopy(base)
    doc["entries"] = []
    doc["catalog"]["problems"] = ["entries[0]: size must be a positive integer",
                                  "schema 2 is not supported (this IgorLM reads schema 1)"]
    doc[META] = {"base": "catalog.json", "edit": "two problems, no entries"}
    return doc


VARIANTS = {"state_badges.json": ("state_saved.json", state_badges),
            "catalog_entries.json": ("catalog.json", catalog_entries),
            "catalog_invalid.json": ("catalog.json", catalog_invalid)}


def _replaced(obj: Any, swaps: dict[str, str]) -> Any:
    """`obj` with every string value's occurrences of each `swaps` key replaced."""
    if isinstance(obj, dict):
        return {k: _replaced(v, swaps) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_replaced(v, swaps) for v in obj]
    if isinstance(obj, str):
        for old, new in swaps.items():
            obj = obj.replace(old, new)
    return obj


def write(bases: dict[str, dict], swaps: dict[str, str] | None = None) -> list[str]:
    """Write the captured bases and every variant derived from them; the written names. String
    values have this checkout's path written as CHECKOUT and each `swaps` key (a throwaway
    staging path) as its value, so a recapture rewrites only what really changed. Values only:
    T-30 compares keys."""
    os.makedirs(DIR, exist_ok=True)
    swaps = dict(swaps or {}, **{REPO: CHECKOUT})
    docs = {k: _replaced(v, swaps) for k, v in bases.items()}
    for name, (base, make) in VARIANTS.items():
        docs[name] = make(docs[base])
    for name, doc in docs.items():
        with open(os.path.join(DIR, name), "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
            f.write("\n")
    return sorted(docs)
