"""VRAM tiers: does a measured bench run fit a 4, 8, 12 or 16 GB card (feature_vram_tiers).

WHY THIS EXISTS. IgorLM's approved chat model needs a 16 GB card. To approve smaller
configurations without owning every card, a bench run on a 16 GB card is HELD TO A BUDGET: the
chat model's measured GPU footprint (bench_probe's footprint reader: the model engine process's
own memory, sampled at 1 Hz over the whole run) must stay within what a real card of the tier
leaves free. This module answers "does a measured run fit a tier"; model_profiles answers "which
settings apply here". They are two reasons to change, so two modules.

  * The budget of tier T is floor_mib(T) - ALLOWANCE_MIB. The floor is the GPU classifier's own
    (catalog.class_floor_mib: TIER_FRACTION x T GiB, D-2), so any card IgorLM classes as
    `cuda-<T>gb` has at least that much; the allowance (OD-3, 1,024 MiB) stands for the desktop
    compositor and the apps a real user's card also holds. Budgets: 2,867 / 6,758 / 10,649 /
    14,540 MiB.
  * verdict() builds a run's `cap` block, the schema other code reads (Phase 2's pass records
    and profile classes, Phase 5's report): exactly CAP_KEYS. A footprint equal to the budget
    is within (EC-10); no footprint is "unmeasured", which never claims a fit (EC-1, EC-2).
    invalid_cap() is the block of an invalid run (bench_validity): no footprint and the verdict
    "invalid", so it can never approve a tier (bug_bench_host_ram_and_dead_session FR-3).
  * coverage() says how much of each bench input size class a context's input window takes,
    from context_fit.window_chars (the one window rule, FR-3).
  * caveat() is the one measured-on wording every surface shows (FR-7, NFR-4): quality and
    memory carry to a real card of the tier, speed is a best case.
  * approval() says whether two stored runs meet the tier's approval bar (FR-9); its rules
    live in tier_approval, which also writes the pass record (R7).

Pure and stdlib only (NFR-1): it runs on system python3. catalog and bench_corpus are imported
inside the functions that read them, because catalog.py imports this module at its top (its
validator holds a pass record's cap to these budgets).
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from igorlm import context_fit

TIERS = (4, 8, 12, 16)                  # GB; the classes cuda-4gb ... cuda-16gb
ALLOWANCE_MIB = 1_024                   # OD-3: room a real card keeps for the desktop and apps
KIB = 1024                              # the bench's KB (bench_corpus's _KB)
METHOD = "measured"                     # OD-2 (a): measured footprint, no VRAM ballast
WITHIN, OVER, UNMEASURED = "within", "over", "unmeasured"
INVALID = "invalid"                     # a run whose stack, engine or session failed (no verdict)
FULL, PARTIAL = "full", "partial"
CAP_KEYS = ("tier_gb", "floor_mib", "allowance_mib", "budget_mib", "footprint_peak_mib",
            "headroom_mib", "verdict", "method")
_CLASS_RE = re.compile(r"^[a-z]+-(\d+)gb$")


class TierError(ValueError):
    """A tier that is not one of TIERS."""


def check_tier(tier_gb: Any) -> int:
    """`tier_gb` when it is one of TIERS (an int, never a bool or a float); TierError naming
    the tiers otherwise."""
    if type(tier_gb) is not int or tier_gb not in TIERS:
        raise TierError(f"tier {tier_gb!r} is not a VRAM tier: the tiers are "
                        f"{', '.join(map(str, TIERS))} (GB)")
    return tier_gb


def floor_mib(tier_gb: int) -> int:
    """The smallest memory (MiB, whole) a card of the tier's class has: the classifier's own
    floor (catalog.class_floor_mib, TIER_FRACTION x tier GiB, truncated: 3,891 / 7,782 /
    11,673 / 15,564), so a tier budget and the GPU class rule can never disagree."""
    from igorlm import catalog              # not at import time: catalog imports this module
    return catalog.class_floor_mib(check_tier(tier_gb))


def budget_mib(tier_gb: int) -> int:
    """The footprint a configuration may peak at to fit the tier: floor less the allowance."""
    return floor_mib(tier_gb) - ALLOWANCE_MIB


def _measured(value: Any) -> int | None:
    """A footprint as whole MiB, or None for anything that is not a finite number >= 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if math.isfinite(value) and value >= 0 else None


def verdict(footprint_peak_mib: int | None, tier_gb: int) -> dict:
    """The run's `cap` block (exactly CAP_KEYS) for a footprint peak (MiB, None when the run
    could not measure it) judged against `tier_gb`. Raises TierError for a tier not in TIERS."""
    tier = check_tier(tier_gb)
    budget, peak = budget_mib(tier), _measured(footprint_peak_mib)
    if peak is None:
        judged, headroom = UNMEASURED, None
    else:
        headroom = budget - peak
        judged = WITHIN if headroom >= 0 else OVER
    return {"tier_gb": tier, "floor_mib": floor_mib(tier), "allowance_mib": ALLOWANCE_MIB,
            "budget_mib": budget, "footprint_peak_mib": peak, "headroom_mib": headroom,
            "verdict": judged, "method": METHOD}


def invalid_cap(tier_gb: int) -> dict:
    """The cap block of an invalid run: verdict(None, tier) with the verdict INVALID. Raises
    TierError for a tier not in TIERS."""
    return dict(verdict(None, tier_gb), verdict=INVALID)


def verdict_line(cap: Mapping) -> str:
    """The one line the CLI prints for a run's cap block."""
    head = f"Tier {cap.get('tier_gb')} GB:"
    if cap.get("verdict") == INVALID:
        return f"{head} no verdict: the run is invalid, so it cannot approve a tier"
    peak, budget, headroom = (cap.get(k) for k in ("footprint_peak_mib", "budget_mib",
                                                   "headroom_mib"))
    if not all(isinstance(v, int) for v in (peak, budget, headroom, cap.get("floor_mib"),
                                            cap.get("allowance_mib"))):
        return f"{head} memory not measured: this run cannot approve a tier"
    if cap.get("verdict") == WITHIN:
        return (f"{head} within budget: footprint {peak:,} MiB of {budget:,} MiB (headroom "
                f"{headroom:,} MiB; floor {cap.get('floor_mib'):,} MiB less the "
                f"{cap.get('allowance_mib'):,} MiB desktop allowance)")
    if cap.get("verdict") == OVER:
        return (f"{head} OVER budget: footprint {peak:,} MiB is {-headroom:,} MiB over the "
                f"{budget:,} MiB budget, so this run cannot approve a "
                f"{cap.get('tier_gb')} GB tier")
    return f"{head} memory not measured: this run cannot approve a tier"


def coverage(context_tokens: int) -> dict:
    """How the input window of a `context_tokens` context covers each bench size class:
    {"context_tokens", "window_chars", "window_kb", "classes": {"S"|"M"|"L": {"upper_kb",
    "coverage"}}}. A class is "full" when the window takes its largest input, else "partial"
    (IgorLM's loud PARTIAL truncation above window_kb)."""
    from igorlm import bench_corpus          # the size classes' one definition
    window = context_fit.window_chars(context_tokens)
    classes = {}
    for name in bench_corpus.SIZE_CLASSES:
        upper = bench_corpus.SIZE_BOUNDS[name][1]
        classes[name] = {"upper_kb": upper // KIB,
                         "coverage": FULL if window >= upper else PARTIAL}
    return {"context_tokens": context_tokens, "window_chars": window,
            "window_kb": round(window / KIB), "classes": classes}


def approval(runs: Sequence[Mapping], tier_gb: int, reference: Mapping | None = None,
             installed: Sequence[Mapping] = ()) -> dict:
    """Does a pair of stored bench runs meet the tier's approval bar T1-T6 (FR-9, plan § Q4),
    with each unmet item named. Pure, and it never flips a status: approval stays the user's
    decision. The rules are tier_approval's (they read bench scores and comparisons, a second
    reason to change); this is FR-9's name for them. Raises TierError for a tier not in
    TIERS."""
    from igorlm import tier_approval         # not at import time: it imports this module
    return tier_approval.approval(runs, check_tier(tier_gb), reference, installed)


def _article(gb: int | str) -> str:
    return "an" if str(gb).startswith(("8", "11", "18")) else "a"


def tier_label(tier_gb: int) -> str:
    """The tier's name on every surface ("12 GB tier")."""
    return f"{check_tier(tier_gb)} GB tier"


def card_gb(gpu_class: Any) -> int | None:
    """The GB of a GPU class name ("cuda-16gb" -> 16), or None when it is not one (a
    damaged run file's class may be any JSON value)."""
    m = _CLASS_RE.match(gpu_class) if isinstance(gpu_class, str) else None
    return int(m.group(1)) if m else None


def caveat(tier_gb: int, measured_on_class: str | None) -> str | None:
    """The measured-on line for a tier measured on a card of `measured_on_class` (e.g.
    "cuda-16gb"; None or unparsable: "a larger card"), or None when that card IS of the tier
    (or smaller): a real-card record needs no caveat."""
    tier = check_tier(tier_gb)
    gb = card_gb(measured_on_class)
    card = f"{_article(gb)} {gb} GB card" if gb is not None else "a larger card"
    if gb is not None and gb <= tier:
        return None
    t = f"{tier} GB"
    return (f"Measured on {card} held to {_article(tier)} {t} budget. Quality and memory carry "
            f"to any {t} card; speed is a best case — a real {t} card is usually "
            f"slower.")
