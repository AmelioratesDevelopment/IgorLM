"""A candidate catalog entry for tests (feature_model_profiles Phase 1).

The shipped catalog has no candidate any more, since the vision entry is approved. Tests of the
candidate rules (an unpinned field emits no flag, the catalog-candidates Setting hides them)
rebuild one from an approved entry with demote(). Stdlib only: test_catalog.py runs on the
system python3.
"""
import copy

CANDIDATE_ID = "vision-candidate-fixture"
_UNPINNED_LOAD = ("parallel", "gpu", "flash_attention", "kv_cache", "offload_kv_cache_to_gpu")


def demote(entry: dict, entry_id: str = CANDIDATE_ID) -> dict:
    """A copy of `entry` as a candidate with no pass record and every pin a pass record would
    back left null (LM Studio's default), under `entry_id`. The input is not changed."""
    cand = copy.deepcopy(entry)
    cand.update(id=entry_id, status="candidate", tested=[])
    cand["load"].update(dict.fromkeys(_UNPINNED_LOAD))
    cand["runtime"]["min_version"] = None
    cand["requires"] = {"accelerator": None, "min_vram_mib": None, "min_free_disk_mib": None}
    return cand
