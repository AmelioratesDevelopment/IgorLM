"""
LM Studio's error bodies that say the routed model cannot be reached: the ONE rule, shared by
the balancer (its cooldown and fallback, feature_lmstudio_multi_engine FR-11) and the daemon's
healer (feature_lmstudio_model_catalog Task 3.4: a catalog autoload identifier that is not
loaded answers model_not_found, and that starts the healer). Moved here from balancer.py,
which imports it unchanged: importing the balancer loads its tables and exits on a missing
backends.toml, so the daemon must not import the balancer itself. Stdlib only.
"""
from __future__ import annotations

import json
import re

_MODEL_NOT_FOUND_RE = re.compile(r'"code"\s*:\s*"model_not_found"')
# LM Studio's 400 when the LM Link connection to the peer drops mid-session (live
# 2026-10-15: `{"error":"LM Link connection entered error state peer_keepalive_timeout"}`).
# The peer stays up and the link recovers on its own, but for now the engine is unreachable.
_LM_LINK_DOWN_RE = re.compile(r'"error"\s*:\s*"LM Link connection entered error state')


def model_unavailable(body: str | None) -> bool:
    """True when an upstream error body says the routed model cannot be reached: LM Studio's
    400 `"code": "model_not_found"` (IT-08, 2026-10-14: "Invalid model identifier ...", the
    answer for an LM Link id whose machine is gone), or an LM Link connection error state
    (the peer's link timed out). An overflow 400 or any other error is False. Reads JSON,
    or the code's key and value in a body cut short."""
    if _LM_LINK_DOWN_RE.search(body or ""):
        return True
    try:
        err = json.loads(body).get("error")
        return isinstance(err, dict) and err.get("code") == "model_not_found"
    except (ValueError, AttributeError):
        return bool(_MODEL_NOT_FOUND_RE.search(body or ""))
