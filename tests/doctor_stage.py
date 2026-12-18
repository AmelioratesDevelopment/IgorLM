#!/usr/bin/env python3
"""Hermetic staging for suites that import igorlm/server.py to render doctor (not a suite).

`stage_server()` points every external dependency server.py reads at import at something
absent, the way tests/test_gpu_priority.py does: IGORLM_LMS and IGORLM_NVIDIA_SMI name
missing binaries; IGORLM_LMSTUDIO, IGORLM_VISION_PORT and IGORLM_DAEMON_PORT name closed
127.0.0.1 ports; IGORLM_LMSTUDIO_HOME is an empty temp dir, so no LM Studio install is found
and nothing can be launched. That is configuration, not a test double. HOME, the engine config
and the models file come from tests/balancer_stage.stage(), called first by the suite.
"""
import os
import tempfile

import balancer_stage as st

_ENV_DROPPED = ("IGORLM_CHAT_MODEL", "IGORLM_CHAT_VRAM_HEADROOM_MB",
                "IGORLM_LMS_WAKE_GATE", "IGORLM_LMSTUDIO_AUTOSTART", "XDG_STATE_HOME")


def _port(url):
    return url.rsplit(":", 1)[1]


def stage_server(balancer_url=None):
    """Set server.py's env knobs before it is imported. `balancer_url` (a base URL, no /v1)
    is the balancer doctor reads; default a closed port."""
    nowhere = os.path.join(tempfile.mkdtemp(prefix="igorlm-doctor-nowhere-"), "absent")
    os.environ.update({
        "IGORLM_LMS": os.path.join(nowhere, "lms"),
        "IGORLM_NVIDIA_SMI": os.path.join(nowhere, "nvidia-smi"),
        "IGORLM_LMSTUDIO": st.closed_url() + "/v1",
        "IGORLM_BALANCER": (balancer_url or st.closed_url()) + "/v1",
        "IGORLM_VISION_PORT": _port(st.closed_url()),
        "IGORLM_DAEMON_PORT": _port(st.closed_url()),   # doctor's bind probe: never :1236
        "IGORLM_LMSTUDIO_HOME": tempfile.mkdtemp(prefix="igorlm-doctor-lms-home-"),
    })
    for key in _ENV_DROPPED:
        os.environ.pop(key, None)
