"""The post-start health check of the activate transaction (feature_release_updates FR-7, D-A8;
the update sequence's step 9).

Healthy means what `igorlmctl status` already looks at: something listens on the daemon's
port (1236), and the balancer (1235) answers GET /status with 200. `port_probe` builds a probe
that polls both until they answer or the wait runs out. `not_checked` is the probe for an
install whose services this updater does not manage (the manual ServiceOps): the user restarts
IgorLM, so there is nothing to wait for. Stdlib only.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from igorlm.hostos import net as hostnet
from igorlm.release import transport

DAEMON_PORT, BALANCER_PORT = 1236, 1235
WAIT_S, INTERVAL_S = 60.0, 1.0
CONNECT_TIMEOUT_S = 2.0
STATUS_CAP = 1 << 20


@dataclass(frozen=True)
class Health:
    """A probe's answer: ok, and what was seen."""

    ok: bool
    detail: str


Probe = Callable[[], Health]


def _daemon_up(port: int) -> bool:
    return hostnet.port_open(port)


def _balancer_up(port: int) -> bool:
    if not hostnet.port_open(port):         # a closed port: no 2 s refusal on Windows
        return False
    try:
        r = transport.request("GET", f"http://127.0.0.1:{port}/status",
                              timeout=CONNECT_TIMEOUT_S, max_bytes=STATUS_CAP)
    except transport.TransportError:
        return False
    return r.status == 200


def _once(daemon_port: int, balancer_port: int) -> Health:
    missing = []
    if not _daemon_up(daemon_port):
        missing.append(f"daemon port {daemon_port} not listening")
    if not _balancer_up(balancer_port):
        missing.append(f"balancer :{balancer_port}/status not answering 200")
    return Health(not missing, "; ".join(missing) or "daemon and balancer answer")


def port_probe(daemon_port: int = DAEMON_PORT, balancer_port: int = BALANCER_PORT, *,
               wait_s: float = WAIT_S, interval_s: float = INTERVAL_S) -> Probe:
    """A probe polling the daemon port and the balancer's /status until both answer or
    `wait_s` passes; its Health says what was still missing."""
    def probe() -> Health:
        deadline = time.monotonic() + wait_s
        while True:
            h = _once(daemon_port, balancer_port)
            if h.ok or time.monotonic() >= deadline:
                return h if h.ok else Health(False, f"after {wait_s:g} s: {h.detail}")
            time.sleep(interval_s)
    return probe


def not_checked(reason: str) -> Probe:
    """A probe that reports ok without looking, saying why (no managed services)."""
    return lambda: Health(True, f"not checked: {reason}")
