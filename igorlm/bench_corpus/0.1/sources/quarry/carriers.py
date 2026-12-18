"""Carrier selection for outgoing shipments."""
import logging

from .config import CARRIER_TIMEOUT_S

log = logging.getLogger("quarry.carriers")


def select_carrier(carriers, weight_kg):
    """The carrier with the lowest cost per kg for this weight; ties go to the name first
    in alphabetical order."""
    usable = [c for c in carriers if c["max_kg"] >= weight_kg]
    return min(usable, key=lambda c: (c["cost_per_kg"], c["name"]), default=None)


def quote(carrier, weight_kg, client):
    """Ask a carrier for a live quote, giving up after CARRIER_TIMEOUT_S."""
    try:
        return client.quote(carrier["name"], weight_kg, timeout=CARRIER_TIMEOUT_S)
    except TimeoutError:
        log.error("quote from %s timed out", carrier["name"])
        return None
