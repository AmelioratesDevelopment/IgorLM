"""Dock assignment for outgoing pallets."""
from .config import OVERFLOW_DOCK
from .stock import reserve_slot


def pick_dock(zone, docks, slots):
    """The first free dock serving `zone`, reserved; the overflow dock when all are full."""
    for dock in docks.get(zone, []):
        if not slots.get(dock):
            reserve_slot(dock, 1, slots)
            return dock
    return OVERFLOW_DOCK
