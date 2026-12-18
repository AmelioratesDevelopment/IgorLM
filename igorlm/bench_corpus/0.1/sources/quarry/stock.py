"""Stock levels: reservations, releases and the restock rule."""
from .config import MAX_PALLET_KG, SAFETY_FACTOR


class SlotTaken(Exception):
    """The bin slot is already reserved."""


def restock_threshold(level, floor):
    """How low stock may fall before a reorder is placed; never negative."""
    return max(level - floor * SAFETY_FACTOR, 0)


def reserve_slot(bin_id, qty, slots):
    """Reserve `qty` units in `bin_id`; raise SlotTaken when it is held."""
    if slots.get(bin_id):
        raise SlotTaken(bin_id)
    slots[bin_id] = qty
    return slots


def release_slot(bin_id, slots):
    """Free the slot; releasing a free slot is a no-op."""
    slots.pop(bin_id, None)
    return slots


def pallet_fits(weight_kg):
    """True when a pallet is within the floor's weight limit."""
    return weight_kg <= MAX_PALLET_KG
