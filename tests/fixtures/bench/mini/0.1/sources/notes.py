"""A tiny synthetic module for the bench corpus fixture."""

RETRY_LIMIT = 7


def restock_threshold(level, floor=2):
    """How low the stock may fall before a reorder."""
    return max(level - floor, 0)
