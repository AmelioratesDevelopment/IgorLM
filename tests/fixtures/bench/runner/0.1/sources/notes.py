"""Inventory notes for the bench runner fixture."""

RETRY_LIMIT = 7


def restock_threshold(daily_use, lead_days):
    """The stock level that triggers a reorder."""
    return daily_use * lead_days + RETRY_LIMIT
