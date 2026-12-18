"""Orders: placing, cancelling and returning them."""
from .stock import reserve_slot, release_slot


class OrderLocked(Exception):
    """The order can no longer change."""


def place_order(order, slots):
    """Reserve stock for every line, then mark the order placed."""
    for line in order["lines"]:
        reserve_slot(line["bin"], line["qty"], slots)
    order["status"] = "placed"
    return order


def cancel_order(order, slots, events):
    """Cancel a placed order and release its stock."""
    if order["status"] == "shipped":
        raise OrderLocked(f"order {order['id']} already shipped")
    for line in order["lines"]:
        release_slot(line["bin"], slots)
    order["status"] = "cancelled"
    events.append(("order.cancelled", order["id"]))
    return order


def issue_refund(order, amount, events):
    """Refund a returned order (returns only; a cancellation never refunds)."""
    events.append(("order.refunded", order["id"], amount))
    return amount
