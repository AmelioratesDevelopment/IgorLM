"""Prices and discounts."""
from .config import BULK_DISCOUNT_MIN_UNITS, BULK_DISCOUNT_PCT


def line_price(units, unit_price):
    """The undiscounted price of one order line."""
    return units * unit_price


def apply_bulk_discount(units, unit_price):
    """The line price, discounted when the order is large enough."""
    price = line_price(units, unit_price)
    if units >= BULK_DISCOUNT_MIN_UNITS:
        price = price * (100 - BULK_DISCOUNT_PCT) / 100
    return round(price, 2)
