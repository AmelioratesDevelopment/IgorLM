"""A shopping cart."""
from .tax import tax_for


def _fmt(cents):
    return f"{cents / 100:.2f}"


class Cart:
    def __init__(self, region):
        self.region = region
        self.items = {}

    def add_item(self, sku, qty, price_cents):
        held = self.items.get(sku, (0, price_cents))[0]
        self.items[sku] = (held + qty, price_cents)

    def total_cents(self):
        net = sum(q * p for q, p in self.items.values())
        return net + tax_for(self.region, net)

    def receipt(self):
        lines = [f"{sku} x{q} {_fmt(p)}" for sku, (q, p) in sorted(self.items.items())]
        lines.append(f"total {_fmt(self.total_cents())}")
        return "\n".join(lines)
