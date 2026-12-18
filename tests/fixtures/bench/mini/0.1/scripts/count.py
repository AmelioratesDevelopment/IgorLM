"""Print a small inventory tally (stdlib only, no network)."""
ITEMS = {"bolts": 4, "nuts": 9, "washers": 2}

for name, qty in sorted(ITEMS.items()):
    print(f"{name}: {qty}")
print(f"items: {len(ITEMS)}")
