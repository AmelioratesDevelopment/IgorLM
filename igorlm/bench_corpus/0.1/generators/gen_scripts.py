"""The corpus scripts run_and_digest tasks execute (scripts/), as text.

They are stdlib-only, read only the corpus file they are given, and never touch the network
(the corpus lint checks every scripts/*.py for a network import). Their tallies use the same
rules as gen_world.tally(), so the planted numbers are the ones they print.
"""

TALLY_LEVELS = '''"""Tally a quarry log by level and by component; print every ERROR line first."""
import sys


def main(path):
    levels, errors_by, total = {}, {}, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\\n").split(" ")
            total += 1
            levels[parts[1]] = levels.get(parts[1], 0) + 1
            if parts[1] == "ERROR":
                errors_by[parts[2]] = errors_by.get(parts[2], 0) + 1
                print(line.rstrip("\\n"))
    print("== totals ==")
    for level in sorted(levels):
        print(f"{level}: {levels[level]}")
    print(f"lines: {total}")
    print("errors by component:")
    for comp, n in sorted(errors_by.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {comp}: {n}")


if __name__ == "__main__":
    main(sys.argv[1])
'''

SLOW_REQUESTS = '''"""List the HTTP requests slower than a threshold, with nearest-rank p50/p90."""
import math
import sys


def percentile(values, p):
    return values[max(0, math.ceil(p / 100 * len(values)) - 1)] if values else None


def main(path, threshold_ms=500):
    calls = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\\n").split(" ")
            if parts[2] == "http":
                calls.append((int(parts[-1][:-2]), f"{parts[3]} {parts[4]}", line.rstrip("\\n")))
    slow = sorted(c for c in calls if c[0] > threshold_ms)
    for ms, _, line in slow:
        print(line)
    values = [c[0] for c in slow]
    print(f"slow requests (over {threshold_ms} ms): {len(slow)}")
    print(f"p50 ms: {percentile(values, 50)}")
    print(f"p90 ms: {percentile(values, 90)}")
    worst = max(calls)
    print(f"slowest: {worst[1]} ({worst[0]} ms)")


if __name__ == "__main__":
    main(sys.argv[1])
'''

CHECK_INVENTORY = '''"""Validate an inventory CSV: a SKU-NNNN id, a B-NNN bin, a non-negative quantity.

Exit 3 when any row fails, 0 when every row is valid.
"""
import csv
import re
import sys


def problems(row):
    out = []
    if not re.fullmatch(r"SKU-\\d{4}", row["sku"]):
        out.append("bad sku")
    if not re.fullmatch(r"B-\\d{3}", row["bin"]):
        out.append(f"bad bin {row['bin']}")
    if int(row["qty"]) < 0:
        out.append(f"negative qty {row['qty']}")
    return out


def main(path):
    rows = failures = 0
    with open(path, newline="", encoding="utf-8") as f:
        for n, row in enumerate(csv.DictReader(f), 2):
            rows += 1
            print(f"row {n}: {row['sku']} {row['bin']} qty {row['qty']}")
            found = problems(row)
            if found:
                failures += 1
                print(f"  FAIL row {n}: {row['sku']}: {', '.join(found)}")
    print(f"rows checked: {rows}, failures: {failures}")
    return 3 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
'''

REPLAY_ORDERS = '''"""Replay an orders file; a negative quantity stops the replay with a ValueError."""
import json
import sys


def replay(order):
    if order["qty"] < 0:
        raise ValueError(f"order {order['id']}: negative quantity {order['qty']}")
    return order["qty"]


def main(path):
    total = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            order = json.loads(line)
            total += replay(order)
            print(f"replayed order {order['id']} ({order['sku']} x{order['qty']}), running "
                  f"total {total}")


if __name__ == "__main__":
    main(sys.argv[1])
'''

SCRIPTS = {"scripts/tally_levels.py": TALLY_LEVELS, "scripts/slow_requests.py": SLOW_REQUESTS,
           "scripts/check_inventory.py": CHECK_INVENTORY,
           "scripts/replay_orders.py": REPLAY_ORDERS}
