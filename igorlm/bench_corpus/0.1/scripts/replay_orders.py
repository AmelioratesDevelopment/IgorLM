"""Replay an orders file; a negative quantity stops the replay with a ValueError."""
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
