"""Validate an inventory CSV: a SKU-NNNN id, a B-NNN bin, a non-negative quantity.

Exit 3 when any row fails, 0 when every row is valid.
"""
import csv
import re
import sys


def problems(row):
    out = []
    if not re.fullmatch(r"SKU-\d{4}", row["sku"]):
        out.append("bad sku")
    if not re.fullmatch(r"B-\d{3}", row["bin"]):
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
