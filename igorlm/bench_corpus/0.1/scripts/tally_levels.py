"""Tally a quarry log by level and by component; print every ERROR line first."""
import sys


def main(path):
    levels, errors_by, total = {}, {}, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split(" ")
            total += 1
            levels[parts[1]] = levels.get(parts[1], 0) + 1
            if parts[1] == "ERROR":
                errors_by[parts[2]] = errors_by.get(parts[2], 0) + 1
                print(line.rstrip("\n"))
    print("== totals ==")
    for level in sorted(levels):
        print(f"{level}: {levels[level]}")
    print(f"lines: {total}")
    print("errors by component:")
    for comp, n in sorted(errors_by.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {comp}: {n}")


if __name__ == "__main__":
    main(sys.argv[1])
