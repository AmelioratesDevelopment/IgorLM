"""List the HTTP requests slower than a threshold, with nearest-rank p50/p90."""
import math
import sys


def percentile(values, p):
    return values[max(0, math.ceil(p / 100 * len(values)) - 1)] if values else None


def main(path, threshold_ms=500):
    calls = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split(" ")
            if parts[2] == "http":
                calls.append((int(parts[-1][:-2]), f"{parts[3]} {parts[4]}", line.rstrip("\n")))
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
