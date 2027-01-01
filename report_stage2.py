"""Aggregate only the stored reviewed moments. Reject changed rankings."""
import csv
import sys
from pathlib import Path


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


labels = read("judgments.csv")
runs = read("paired.csv") + read("external_results.csv")
if len(sys.argv) > 1:
    rerun = [r for path in sys.argv[1:] for r in read(path)]
    if rerun != runs:
        raise SystemExit("Rankings changed. Review the new moments before scoring.")
assert [x["id"] for x in labels] == [x["id"] for x in runs]
for name, start, end in [("original", 0, 13), ("reworded", 13, 39), ("additional", 39, 47)]:
    pairs = list(zip(runs[start:end], labels[start:end]))
    print(name, len(pairs), {m: sum(int(y[m]) for _, y in pairs)
                            for m in ("full", "two", "fusion", "final")})
    for agreement in ("True", "False"):
        group = [int(y["final"]) for x, y in pairs if x["agree"] == agreement]
        print("agreement", agreement, "supported", sum(group), "of", len(group))
    print("unchanged after rounding", sum(x["final"] == x["half_precision"] for x, _ in pairs))
