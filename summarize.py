"""Join saved rankings to visual judgments only when the reviewed moments match."""
import csv
import json
from pathlib import Path
from statistics import median
import sys


def predictions(folder):
    read = lambda f: json.loads((folder / f).read_text())
    for a, b in zip(read("answers.json"), read("reliability.json"), strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Mismatched query order")
        yield [a["id"], a["video_id"], str(a["time_s"]), b["crop_video"],
               str(b["crop_time_s"]), str(b["view_cosine"])]


def summarize(folder):
    with Path("review.csv").open() as f:
        labels = {tuple(r[:5]): r[6:] for r in list(csv.reader(f))[1:]}
    rows = list(predictions(folder))
    if not rows:
        raise ValueError("Empty run")
    results = [labels.get(tuple(r[:5])) for r in rows]
    deltas = [abs(float(r[2])-float(r[4])) for r in rows if r[1] == r[3]]
    print(folder, "queries", len(rows), "same clip", len(deltas),
          "exact moment", deltas.count(0), "median shift (same clip)",
          median(deltas) if deltas else None)
    if all(results):
        print("full supported", sum(r[0] == "yes" for r in results),
              "crop supported", sum(r[1] == "yes" for r in results),
              "both supported", results.count(["yes", "yes"]))
    else:
        print("Unreviewed selections. Inspect new frames before reporting support.")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        summarize(Path(arg))
