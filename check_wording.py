"""Run the current search on wording probes, without using review data."""
import argparse
import csv
import json
from pathlib import Path

from main import search


def run(index, output):
    output.mkdir(parents=True, exist_ok=True)
    questions = []
    for i, text in enumerate(Path("paraphrases.txt").read_text().splitlines()):
        questions.append({"id": f"Q{i//2+1:02}{'ab'[i%2]}", "text": text})
    for i, text in enumerate(Path("fresh.txt").read_text().splitlines(), 1):
        questions.append({"id": f"H{i:02}", "text": text})
    source = output / "queries.json"
    source.write_text(json.dumps(questions))
    search(index, source, output / "answers.json")
    answers = json.loads((output / "answers.json").read_text())
    audit = json.loads((output / "reliability.json").read_text())
    with Path("paired.csv").open() as f:
        prior = {row["id"]: row["final"] for row in csv.DictReader(f)}
    with (output / "wording.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "previous", "revised", "method", "views_agree"])
        for a, b in zip(answers, audit, strict=True):
            writer.writerow([a["id"], prior.get(a["id"], ""),
                             f"{a['video_id']}@{a['time_s']:g}" if a["status"] == "FOUND" else "NOT_FOUND", b["method"], b["views_agree"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.index, args.out)
