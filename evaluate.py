"""Run from repository root with an assessment index and original queries."""
import json
import sys
from pathlib import Path
from main import save_json, search

if __name__ == "__main__":
    index, source, dest = map(Path, sys.argv[1:])
    dest.mkdir(parents=True, exist_ok=True)
    combined = dest / "questions.json"
    save_json(combined, json.loads(source.read_text()) + json.loads(Path("probes.json").read_text()))
    for method in ["baseline", "default"]:
        search(index, combined, dest / method / "answers.json", baseline=method == "baseline")
