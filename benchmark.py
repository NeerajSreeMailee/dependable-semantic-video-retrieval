"""Measure two fresh search processes over a single shared, freshly built index."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def worker(args):
    import main
    return main.search(args.work / "index", args.queries,
                       args.work / args.mode / "answers.json",
                       cache_size=512 if args.mode == "cached" else 0,
                       passes=3, launched=args.launched)


def benchmark(args):
    args.work.mkdir(parents=True, exist_ok=False)
    python = sys.executable
    build = subprocess.check_output([python, "main.py", "index", "--videos", args.videos,
                                     "--out", args.work / "index"], text=True)
    report = {"build": json.loads(build), "query_ids": [q["id"] for q in json.loads(args.queries.read_text())]}
    for mode in ("uncached", "cached"):
        cmd = [python, __file__, "--mode", mode, "--queries", args.queries,
               "--work", args.work, "--videos", args.videos, "--launched"]
        measured = json.loads(subprocess.check_output(cmd + [str(perf_counter())], text=True))
        assert measured["device"] == report["build"]["device"]
        report[mode] = measured
    for name in ("answers.json", "reliability.json", "contact.jpg"):
        if (args.work / "uncached" / name).read_bytes() != (args.work / "cached" / name).read_bytes():
            raise RuntimeError(f"Cache changed {name}")
    (args.work / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("videos", "queries", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--mode", choices=["uncached", "cached"])
    parser.add_argument("--launched", type=float)
    args = parser.parse_args()
    if args.mode:
        print(json.dumps(worker(args)))
    else:
        benchmark(args)
