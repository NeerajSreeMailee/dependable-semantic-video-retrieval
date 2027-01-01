"""Replay paired Stage 2 rankings. No judgments enter search."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import main as m


def read_index(path):
    meta = json.loads((path / "metadata.json").read_text())
    features = np.load(path / "features.npy")
    if meta["revision"] != m.REV or features.shape[1] != 10:
        raise ValueError("Expected the Stage 2 model and ten views")
    return meta["rows"], features


@m.torch.inference_mode()
def run(args):
    rows, features = read_index(args.index)
    questions = json.loads(args.queries.read_text())
    if args.extra:
        more, vectors = read_index(args.extra)
        if {r[0] for r in rows} & {r[0] for r in more}:
            raise ValueError("Duplicate clip IDs across indexes")
        rows += more
        features = np.concatenate((features, vectors))
    else:
        for i, text in enumerate(Path("paraphrases.txt").read_text().splitlines()):
            questions.append(dict(id=f"Q{i//2+1:02}{'ab'[i%2]}", text=text))
    model, _ = m.load()
    tokenize = m.open_clip.get_tokenizer(m.MODEL)

    def rank(text):
        vector = model.encode_text(tokenize([text]).to(m.DEVICE), normalize=True)
        return features @ vector[0].cpu().numpy()

    rounded = features.astype(np.float16).astype(np.float32)

    def compact_rank(text):
        vector = model.encode_text(tokenize([text]).to(m.DEVICE), normalize=True)
        return rounded @ vector[0].cpu().numpy()

    rank("a photo")
    times = []
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "full", "two", "fusion", "final", "agree", "method", "half_precision"])
        for q in questions:
            text = q["text"]
            start = perf_counter()
            scores = m.score_query(text, rows, rank)
            final, method = m.select_moment(text, rows, features, scores, rank)
            times.append(1000*(perf_counter()-start))
            full, center = scores[:, :2].T
            region = scores[:, 2:].max(1)
            two, fusion = full, full
            if not m.temporal_parts(text)[1]:
                two = (.35*full + .25*center)/.60
                fusion = .35*full + .25*center + .40*region
            agree = len({rows[v.argmax()][0] for v in (full, center, region)}) == 1
            def moment(v):
                clip, t = rows[v.argmax()]
                return f"{clip}@{t:g}"
            compact_scores = m.score_query(text, rows, compact_rank)
            compact, _ = m.select_moment(text, rows, rounded, compact_scores, compact_rank)
            writer.writerow([q["id"], *map(moment, (full, two, fusion, final)), agree, method, moment(compact)])
    print("median ms", np.median(times), "vector bytes", features.nbytes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["index", "queries", "output", "extra"]:
        parser.add_argument("--"+name, type=Path, required=name!="extra")
    run(parser.parse_args())
