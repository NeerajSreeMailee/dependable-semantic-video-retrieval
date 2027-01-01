import argparse
from functools import lru_cache
from rejection import assess, bare_object
import json
import re
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import open_clip
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

REV = "a6f597a30f7b82c51704746581f9a4e41421e878"
MODEL = "ViT-B-32-quickgelu"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def synchronize():
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elif DEVICE == "mps":
        torch.mps.synchronize()


def load():
    weights = hf_hub_download("timm/vit_base_patch32_clip_224.openai",
                              "open_clip_model.safetensors", revision=REV)
    model, _, transform = open_clip.create_model_and_transforms(
        MODEL, pretrained=weights, device=DEVICE)
    return model.eval(), transform


def samples(path):
    cap = cv2.VideoCapture(str(path))
    previous = -1
    target = 0
    try:
        while cap.grab():
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not np.isfinite(ts) or ts <= previous:
                raise ValueError(f"Invalid presentation timestamps in {path}")
            previous = ts
            if ts + 1e-7 < target:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode {path} at {ts}")
            yield ts, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            target = (int((ts + 1e-7) * 2) + 1) / 2
        if previous < 0:
            raise ValueError(f"No frames in {path}")
    finally:
        cap.release()


def regions(im):
    """Overlapping squares in row-major order, including all four edges."""
    w, h = im.size
    side = round(min(w, h) * .62)
    for y in np.linspace(0, h-side, 2).round().astype(int):
        for x in np.linspace(0, w-side, 4).round().astype(int):
            yield im.crop((x, y, x+side, y+side))


@torch.inference_mode()
def index(videos, out):
    synchronize()
    start = perf_counter()
    model, transform = load()
    out.mkdir(parents=True, exist_ok=True)
    rows, batches, pending, counts = [], [], [], {}

    def flush():
        x = torch.stack(pending).to(DEVICE)
        batches.append(model.encode_image(x, normalize=True).cpu().numpy())
        pending.clear()

    for path in sorted(videos.iterdir()):
        if path.suffix.lower() != ".mp4":
            continue
        counts[path.stem] = 0
        for ts, im in samples(path):
            counts[path.stem] += 1
            tiles = list(regions(im))
            im.thumbnail((480, 320))
            im.save(out / f"{len(rows)}.jpg", quality=90)
            rows.append((path.stem, ts))
            pending.extend([transform(im.resize((224, 224), Image.Resampling.BICUBIC)),
                            transform(im)])
            pending.extend(transform(tile) for tile in tiles)
            if len(pending) >= 30:
                flush()
    if not rows:
        raise ValueError("No MP4 frames found")
    if pending:
        flush()
    np.save(out / "features.npy", np.concatenate(batches).reshape(len(rows), 10, -1))
    (out / "metadata.json").write_text(json.dumps(dict(rows=rows, revision=REV)))
    synchronize()
    stats = dict(device=DEVICE, frames=counts, seconds=perf_counter()-start,
                 bytes=sum(p.stat().st_size for p in out.iterdir()))
    print(json.dumps(stats))
    return stats


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def temporal_parts(text):
    """Return the requested action and objects that should have left the scene."""
    gone = r"(?:(?:are|is) (?:gone|no longer visible)|(?:have |has )?(?:left|passed|disappeared)(?: the scene| the frame| by)?)"
    original = text
    text = " ".join(text.split()).rstrip(".!?")
    departed = re.fullmatch(r"(.+?) with (?:both )?(.+?) (?:already )?out of sight", text, re.I)
    if departed:
        return departed[1].rstrip(","), re.split(r" and ", departed[2], flags=re.I)
    absent = (r"(?:when|once|after) neither (.+? nor .+?) "
              r"(?:remains?(?: in view| in the scene)?|(?:is|are) (?:visible|present))")
    leading = re.fullmatch(absent + r",? (.+)", text, re.I)
    trailing = re.fullmatch(r"(.+?) " + absent, text, re.I)
    if leading or trailing:
        objects, action = leading.groups() if leading else trailing.groups()[::-1]
        return action.rstrip(","), re.split(r" nor ", objects, flags=re.I)
    prefix = re.fullmatch(r"(?:after|once) (.+?) " + gone + r",? (.+)", text, re.I)
    suffix = re.fullmatch(r"(.+?) (?:after|once) (.+?) " + gone, text, re.I)
    if prefix:
        objects, action = prefix.groups()
    elif suffix:
        action, objects = suffix.groups()
    else:
        return original, []
    return action.rstrip(","), re.split(r" and ", objects, flags=re.I)


def count_pair(text):
    """Contrast an explicit small count with one fewer of the same noun."""
    words = ["zero", "one", "two", "three", "four", "five", "six"]
    match = re.search(r"\b(two|three|four|five|six|[2-6])\s+(?:[a-z-]+\s+){0,3}?([a-z-]+s)\b", text.lower())
    if not match:
        return None
    count, noun = match.groups()
    n = int(count) if count.isdigit() else words.index(count)
    lower = noun.removesuffix("s") if n == 2 else noun
    return f"{words[n]} {noun}", f"{words[n-1]} {lower}"


def score_query(text, rows, rank, baseline=False):
    if baseline:
        return rank(text)
    action, objects = temporal_parts(text)
    raw = rank((bare_object(action) if not objects else None) or action)
    if not objects:
        # Blend a short scene or pose cue with the complete description.
        pair = count_pair(text)
        if pair:
            return raw + (rank(pair[0]) - rank(pair[1]))
        room = re.search(r"\b(classroom|bedroom|bathroom|boardroom|showroom|storeroom|workroom|kitchen|office|library|warehouse)\s+(?:window|door|wall|corner|floor|ceiling)s?\b", text, re.I)
        if room:
            place = room[1].lower()
            article = "an" if place[0] in "aeiou" else "a"
            return .35*raw + .65*rank(f"{article} {place}")
        cue = None
        if re.search(r"\bwaiting (?:hall|room|area)\b|\bseating area\b.*\bwaiting\b", text, re.I):
            cue = "a waiting room with seats"
        elif re.search(r"\b(?:bent|bend(?:s|ing)?|stoop(?:s|ing)?) over\b", text, re.I):
            target = re.split(r"\bover\b", text, flags=re.I)[-1].strip(" .!?")
            target = re.sub(r"\bground\b", "floor", target, flags=re.I)
            target = re.sub(r"\ba floor (\w+)", r"a \1 on the floor", target, flags=re.I)
            cue = "a person bending over " + target
        elif re.search(r"\b(?:stand(?:ing|s)|stationary)\b", text, re.I) and re.search(r"\bleft of\b|\bright of\b|farther (?:left|right)", text, re.I):
            color = re.search(r"\b(red|blue|green|white|black|yellow|orange|purple|pink)\b", text, re.I)
            if color:
                cue = f"a person in {color[1].lower()} standing still"
        return raw if cue is None else .45*raw + .55*rank(cue)
    scores = raw.copy()
    groups = {}
    for i, (clip, _) in enumerate(rows):
        groups.setdefault(clip, []).append(i)
    for obj in objects:
        evidence = rank(obj)
        for ids in groups.values():
            for view in range(scores.shape[1]):
                values = evidence[ids, view]
                peak = int(values.argmax())
                scores[ids[:peak+1], view] = -np.inf
                scores[ids, view] += values[peak] - 0.5 * values
    # A missing candidate in one view must not alter the other view's ranking.
    empty = ~np.isfinite(scores).any(axis=0)
    scores[:, empty] = raw[:, empty]
    return scores


def select_moment(text, rows, features, scores, rank, baseline=False):
    """Keep temporal masks intact and separate localization from action timing."""
    if baseline or scores.shape[1] == 2 or temporal_parts(text)[1]:
        return scores[:, 0], "full"
    local = scores[:, 2:]
    frame, tile = np.unravel_index(local.argmax(), local.shape)
    tile += 2
    reach = re.search(r"\b(?:reach(?:es|ing)?|(?:extend|stretch)(?:s|ing|es)? (?:an? |their )?(?:arm|hand))\b", text, re.I)
    action = re.search(r"\b(?:bend(?:s|ing)?|lean(?:s|ing)?|(?:get(?:s|ting)?|stand(?:s|ing)?) up|ris(?:e|es|ing))\b", text, re.I)
    bend = re.search(r"\b(?:bent|stoop(?:s|ing)?) over\b", text, re.I)
    rise = re.search(r"\b(?:(?:get(?:s|ting)?|stand(?:s|ing)?) up|ris(?:e|es|ing)|leav(?:ing|es) (?:a )?seated position)\b", text, re.I)
    if not (reach or action or bend or rise):
        return .35*scores[:, 0] + .25*scores[:, 1] + .40*local.max(1), "fusion"

    # First locate the strongest interaction region in the whole collection.
    ids = np.array([i for i, row in enumerate(rows) if row[0] == rows[frame][0]])
    result = np.full(len(rows), -np.inf)
    if rise and len(ids) >= 3:
        # Compare posture margins over one second within the selected clip.
        context = " behind a table" if re.search(r"\btable\b", text, re.I) else ""
        standing = rank("a person standing up" + context)
        seated = rank("a person sitting" + (" at a table" if context else " on a chair"))
        margin = (standing - seated)[ids, 2:]
        result[ids[2:]] = (margin[2:] - margin[:-2]).max(1)
        return result, "posture transition"
    if re.search(r"\b(?:bent|bend(?:s|ing)?|stoop(?:s|ing)?) over\b", text, re.I):
        result[ids] = scores[ids, tile]
        return result, "localized bend"
    if reach and re.search(r"\b(?:exchange|handoff|handing|passing)\b", text, re.I):
        # A handoff can span adjacent tiles. Preserve the full query for both.
        result[ids] = np.sort(local[ids], axis=1)[:, -2:].mean(1)
        return result, "two-region interaction"
    if reach:
        pose = rank("a person leaning over and reaching for an object")
        result[ids] = pose[ids, tile]
        return result, "reach pose"
    vectors = features[ids, tile]
    change = 1 - vectors @ vectors.mean(0)
    result[ids] = scores[ids, tile] + .35*change
    return result, "regional change"


def ordered_parts(text):
    """Parse a target and a reference without overriding departure clauses."""
    if temporal_parts(text)[1]:
        return None
    phrase = text.strip().rstrip(".!?")
    leading = re.fullmatch(r"(after|before) (.+?),\s*(.+)", phrase, re.I)
    if leading:
        relation, reference, target = leading.groups()
    else:
        trailing = re.fullmatch(r"(.+?),?\s+(after|before)\s+(.+)", phrase, re.I)
        if not trailing:
            return None
        target, relation, reference = trailing.groups()
    return target.rstrip(","), relation.lower(), reference


def fuse(scores):
    if scores.shape[1] == 2:
        return scores[:, 0]
    return .35*scores[:, 0] + .25*scores[:, 1] + .40*scores[:, 2:].max(1)


def ordered_rank(rows, target, reference, relation):
    """Maximize target evidence strictly on the requested side of a clip-local peak."""
    result = np.full(len(rows), -np.inf)
    groups = {}
    for i, (clip, _) in enumerate(rows):
        groups.setdefault(clip, []).append(i)
    for ids in groups.values():
        anchor = ids[reference[ids].argmax()]
        for i in ids:
            delta = rows[i][1] - rows[anchor][1]
            if (delta > 0 if relation == "after" else delta < 0):
                result[i] = target[i]
    return result


@torch.inference_mode()
def search(index, queries, out, baseline=False, cache_size=512, passes=0, launched=None):
    meta = json.loads((index / "metadata.json").read_text())
    if meta["revision"] != REV:
        raise ValueError("Rebuild the index with the current weights")
    rows = meta["rows"]
    features = np.load(index / "features.npy")
    questions = json.loads(queries.read_text())
    model, _ = load()
    tokenize = open_clip.get_tokenizer(MODEL)

    @lru_cache(maxsize=cache_size)
    def encode(text):
        vector = model.encode_text(tokenize([text]).to(DEVICE), normalize=True)
        return vector[0].cpu().numpy()

    def rank(text):
        return features @ encode(text)

    def run_pass():
        answers, audit, timings = [], [], []
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet = Image.new("RGB", (480, 350 * max(1, len(questions))), "#172233")
        draw = ImageDraw.Draw(sheet)
        for i, q in enumerate(questions):
            synchronize()
            start = perf_counter()
            parts = None if baseline else ordered_parts(q["text"])
            text = parts[0] if parts else q["text"]
            scores = score_query(text, rows, rank, baseline)
            if parts:
                _, relation, reference = parts
                anchors = fuse(rank(reference))
                ranking = ordered_rank(rows, fuse(scores), anchors, relation)
                method = "ordered " + relation
            else:
                ranking, method = select_moment(text, rows, features, scores, rank, baseline)
            winner = int(ranking.argmax())
            full, crop = scores[:, :2].argmax(axis=0)
            region = int(scores[:, 2:].max(1).argmax()) if scores.shape[1] > 2 else None
            evidence = ({"reasons": []} if baseline else
                        assess(temporal_parts(text)[0], rows, winner, rank, index / f"{winner}.jpg"))
            rejected = bool(evidence["reasons"])
            if not np.isfinite(ranking[winner]):
                evidence["reasons"].append("no ordered pair")
                rejected = True
            clip, ts = rows[winner]
            if parts:
                ids = [j for j, row in enumerate(rows) if row[0] == clip]
                evidence["reference"] = rows[ids[anchors[ids].argmax()]]
            if rejected:
                answers.append(dict(id=q["id"], status="NOT_FOUND"))
            else:
                answers.append(dict(id=q["id"], status="FOUND", video_id=clip,
                                    time_s=ts, score=round(float(ranking[winner]), 6)))
            audit.append(dict(id=q["id"], crop_video=rows[crop][0], crop_time_s=rows[crop][1],
                              same_clip=clip == rows[crop][0],
                              view_cosine=round(float(features[winner, 0] @ features[winner, 1]), 5)))
            if region is not None:
                audit[-1].update(method=method, full=rows[full], regional=rows[region],
                                 regional_tile=int(scores[region, 2:].argmax()),
                                 views_agree=bool(rows[full][0] == rows[crop][0] == rows[region][0]))
            audit[-1].update(candidate=rows[winner], evidence=evidence)
            with Image.open(index / f"{winner}.jpg") as im:
                sheet.paste(im, ((480-im.width)//2, i*350+30+(320-im.height)//2))
            draw.text((10, i*350+5), f"{q['id']}    {clip}    {ts:.3f} s" +
                      ("   REJECTED CANDIDATE" if rejected else ""), font_size=18)
            synchronize()
            timings.append(1000 * (perf_counter() - start))
        return answers, audit, sheet, timings

    synchronize()
    ready = perf_counter()
    answers, audit, sheet, first = run_pass()
    warm = []
    for _ in range(passes):
        repeated, diagnostic, _, timings = run_pass()
        if repeated != answers or diagnostic != audit:
            raise RuntimeError("Non-reproducible search pass")
        warm.append(timings)
    save_json(out, answers)
    save_json(out.with_name("reliability.json"), audit)
    sheet.save(out.with_name("contact.jpg"), quality=94)
    if passes:
        return dict(device=DEVICE, startup_s=ready-launched, first_pass_ms=first,
                    warm_ms=warm, median_ms=float(np.median(warm)),
                    p95_ms=float(np.percentile(warm, 95)), cache=encode.cache_info()._asdict())
    print(DEVICE, "query ms", first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    for func, names in [(index, ["videos", "out"]), (search, ["index", "queries", "out"])]:
        command = commands.add_parser(func.__name__)
        command.set_defaults(func=func)
        if func is search:
            command.add_argument("--baseline", action="store_true")
        for name in names:
            command.add_argument("--" + name, type=Path, required=True)
    args = vars(parser.parse_args())
    args.pop("func")(**args)
