# Search for details · AI2SEE Stage 2

[Before and after](comparison.jpg) · [All 13 answers](answers.json) · [Results and limitations](STAGE2.md) · [Representation audit](reliability.json)

The frozen search missed the backpack on a bench and selected the locker hallway. Combining full scenes and local regions recovered the backpack. Action timing needed a second step. The [review](STAGE2.md) covers every selected moment, including uncertain details and the additional indexing cost.

## Robustness beyond the supplied wording

[Wording evaluation](WORDING.md) covers the improvement from 17/26 to 26/26 development paraphrases, 13 additional phrasings on the same footage, and an original 6/8 on separate public videos. After tuning on both misses, the same eight probes reached 8/8. These are visual checks by the coding agent.

## Run locally

Use Python 3.13 and a fresh environment. Set S1 and S2 to the two extracted folders. Keep the supplied files and generated indexes local. The pinned [OpenAI ViT-B/32 weights](https://huggingface.co/timm/vit_base_patch32_clip_224.openai/tree/a6f597a30f7b82c51704746581f9a4e41421e878) download on first use through [OpenCLIP](https://github.com/mlfoundations/open_clip).

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
S1=/path/to/AI2SEE_Stage_1
S2=/path/to/AI2SEE_Stage_2
mkdir videos
cp "$S1"/videos/*.mp4 "$S2"/videos/*.mp4 videos/
python -c 'import json,sys; print(json.dumps([q for f in sys.argv[1:] for q in json.load(open(f))]))' "$S1/queries.json" "$S2/queries.json" > queries.json
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
AI2SEE_DATA=. python -m unittest -v
```

The index samples the first presentation timestamp at or after each half-second boundary. This limits encoding cost but may skip brief events. Use unique MP4 stems and a fresh index directory. Search runs without the source videos. It writes contact.jpg and reliability.json beside the answers. FOUND returns the highest-ranked candidate even if the evidence is absent. See [scoring and costs](STAGE2.md).

## Replay the frozen comparison

Use a checkout with full history. The optional --baseline switch is literal CLIP and differs from the submitted Stage 1 pipeline. These commands replay the actual submitted code on the expanded collection.

```sh
git show 74ff45bb7d9c05d847cb58922e1c09a34d22c08e:main.py > frozen.py
python frozen.py index --videos videos --out frozen_index
python frozen.py search --index frozen_index --queries queries.json --out before/answers.json
python compare.py before . comparison.jpg
```

[Stage 1 snapshot and its original experiments](https://github.com/NeerajSreeMailee/dependable-semantic-video-retrieval/tree/74ff45bb7d9c05d847cb58922e1c09a34d22c08e) remain reproducible at the submitted commit. EVALUATION.md and the paraphrase scripts describe that historical run.

## Attribution

MEVA, Kitware Inc. and IARPA, CC BY 4.0. AI2SEE prepared the excerpts. Selected frames were resized, labeled and paired for review. No endorsement implied. See [V1 and V2 credits](CREDIT.txt) and [V3 and V4 credits](CREDIT_STAGE2.txt).
