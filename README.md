# Stage 3 · When should search return nothing?

[Calibration, comparison and agent log](STAGE3.md) · [Frozen answers](stage2_baseline.json) · [Current answers](answers.json) · [Paired evidence](comparison.jpg) · [Decision audit](reliability.json)

On 20 supplied questions, four candidates were rejected, 16 were retained and one interaction was retimed. The two original stress failures were corrected. Five of eight additional negative prompts were rejected. The comparison shows discarded candidates explicitly. Original videos stay local.

## Run locally

Use Python 3.13 and a fresh environment. Set S1 and S2 to the two extracted folders. Keep the supplied files and generated indexes local. The pinned [OpenAI ViT-B/32 weights](https://huggingface.co/timm/vit_base_patch32_clip_224.openai/tree/a6f597a30f7b82c51704746581f9a4e41421e878) download on first use through [OpenCLIP](https://github.com/mlfoundations/open_clip).

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
S1=/path/to/AI2SEE_Stage_1
S2=/path/to/AI2SEE_Stage_2
S3=/path/to/AI2SEE_Stage_3
mkdir videos
cp "$S1"/videos/*.mp4 "$S2"/videos/*.mp4 videos/
python -c 'import json,sys; print(json.dumps([q for f in sys.argv[1:] for q in json.load(open(f))]))' "$S1/queries.json" "$S2/queries.json" "$S3/queries.json" > queries.json
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
AI2SEE_DATA=. python -m unittest -v
```

The index samples the first presentation timestamp at or after each half-second boundary. This limits encoding cost but may skip brief events. Use unique MP4 stems and a fresh index directory. Search runs without the source videos. It writes contact.jpg and reliability.json beside the answers. FOUND includes the best accepted moment. NOT_FOUND omits the candidate fields. Run the extra probes with `python main.py search --index index --queries rejection_checks.json --out checks/answers.json`.

Run the [reserved negatives](negative_holdout.json) with `python main.py search --index index --queries negative_holdout.json --out reserved/answers.json`. Compare against [saved decisions](negative_results.json).

## Replay the locked Stage 2 baseline

Use the four-video index and combined questions above. The index format is unchanged. Use the exact previous source rather than the literal CLIP option.

```sh
git show 188d765004a51a5ee0deec4a985806a62ca68e84:main.py > frozen.py
python frozen.py search --index index --queries queries.json --out before/answers.json
python compare.py before . comparison.jpg
```

Earlier research notes describe their respective checkpoints. See [Stage 1](https://github.com/NeerajSreeMailee/dependable-semantic-video-retrieval/tree/74ff45bb7d9c05d847cb58922e1c09a34d22c08e) and [Stage 2](https://github.com/NeerajSreeMailee/dependable-semantic-video-retrieval/tree/188d765004a51a5ee0deec4a985806a62ca68e84).

## Attribution

MEVA, Kitware Inc. and IARPA, CC BY 4.0. AI2SEE prepared the excerpts. Selected frames were resized, labeled and paired for review. No endorsement implied. See [V1 and V2 credits](CREDIT.txt) and [V3 and V4 credits](CREDIT_STAGE2.txt).
