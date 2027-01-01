# Stage 4 · Repeated video search

[Short report and AI log](STAGE4.md) · [24 answers](answers.json) · [Contact sheet](contact.jpg) · [Raw measurements](measurements.json) · [Before and after](comparison.jpg)

## Run locally

Use Python 3.13 with the four supplied MP4s in one directory. The final packet's all_public.json already contains all 24 questions. Substitute your extracted paths below. The first run needs access to the pinned [OpenAI ViT-B/32 weights](https://huggingface.co/timm/vit_base_patch32_clip_224.openai/tree/a6f597a30f7b82c51704746581f9a4e41421e878) through [OpenCLIP](https://github.com/mlfoundations/open_clip).

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
mkdir videos
cp /path/to/AI2SEE_Stage_1/videos/*.mp4 /path/to/AI2SEE_Stage_2/videos/*.mp4 videos/
cp /path/to/AI2SEE_Stage_4/all_public.json queries.json
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
AI2SEE_DATA=. python -m unittest -v
python benchmark.py --videos videos --queries queries.json --work replay
```

Use fresh output directories and unique filename stems. Search accepts any JSON array of id/text pairs and reads the saved index without MP4s. It writes contact.jpg and reliability.json beside the answers. Rejected thumbnails show discarded candidates. The benchmark creates a new work directory with a shared index, uncached and cached outputs and measurements.json. Raw timings vary across runs.

## Replay the previous deployment

The [locked Stage 3 snapshot](https://github.com/NeerajSreeMailee/dependable-semantic-video-retrieval/tree/c1688ae27db232e72f544c80b01792b94b1761b1) used the same index format. Run the following in a checkout with full history. Earlier reports describe their corresponding versions.

```sh
git show c1688ae27db232e72f544c80b01792b94b1761b1:main.py > frozen.py
python frozen.py search --index index --queries queries.json --out previous/answers.json
python compare.py previous . comparison.jpg
```

## Attribution

MEVA, Kitware Inc. and IARPA, CC BY 4.0. AI2SEE prepared the excerpts. Selected frames were resized, labeled and paired for review. No endorsement implied. [V1 and V2 credits](CREDIT.txt) · [V3 and V4 credits](CREDIT_STAGE2.txt)
