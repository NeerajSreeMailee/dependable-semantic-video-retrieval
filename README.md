# Find the moment · AI2SEE Stage 1

Search a collection of silent MP4s with OpenCLIP. The [answers](answers.json) and [framing comparison](reliability.json) correspond to the supplied five questions in input order.

![One selected frame per question](contact.jpg)

## Stage 1 reliability audit

[Results, visual review criteria and reproduction commands](EVALUATION.md) cover 15 paraphrases, a literal CLIP baseline, the original checkpoint and two additional public clips. The primary search passed visual review on 15/15 development paraphrases. The center crop passed 14/15. Both views missed the same white van on the separate transfer check. Use the optional search flag `--baseline` to disable temporal parsing.

## Reproduce

Use Python 3.13 (tested on macOS with 3.13.7). Supply the assessment's videos directory and queries.json locally, or substitute their paths below. Use a fresh output directory for each index. The first run needs access to Hugging Face for weights. No footage is sent to the model provider.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

Use unique filename stems as clip IDs. Search needs only the saved index, model and JSON array of id/text objects. It writes contact.jpg and reliability.json alongside the answer file. Keep those filenames free. The index contains thumbnails and belongs outside version control.

## Ranking and timing

OpenCV reads presentation times in milliseconds from the supplied clips. Take the first frame at or after each half-second boundary. This limits image encoding cost while sampling short actions more often than once per second. Faster events can fall between samples. Each sampled frame produces a thumbnail and two unit vectors from [OpenCLIP](https://github.com/mlfoundations/open_clip) ViT-B-32-quickgelu, using [OpenAI weights from timm](https://huggingface.co/timm/vit_base_patch32_clip_224.openai/tree/a6f597a30f7b82c51704746581f9a4e41421e878), open_clip_model.safetensors. Inference runs locally.

The main view resizes the whole thumbnail to 224 × 224 to retain peripheral objects at the cost of distortion. Ordinary queries maximize text/image cosine over all frames. For “X after A and B are gone”, score each clip independently. Require the frame to follow each named object's strongest match in that clip. Add each object's peak cosine minus half its current cosine to the cosine for X, then maximize globally. This rewards earlier evidence and discounts objects still visible. Each view independently falls back to X alone if it has no eligible frame. Scores are ranking values, incomparable across query types. FOUND always returns the best candidate even for absent events.

## What changed after inspection

The raw Q05 text selected V2 at 19.5 s, exactly the Q02 bus frame. A plausible cause is that object words dominate temporal language. Splitting the clause and penalizing current objects alone after their peaks selected the indoor V1 at 43.5 s. Rewarding prior peak evidence as well selected V2 at 54.5 s. At 53.5, 54.5 and 55.5 s the pedestrian moves progressively left. This rule was developed on the example. Test it on unseen clips with repeated appearances and paraphrased questions. A last peak can exclude valid earlier events, and the rule cannot verify direction or handle arbitrary temporal language.

Q01 shows the waiting room, Q02 the bus and Q03 the cyclist. Q04 appears to show someone at the end of the pink bench near the windows. Precise seat contact is harder to judge at this scale.

## Representation reliability

Repeat ranking with the model's aspect-preserving center crop. All five clip IDs agreed, but only Q03 retained its exact timestamp. Absolute shifts were 3, 1, 0, 5 and 5.5 seconds in order. The view_cosine field compares embeddings of the same winning frame under both transforms. Q05 had 0.899 similarity yet moved 5.5 seconds. Check neighboring frames before trusting temporal precision. This probe changes both geometry and visible area and cannot isolate either cause. Agreement measures stability, not accuracy. No official labels or held-out scores were available.

## Original checkpoint measurements and agent log

Apple MPS, cached weights, 120 samples per clip, 240 total, 480 image embeddings. Fresh rebuild took 6.415 s including model loading after imports. Index size was 11,140,216 bytes including thumbnails. After one warm-up, tokenization through ranking took 10.91, 10.98, 10.58, 10.48 and 31.38 ms respectively (median 10.91 ms). This single pass excludes startup and output writing.

The coding agent was asked to persist the index and check retrieval reliability. A second index build followed by a separate search reproduced answers, contact sheet and reliability JSON byte for byte on the same machine. Retain the full-frame ranking and publish crop results as an audit because the crop changed four timestamps. Other devices may differ. The installed environment was used for testing.

## Attribution

[MEVA credit and source information](CREDIT.txt) · Kitware Inc. and IARPA, CC BY 4.0. AI2SEE prepared the excerpts. This project extracted, resized and labeled selected frames for the contact sheet. No endorsement implied.
