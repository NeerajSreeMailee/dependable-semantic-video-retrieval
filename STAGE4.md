# Repeated search and event order

## What changed

The [locked Stage 3 run](stage3_baseline.json) was saved before editing. The [final answers](answers.json) keep the first 20 entries byte-equivalent after serialization, including four NOT_FOUND decisions. The four new results are visually plausible on the supplied clips. This review does not establish hidden-set accuracy.

For simple before/after clauses, split the requested event from its reference. Within each clip, take the reference's strongest frame, then maximize the target score strictly on the requested side of that time. Compare eligible frames across clips. Use 35% full-frame cosine, 25% center cosine and 40% best tile cosine. Existing departure rules and [rejection checks](STAGE3.md) remain active. [Diagnostics](reliability.json) include reference peaks. Scores rank candidates and are not calibrated probabilities.

| Query | Frozen → final | Visible evidence |
|---|---|---|
| Q21 | V2 50 → 50 s | Dark-clothed pedestrian on the driveway left of the red SUV. |
| Q22 | V2 20.5 → 19.5 s | Bus overlaps the lift before the cyclist peak at 35.5 s. |
| Q23 | V4 40.5 → 52 s | Bag on shoulder at the table after bending at 34.5 s. |
| Q24 | V3 52.5 → 53 s | Dark-clothed walker moves left between 52 and 54 s. The light-blue customer is at the table at 42.5 s. |

## Two failure analyses

**V4, 40.5 s.** The upright pose matched Q23, but another customer obscured the shoulder. The frame did not establish the bag's position. Separating the earlier bend from the requested state selected 52 s, where the bag is visible. A later peak could still refer to another person because there is no identity tracking.

**V2, 35.5 s.** Q22 asks for a time before the cyclist appears. The reference detector peaks at 35.5 s even though a cyclist is already visible at 32.5 s. A bus frame in that interval could pass incorrectly. The selected 19.5 s frame precedes both observations. Detecting onset would require testing sustained evidence rather than treating a peak as arrival.

## Matched performance test

Python 3.13.7, Apple MPS, local weights, 480 frames at 2 Hz, 120 per clip. One shared index took 33.58 s including model loading, decode, ten views per sample, feature extraction and disk writes. Size was 28,751,195 bytes including thumbnails. Both workers used identical inputs, 224-pixel model views and the same temporal and verification logic.

| Metric | No text cache | 512-entry text cache |
|---|---:|---:|
| Fresh process to ready | 2.556 s | 2.261 s |
| First query | 107.37 ms | 99.43 ms |
| First 24 queries, summed | 678.99 ms | 652.46 ms |
| Warm median | 23.55 ms | 1.27 ms |
| Warm p95 | 41.47 ms | 2.20 ms |

[Raw per-query times](measurements.json) cover one complete warm-up followed by three passes in order, 72 measured queries per worker. The timer synchronizes MPS at both ends. It includes text extraction on misses, similarity search, rejection, diagnostics, thumbnail decoding and drawing. Final file serialization is outside query latency. Cold start includes process launch, imports, index, model and tokenizer loading. OS caches were not cleared. The uncached process ran first.

## AI log

Asked the coding agent to isolate repeated work. Accepted its proposal to cache normalized text vectors only. The baseline encoded 208 prompts including warm-up. The revised version had 48 misses and 160 hits, using about 96 KiB of vector payload plus overhead. Ranking and verification still run every time. Answers, diagnostics and contact sheets matched byte for byte across cache modes. New processes start empty, and novel prompts may see no gain. A separate smoke test used renamed clip IDs and two reworded requests without source edits.
