# Stage 2 · Search for details

## Prediction before changing retrieval

The locked Stage 1 code ranked the hallway at 52.5 s for Q06. In the supplied V1 MP4 at 33.5 s the patterned bag occupies a small area on the right bench. At 224 pixels across, resizing the entire scene leaves little detail for the pattern. I predict that overlapping, source-resolution crops will promote the waiting room. A crop may lose the spatial context needed for Q10. Compare both on the same four clips.

## What the frames show

[Side-by-side evidence](comparison.jpg) pairs the actual top-ranked frames, with frozen results on the left. [Frozen answers](frozen_answers.json) and [revised answers](answers.json) use the same 480 samples. The original two-clip Stage 1 run is a separate experiment.

| Query | Frozen clip / seconds | Revised clip / seconds | Visual review |
|---|---|---|---|
| Q01 | V4 17.5 | V1 28 | Hallway replaced by indoor rows of benches. |
| Q02 | V2 19.5 | V2 18.5 | White bus crossing the foreground in both. |
| Q03 | V2 35.5 | V2 35.5 | Rider between vehicles. |
| Q04 | V3 10 | V1 23 | Gym replaced by person seated on pink bench by window. |
| Q05 | V2 54.5 | V2 54.5 | Walker moving left after bus and cyclist. |
| Q06 | V4 52.5 | V1 27.5 | Patterned backpack on right black bench, confirming the prediction. |
| Q07 | V2 25 | V2 24.5 | Small dark red hydrant above the left vehicle roof. Base partly hidden. |
| Q08 | V3 5.5 | V3 5.5 | Silver dispensers on left table beside bleachers. |
| Q09 | V4 1 | V4 1 | Orange packets on near end of table, lockers at right. |
| Q10 | V3 10 | V3 5.5 | Red top left of all chair rows on gym floor. |
| Q11 | V1 33.5 | V4 35 | Person in black bent over floor bag. Green footwear and bun are clearer earlier in the sequence than during the bend. |
| Q12 | V3 39.5 | V3 45.5 | Approach replaced by extended arm over the drinks table. Shirt shade and exact item are less clear. |
| Q13 | V4 1 | V4 10 | Seated pose replaced by rise. At 9.5, 10 and 10.5 s the person lifts from the chair and straightens. |

Six visible misses improved. No earlier query showed a visible regression against the four-clip baseline. Q01 and Q04 had previously worked with only two clips, illustrating how new distractors can displace correct answers. The coding agent reviewed these development results using the selected images and original video details. No independent labels or official score were available.

## Why the representations differ

The same frozen CLIP encoder sees a resized whole frame, a center crop and eight square crops from the source before thumbnailing. The four columns and two rows include all corners. Each tile spans 62% of the shorter side. Very wide videos can leave gaps. Ordinary ranking uses 35% whole-frame cosine, 25% center cosine and 40% maximum tile cosine. This retains context when a crop contains a similar but unrelated object. Departure clauses keep Stage 1 full-frame temporal scoring.

[View audit](reliability.json) records whole, center and strongest regional moments. Tile numbers start at zero in row-major order. All three picked the same clip on 8/13 queries. Four of five disagreements accompanied a frozen miss (Q01, Q04, Q06, Q11). Q08 was already correct. Even with clip agreement, Q12 and Q13 missed the action in the baseline. The top tile is a ranking diagnostic, not a verified object location. For Q07, inspection found the hydrant at left even though the regional maximum was on the right.

### Original action-timing experiment

The following experiment predates the [wording revision](WORDING.md), which replaced the bend and rise scoring rules and added short text cues.

Simple fusion alone selected V1 4 s for Q11, V3 5.5 s for Q12 and V4 51 s for Q13. None showed the requested action. For selected interaction verbs, first find the clip and tile with highest query cosine across all frames. For bending and rising, add 0.35 times the distance from the tile's usual appearance (one minus dot product with its clip mean) to local cosine. For reaching, rank that tile over time using the generic pose prompt in main.py. The original query determines the location, so a pose involving a different person in the same tile can still win. The search never consults query IDs or source annotations.

The action rules, prompt and weight were developed after inspecting these clips. I compared several pose descriptions and change weights. The 0.35 weight moved Q13 from 51 to 10 seconds. Background changes, moving cameras, ambiguous verbs and an incorrect initial tile can defeat the method. Ranking scores differ by method and are not probabilities.

## Original measured cost

Python 3.13.7, macOS Apple MPS, cached weights, 2 Hz, four one-minute clips. One measured run per variant. Index timing includes model loading after imports. Warm latency covers text encoding and selection after one warm-up, excluding image assembly and writes.

| Measure | Frozen | Stage 2 |
|---|---:|---:|
| Sampled frames | 480 | 480 |
| Image vectors | 960 | 4,800 |
| Index build | 11.97 s | 34.11 s |
| Disk including thumbnails | 20,886,875 B | 28,751,195 B |
| Peak resident memory during indexing | 965,509,120 B | 994,344,960 B |
| Median warm time across 13 queries | 11.29 ms | 10.84 ms |

Indexing took 2.85 times as long. Similar warm medians do not establish a speedup. Device load affects timings. The additional pose pass for Q12 took the query to 21.55 ms.

## Agent log and verification

Instruction was to freeze the old system before adding regional evidence. Ran the submitted commit on all four clips before editing, saved both rankings and inspected the Q06 miss. Retained global context after reviewing the isolated regional results. Added synthetic tests for a small object losing to a whole-frame distractor and for pose reranking escaping the selected clip or tile. In the original run nine tests passed including a fresh four-video rebuild and two independent searches. A separate replay reproduced the published JSON files and contact sheet byte for byte.
