# When should search return nothing?

The [locked Stage 2 commit](https://github.com/NeerajSreeMailee/dependable-semantic-video-retrieval/tree/188d765004a51a5ee0deec4a985806a62ca68e84) returned a moment for every question. I saved [all 20 baseline answers](stage2_baseline.json) before editing. The first 13 matched the submitted answers exactly. The [revised answers](answers.json) reject four unsupported requests, retain all 16 judged present and correct one mistimed interaction. See the [paired frames](comparison.jpg). Rejected thumbnails show the discarded candidate for inspection.

## Evidence rule

First rank as in Stage 2. A simple English parser extracts a subject, skipping generic people and using a two-word phrase for plural objects. Across all ten representations, compare the subject's highest cosine anywhere with its highest cosine in the selected clip. Reject if the archive peak is at least 0.260 and the gap exceeds 0.022. This tests whether the scene matched while the object was better supported elsewhere. Missing subject parses skip this test.

For an explicit bright hue, also reject when fewer than 0.1% of thumbnail pixels fall within eight OpenCV hue units of it with saturation at least 120 and brightness at least 140. Either veto produces only id and NOT_FOUND. Otherwise keep the original FOUND fields. [Diagnostics](reliability.json) record the actual peaks, pixel fractions and reasons. Scores are ranking signals, not probabilities.

## Calibration and separation

Initial calibration used Q02–Q04 and Q14/Q16. Bus and bicycle positives had matching clip and archive peaks around 0.286 and 0.281. For Q14, cyclist peaked at 0.269 across clips but only 0.238 in the gym. I chose a floor just below that archive peak and a gap below the observed 0.031. Q16 had zero bright yellow pixels. The low color floor permits small patches while excluding complete absence. These are manually chosen heuristics with very few examples.

After the first pass, Q08 and Q19 became development cases. A lone noun incorrectly rejected the dispensers. Keeping the compound fixed that loss. The original reach prompt put Q19 at 39 s before contact. For exchange wording, rank the mean of the two strongest tiles in the localized clip. This retains both participants and selected 51.5 s. These two examples are excluded from the separate evaluation.

| Group | Genuine | Absent | False matches rejected | Genuine requests rejected |
|---|---:|---:|---:|---:|
| Initial calibration, 5 | 3 | 2 | 2 | 0 |
| Follow-up development, 2 | 2 | 0 | 0 | 0 |
| Remaining 13 | 11 | 2 | 2 | 0 |
| Total | 16 | 4 | 4 | 0 |

The remaining group is Q01, Q05–Q07, Q09–Q13, Q15, Q17, Q18 and Q20. None selected the rejection thresholds. Its nine older questions were already used for Stage 2 retrieval development. The four new questions were visible during assessment review. This is a same-archive check, not a blind or independent benchmark.

## Visual review

Q01–Q13 retained exactly the same clip, time and score as the frozen run. [Earlier frame review](STAGE2.md) documents the corresponding revised column and uncertainty about clothing in Q11 and Q12. The two original baselines differ because Stage 1 used fewer views.

| Query | Frozen candidate | Stage 3 | Evidence |
|---|---|---|---|
| Q14 | V3 46.5 | NOT_FOUND | Gym floor and chairs, no cyclist. Stronger cyclist evidence outdoors. |
| Q15 | V1 28 | Retained | Small white sign on a black pole by the left wall. |
| Q16 | V2 14.5 | NOT_FOUND | Passing bus is white. |
| Q17 | V1 37 | Retained | Pale bag beside the seated person in a light top. |
| Q18 | V4 53 | NOT_FOUND | Locker corridor, no bright yellow helmet visible. |
| Q19 | V4 39 | V4 51.5 | Customer in sunglasses reaches across the table and hands meet. |
| Q20 | V1 28 | NOT_FOUND | Pink bench present, no red bicycle. Stronger bicycle evidence outdoors. |

Agent visual judgments rely on sampled footage and original-frame inspection. They cannot prove absence between frames. A correct object elsewhere in the clip can mask a wrong timestamp. Unrelated colored pixels can satisfy the hue test, and lighting can hide a true color.

## Initial stress check and agent log

The instruction was to preserve the frozen run and evaluate rejection separately. Checked the two unexpected development failures above and reran all 20. Also tested [six additional prompts](rejection_checks.json) with [original results](https://github.com/NeerajSreeMailee/dependable-semantic-video-retrieval/blob/2eeb0a37858c78cc7669b76f3ecf8964175efc82/rejection_results.json). The initial parser treated “gymnasium” as the subject of “bus inside the school gymnasium”. Added spatial boundaries and a regression test. After this adjustment two of three negatives were rejected. The absent giraffe still returned a hallway because evidence was weak everywhere. All three positives were accepted but only the cyclist and bus were correctly localized. The backpack query picked the gym. These failures illustrate why acceptance and correct localization need separate review.

## Follow-up · Object evidence versus scene context

Both misses on the original six prompts were used for development. For short requests with an unmodified subject, strip the command prefix and terminal punctuation before ranking. This moved the backpack from the gym to the right bench in V1 at 28 s. For weak archive-wide object peaks (below 0.25), replace the noun with “thing” and rescore the same frame with the same view weights. Reject if the original phrase gains less than 0.005. This compares the contribution of the subject against a nearly identical scene description. The extra check only applies to simple requests the parser recognizes.

The giraffe had a higher raw peak (0.249) than the backpack (0.243). A simple minimum alone would have lost the backpack. Their respective gains were 0.00035 and 0.01592. Both cutoffs were selected using these cases. The [six revised results](rejection_results.json) are development results. The parser now handles “moving” and avoids treating “bus” as plural. All 20 assessment answers stayed byte-identical.

### Reserved negatives

Eight [author-written negatives](negative_holdout.json) were set aside before choosing the rule and run afterward without retuning. The system rejected five, including the elephant, refrigerator, purple tractor, indoor bicycle and hallway bus. Three false acceptances remain. The piano and zebra exceeded the weak-evidence cutoff. The sailboat gained 0.026 over the generic prompt despite no visible boat. Reviewed the three selected frames and found only the waiting room or gym. See [decisions](negative_results.json) and [diagnostics](negative_evidence.json).

These are additional questions on familiar footage, not independent human labels or new videos. A negative-only test cannot measure lost positives. The original 16 accepted assessment requests remained accepted. The new branch adds two text encodings when triggered.
