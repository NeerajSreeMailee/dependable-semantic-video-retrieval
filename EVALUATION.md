# Does the same evidence survive a change of framing?

Two rankings agreed on the video for all 20 assessment prompts. Only one pair selected exactly the same moment. On visual review, both selected moments supported the request in 19 cases. For the remaining pair only the full-frame ranking found the requested event.

## Comparison on the same saved index

| Full-frame ranking | Supplied | New wording | Combined | After-departure family |
|---|---:|---:|---:|---:|
| Literal CLIP cosine | 4/5 | 12/15 | 16/20 | 0/4 |
| [First checkpoint](https://github.com/NeerajSreeMailee/dependable-semantic-video-retrieval/tree/460ce021315c5a5a467e709dae64b0e24bedab90) | 5/5 | 12/15 | 17/20 | 1/4 |
| [Earlier parser](https://github.com/NeerajSreeMailee/dependable-semantic-video-retrieval/tree/730267ab5c6c398807c71ae7823155ea1e92c8a5) | 5/5 | 14/15 | 19/20 | 3/4 |
| Current parser | 5/5 | 15/15 | 20/20 | 4/4 |

Counts are judgments of visible evidence by the coding agent. These are five correlated query families on two familiar clips. The 15 additional prompts were authored during development. The gain over the first checkpoint comes entirely from three supported phrasings of one event. No model training, independent annotation or official grading was involved.

The parser recognizes leading and trailing departure clauses with “after” or “once”. Q05a and Q05b now select the walker at 54.5 s instead of the bus at 19.5 s. After inspecting the Q05c miss, we added a general rule for paired exclusions such as “when neither ... nor ... remains”. This is an in-sample fix. The wording and review criteria were unchanged. The rule assumes object peaks precede departure and cannot infer motion direction. Repeated appearances and objects absent throughout a clip can break it.

## Representation reliability

For each query compare whole-frame square resizing with an aspect-preserving center crop. Inspect the original thumbnails selected by each ranking. Count a match when the requested subject and setting or event are visible, allowing different moments. For the walking event check movement across neighboring frames and require that the bus and cyclist have passed. Q04 seat contact is less clear at thumbnail scale. The cyclist in Q03b/c is near the right edge at 38 s. These judgments are approximate.

| Revised search | Same clip | Exact time and clip | Median absolute shift | Both moments supported | Both missed |
|---|---:|---:|---:|---:|---:|
| Assessment and paraphrases | 20/20 | 1/20 | 4.00 s | 19/20 | 0/20 |
| Additional scenes | 6/6 | 0/6 | 2.62 s | 5/6 | 1/6 |

Q01b moved 43.5 seconds within the same waiting room and remained useful. For Q05c, the pedestrian moves left across 47.5, 48.5 and 49.5 s. Full-frame search selected 48.5 s. The crop selected 36 s while the cyclist was still present, despite a same-frame cosine of 0.88136 at the full-frame winner. Image similarity alone cannot certify that the text was satisfied. The framing change affects both geometry and context. This study cannot isolate their individual effects.

[Reviewed pairs](review.csv) are deduplicated across methods by question and both moments. Full and crop judgments refer to the returned moments in the original scene. The search code never reads these judgments. Review changed results before assigning new labels.

## Additional scenes

After preparing the ranking rules, previewed the opening images of two public OpenCV clips to write six [scene and object probes](transfer.json). Searched both alongside the two supplied clips, with all four competing. The first three targeted tree, the last three vtest. The test included 318 sampled frames. T1–T5 retrieved foliage, pedestrians and a tripod as requested. T6 retrieved a white bus in V2 instead of the parked white van in vtest. Both views made this error. No adjustments were made to address it.

This is a small transfer check on previously unused footage with known scene contents. It does not establish performance on the evaluator's hidden videos, temporal transfer or independence from CLIP pretraining.

## Reproduce

Use the environment and assessment index described in the README. Set DATA to the supplied folder. The integration test rebuilds the index and runs two separate search processes. The optional historical comparison requires the original commit in local Git history.

```sh
export DATA=/path/to/AI2SEE_Stage_1
AI2SEE_DATA="$DATA" python -m unittest -v
python evaluate.py index "$DATA/queries.json" audit
git show 460ce021315c5a5a467e709dae64b0e24bedab90:main.py > audit/previous.py
python audit/previous.py search --index index --queries audit/questions.json --out audit/previous/answers.json
python summarize.py audit/baseline audit/previous audit/default
```

For the optional transfer check use FFmpeg with libx264 and the [OpenCV 4.12.0 samples](https://github.com/opencv/opencv/tree/4.12.0/samples/data). Keep these files local. Start with an empty pool directory.

```sh
mkdir pool
cp "$DATA"/videos/*.mp4 pool/
for name in tree vtest; do
  curl -fsSL "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/$name.avi" -o "$name.avi"
  ffmpeg -loglevel error -i "$name.avi" -t 20 -an -c:v libx264 "pool/$name.mp4"
done
python main.py index --videos pool --out mixed
python main.py search --index mixed --queries transfer.json --out transfer/answers.json
python summarize.py transfer
```

Python 3.13.7 on macOS, fresh virtual environment, pinned direct dependencies, pip check passed and cached weights loaded offline. Seven tests passed including the real-video integration test. The revised CLI reproduced all three published outputs byte for byte. On Apple MPS the integration build took 6.505 s for 240 samples and 11,140,216 bytes. Median warm ranking times were 11.35 ms and 11.13 ms over five queries in each process. Hardware, codecs and library versions may change timings and near-ties.

## Agent verification log

The instruction was to test whether retrieval survived rewording and framing changes. A draft parser stripped punctuation even from ordinary questions, changing Q04 from 3.5 to 7 seconds. Restored literal text outside recognized clauses, added a regression test and reran the comparison. The paired-exclusion test failed before the change and passed afterward. Only Q05c changed among the 20 rankings. The crop miss and transfer failure remain documented.
