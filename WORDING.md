# How well does the search handle rewording?

| Visual evidence at the selected moment | Previous | Revised |
|---|---:|---:|
| Supplied questions | 13/13 | 13/13 |
| Development paraphrases | 17/26 | 26/26 |
| Reserved wording on the same clips | Not run | 13/13 |
| Separate public-video probes | 6/8 | 6/8 |

The coding agent assessed the central scene or action. Some clothing details in the bend and reach are uncertain. The 26 prompts guided development. The [additional 13](fresh.txt) were written before changing the code and evaluated after choosing the rules. They share the same author, events and videos. No independent grader or hidden assessment results are available.

[Paired selections](wording.csv) show all nine changed development results. The other 17 stayed at the same moment. On the supplied set only Q01 and Q10 changed timestamps, both within the intended scene. The external replay reproduced the earlier rankings including the two-bottle count error and the blank backdrop mistaken for a flip chart.

## What changed

| Prompts | Earlier failure | Revised evidence |
|---|---|---|
| Q01a/b | Gym | V1 28 s, multiple waiting-room benches |
| Q05b | Bus still present | V2 48.5 s, pedestrian moving left |
| Q10b | Mid-stride | V3 10 s, standing to the left of chairs |
| Q11a/b | Wrong room | V4 35 and 34.5 s, bending over the floor bag |
| Q12b | Arm no longer extended | V3 45.5 s, reach across table |
| Q13a/b | Seated or already standing | V4 10 s, chair rise between 9.5 and 10.5 s |

For recognized waiting areas, bending targets and color-qualified standing descriptions, combine 45% of the original similarity with 55% of a shorter cue. This reduces sensitivity to extra details but can underweight a qualifier. A departure rule now handles “out of sight”. Arm extension can trigger the existing reach pose search. The bend uses the strongest localized match because emphasizing visual change selected an unrelated movement at 51.5 s in a trial.

For a rise, use the query to select a clip. Compare standing and sitting cosines in each tile. Pick the largest increase in that margin over two sampling intervals. The selected time is the later sample. This can follow a different person in a crowded room. The prompt uses table context when mentioned. The rules and prompts were selected on these examples. They are English heuristics and do not provide general language understanding.

## Replay

After building the Stage 2 index, run the commands below. Inspect the generated contact sheet for evidence. The CSV compares moments only and never assigns correctness automatically.

```sh
python check_wording.py --index index --out wording_check
diff wording.csv wording_check/wording.csv
```

The 39 results matched their separate development and reserved runs. Eleven automated tests passed, including a fresh index and two independent searches. The published answers used a warm median of 11.80 ms over 13 questions on Apple MPS. Q13 took 32.24 ms with two additional text encodings. The [earlier audit](ROBUSTNESS.md) stays available for comparison.

## Follow-up on the two external misses

The [original transfer run](external_results.csv) supported 6/8 requests. After inspecting the two misses, the [revised run](tuned_external.csv) supported 8/8 on those same prompts. This is a development result. An independent transfer estimate would require new footage and prompts.

| Probe | Earlier selection | Revised selection | Visual check |
|---|---|---|---|
| B1 | Bottle clip 8.51 s | Bottle clip 1.01 s | Three separated blue-capped bottles now visible instead of two |
| C2 | Produce conveyor 0.50 s | Classroom 6.50 s | Blank flip chart visible on the right by the windows |

For explicit counts from two through six, the ranker adds the cosine for a short count-and-noun phrase and subtracts the corresponding phrase with one fewer item. This costs two text encodings. It can misread complex noun phrases or irregular plurals and does not count detected objects. For a recognized room beside an architectural term such as “office window”, 65% of the similarity comes from the room alone and 35% from the full request. This costs one extra encoding and may overemphasize the scene. These rules were chosen on the examples. Neither uses clip IDs or timestamps.

The other six external selections were unchanged. All 13 supplied outputs and the 39 wording selections matched the prior revision. With the two indexes prepared as in the historical robustness study, replay from the current checkout using:

```sh
python audit_stage2.py --index index --extra scratch/extra --queries external_probes.json --output repeat_external.csv
diff tuned_external.csv repeat_external.csv
```
