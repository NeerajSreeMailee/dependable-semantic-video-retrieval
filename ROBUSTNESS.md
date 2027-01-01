# Stage 2 robustness audit before the wording revision

Replay this historical study at [commit 4112eea](https://github.com/NeerajSreeMailee/dependable-semantic-video-retrieval/tree/4112eeaf67620c77d29f5ee1b49830855d567c52). See [the follow-up](WORDING.md) for current results.

The strongest improvement on the supplied wording was action timing. That advantage disappeared on new wording. Keep the 13 original examples separate from the stress tests.

## Same frames, different ranking rules

| Agent-reviewed evidence | Full frame | Full + center | Add regions | Add action timing |
|---|---:|---:|---:|---:|
| 13 supplied questions | 7 | 9 | 10 | 13 |
| 26 fresh paraphrases | 15 | 16 | 17 | 17 |
| 8 probes on four new clips | 6 | 5 | 6 | 6 |

The [published model](https://github.com/NeerajSreeMailee/dependable-semantic-video-retrieval/tree/ee3103d97c36dd4d1ad1feace6f28ac5b2e1d36b) was unchanged. Full and final reproduced all 13 previously saved selections. Two views use weights 35:25 normalized to sum to one. Fusion adds the strongest tile at 40%. Final applies the existing action rules. All variants retain Stage 1 departure handling. This isolates ranking choices using the same index, so it does not measure the runtime of four independent implementations.

The coding agent wrote [two variants per family](paraphrases.txt) before scoring them, then inspected candidate frames. There was no independent human grader. These are correlated development examples. The [judgments](judgments.csv) record visible support, including uncertainty for Q11 and Q12. An upright person mid-stride was insufficient for “standing” in Q10b. The alternative reach at 54 s is a borderline positive for fusion. Reclassifying it would reduce fusion to 16/26. See [paired selections](paired.csv).

## What agreement tells us

Full, center and best-region rankings picked the same clip on 21/26 paraphrases. Final evidence was supported in 15/21 of these cases and 2/5 disagreements. Reviewing only disagreements would catch just three of nine misses. Q11a and Q11b agreed on the wrong room. Q13a found the hallway but selected the seated person before the rise. Both waiting-room variants picked the gym. The next useful check is whether a posture actually changes across adjacent frames.

## Transfer check

Four previously unused [Intel sample videos](https://github.com/intel-iot-devkit/sample-videos/tree/57978890822836f2b4743852f04f62fc511757e4) contributed 96 more frames. The eight [new questions](external_probes.json) were written after scene previews. All eight clips competed together. The original four served as distractors. These probes test scene and object transfer only. They do not establish performance on hidden assessment data or novelty relative to CLIP pretraining.

[Results](external_results.csv) show the intended video in 7/8 cases but visible support in 6/8. All three views agreed on the clip every time. B1 requested three bottles and returned two. C2 matched a blank conveyor backdrop instead of the classroom flip chart. For B2 “several” required at least three. No external footage is included.

## Storage experiment

On the 480-frame index, the NumPy vector file shrank from 9,830,528 to 4,915,328 bytes when saved as float16. Keeping thumbnails and metadata would reduce total disk use from 28,751,195 to 23,835,995 bytes (17.1%). Rounding vectors to float16 and restoring float32 for ranking preserved the top clip and sampled timestamp on all 47 questions in both runs. This does not imply identical scores, lower build time or faster search. The production index remains float32. [Measured indexing costs](STAGE2.md) still apply.

## Replay

Follow the README to prepare index and queries.json. Use the same environment and FFmpeg with libx264. The report checks saved selections before applying the visual judgments. If any moment differs, review it separately.

```sh
python audit_stage2.py --index index --queries queries.json --output replay.csv
mkdir -p scratch/new
rev=57978890822836f2b4743852f04f62fc511757e4
for name in classroom bottle-detection fruit-and-vegetable-detection store-aisle-detection; do
  curl -fsSL "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/$rev/$name.mp4" -o "scratch/$name.mp4"
  ffmpeg -loglevel error -i "scratch/$name.mp4" -t 12 -an -c:v libx264 "scratch/new/$name.mp4"
done
python main.py index --videos scratch/new --out scratch/extra
python audit_stage2.py --index index --extra scratch/extra --queries external_probes.json --output replay_extra.csv
python report_stage2.py replay.csv replay_extra.csv
```

For the stored counts alone run `python report_stage2.py`. The audit deliberately keeps both precisions in memory. It never uses review labels for retrieval.
